// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! An image's texels in memory, read and written in the image's format. Optimal images use the
//! GPU's tiled layout ([`Tiled`]), depth and stencil as two planes: D16 as 16 bits, D24 and D32
//! as FP32 (how the hardware tests and stores them), stencil as a byte. Linear, block-compressed
//! and odd-sized formats stay row-major.

use crate::ffi::*;
use crate::fmt;
use crate::image::{Image, blocks};
use crate::memory::{Host, ViewBuffer};
use borg_layout::image::{Blocks, Shape, Tiled};

const Z24_MAX: f64 = 16777215.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Planes {
    Color,
    /// Depth in plane 0, two bytes (D16) or four (FP32); stencil in plane 1 when it has one.
    Depth {
        z16: bool,
        stencil: bool,
    },
    Stencil,
}

#[derive(Clone, Copy)]
enum Kind {
    Linear(Shape, Blocks),
    Tiled(Tiled, Planes),
}

/// Whether and how an image of format `f` is stored tiled. Storage images stay linear: shaders
/// address them by rows.
pub fn planes(
    f: VkFormat,
    tiling: VkImageTiling,
    usage: VkImageUsageFlags,
    flags: VkImageCreateFlags,
) -> Option<Planes> {
    let pf = fmt::pipe(f);
    let b = blocks(f);
    // A storage image is tiled only where shaders address it in place (storage_layout): not a
    // 16-byte texel, whose halves lie 128 bytes apart in a tile, nor views in other formats.
    let linear_storage = usage & VK_IMAGE_USAGE_STORAGE_BIT != 0
        && (b.bs == 16
            || flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT != 0
            || !unsafe { borg_lower_image_in_place(pf) });
    if tiling != VK_IMAGE_TILING_OPTIMAL
        || linear_storage
        || fmt::is_compressed(pf)
        || b.bw * b.bh * b.bd != 1
    {
        return None;
    }
    let (z, s) = (fmt::vk_has_depth(f), fmt::vk_has_stencil(f));
    match (z, s) {
        (true, _) => Some(Planes::Depth {
            z16: !crate::format::depth_is_d32(f),
            stencil: s,
        }),
        (false, true) => Some(Planes::Stencil),
        _ => matches!(b.bs, 1 | 2 | 4 | 8 | 16).then_some(Planes::Color),
    }
}

/// The tiled layout of an image with `planes`.
pub fn tiled_layout(shape: Shape, f: VkFormat, planes: Planes) -> Tiled {
    let one = |bs| Blocks {
        bs,
        bw: 1,
        bh: 1,
        bd: 1,
    };
    let p = match planes {
        Planes::Color => [blocks(f), one(0)],
        Planes::Depth { z16, stencil } => [one(if z16 { 2 } else { 4 }), one(stencil as u32)],
        Planes::Stencil => [one(1), one(0)],
    };
    Tiled {
        shape,
        planes: p,
        plane1: 0,
    }
}

pub struct Texels<'a> {
    host: Host<'a>,
    pf: pipe_format,
    bs: usize,
    is3d: bool,
    extent: [u32; 3],
    kind: Kind,
    /// The last linear level and layer: key, offset, row, slice and sample plane bytes.
    lin: std::cell::Cell<[u64; 5]>,
}

fn kind(img: &Image) -> Kind {
    let shape = crate::image::shape(img);
    let tiling = crate::modifier::effective(img.vk.tiling, img.vk.drm_format_mod);
    match planes(
        img.vk.format,
        tiling,
        img.vk.usage as VkImageUsageFlags,
        img.vk.create_flags as VkImageCreateFlags,
    ) {
        Some(p) => Kind::Tiled(
            Tiled {
                plane1: img.plane1,
                ..tiled_layout(shape, img.vk.format, p)
            },
            p,
        ),
        None => Kind::Linear(shape, blocks(img.vk.format)),
    }
}

/// The image's tiled layout, None for a linear one; unlike `Texels::of` it does not read the
/// image, which over the board's link would fetch it.
pub fn tiled_of(img: &Image) -> Option<(Tiled, Planes)> {
    match kind(img) {
        Kind::Tiled(t, p) => Some((t, p)),
        Kind::Linear(..) => None,
    }
}

/// A depth/stencil texel of format `pf` as its planes store it: depth (D16 in the first two
/// bytes, else FP32) and stencil.
pub fn depth_planes(pf: pipe_format, data: &[u8]) -> ([u8; 4], u8) {
    match pf {
        PIPE_FORMAT_Z16_UNORM => ([data[0], data[1], 0, 0], 0),
        PIPE_FORMAT_Z16_UNORM_S8_UINT => ([data[0], data[1], 0, 0], data[2]),
        PIPE_FORMAT_Z32_FLOAT => (data[..4].try_into().unwrap(), 0),
        pf => {
            let w = u32::from_le_bytes(data[..4].try_into().unwrap());
            let z = if pf == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT {
                f32::from_bits(w)
            } else {
                let u = if pf == PIPE_FORMAT_X8Z24_UNORM || pf == PIPE_FORMAT_S8_UINT_Z24_UNORM {
                    w >> 8
                } else {
                    w & 0xFF_FFFF
                };
                (u as f64 / Z24_MAX) as f32
            };
            (z.to_le_bytes(), fmt::unpack_s(pf, data))
        }
    }
}

impl<'a> Texels<'a> {
    /// The image's texels on the host, once what the ring holds has rendered.
    pub fn of(img: &'a Image) -> Option<Self> {
        if !crate::host::host() {
            return None;
        }
        let kind = kind(img);
        let e = img.vk.extent;
        Some(Texels {
            host: img.host()?,
            pf: fmt::pipe(img.vk.format),
            bs: blocks(img.vk.format).bs as usize,
            is3d: img.vk.image_type == VK_IMAGE_TYPE_3D,
            extent: [e.width, e.height, e.depth],
            kind,
            lin: std::cell::Cell::new([u64::MAX; 5]),
        })
    }

    /// Bytes of one texel (block) in the image's format.
    pub fn bs(&self) -> usize {
        self.bs
    }

    pub fn tiled(&self) -> Option<(Tiled, Planes)> {
        match self.kind {
            Kind::Tiled(t, p) => Some((t, p)),
            Kind::Linear(..) => None,
        }
    }

    fn linear(
        &self,
        s: &Shape,
        b: Blocks,
        level: u32,
        layer: u32,
        [x, y, z]: [u32; 3],
        smp: u32,
    ) -> usize {
        // A copy walks one level and layer texel by texel: its offsets are computed once.
        let key = (level as u64) << 32 | layer as u64;
        let mut c = self.lin.get();
        if c[0] != key {
            let (off, stride) = s.level_offset(level, if self.is3d { 0 } else { layer }, b);
            let w = |e: u32, block: u32| {
                e.checked_shr(level).unwrap_or(0).max(1).div_ceil(block) as u64
            };
            let row = stride as u64 * b.bs as u64;
            c = [
                key,
                off,
                row,
                row * w(self.extent[1], b.bh),
                s.sample_plane_size(b),
            ];
            self.lin.set(c);
        }
        let [_, off, row, slice, plane] = c;
        (off + z as u64 * slice + y as u64 * row + x as u64 * b.bs as u64 + smp as u64 * plane)
            as usize
    }

    fn at(&self, t: &Tiled, p: usize, level: u32, layer: u32, xyz: [u32; 3], smp: u32) -> usize {
        t.texel(p, level, if self.is3d { 0 } else { layer }, xyz, smp) as usize
    }

    /// Texel `xyz` (in blocks; z is the slice of a 3D image) of `level`, `layer` and sample `smp`
    /// into `out`, which holds at least `bs()` bytes.
    pub fn read(&self, level: u32, layer: u32, xyz: [u32; 3], smp: u32, out: &mut [u8]) -> bool {
        let out = &mut out[..self.bs];
        let h = &self.host;
        match &self.kind {
            Kind::Linear(s, b) => h.read(self.linear(s, *b, level, layer, xyz, smp), out),
            Kind::Tiled(t, Planes::Color) => {
                let o = self.at(t, 0, level, layer, xyz, smp);
                if self.bs == 16 {
                    let (a, b) = out.split_at_mut(8);
                    h.read(o, a) && h.read(o + 128, b)
                } else {
                    h.read(o, out)
                }
            }
            Kind::Tiled(t, Planes::Stencil) => h.read(self.at(t, 0, level, layer, xyz, smp), out),
            Kind::Tiled(t, Planes::Depth { z16, stencil }) => {
                let mut zb = [0u8; 4];
                let n = if *z16 { 2 } else { 4 };
                if !h.read(self.at(t, 0, level, layer, xyz, smp), &mut zb[..n]) {
                    return false;
                }
                let mut s = [0u8];
                if *stencil && !h.read(self.at(t, 1, level, layer, xyz, smp), &mut s) {
                    return false;
                }
                out.fill(0);
                match self.pf {
                    PIPE_FORMAT_Z16_UNORM => out.copy_from_slice(&zb[..2]),
                    PIPE_FORMAT_Z16_UNORM_S8_UINT => {
                        out[..2].copy_from_slice(&zb[..2]);
                        out[2] = s[0];
                    }
                    PIPE_FORMAT_Z32_FLOAT => out.copy_from_slice(&zb),
                    pf => {
                        let z = f32::from_le_bytes(zb);
                        if pf == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT {
                            out[..4].copy_from_slice(&zb);
                        } else {
                            let u = (z.clamp(0.0, 1.0) as f64 * Z24_MAX).round() as u32;
                            out[..4].copy_from_slice(
                                &(if pf == PIPE_FORMAT_X8Z24_UNORM
                                    || pf == PIPE_FORMAT_S8_UINT_Z24_UNORM
                                {
                                    u << 8
                                } else {
                                    u
                                })
                                .to_le_bytes(),
                            );
                        }
                        if *stencil {
                            fmt::pack_s(pf, out, s[0]);
                        }
                    }
                }
                true
            }
        }
    }

    /// A `w` x `h` region at `x0, y0` of a single-sample colour image between the image and linear
    /// rows of `pitch` bytes at `at` in `buf`, a tile row at a time; false where it does not apply.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_region(
        &self,
        level: u32,
        layer: u32,
        [x0, y0]: [u32; 2],
        [w, h]: [u32; 2],
        buf: &Host,
        at: usize,
        pitch: usize,
        to_buffer: bool,
    ) -> bool {
        let Kind::Tiled(t, Planes::Color) = &self.kind else {
            return false;
        };
        if self.bs == 16 || t.shape.samples > 1 || self.is3d || w == 0 || h == 0 {
            return false;
        }
        let bs = self.bs;
        let dim = |e: u32| e.checked_shr(level).unwrap_or(0).max(1) as usize;
        let (lw, lh) = (dim(t.shape.extent[0]), dim(t.shape.extent[1]));
        let (x0, y0, w, h) = (x0 as usize, y0 as usize, w as usize, h as usize);
        if x0 + w > lw || y0 + h > lh {
            return false;
        }
        let tpr = lw.div_ceil(4);
        let base = t.level_base(0, level, layer) as usize;
        let (Some(img), Some(lin)) = (
            self.host.span(base, tpr * lh.div_ceil(4) * 16 * bs),
            buf.span(at, (h - 1) * pitch + w * bs),
        ) else {
            return false;
        };
        for y in y0..y0 + h {
            let row = unsafe { lin.add((y - y0) * pitch) };
            let mut x = x0;
            while x < x0 + w {
                let k = (4 - (x & 3)).min(x0 + w - x);
                let o = ((y >> 2) * tpr + (x >> 2)) * 16 * bs + ((x & 3) | (y & 3) << 2) * bs;
                let (i, l) = unsafe { (img.add(o), row.add((x - x0) * bs)) };
                let (src, dst) = if to_buffer { (i, l) } else { (l, i) };
                unsafe { std::ptr::copy(src, dst, k * bs) };
                x += k;
            }
        }
        true
    }

    /// Where the texels from `xyz` on along x lie one after the other in memory, and how many of
    /// the next `n` do.
    fn span(&self, level: u32, layer: u32, xyz: [u32; 3], n: u32) -> Option<(usize, u32)> {
        match &self.kind {
            Kind::Linear(s, b) => Some((self.linear(s, *b, level, layer, xyz, 0), n)),
            Kind::Tiled(t, Planes::Color) if self.bs != 16 && t.shape.samples <= 1 => {
                Some((self.at(t, 0, level, layer, xyz, 0), n.min(4 - (xyz[0] & 3))))
            }
            _ => None,
        }
    }

    /// How many of the next `n` texels from `xyz` on, at most, one `read_run` or `write_run` moves.
    pub fn run(&self, level: u32, layer: u32, xyz: [u32; 3], n: u32) -> u32 {
        self.span(level, layer, xyz, n).map_or(1, |(_, k)| k.max(1))
    }

    /// The texels of sample 0 from `xyz` on into `out`, `run` of them at most.
    pub fn read_run(&self, level: u32, layer: u32, xyz: [u32; 3], out: &mut [u8]) -> bool {
        match self.span(level, layer, xyz, (out.len() / self.bs) as u32) {
            Some((o, k)) => self.host.read(o, &mut out[..k as usize * self.bs]),
            None => self.read(level, layer, xyz, 0, out),
        }
    }

    /// The inverse of [`read_run`](Self::read_run).
    pub fn write_run(&self, level: u32, layer: u32, xyz: [u32; 3], data: &[u8]) -> bool {
        match self.span(level, layer, xyz, (data.len() / self.bs) as u32) {
            Some((o, k)) => self.host.write(o, &data[..k as usize * self.bs]),
            None => self.write(level, layer, xyz, 0, data),
        }
    }

    /// The inverse of [`read`](Self::read): `data` holds a texel in the image's format.
    pub fn write(&self, level: u32, layer: u32, xyz: [u32; 3], smp: u32, data: &[u8]) -> bool {
        let data = &data[..self.bs];
        let h = &self.host;
        match &self.kind {
            Kind::Linear(s, b) => h.write(self.linear(s, *b, level, layer, xyz, smp), data),
            Kind::Tiled(t, Planes::Color) => {
                let o = self.at(t, 0, level, layer, xyz, smp);
                if self.bs == 16 {
                    h.write(o, &data[..8]) && h.write(o + 128, &data[8..])
                } else {
                    h.write(o, data)
                }
            }
            Kind::Tiled(t, Planes::Stencil) => h.write(self.at(t, 0, level, layer, xyz, smp), data),
            Kind::Tiled(t, Planes::Depth { z16, stencil }) => {
                let (zb, s) = depth_planes(self.pf, data);
                let s = if *stencil { s } else { 0 };
                let n = if *z16 { 2 } else { 4 };
                h.write(self.at(t, 0, level, layer, xyz, smp), &zb[..n])
                    && (!*stencil || h.write(self.at(t, 1, level, layer, xyz, smp), &[s]))
            }
        }
    }

    /// Copies texel (x0, y0)'s stored bytes over the `w` x `h` rectangle from it, in the planes
    /// `aspects` selects: a clear packs one texel, not each. Tiled images only; a band of whole
    /// tiles is one write, else a tile's row of four texels.
    pub fn fill_from_first(
        &self,
        level: u32,
        layer: u32,
        [x0, y0, z]: [u32; 3],
        [w, h]: [u32; 2],
        smp: u32,
        aspects: VkImageAspectFlags,
    ) -> bool {
        let Kind::Tiled(t, planes) = &self.kind else {
            return false;
        };
        let units = match *planes {
            Planes::Color if self.bs <= 8 => vec![(0, self.bs)],
            Planes::Color => return false,
            Planes::Stencil => vec![(0, 1)],
            Planes::Depth { z16, stencil } => {
                let depth = (aspects & VK_IMAGE_ASPECT_DEPTH_BIT != 0)
                    .then_some((0, if z16 { 2 } else { 4 }));
                let s = (stencil && aspects & VK_IMAGE_ASPECT_STENCIL_BIT != 0).then_some((1, 1));
                depth.into_iter().chain(s).collect()
            }
        };
        let layer = if self.is3d { 0 } else { layer };
        for (p, n) in units {
            let at = |x: u32, y: u32| t.texel(p, level, layer, [x, y, z], smp) as usize;
            let mut unit = [0u8; 8];
            if !self.host.read(at(x0, y0), &mut unit[..n]) {
                return false;
            }
            let run = unit[..n].repeat(4);
            // Tile-aligned: a band of tiles, four rows high, is one stretch of memory.
            let band = unit[..n].repeat(4 * w as usize);
            let mut y = y0;
            while y % 4 == 0 && x0 % 4 == 0 && w % 4 == 0 && y + 4 <= y0 + h {
                let o = at(x0, y);
                if at(x0 + w - 1, y + 3) != o + band.len() - n {
                    break;
                }
                if !self.host.write(o, &band) {
                    return false;
                }
                y += 4;
            }
            for y in y..y0 + h {
                let mut x = x0;
                while x < x0 + w {
                    let o = at(x, y);
                    let four = x % 4 == 0 && x + 4 <= x0 + w && at(x + 3, y) == o + 3 * n;
                    if !self.host.write(o, if four { &run } else { &run[..n] }) {
                        return false;
                    }
                    x += if four { 4 } else { 1 };
                }
            }
        }
        true
    }
}

/// Calls `f` with every texel of a tiled image and its offset in the linear layout.
fn walk_linear(
    img: &Image,
    mut f: impl FnMut(&Texels, (u32, u32, [u32; 3], u32), usize),
) -> Option<usize> {
    let t = Texels::of(img).filter(|t| t.tiled().is_some())?;
    let (s, b) = (crate::image::shape(img), blocks(img.vk.format));
    let e = img.vk.extent;
    let plane = s.sample_plane_size(b) as usize;
    for layer in 0..s.layers.max(1) {
        for level in 0..s.levels.max(1) {
            let d = |v: u32| v.checked_shr(level).unwrap_or(0).max(1);
            let (off, stride) = s.level_offset(level, layer, b);
            let (w, h, dd) = (d(e.width), d(e.height), if t.is3d { d(e.depth) } else { 1 });
            for smp in 0..s.samples.max(1) {
                for z in 0..dd {
                    for y in 0..h {
                        for x in 0..w {
                            f(
                                &t,
                                (level, layer, [x, y, z], smp),
                                off as usize
                                    + smp as usize * plane
                                    + ((z * h + y) * stride + x) as usize * t.bs,
                            );
                        }
                    }
                }
            }
        }
    }
    Some(s.size(b) as usize)
}

/// A tiled image's texels in the linear layout, for code that reads linear images; None when
/// the image is linear already.
/// How a shader addresses level `lvl`, layer `l0` of a storage image in place (borgc:
/// borg_image_addr): the offset of its first texel, the bytes per row of texels or of 4x4 tiles,
/// per layer or 3D slice, per texel or tile along x, and the tile shift (0 linear, 2 tiled).
pub fn storage_layout(img: &Image, lvl: u32, l0: u32) -> Option<[u64; 5]> {
    let mip = |e: u32| (e >> lvl).max(1) as u64;
    let solid = img.vk.image_type == VK_IMAGE_TYPE_3D;
    // Only the layout: nothing is read, so the ring need not finish.
    if !img.backed() {
        return None;
    }
    match kind(img) {
        Kind::Linear(sh, b) => {
            let (off, stride) = sh.level_offset(lvl, l0, b);
            let row = stride as u64 * b.bs as u64;
            Some([
                off,
                row,
                if solid {
                    row * mip(img.vk.extent.height)
                } else {
                    sh.layer_size(b)
                },
                b.bs as u64,
                0,
            ])
        }
        Kind::Tiled(t, Planes::Color) if t.planes[0].bs != 16 && t.shape.samples <= 1 => {
            let (tile, tpr) = (t.tile_bytes(0), mip(img.vk.extent.width).div_ceil(4));
            let row = tpr * tile;
            let step = if solid {
                row * mip(img.vk.extent.height).div_ceil(4)
            } else {
                t.layer_size(0)
            };
            Some([
                t.level_base(0, lvl, if solid { 0 } else { l0 }),
                row,
                step,
                tile,
                2,
            ])
        }
        _ => None,
    }
}

/// A storage image view's descriptor words for a shader that addresses it in place (borgc:
/// borg_image_desc): base, the strides of storage_layout, width, height, and depth, layers or
/// cubes for imageSize, the x stride and the tile shift.
pub fn storage_words(img: &Image, view: Option<&vk_image_view>) -> Option<[u32; 8]> {
    let (lvl, l0, nl) = view.map_or((0, 0, img.vk.array_layers), |v| {
        (v.base_mip_level, v.base_array_layer, v.layer_count)
    });
    let [off, row, step, xs, shift] = storage_layout(img, lvl, l0)?;
    let gpu = img
        .memory()
        .map(|m| m.gpu)
        .filter(|&g| g != 0 && img.vk.samples == 1)?;
    let mip = |e: u32| (e >> lvl).max(1);
    let n = if img.vk.image_type == VK_IMAGE_TYPE_3D {
        mip(img.vk.extent.depth)
    } else if view.is_some_and(|v| v.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) {
        nl / 6
    } else {
        nl
    };
    Some([
        gpu + (img.offset + off) as u32,
        row as u32,
        step as u32,
        mip(img.vk.extent.width),
        mip(img.vk.extent.height),
        n,
        xs as u32,
        shift as u32,
    ])
}

/// A storage texel buffer's descriptor words: its address and texel count.
pub fn texel_words(bv: &vk_buffer_view) -> Option<[u32; 8]> {
    let pf = fmt::pipe(bv.format);
    let bs = fmt::blocksize(pf) as u64;
    if bs == 0 || !unsafe { borg_lower_image_in_place(pf) } {
        return None;
    }
    let tb = bv.buffer()?;
    let gpu = tb.memory().map(|m| m.gpu).filter(|&g| g != 0)?;
    let n = (bv.range / bs).min(u32::MAX as u64) as u32;
    Some([gpu + (tb.offset + bv.offset) as u32, 0, 0, n, 1, 1, 0, 0])
}

pub fn linear_copy(img: &Image) -> Option<Vec<u8>> {
    let mut lin = vec![
        0u8;
        Texels::of(img)
            .filter(|t| t.tiled().is_some())
            .map(|_| crate::image::shape(img).size(blocks(img.vk.format)))?
            as usize
    ];
    let mut texel = [0u8; 16];
    walk_linear(img, |t, (level, layer, xyz, smp), o| {
        if t.read(level, layer, xyz, smp, &mut texel) {
            lin[o..o + t.bs].copy_from_slice(&texel[..t.bs]);
        }
    })?;
    Some(lin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d24_survives_the_float_plane() {
        for u in [
            0u32, 1, 2, 0x7F_FFFF, 0x80_0000, 0xFF_FFFE, 0xFF_FFFF, 12_345_678,
        ] {
            let z = (u as f64 / Z24_MAX) as f32;
            assert_eq!((z as f64 * Z24_MAX).round() as u32, u);
        }
    }

    #[test]
    fn which_images_tile() {
        let (opt, u) = (VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT);
        assert_eq!(
            planes(VK_FORMAT_R8G8B8A8_UNORM, opt, u, 0),
            Some(Planes::Color)
        );
        assert_eq!(
            planes(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_LINEAR, u, 0),
            None
        );
        assert_eq!(
            planes(VK_FORMAT_R8G8B8A8_UNORM, opt, VK_IMAGE_USAGE_STORAGE_BIT, 0),
            Some(Planes::Color)
        );
        assert_eq!(
            planes(
                VK_FORMAT_R32G32B32A32_SFLOAT,
                opt,
                VK_IMAGE_USAGE_STORAGE_BIT,
                0
            ),
            None
        );
        assert_eq!(planes(VK_FORMAT_R8G8B8_UNORM, opt, u, 0), None);
        assert_eq!(
            planes(VK_FORMAT_D24_UNORM_S8_UINT, opt, u, 0),
            Some(Planes::Depth {
                z16: false,
                stencil: true
            })
        );
        assert_eq!(
            planes(VK_FORMAT_D16_UNORM, opt, u, 0),
            Some(Planes::Depth {
                z16: true,
                stencil: false
            })
        );
        assert_eq!(planes(VK_FORMAT_S8_UINT, opt, u, 0), Some(Planes::Stencil));
    }
}
