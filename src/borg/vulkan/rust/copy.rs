// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! Transfers, done by the host in mapped memory: buffer fills, updates and copies, image
//! copies, blits and resolves.

use crate::corpus::{borgvk_corpus_log, borgvk_corpus_on, hash};
use crate::engine::{self, Copy, Side};
use crate::entrypoint::{Handle, entrypoint, pointee};
use crate::ffi::*;
use crate::fmt;
use crate::image::{Image, aspect_blocks, blocks, z16_pack, z16_unpack};
use crate::memory::Buffer;
use crate::render::{at_level, resolve_image};
use crate::texel::{Texel, is_partial_ds_aspect, pack_rgba_float, unpack_rgba_float};
use crate::texels::Texels;
use crate::vk::*;
use std::ffi::c_void;

pointee!(
    VkCopyBufferInfo2,
    VkCopyImageInfo2,
    VkCopyImageToBufferInfo2,
    VkCopyBufferToImageInfo2,
    VkBlitImageInfo2,
    VkResolveImageInfo2
);

/// `n` bytes from `src` to `dst` as rows of up to 16384 units of the largest of 4, 2 and 1 bytes
/// that divides the addresses and the size; a fill writes the word `fill` in units of 4.
fn linear_copies(src: u64, dst: u64, n: u64, fill: Option<u32>) -> Vec<Copy> {
    const ROW: u64 = 16384;
    let unit = [4u64, 2, 1]
        .into_iter()
        .find(|&k| (src | dst | n) % k == 0)
        .unwrap();
    let (lbs, units) = (unit.trailing_zeros(), n / unit);
    let (rows, rest) = (units / ROW, units % ROW);
    let side = |a: u64| Side::linear(a, ROW * unit, 0);
    let fill = fill.map(|w| [w; 4]);
    let mut v = Vec::new();
    if rows > 0 {
        v.push(Copy {
            lbs,
            src: side(src),
            dst: side(dst),
            extent: [ROW as u32, rows.min(1 << 16) as u32, 1],
            fill,
        });
    }
    if rest > 0 {
        let off = rows * ROW * unit;
        v.push(Copy {
            lbs,
            src: side(src + off),
            dst: side(dst + off),
            extent: [rest as u32, 1, 1],
            fill,
        });
    }
    v
}

entrypoint! {
    fn borgvk_CmdFillBuffer(_cmd: VkCommandBuffer, buffer: &Buffer,
        offset: VkDeviceSize, size: VkDeviceSize, data: u32) {
        let size = if size == VK_WHOLE_SIZE as u64 { (buffer.vk.size - offset) & !3 } else { size };
        if buffer_gpu(buffer).is_some_and(|g|
            engine::run(&linear_copies(0, g + offset, size, Some(data)), &[])) {
            return;
        }
        if !crate::host::host() {
            return;
        }
        let Some(h) = buffer.host() else { return };
        h.fill(offset as usize, &data.to_ne_bytes(), (size / 4) as usize);
    }
}

entrypoint! {
    fn borgvk_CmdUpdateBuffer(_cmd: VkCommandBuffer, buffer: &Buffer,
        offset: VkDeviceSize, size: VkDeviceSize, data: *const c_void) {
        if data.is_null() {
            return;
        }
        let bytes = unsafe { std::slice::from_raw_parts(data.cast(), size as usize) };
        if buffer_gpu(buffer).is_some_and(|g|
            engine::run(&linear_copies(0, g + offset, size, None), bytes)) {
            return;
        }
        if !crate::host::host() {
            return;
        }
        let Some(h) = buffer.host() else { return };
        h.write(offset as usize, bytes);
    }
}

fn copy_buffer(src: &Buffer, dst: &Buffer, regions: impl Iterator<Item = (u64, u64, u64)>) {
    let regions: Vec<_> = regions.collect();
    if let (Some(s), Some(d)) = (buffer_gpu(src), buffer_gpu(dst)) {
        let copies: Vec<_> = regions
            .iter()
            .flat_map(|&(f, t, n)| linear_copies(s + f, d + t, n, None))
            .collect();
        if engine::run(&copies, &[]) {
            return;
        }
    }
    if !crate::host::host() {
        return;
    }
    let (Some(s), Some(d)) = (src.host(), dst.host()) else {
        return;
    };
    for (from, to, size) in regions {
        s.copy(from as usize, &d, to as usize, size as usize);
    }
}

entrypoint! {
    fn borgvk_CmdCopyBuffer(_cmd: VkCommandBuffer, src: &Buffer, dst: &Buffer,
        _count: u32, regions: &[VkBufferCopy]) {
        copy_buffer(src, dst, regions.iter().map(|r| (r.srcOffset, r.dstOffset, r.size)));
    }
}

entrypoint! {
    fn borgvk_CmdCopyBuffer2(_cmd: VkCommandBuffer, i: &VkCopyBufferInfo2) {
        let (Some(s), Some(d)) = (unsafe { (i.srcBuffer.get_ref(), i.dstBuffer.get_ref()) })
            else { return };
        copy_buffer(s, d, i.regions().iter().map(|r| (r.srcOffset, r.dstOffset, r.size)));
    }
}

/// A mip level and a run of layers; `layers` may be Vulkan's "remaining".
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Sub {
    pub aspect: u32,
    pub level: u32,
    pub layer: u32,
    pub layers: u32,
}

impl From<VkImageSubresourceLayers> for Sub {
    fn from(s: VkImageSubresourceLayers) -> Self {
        Sub {
            aspect: s.aspectMask,
            level: s.mipLevel,
            layer: s.baseArrayLayer,
            layers: s.layerCount,
        }
    }
}

/// An image copy or resolve.
#[derive(Clone, Copy)]
pub struct Region {
    pub src: Sub,
    pub src_offset: [i32; 3],
    pub dst: Sub,
    pub dst_offset: [i32; 3],
    pub extent: [u32; 3],
}

/// Laid out as VkBufferImageCopy: the corpus key hashes its bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct BufferRegion {
    buffer_offset: u64,
    row_length: u32,
    image_height: u32,
    sub: Sub,
    offset: [i32; 3],
    extent: [u32; 3],
}
const _: () = assert!(size_of::<BufferRegion>() == size_of::<VkBufferImageCopy>());

struct BlitRegion {
    src: Sub,
    src_offsets: [[i32; 3]; 2],
    dst: Sub,
    dst_offsets: [[i32; 3]; 2],
}

fn xyz(o: VkOffset3D) -> [i32; 3] {
    [o.x, o.y, o.z]
}

fn whd(e: VkExtent3D) -> [u32; 3] {
    [e.width, e.height, e.depth]
}

macro_rules! from_vk {
    ($t:ty, Region) => {
        impl From<&$t> for Region {
            fn from(r: &$t) -> Self {
                let (src, dst) = (r.srcSubresource.into(), r.dstSubresource.into());
                Region {
                    src,
                    src_offset: xyz(r.srcOffset),
                    dst,
                    dst_offset: xyz(r.dstOffset),
                    extent: whd(r.extent),
                }
            }
        }
    };
    ($t:ty, BufferRegion) => {
        impl From<&$t> for BufferRegion {
            fn from(r: &$t) -> Self {
                BufferRegion {
                    buffer_offset: r.bufferOffset,
                    row_length: r.bufferRowLength,
                    image_height: r.bufferImageHeight,
                    sub: r.imageSubresource.into(),
                    offset: xyz(r.imageOffset),
                    extent: whd(r.imageExtent),
                }
            }
        }
    };
    ($t:ty, BlitRegion) => {
        impl From<&$t> for BlitRegion {
            fn from(r: &$t) -> Self {
                let (src, dst) = (r.srcSubresource.into(), r.dstSubresource.into());
                BlitRegion {
                    src,
                    src_offsets: r.srcOffsets.map(xyz),
                    dst,
                    dst_offsets: r.dstOffsets.map(xyz),
                }
            }
        }
    };
}
from_vk!(VkImageCopy, Region);
from_vk!(VkImageCopy2, Region);
from_vk!(VkImageResolve, Region);
from_vk!(VkImageResolve2, Region);
from_vk!(VkBufferImageCopy, BufferRegion);
from_vk!(VkBufferImageCopy2, BufferRegion);
from_vk!(VkImageBlit, BlitRegion);
from_vk!(VkImageBlit2, BlitRegion);

fn layers(image: &vk_image, s: &Sub) -> u32 {
    if s.layers == VK_REMAINING_ARRAY_LAYERS as u32 {
        image.array_layers.wrapping_sub(s.layer)
    } else {
        s.layers
    }
}

/// One depth or stencil texel from one combined format to another; `d` holds the destination
/// texel, whose other aspect stays.
fn copy_depth_stencil(spf: pipe_format, s: &Texel, dpf: pipe_format, d: &mut Texel, stencil: bool) {
    let (sz16, dz16) = (
        spf == PIPE_FORMAT_Z16_UNORM_S8_UINT,
        dpf == PIPE_FORMAT_Z16_UNORM_S8_UINT,
    );
    if stencil {
        let v = if sz16 { s[2] } else { fmt::unpack_s(spf, s) };
        if dz16 {
            d[2] = v;
        } else {
            fmt::pack_s(dpf, d, v);
        }
    } else {
        let z = if sz16 {
            z16_unpack([s[0], s[1]])
        } else {
            fmt::unpack_z(spf, s)
        };
        if dz16 {
            d[..2].copy_from_slice(&z16_pack(z));
        } else {
            fmt::pack_z(dpf, d, z);
        }
    }
}

fn copy_image(src: &Image, dst: &Image, reg: &Region) {
    let (Some(st), Some(dt)) = (Texels::of(src), Texels::of(dst)) else {
        return;
    };
    let (sb, db) = (blocks(src.vk.format), blocks(dst.vk.format));
    if sb.bd > 1 || db.bd > 1 {
        return;
    }
    let (spf, dpf) = (fmt::pipe(src.vk.format), fmt::pipe(dst.vk.format));
    let (se, de) = (
        aspect_blocks(src.vk.format, reg.src.aspect),
        aspect_blocks(dst.vk.format, reg.dst.aspect),
    );
    let w_blocks = reg.extent[0].div_ceil(se.bw);
    let h_blocks = reg.extent[1].div_ceil(se.bh);
    let (s3d, d3d) = (
        src.vk.image_type == VK_IMAGE_TYPE_3D,
        dst.vk.image_type == VK_IMAGE_TYPE_3D,
    );
    let slice_bd = if s3d {
        sb.bd
    } else if d3d {
        db.bd
    } else {
        1
    };
    let slices = if s3d || d3d {
        reg.extent[2].div_ceil(slice_bd)
    } else {
        layers(&src.vk, &reg.src)
    };
    let ([sx, sy, sz0], [dx, dy, dz0]) = (reg.src_offset, reg.dst_offset);
    // One aspect of a combined depth/stencil format goes texel by texel into the other's.
    let whole = se.bs == sb.bs && de.bs == db.bs;
    let stencil = reg.src.aspect & VK_IMAGE_ASPECT_STENCIL_BIT != 0;
    let (mut s, mut d): (Texel, Texel) = ([0; 32], [0; 32]);
    for l in 0..slices {
        let (sl, sz) = if s3d {
            (0, sz0 as u32 / sb.bd + l)
        } else {
            (reg.src.layer + l, 0)
        };
        let (dl, dz) = if d3d {
            (0, dz0 as u32 / db.bd + l)
        } else {
            (reg.dst.layer + l, 0)
        };
        for smp in 0..if whole { src.vk.samples.max(1) } else { 1 } {
            for row in 0..h_blocks {
                for col in 0..w_blocks {
                    let sxyz = [sx as u32 / sb.bw + col, sy as u32 / sb.bh + row, sz];
                    let dxyz = [dx as u32 / db.bw + col, dy as u32 / db.bh + row, dz];
                    if !st.read(reg.src.level, sl, sxyz, smp, &mut s) {
                        continue;
                    }
                    if whole {
                        dt.write(reg.dst.level, dl, dxyz, smp, &s);
                    } else if dt.read(reg.dst.level, dl, dxyz, smp, &mut d) {
                        copy_depth_stencil(spf, &s, dpf, &mut d, stencil);
                        dt.write(reg.dst.level, dl, dxyz, smp, &d);
                    }
                }
            }
        }
    }
}

/// One region between two images as a copy on the engine: the same texel size and blocks, every
/// layer or 3D slice.
fn image_copy(src: &Image, dst: &Image, reg: &Region) -> Option<Copy> {
    let (_, sb) = engine::plane(src, reg.src.aspect)?;
    let (_, db) = engine::plane(dst, reg.dst.aspect)?;
    if sb.bs != db.bs || (sb.bw, sb.bh) != (db.bw, db.bh) {
        return None;
    }
    let (s3d, d3d) = (
        src.vk.image_type == VK_IMAGE_TYPE_3D,
        dst.vk.image_type == VK_IMAGE_TYPE_3D,
    );
    let n = if s3d || d3d {
        reg.extent[2].max(1)
    } else {
        layers(&src.vk, &reg.src)
    };
    let ([sx, sy, sz], [dx, dy, dz]) = (
        reg.src_offset.map(|o| o as u32),
        reg.dst_offset.map(|o| o as u32),
    );
    let (s, bs) = engine::image_side(
        src,
        reg.src.aspect,
        reg.src.level,
        if s3d { sz } else { reg.src.layer },
        [sx / sb.bw, sy / sb.bh],
    )?;
    let (d, _) = engine::image_side(
        dst,
        reg.dst.aspect,
        reg.dst.level,
        if d3d { dz } else { reg.dst.layer },
        [dx / db.bw, dy / db.bh],
    )?;
    let (lbs, k) = engine_texels(bs, !s.tiled && !d.tiled)?;
    let (w, h) = (reg.extent[0].div_ceil(sb.bw), reg.extent[1].div_ceil(sb.bh));
    Some(Copy {
        lbs,
        src: s,
        dst: d,
        extent: [w * k, h, n],
        fill: None,
    })
}

/// The regions the engine takes in one job, the others on the host.
fn copy_images(src: &Image, dst: &Image, regions: &[Region]) {
    let copies: Vec<_> = regions.iter().map(|r| image_copy(src, dst, r)).collect();
    let on: Vec<Copy> = copies.iter().flatten().copied().collect();
    let ran = !on.is_empty() && engine::run(&on, &[]);
    for (r, _) in regions
        .iter()
        .zip(&copies)
        .filter(|(_, c)| !ran || c.is_none())
    {
        copy_image(src, dst, r);
    }
    // The extent is in the source's texels: in blocks of the destination's.
    let (sb, db) = (blocks(src.vk.format), blocks(dst.vk.format));
    for r in regions {
        let e = [
            r.extent[0].div_ceil(sb.bw) * db.bw,
            r.extent[1].div_ceil(sb.bh) * db.bh,
            r.extent[2],
        ];
        decode(dst, &r.dst, r.dst_offset, e);
    }
}

entrypoint! {
    fn borgvk_CmdCopyImage(_cmd: VkCommandBuffer, src: &Image, _sl: VkImageLayout,
        dst: &Image, _dl: VkImageLayout, _count: u32, regions: &[VkImageCopy]) {
        copy_images(src, dst, &regions.iter().map(Into::into).collect::<Vec<_>>());
    }
}

entrypoint! {
    fn borgvk_CmdCopyImage2(_cmd: VkCommandBuffer, i: &VkCopyImageInfo2) {
        let (Some(s), Some(d)) = (unsafe { (i.srcImage.get_ref(), i.dstImage.get_ref()) })
            else { return };
        copy_images(s, d, &i.regions().iter().map(Into::into).collect::<Vec<_>>());
    }
}

/// One region between an image and a buffer, towards the buffer when `to_buffer`.
fn buffer_image(img: &Image, buf: &Buffer, reg: &BufferRegion, to_buffer: bool) {
    let (Some(it), Some(bh)) = (Texels::of(img), buf.host()) else {
        return;
    };
    let (ib, sub) = (blocks(img.vk.format), reg.sub);
    let a = aspect_blocks(img.vk.format, sub.aspect);
    let w_blocks = reg.extent[0].div_ceil(a.bw);
    let h_blocks = reg.extent[1].div_ceil(a.bh);
    // 0 means tightly packed.
    let row_len = if reg.row_length != 0 {
        reg.row_length.div_ceil(a.bw)
    } else {
        w_blocks
    } as usize;
    let img_h = if reg.image_height != 0 {
        reg.image_height.div_ceil(a.bh)
    } else {
        h_blocks
    } as usize;
    let is3d = img.vk.image_type == VK_IMAGE_TYPE_3D;
    let slices = if is3d {
        reg.extent[2].max(1)
    } else {
        sub.layers.max(1)
    };
    let whole = a.bs == ib.bs && !is_partial_ds_aspect(img.vk.format, sub.aspect);
    let abs = a.bs as usize;
    let brow = row_len * abs;
    let stencil = sub.aspect & VK_IMAGE_ASPECT_STENCIL_BIT != 0;
    let aspect = if stencil {
        VK_IMAGE_ASPECT_STENCIL_BIT
    } else {
        VK_IMAGE_ASPECT_DEPTH_BIT
    };
    let (ipf, bpf) = (
        fmt::pipe(img.vk.format),
        if whole {
            PIPE_FORMAT_NONE
        } else {
            fmt::pipe(fmt::aspect_format(img.vk.format, aspect))
        },
    );
    let (mut t, mut b): (Texel, Texel) = ([0; 32], [0; 32]);
    let [ox, oy, oz] = reg.offset;
    for l in 0..slices {
        let (layer, z) = if is3d {
            (0, oz as u32 + l)
        } else {
            (sub.layer + l, 0)
        };
        let bt = reg.buffer_offset as usize + l as usize * img_h * brow;
        if whole
            && ib.bw == 1
            && ib.bh == 1
            && it.copy_region(
                sub.level,
                layer,
                [ox as u32, oy as u32],
                [w_blocks, h_blocks],
                &bh,
                bt,
                brow,
                to_buffer,
            )
        {
            continue;
        }
        for row in 0..h_blocks {
            let mut col = 0;
            while col < w_blocks {
                let xyz = [ox as u32 / ib.bw + col, oy as u32 / ib.bh + row, z];
                let bo = bt + row as usize * brow + col as usize * abs;
                if whole {
                    let k = it.run(
                        sub.level,
                        layer,
                        xyz,
                        (w_blocks - col).min((t.len() / abs) as u32),
                    );
                    let n = k as usize * abs;
                    if to_buffer {
                        if it.read_run(sub.level, layer, xyz, &mut t[..n]) {
                            bh.write(bo, &t[..n]);
                        }
                    } else if bh.read(bo, &mut t[..n]) {
                        it.write_run(sub.level, layer, xyz, &t[..n]);
                    }
                    col += k;
                    continue;
                }
                col += 1;
                if it.read(sub.level, layer, xyz, 0, &mut t) && bh.read(bo, &mut b[..abs]) {
                    if to_buffer {
                        copy_depth_stencil(ipf, &t, bpf, &mut b, stencil);
                        bh.write(bo, &b[..abs]);
                    } else {
                        copy_depth_stencil(bpf, &b, ipf, &mut t, stencil);
                        it.write(sub.level, layer, xyz, 0, &t);
                    }
                }
            }
        }
    }
}

/// What copies wrote into an ETC2 or EAC image, decoded for the texture unit.
fn decode(img: &Image, sub: &Sub, offset: [i32; 3], extent: [u32; 3]) {
    if crate::image::decoded_format(img.vk.format).is_none() {
        return;
    }
    let [x, y, z] = offset.map(|o| o.max(0) as u32);
    let (first, n) = if img.vk.image_type == VK_IMAGE_TYPE_3D {
        (z, extent[2].max(1))
    } else {
        (sub.layer, layers(&img.vk, sub))
    };
    if !crate::etc2::decode(
        img,
        sub.level,
        first,
        n,
        [
            x,
            y,
            x.saturating_add(extent[0]),
            y.saturating_add(extent[1]),
        ],
    ) {
        crate::util::log(
            crate::util::MESA_LOG_WARN,
            "borgvk: an ETC2 or EAC region was not decoded".into(),
        );
    }
}

/// The engine's texel size for `bs`-byte blocks between two sides: a power of two up to 16, or
/// for two linear sides the largest of 4, 2 and 1 that divides `bs`; and the width it multiplies.
fn engine_texels(bs: u32, linear: bool) -> Option<(u32, u32)> {
    match bs {
        _ if bs.is_power_of_two() && bs <= 16 => Some((bs.trailing_zeros(), 1)),
        _ if linear => {
            let k = 1u32 << bs.trailing_zeros().min(2);
            Some((k.trailing_zeros(), bs / k))
        }
        _ => None,
    }
}

/// A buffer's address in device memory.
fn buffer_gpu(b: &Buffer) -> Option<u64> {
    b.memory()
        .map(|m| m.gpu as u64)
        .filter(|&g| g != 0)
        .map(|g| g + b.offset)
}

/// One region between an image and a buffer as a copy on the engine, every layer or slice.
fn region_copy(img: &Image, buf: &Buffer, reg: &BufferRegion, to_buffer: bool) -> Option<Copy> {
    let sub = reg.sub;
    if engine::is_d24(img.vk.format) && sub.aspect == VK_IMAGE_ASPECT_DEPTH_BIT {
        return None;
    }
    let (_, b) = engine::plane(img, sub.aspect)?;
    let is3d = img.vk.image_type == VK_IMAGE_TYPE_3D;
    let [ox, oy, oz] = reg.offset.map(|o| o as u32);
    let first = if is3d { oz } else { sub.layer };
    let (image, bs) =
        engine::image_side(img, sub.aspect, sub.level, first, [ox / b.bw, oy / b.bh])?;
    let (w, h) = (reg.extent[0].div_ceil(b.bw), reg.extent[1].div_ceil(b.bh));
    let row = if reg.row_length != 0 {
        reg.row_length.div_ceil(b.bw)
    } else {
        w
    } as u64
        * bs as u64;
    let rows = if reg.image_height != 0 {
        reg.image_height.div_ceil(b.bh)
    } else {
        h
    } as u64;
    let buffer = Side::linear(buffer_gpu(buf)? + reg.buffer_offset, row, rows * row);
    let (lbs, k) = engine_texels(bs, !image.tiled)?;
    let n = if is3d {
        reg.extent[2].max(1)
    } else {
        layers(&img.vk, &sub)
    };
    let (src, dst) = if to_buffer {
        (image, buffer)
    } else {
        (buffer, image)
    };
    Some(Copy {
        lbs,
        src,
        dst,
        extent: [w * k, h, n],
        fill: None,
    })
}

/// A D24 depth region between a buffer's X8_D24 words and the image's FP32 depth plane,
/// converted by a kernel on Borg. Whether it ran.
fn d24_copy(img: &Image, buf: &Buffer, reg: &BufferRegion, to_buffer: bool) -> bool {
    let sub = reg.sub;
    if !engine::is_d24(img.vk.format)
        || sub.aspect != VK_IMAGE_ASPECT_DEPTH_BIT
        || img.vk.samples > 1
    {
        return false;
    }
    let (Some((t, _)), Some(bg), Some(gpu)) = (
        crate::texels::tiled_of(img),
        buffer_gpu(buf),
        img.memory().map(|m| m.gpu as u64).filter(|&g| g != 0),
    ) else {
        return false;
    };
    let Some(k) = crate::meta::kernel(crate::meta::Kind::D24(!to_buffer), 0) else {
        return false;
    };
    let [ox, oy, oz] = reg.offset.map(|o| o.max(0) as u32);
    let [w, h, _] = reg.extent;
    let row = if reg.row_length != 0 {
        reg.row_length
    } else {
        w
    } as u64
        * 4;
    let rows = if reg.image_height != 0 {
        reg.image_height
    } else {
        h
    } as u64;
    let is3d = img.vk.image_type == VK_IMAGE_TYPE_3D;
    let n = if is3d {
        reg.extent[2].max(1)
    } else {
        layers(&img.vk, &sub)
    };
    let tiles = img
        .vk
        .extent
        .width
        .checked_shr(sub.level)
        .unwrap_or(0)
        .max(1)
        .div_ceil(4);
    let rects: Option<Vec<_>> = (0..n)
        .map(|l| {
            let (layer, z) = if is3d {
                (0, oz + l)
            } else {
                (sub.layer + l, 0)
            };
            let plane = gpu + img.offset + t.texel(0, sub.level, layer, [0, 0, z], 0);
            let b = bg + reg.buffer_offset + l as u64 * rows * row;
            let u = |v: u64| u32::try_from(v).ok();
            // Each side: base, pitch, tiled, a spare word, x0 | y0 << 16.
            let image = [u(plane)?, tiles, 1, 0, ox | oy << 16];
            let buffer = [u(b)?, u(row)?, 0, 0, 0];
            let (s, d) = if to_buffer {
                (image, buffer)
            } else {
                (buffer, image)
            };
            Some(([0, 0, w, h], [s, d].concat()))
        })
        .collect();
    rects.is_some_and(|r| crate::meta::run_free(&k, [w, h], &r))
}

fn buffer_image_copies(img: &Image, buf: &Buffer, regions: &[BufferRegion], to_buffer: bool) {
    if to_buffer && crate::scanout::presenting_in_place() {
        return;
    }
    if blocks(img.vk.format).bd > 1 {
        return;
    }
    // In order, as regions may overlap: the engine takes runs of regions, a D24 depth region
    // its kernel.
    let d24 = |r: &BufferRegion| {
        engine::is_d24(img.vk.format) && r.sub.aspect == VK_IMAGE_ASPECT_DEPTH_BIT
    };
    let (mut cpu, mut i) = (Vec::new(), 0);
    while i < regions.len() {
        if d24(&regions[i]) {
            if !d24_copy(img, buf, &regions[i], to_buffer) {
                cpu.push(&regions[i]);
            }
            i += 1;
            continue;
        }
        let j = regions[i..]
            .iter()
            .position(d24)
            .map_or(regions.len(), |k| i + k);
        let copies: Vec<_> = regions[i..j]
            .iter()
            .map(|r| region_copy(img, buf, r, to_buffer))
            .collect();
        let on: Vec<Copy> = copies.iter().flatten().copied().collect();
        let ran = !on.is_empty() && engine::run(&on, &[]);
        cpu.extend(
            regions[i..j]
                .iter()
                .zip(&copies)
                .filter(|(_, c)| !ran || c.is_none())
                .map(|(r, _)| r),
        );
        i = j;
    }
    if !cpu.is_empty() {
        if !crate::host::host() {
            return;
        }
        let (Some(_), Some(_)) = (img.host(), buf.host()) else {
            return;
        };
        for r in cpu {
            buffer_image(img, buf, r, to_buffer);
        }
    }
    for r in regions.iter().filter(|_| !to_buffer) {
        decode(img, &r.sub, r.offset, r.extent);
    }
    if to_buffer
        && regions.len() == 1
        && regions[0].offset == [0; 3]
        && crate::scanout::wants(img, regions[0].extent)
    {
        // Which frame a present shows is known at submit.
        if crate::host::at_submit() {
            return;
        }
        let r = &regions[0];
        if let Some(g) = buffer_gpu(buf).and_then(|g| u32::try_from(g + r.buffer_offset).ok()) {
            crate::scanout::copied(img, r.row_length, g);
        }
    }
    if to_buffer && borgvk_corpus_on() {
        if !crate::host::host() {
            return;
        }
        let Some(bh) = buf.host() else { return };
        let key = hash(BORGVK_CORPUS_SEED, &img.vk.format.to_ne_bytes());
        let key = hash(key, unsafe {
            std::slice::from_raw_parts(regions.as_ptr().cast(), size_of_val(regions))
        });
        let content = bh
            .with_bytes(0, buf.vk.size as usize, |b| hash(BORGVK_CORPUS_SEED, b))
            .unwrap_or(BORGVK_CORPUS_SEED);
        borgvk_corpus_log(b'R' as _, key, content);
    }
}

fn buffer_regions<T>(regions: &[T]) -> Vec<BufferRegion>
where
    for<'a> &'a T: Into<BufferRegion>,
{
    regions.iter().map(Into::into).collect()
}

entrypoint! {
    fn borgvk_CmdCopyImageToBuffer(_cmd: VkCommandBuffer, src: &Image,
        _sl: VkImageLayout, dst: &Buffer, _count: u32, regions: &[VkBufferImageCopy]) {
        buffer_image_copies(src, dst, &buffer_regions(regions), true);
    }
}

entrypoint! {
    fn borgvk_CmdCopyBufferToImage(_cmd: VkCommandBuffer, src: &Buffer,
        dst: &Image, _dl: VkImageLayout, _count: u32, regions: &[VkBufferImageCopy]) {
        buffer_image_copies(dst, src, &buffer_regions(regions), false);
    }
}

entrypoint! {
    fn borgvk_CmdCopyImageToBuffer2(_cmd: VkCommandBuffer, i: &VkCopyImageToBufferInfo2) {
        let (Some(img), Some(buf)) = (unsafe { (i.srcImage.get_ref(), i.dstBuffer.get_ref()) })
            else { return };
        buffer_image_copies(img, buf, &buffer_regions(i.regions()), true);
    }
}

entrypoint! {
    fn borgvk_CmdCopyBufferToImage2(_cmd: VkCommandBuffer, i: &VkCopyBufferToImageInfo2) {
        let (Some(img), Some(buf)) = (unsafe { (i.dstImage.get_ref(), i.srcBuffer.get_ref()) })
            else { return };
        buffer_image_copies(img, buf, &buffer_regions(i.regions()), false);
    }
}

fn read_z(pf: pipe_format, t: &Texel) -> f32 {
    if pf == PIPE_FORMAT_Z16_UNORM_S8_UINT {
        return z16_unpack([t[0], t[1]]);
    }
    fmt::unpack_z(pf, t)
}

fn write_z(pf: pipe_format, t: &mut Texel, z: f32) {
    if pf == PIPE_FORMAT_Z16_UNORM_S8_UINT {
        t[..2].copy_from_slice(&z16_pack(z));
    } else {
        fmt::pack_z(pf, t, z);
    }
}

/// The two texels around a coordinate along one axis and their weights.
fn taps(f: f32, size: u32) -> ([i32; 2], [f32; 2]) {
    let i0 = f.floor() as i32;
    let t = f - i0 as f32;
    let c = |i: i32| i.clamp(0, size as i32 - 1);
    ([c(i0), c(i0 + 1)], [1.0 - t, t])
}

fn blit(src: &Image, dst: &Image, regions: &[BlitRegion], nearest: bool) {
    let gpu: Vec<_> = regions
        .iter()
        .map(|r| crate::blit::Region {
            src: (r.src.level, r.src.layer, layers(&src.vk, &r.src)),
            src_offsets: r.src_offsets,
            dst: (r.dst.level, r.dst.layer),
            dst_offsets: r.dst_offsets,
        })
        .collect();
    if crate::blit::run(src, dst, &gpu, nearest) {
        return;
    }
    if src.host().is_none() || dst.host().is_none() {
        return;
    }
    let db = blocks(dst.vk.format);
    if db.bw > 1 || db.bh > 1 {
        return;
    }
    let sb = blocks(src.vk.format);
    if sb.bw > 1 || sb.bh > 1 {
        return;
    }
    let (Some(stx), Some(dtx)) = (Texels::of(src), Texels::of(dst)) else {
        return;
    };
    let (spf, dpf) = (fmt::pipe(src.vk.format), fmt::pipe(dst.vk.format));
    let (is_uint, is_sint) = (fmt::is_pure_uint(spf), fmt::is_pure_sint(spf));
    let (s3d, d3d) = (
        src.vk.image_type == VK_IMAGE_TYPE_3D,
        dst.vk.image_type == VK_IMAGE_TYPE_3D,
    );
    let shr = |e: u32, l: u32| e.checked_shr(l).unwrap_or(0).max(1);
    for reg in regions {
        let aspect = reg.src.aspect;
        let (depth, stencil) = (
            aspect & VK_IMAGE_ASPECT_DEPTH_BIT != 0,
            aspect & VK_IMAGE_ASPECT_STENCIL_BIT != 0,
        );
        let ([s0, s1], [d0, d1]) = (reg.src_offsets, reg.dst_offsets);
        let (dex, dey, dez) = (
            (d1[0] - d0[0]) as f32,
            (d1[1] - d0[1]) as f32,
            (d1[2] - d0[2]) as f32,
        );
        let (sex, sey, sez) = (
            (s1[0] - s0[0]) as f32,
            (s1[1] - s0[1]) as f32,
            (s1[2] - s0[2]) as f32,
        );
        let (sl, dl) = (reg.src.level, reg.dst.level);
        let nlayers = if s3d || d3d {
            1
        } else {
            layers(&src.vk, &reg.src)
        };
        for l in 0..nlayers {
            let (sw, sh_) = (shr(src.vk.extent.width, sl), shr(src.vk.extent.height, sl));
            let sd = if s3d { shr(src.vk.extent.depth, sl) } else { 1 };
            let (slay, dlay) = (
                if s3d { 0 } else { reg.src.layer + l },
                if d3d { 0 } else { reg.dst.layer + l },
            );
            let rd = |x: i32, y: i32, z: i32| {
                let mut t: Texel = [0; 32];
                stx.read(
                    sl,
                    slay,
                    [x as u32, y as u32, if s3d { z as u32 } else { 0 }],
                    0,
                    &mut t,
                )
                .then_some(t)
            };
            let w = |d: i32, o: i32, e: f32| {
                if e != 0.0 {
                    (d as f32 + 0.5 - o as f32) / e
                } else {
                    0.5
                }
            };
            for dz in d0[2].min(d1[2])..d0[2].max(d1[2]) {
                let sz = s0[2] as f32 + w(dz, d0[2], dez) * sez;
                for dy in d0[1].min(d1[1])..d0[1].max(d1[1]) {
                    let sy = s0[1] as f32 + w(dy, d0[1], dey) * sey;
                    for dx in d0[0].min(d1[0])..d0[0].max(d1[0]) {
                        let sx = s0[0] as f32 + w(dx, d0[0], dex) * sex;
                        let dxyz = [dx as u32, dy as u32, if d3d { dz as u32 } else { 0 }];
                        let mut d: Texel = [0; 32];
                        if !dtx.read(dl, dlay, dxyz, 0, &mut d) {
                            continue;
                        }
                        let near = || {
                            let c = |f: f32, n: u32| (f.floor() as i32).clamp(0, n as i32 - 1);
                            rd(c(sx, sw), c(sy, sh_), c(sz, sd))
                        };
                        let (xs, xw) = taps(sx - 0.5, sw);
                        let (ys, yw) = taps(sy - 0.5, sh_);
                        let (zs, zw) = taps(sz - 0.5, sd);
                        // The weighted taps of the linear filter, z outermost.
                        let linear = || {
                            (0..8).filter_map(move |i| {
                                let (ix, iy, iz) = (i & 1, i >> 1 & 1, i >> 2);
                                let weight = xw[ix] * yw[iy] * zw[iz];
                                (weight != 0.0).then(|| {
                                    (rd(xs[ix], ys[iy], zs[iz]).unwrap_or([0; 32]), weight)
                                })
                            })
                        };
                        let Some(n) = near() else { continue };
                        if stencil {
                            copy_depth_stencil(spf, &n, dpf, &mut d, true);
                        }
                        if depth {
                            if nearest {
                                copy_depth_stencil(spf, &n, dpf, &mut d, false);
                            } else {
                                let acc =
                                    linear().fold(0.0, |acc, (t, wt)| acc + read_z(spf, &t) * wt);
                                write_z(dpf, &mut d, acc);
                            }
                        }
                        if !(depth || stencil) {
                            if nearest {
                                if is_uint || is_sint {
                                    // The integer bit pattern either way.
                                    let mut v = [0u32; 4];
                                    fmt::unpack_rgba(spf, &n, &mut v);
                                    fmt::pack_rgba(dpf, &mut d, &v);
                                } else {
                                    let mut v = [0.0; 4];
                                    unpack_rgba_float(src.vk.format, spf, &n, &mut v);
                                    pack_rgba_float(dst.vk.format, dpf, &mut d, &v);
                                }
                            } else {
                                let mut acc = [0f32; 4];
                                for (t, wt) in linear() {
                                    let mut v = [0.0; 4];
                                    unpack_rgba_float(src.vk.format, spf, &t, &mut v);
                                    for c in 0..4 {
                                        acc[c] += v[c] * wt;
                                    }
                                }
                                pack_rgba_float(dst.vk.format, dpf, &mut d, &acc);
                            }
                        }
                        dtx.write(dl, dlay, dxyz, 0, &d);
                    }
                }
            }
        }
    }
}

entrypoint! {
    fn borgvk_CmdBlitImage(_cmd: VkCommandBuffer, src: &Image, _sl: VkImageLayout,
        dst: &Image, _dl: VkImageLayout, _count: u32, regions: &[VkImageBlit], filter: VkFilter) {
        let regions: Vec<BlitRegion> = regions.iter().map(Into::into).collect();
        blit(src, dst, &regions, filter == VK_FILTER_NEAREST);
    }
}

entrypoint! {
    fn borgvk_CmdBlitImage2(_cmd: VkCommandBuffer, i: &VkBlitImageInfo2) {
        let (Some(s), Some(d)) = (unsafe { (i.srcImage.get_ref(), i.dstImage.get_ref()) })
            else { return };
        let regions: Vec<BlitRegion> = i.regions().iter().map(Into::into).collect();
        blit(s, d, &regions, i.filter == VK_FILTER_NEAREST);
    }
}

/// Averages the samples of one region into a single-sampled image.
fn resolve_region(src: &Image, dst: &Image, reg: &Region) {
    let (Some(st), Some(dt)) = (Texels::of(src), Texels::of(dst)) else {
        return;
    };
    let (spf, dpf) = (fmt::pipe(src.vk.format), fmt::pipe(dst.vk.format));
    let samples = src.vk.samples.max(1);
    let int_copy = fmt::is_pure_integer(spf) && st.bs() == dt.bs();
    let (ss, ds) = (reg.src, reg.dst);
    let (mut s, mut d): (Texel, Texel) = ([0; 32], [0; 32]);
    for l in 0..layers(&src.vk, &ss) {
        for y in 0..reg.extent[1] {
            for x in 0..reg.extent[0] {
                let sxyz = [
                    reg.src_offset[0] as u32 + x,
                    reg.src_offset[1] as u32 + y,
                    0,
                ];
                let dxyz = [
                    reg.dst_offset[0] as u32 + x,
                    reg.dst_offset[1] as u32 + y,
                    0,
                ];
                if int_copy {
                    if st.read(ss.level, ss.layer + l, sxyz, 0, &mut s) {
                        dt.write(ds.level, ds.layer + l, dxyz, 0, &s);
                    }
                    continue;
                }
                if !dt.read(ds.level, ds.layer + l, dxyz, 0, &mut d) {
                    continue;
                }
                let mut acc = [0.0f32; 4];
                for smp in 0..samples {
                    s = [0; 32];
                    st.read(ss.level, ss.layer + l, sxyz, smp, &mut s);
                    let mut v = [0.0; 4];
                    unpack_rgba_float(src.vk.format, spf, &s, &mut v);
                    acc.iter_mut().zip(v).for_each(|(a, v)| *a += v);
                }
                acc.iter_mut().for_each(|a| *a /= samples as f32);
                pack_rgba_float(dst.vk.format, dpf, &mut d, &acc);
                dt.write(ds.level, ds.layer + l, dxyz, 0, &d);
            }
        }
    }
}

/// A resolve on Borg, layer by layer (render::resolve_image); whether it ran.
fn resolve_on_gpu(src: &Image, dst: &Image, reg: &Region) -> bool {
    (0..layers(&src.vk, &reg.src)).all(|l| {
        let s = at_level(src, reg.src.level, reg.src.layer + l, src.vk.format);
        let d = at_level(dst, reg.dst.level, reg.dst.layer + l, dst.vk.format);
        s.zip(d).is_some_and(|(s, d)| {
            dst.vk.format == src.vk.format
                && resolve_image(&s, &d, reg.src_offset, reg.dst_offset, reg.extent)
        })
    })
}

/// On Borg, else on the host.
pub fn resolve(src: &Image, dst: &Image, reg: &Region) {
    if !resolve_on_gpu(src, dst, reg) {
        resolve_region(src, dst, reg);
    }
}

entrypoint! {
    fn borgvk_CmdResolveImage(_cmd: VkCommandBuffer, src: &Image, _sl: VkImageLayout,
        dst: &Image, _dl: VkImageLayout, _count: u32, regions: &[VkImageResolve]) {
        for r in regions {
            resolve(src, dst, &r.into());
        }
    }
}

entrypoint! {
    fn borgvk_CmdResolveImage2(_cmd: VkCommandBuffer, i: &VkResolveImageInfo2) {
        let (Some(s), Some(d)) = (unsafe { (i.srcImage.get_ref(), i.dstImage.get_ref()) })
            else { return };
        for r in i.regions() {
            resolve(s, d, &r.into());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_copies_split_rows_by_unit() {
        let c = linear_copies(0x1000, 0x2000, 16384 * 4 * 2 + 12, None);
        assert_eq!(c.len(), 2);
        assert_eq!(
            (c[0].lbs, c[0].extent, c[0].dst.pitch),
            (2, [16384, 2, 1], 65536)
        );
        assert_eq!(
            (c[1].src.base, c[1].dst.base, c[1].extent),
            (0x1000 + 0x20000, 0x22000, [3, 1, 1])
        );
        assert_eq!(linear_copies(0x1002, 0x2000, 6, None)[0].lbs, 1);
        assert_eq!(linear_copies(0x1001, 0x2000, 6, None)[0].extent, [6, 1, 1]);
        assert_eq!(linear_copies(0, 0x2000, 8, Some(7))[0].fill, Some([7; 4]));
    }
}
