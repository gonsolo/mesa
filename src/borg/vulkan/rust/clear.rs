// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! Clears of images and of attachments, written by the host into the image memory.

use crate::cmd_buffer::{CommandBuffer, Step};
use crate::engine::{self, Copy, Side};
use crate::entrypoint::{entrypoint, pointee};
use crate::ffi::*;
use crate::fmt;
use crate::image::{Image, ViewImage, aspect_blocks, blocks};
use crate::texel::{Texel, pack_clear_color, write_depth_stencil};
use crate::texels::Texels;
use crate::vk::{ClearColorValue, ClearValue};

fn level_count(image: &vk_image, r: &VkImageSubresourceRange) -> u32 {
    if r.levelCount == VK_REMAINING_MIP_LEVELS as u32 {
        image.mip_levels.wrapping_sub(r.baseMipLevel)
    } else {
        r.levelCount
    }
}

fn layer_count(image: &vk_image, r: &VkImageSubresourceRange) -> u32 {
    if r.layerCount == VK_REMAINING_ARRAY_LAYERS as u32 {
        image.array_layers.wrapping_sub(r.baseArrayLayer)
    } else {
        r.layerCount
    }
}

/// The image's texels and format, when it has memory and a block is one texel deep.
fn mapped(image: &Image) -> Option<(Texels<'_>, pipe_format)> {
    (blocks(image.vk.format).bd <= 1).then_some(())?;
    Some((Texels::of(image)?, fmt::pipe(image.vk.format)))
}

/// Calls `f` with every texel (level, layer, block, sample) of the ranges.
fn for_each_texel(
    image: &Image,
    ranges: &[VkImageSubresourceRange],
    mut f: impl FnMut(u32, u32, [u32; 3], u32),
) {
    let b = blocks(image.vk.format);
    let dim =
        |e: u32, level: u32, block: u32| e.checked_shr(level).unwrap_or(0).max(1).div_ceil(block);
    for r in ranges {
        for level in (0..level_count(&image.vk, r)).map(|l| r.baseMipLevel + l) {
            let e = image.vk.extent;
            let (w, h, d) = (
                dim(e.width, level, b.bw),
                dim(e.height, level, b.bh),
                dim(e.depth, level, b.bd),
            );
            for layer in (0..layer_count(&image.vk, r)).map(|l| r.baseArrayLayer + l) {
                for s in 0..image.vk.samples.max(1) {
                    for z in 0..d {
                        for y in 0..h {
                            for x in 0..w {
                                f(level, layer, [x, y, z], s);
                            }
                        }
                    }
                }
            }
        }
    }
}

pointee!(VkClearColorValue, VkClearDepthStencilValue);

/// Fills of `aspect`'s plane in every level and layer (or 3D slice) of `r` with the bytes of
/// `texel` on the copy engine, texels of 3, 6 or 12 bytes as copies of `pattern`; None where it
/// does not take one.
fn fills(
    image: &Image,
    aspect: VkImageAspectFlags,
    r: &VkImageSubresourceRange,
    texel: &[u8],
) -> Option<Vec<Copy>> {
    let is3d = image.vk.image_type == VK_IMAGE_TYPE_3D;
    let b = aspect_blocks(image.vk.format, aspect);
    (0..level_count(&image.vk, r))
        .map(|l| r.baseMipLevel + l)
        .map(|level| {
            let dim = |e: u32, block: u32| e.checked_shr(level).unwrap_or(0).max(1).div_ceil(block);
            let e = image.vk.extent;
            let (n, first) = if is3d {
                (dim(e.depth, 1), 0)
            } else {
                (layer_count(&image.vk, r), r.baseArrayLayer)
            };
            let (side, bs) = engine::image_side(image, aspect, level, first, [0, 0])?;
            if !bs.is_power_of_two() && !side.tiled && bs <= 16 {
                // Bytes of a row of texels from the list's data (`pattern`), each row reading it.
                return Some(Copy {
                    lbs: 0,
                    src: Side::linear(0, 0, 0),
                    dst: side,
                    extent: [dim(e.width, b.bw) * bs, dim(e.height, b.bh), n],
                    fill: None,
                });
            }
            if !bs.is_power_of_two() || bs as usize > texel.len().min(16) {
                return None;
            }
            let mut f = [0u8; 16];
            f[..bs as usize].copy_from_slice(&texel[..bs as usize]);
            let fill = std::array::from_fn(|i| {
                u32::from_le_bytes([f[4 * i], f[4 * i + 1], f[4 * i + 2], f[4 * i + 3]])
            });
            Some(Copy {
                lbs: bs.trailing_zeros(),
                src: Side::default(),
                dst: side,
                extent: [dim(e.width, b.bw), dim(e.height, b.bh), n],
                fill: Some(fill),
            })
        })
        .collect::<Option<Vec<_>>>()
}

entrypoint! {
    fn borgvk_CmdClearColorImage(_cmd: VkCommandBuffer, image: &Image, _layout: VkImageLayout,
        color: &VkClearColorValue, _count: u32, ranges: &[VkImageSubresourceRange]) {
        let mut pixel = [0u8; 16];
        pack_clear_color(image.vk.format, fmt::pipe(image.vk.format), &mut pixel, color);
        let copies = ranges.iter().map(|r| fills(image, VK_IMAGE_ASPECT_COLOR_BIT, r, &pixel))
            .collect::<Option<Vec<_>>>();
        let bs = fmt::blocksize(fmt::pipe(image.vk.format)) as usize;
        let pattern = if bs.is_power_of_two() { Vec::new() }
            else { pixel[..bs.min(16)].repeat(image.vk.extent.width as usize) };
        if copies.is_some_and(|c| engine::run(&c.concat(), &pattern))
            || draw_image_clear(image, ranges, &pixel) {
            return;
        }
        let Some((t, _)) = mapped(image) else { return };
        for_each_texel(image, ranges, |level, layer, xyz, s| {
            t.write(level, layer, xyz, s, &pixel);
        });
    }
}

/// Writes the depth and stencil in `aspect` of a texel, keeping the other aspect.
fn write_ds(
    t: &Texels,
    at: (u32, u32, [u32; 3], u32),
    pf: pipe_format,
    aspect: VkImageAspectFlags,
    ds: &VkClearDepthStencilValue,
) {
    let mut v: Texel = [0; 32];
    if t.read(at.0, at.1, at.2, at.3, &mut v) {
        write_depth_stencil(pf, &mut v, aspect, ds.depth, ds.stencil as u8);
        t.write(at.0, at.1, at.2, at.3, &v);
    }
}

entrypoint! {
    fn borgvk_CmdClearDepthStencilImage(_cmd: VkCommandBuffer, image: &Image,
        _layout: VkImageLayout, ds: &VkClearDepthStencilValue, _count: u32,
        ranges: &[VkImageSubresourceRange]) {
        let pf = fmt::pipe(image.vk.format);
        let mut v: Texel = [0; 32];
        write_depth_stencil(pf, &mut v, VK_IMAGE_ASPECT_DEPTH_BIT, ds.depth, 0);
        let (z, s) = (crate::texels::depth_planes(pf, &v).0, [ds.stencil as u8]);
        let copies = ranges.iter().flat_map(|r| [VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_ASPECT_STENCIL_BIT].map(|a| (r, a))).filter(|(r, a)| r.aspectMask & a != 0)
            .map(|(r, a)| fills(image, a, r,
                if a == VK_IMAGE_ASPECT_DEPTH_BIT { &z } else { &s }))
            .collect::<Option<Vec<_>>>();
        if copies.is_some_and(|c| engine::run(&c.concat(), &[])) {
            return;
        }
        let Some((t, pf)) = mapped(image) else { return };
        for r in ranges {
            for_each_texel(image, std::slice::from_ref(r),
                |level, layer, xyz, s| write_ds(&t, (level, layer, xyz, s), pf, r.aspectMask, ds));
        }
    }
}

/// Clears `rect` of the attachment `view` in `aspect`, in layers from `base_layer` on.
/// A clear of whole levels of a tiled image: the planes' pages are not fetched from the board
/// first.
fn discard_cleared(
    image: &Image,
    view: &vk_image_view,
    aspect: VkImageAspectFlags,
    rect: VkRect2D,
    base_layer: u32,
    layers: u32,
) {
    let tiling = crate::modifier::effective(image.vk.tiling, image.vk.drm_format_mod);
    let Some(planes) = crate::texels::planes(
        image.vk.format,
        tiling,
        image.vk.usage as _,
        image.vk.create_flags as _,
    ) else {
        return;
    };
    let (level, e) = (view.base_mip_level, image.vk.extent);
    let whole = rect.offset.x == 0
        && rect.offset.y == 0
        && rect.extent.width == e.width.checked_shr(level).unwrap_or(0).max(1)
        && rect.extent.height == e.height.checked_shr(level).unwrap_or(0).max(1);
    let (Some(m), Some(heap)) = (image.memory(), crate::heap::get()) else {
        return;
    };
    // As mapped(): the clear below writes every texel.
    if !whole
        || image.vk.image_type == VK_IMAGE_TYPE_3D
        || m.gpu == 0
        || m.map.is_null()
        || blocks(image.vk.format).bd > 1
    {
        return;
    }
    let t = borg_layout::image::Tiled {
        plane1: image.plane1,
        ..crate::texels::tiled_layout(crate::image::shape(image), image.vk.format, planes)
    };
    let ps: &[usize] = match planes {
        crate::texels::Planes::Color | crate::texels::Planes::Stencil => &[0],
        crate::texels::Planes::Depth { stencil, .. } => match (
            aspect & VK_IMAGE_ASPECT_DEPTH_BIT != 0,
            stencil && aspect & VK_IMAGE_ASPECT_STENCIL_BIT != 0,
        ) {
            (true, true) => &[0, 1],
            (true, false) => &[0],
            (false, true) => &[1],
            _ => &[],
        },
    };
    for layer in (0..layers).map(|l| view.base_array_layer + base_layer + l) {
        for &p in ps {
            let off = t.level_base(p, level, layer);
            let len = t.level_offset(p, level + 1) - t.level_offset(p, level);
            heap.discard(m.gpu + image.offset as u32 + off as u32, len as usize);
        }
    }
}

/// The texel a clear writes in `aspect`'s plane: colour in the view's format, depth and
/// stencil as their planes hold them.
fn clear_texel(
    view: &vk_image_view,
    image: &Image,
    aspect: VkImageAspectFlags,
    value: &VkClearValue,
) -> ([u8; 16], u32) {
    let mut px = [0u8; 16];
    if aspect == VK_IMAGE_ASPECT_COLOR_BIT {
        pack_clear_color(view.format, fmt::pipe(view.format), &mut px, value.color());
        return (px, fmt::blocksize(fmt::pipe(view.format)));
    }
    let (pf, ds) = (fmt::pipe(image.vk.format), value.depth_stencil());
    let mut v: Texel = [0; 32];
    write_depth_stencil(pf, &mut v, aspect, ds.depth, ds.stencil as u8);
    let (z, st) = crate::texels::depth_planes(pf, &v);
    if aspect == VK_IMAGE_ASPECT_STENCIL_BIT {
        px[0] = st;
        return (px, 1);
    }
    px[..4].copy_from_slice(&z);
    (
        px,
        if crate::format::depth_is_d32(image.vk.format) {
            4
        } else {
            2
        },
    )
}

/// A colour rectangle per layer drawn on Borg into a raw attachment of the texel's size.
fn draw_clear(
    view: &vk_image_view,
    image: &Image,
    px: &[u8; 16],
    bs: u32,
    rect: [u32; 4],
    base_layer: u32,
    layers: u32,
) -> bool {
    let raw = match bs {
        1 => VK_FORMAT_R8_UINT,
        2 => VK_FORMAT_R16_UINT,
        4 => VK_FORMAT_R32_UINT,
        8 => VK_FORMAT_R32G32_UINT,
        16 => VK_FORMAT_R32G32B32A32_UINT,
        _ => return false,
    };
    let targets: Option<Vec<Image>> = (0..layers)
        .map(|l| {
            crate::render::at_level(
                image,
                view.base_mip_level,
                view.base_array_layer + base_layer + l,
                view.format,
            )
            .filter(|t| {
                crate::host::placement(
                    Some(t),
                    &[],
                    None,
                    None,
                    [t.vk.extent.width, t.vk.extent.height],
                )
                .is_some()
            })
        })
        .collect();
    let opt = crate::pipeline::frag_options(&[raw], false);
    let (Some(targets), Some(k)) = (targets, crate::meta::kernel(crate::meta::Kind::Fill, opt))
    else {
        return false;
    };
    let w = |i: usize| u32::from_le_bytes(px[4 * i..4 * i + 4].try_into().unwrap());
    let push = vec![w(0), w(1), w(2), w(3)];
    let flush = crate::format::flush_format(raw);
    targets
        .iter()
        .all(|t| crate::meta::run(t, flush, &k, None, &[(rect, push.clone())]))
}

/// Every level and layer of the ranges drawn on Borg, for images the engine does not fill
/// (multisampled ones).
fn draw_image_clear(image: &Image, ranges: &[VkImageSubresourceRange], px: &[u8; 16]) -> bool {
    let bs = fmt::blocksize(fmt::pipe(image.vk.format));
    let is3d = image.vk.image_type == VK_IMAGE_TYPE_3D;
    ranges.iter().all(|r| {
        (0..level_count(&image.vk, r))
            .map(|l| r.baseMipLevel + l)
            .all(|level| {
                let dim = |e: u32| e.checked_shr(level).unwrap_or(0).max(1);
                let e = image.vk.extent;
                let (first, n) = if is3d {
                    (0, dim(e.depth))
                } else {
                    (r.baseArrayLayer, layer_count(&image.vk, r))
                };
                let mut v = vk_image_view {
                    format: image.vk.format,
                    base_mip_level: level,
                    base_array_layer: first,
                    ..Default::default()
                };
                v.image = std::ptr::from_ref(&image.vk).cast_mut();
                draw_clear(&v, image, px, bs, [0, 0, dim(e.width), dim(e.height)], 0, n)
            })
    })
}

/// `rect` of every layer of the view's level in `aspect`'s plane as one fill on the copy engine.
fn engine_clear(
    view: &vk_image_view,
    image: &Image,
    aspect: VkImageAspectFlags,
    px: &[u8; 16],
    bs: u32,
    rect: [u32; 4],
    base_layer: u32,
    layers: u32,
) -> bool {
    let b = aspect_blocks(image.vk.format, aspect);
    if !bs.is_power_of_two() || bs > 16 || b.bw * b.bh != 1 {
        return false;
    }
    let first = view.base_array_layer + base_layer;
    let Some((side, pbs)) = engine::image_side(
        image,
        aspect,
        view.base_mip_level,
        first,
        [rect[0], rect[1]],
    ) else {
        return false;
    };
    if pbs != bs {
        return false;
    }
    let fill =
        std::array::from_fn(|i| u32::from_le_bytes(px[4 * i..4 * i + 4].try_into().unwrap()));
    let c = Copy {
        lbs: bs.trailing_zeros(),
        src: Side::default(),
        dst: side,
        extent: [rect[2] - rect[0], rect[3] - rect[1], layers],
        fill: Some(fill),
    };
    engine::run(&[c], &[])
}

/// Clears `rect` of the attachment `view` in `aspect`, in layers from `base_layer` on: colour
/// drawn on Borg, else every aspect as a fill on the copy engine, else by the host.
pub fn clear_rect(
    view: &vk_image_view,
    aspect: VkImageAspectFlags,
    value: &VkClearValue,
    rect: VkRect2D,
    base_layer: u32,
    layers: u32,
) {
    let Some(image) = view.image() else { return };
    let r = [
        rect.offset.x.max(0) as u32,
        rect.offset.y.max(0) as u32,
        (rect.offset.x.max(0) as u32).saturating_add(rect.extent.width),
        (rect.offset.y.max(0) as u32).saturating_add(rect.extent.height),
    ];
    if r[0] >= r[2] || r[1] >= r[3] || layers == 0 {
        return;
    }
    let one = |a: VkImageAspectFlags| {
        let (px, bs) = clear_texel(view, image, a, value);
        (a == VK_IMAGE_ASPECT_COLOR_BIT && draw_clear(view, image, &px, bs, r, base_layer, layers))
            || engine_clear(view, image, a, &px, bs, r, base_layer, layers)
    };
    let aspects = [
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_IMAGE_ASPECT_STENCIL_BIT,
    ];
    let mut rest = 0;
    for a in aspects.into_iter().filter(|&a| aspect & a != 0) {
        if !one(a) {
            rest |= a;
        }
    }
    if rest != 0 {
        clear_rect_host(view, rest, value, rect, base_layer, layers);
    }
}

fn clear_rect_host(
    view: &vk_image_view,
    aspect: VkImageAspectFlags,
    value: &VkClearValue,
    rect: VkRect2D,
    base_layer: u32,
    layers: u32,
) {
    let Some(image) = view.image() else { return };
    if !crate::host::host() {
        return;
    }
    discard_cleared(image, view, aspect, rect, base_layer, layers);
    let Some((t, pf)) = mapped(image) else { return };
    let mut pixel = [0u8; 16];
    let (color, ds) = (
        aspect & VK_IMAGE_ASPECT_COLOR_BIT != 0,
        value.depth_stencil(),
    );
    if color {
        // In the view's format, which may differ from the image's (mutable formats).
        pack_clear_color(
            view.format,
            fmt::pipe(view.format),
            &mut pixel,
            value.color(),
        );
    }
    let (x0, y0, w, h) = (
        rect.offset.x as u32,
        rect.offset.y as u32,
        rect.extent.width,
        rect.extent.height,
    );
    let is3d = image.vk.image_type == VK_IMAGE_TYPE_3D;
    for l in 0..layers {
        // A layer of a 3D image's view is a slice.
        let layer = view.base_array_layer + base_layer + l;
        let (layer, z) = if is3d { (0, layer) } else { (layer, 0) };
        for s in 0..image.vk.samples.max(1) {
            let one = |x: u32, y: u32| {
                if color {
                    t.write(view.base_mip_level, layer, [x, y, z], s, &pixel);
                } else {
                    write_ds(
                        &t,
                        (view.base_mip_level, layer, [x, y, z], s),
                        pf,
                        aspect,
                        &ds,
                    );
                }
            };
            if w == 0 || h == 0 {
                continue;
            }
            one(x0, y0);
            if t.fill_from_first(view.base_mip_level, layer, [x0, y0, z], [w, h], s, aspect) {
                continue;
            }
            for y in y0..y0.wrapping_add(h) {
                for x in x0..x0.wrapping_add(w) {
                    one(x, y);
                }
            }
        }
    }
}

entrypoint! {
    fn borgvk_CmdClearAttachments(c: &mut CommandBuffer, _natt: u32,
        atts: &[VkClearAttachment], _nrects: u32, rects: &[VkClearRect]) {
        if !crate::record::gate(c) {
            return;
        }
        crate::draw::flush_draws(c); // the draws so far come first
        if !c.in_rendering {
            return;
        }
        let rec = c.recording();
        if crate::render::clear_as_load(c, atts, rects) {
            if rec {
                let step = Step::Pending(c.load_clear.clone());
                let r = c.rec();
                r.steps.push(crate::cmd_buffer::Placed { at: r.cur, first: r.cur, step });
            }
            return;
        }
        crate::render::load_clears(c);
        let clear = |c: &mut CommandBuffer, view: &vk_image_view, aspect, value: &VkClearValue,
                     r: &VkClearRect| {
            if rec {
                let step = Step::Clear { view, aspect, value: *value,
                    rect: r.rect, layer: r.baseArrayLayer, layers: r.layerCount };
                let r = c.rec();
                r.steps.push(crate::cmd_buffer::Placed { at: r.cur, first: r.cur, step });
            } else {
                clear_rect(view, aspect, value, r.rect, r.baseArrayLayer, r.layerCount);
            }
        };
        for att in atts {
            let has = |a| att.aspectMask & a != 0;
            if has(VK_IMAGE_ASPECT_COLOR_BIT) {
                let view = (att.colorAttachment < c.color_attachment_count)
                    .then(|| c.color_view(att.colorAttachment as usize)).flatten();
                if let Some(view) = view.map(std::ptr::from_ref) {
                    for r in rects {
                        clear(c, unsafe { &*view }, VK_IMAGE_ASPECT_COLOR_BIT, &att.clearValue, r);
                    }
                }
                continue;
            }
            for r in rects {
                if let Some(view) = c.depth_view().filter(|_| has(VK_IMAGE_ASPECT_DEPTH_BIT))
                    .map(std::ptr::from_ref) {
                    clear(c, unsafe { &*view }, VK_IMAGE_ASPECT_DEPTH_BIT, &att.clearValue, r);
                }
                if let Some(view) = c.stencil_view().filter(|_| has(VK_IMAGE_ASPECT_STENCIL_BIT))
                    .map(std::ptr::from_ref) {
                    clear(c, unsafe { &*view }, VK_IMAGE_ASPECT_STENCIL_BIT, &att.clearValue, r);
                }
            }
        }
    }
}

/// The flusher's UNORM8 of an FP16 channel (ColorQuantize.quantize8): round(v * 255).
pub(crate) fn quantize8(h: u16) -> Option<u8> {
    let (e, m) = ((h >> 10 & 31) as i32, (h & 1023) as f64);
    if e == 31 {
        return None;
    }
    let v = if e == 0 {
        m * 2f64.powi(-24)
    } else {
        (1024.0 + m) * 2f64.powi(e - 25)
    };
    Some(if h >> 15 != 0 {
        0
    } else {
        (v * 255.0 + 0.5).floor().min(255.0) as u8
    })
}

/// The flusher's D16 of an FP32 depth (DepthQuantize.quantize16Fp32): round(d * 65535).
pub(crate) fn quantize16(d: f32) -> u16 {
    let e = d.to_bits() >> 23 & 255;
    if d.is_sign_negative() || e == 0 {
        0
    } else if e >= 127 {
        65535
    } else {
        (d as f64 * 65535.0 + 0.5).floor().min(65535.0) as u16
    }
}

/// Clears all of a large single-level, single-layer, single-sample attachment with a pass on Borg
/// when that stores the bytes the CPU's clear would: there the CPU's clear (Linux on Hutt) or the
/// upload of what it wrote (USB) costs more than the pass.
pub fn on_gpu(
    view: &vk_image_view,
    aspect: VkImageAspectFlags,
    value: &VkClearValue,
    rect: VkRect2D,
    base_layer: u32,
    layers: u32,
    alloc: *const VkAllocationCallbacks,
) -> bool {
    use crate::list::Cmd;
    let Some(img) = view.image() else {
        return false;
    };
    let (w, h) = (img.vk.extent.width, img.vk.extent.height);
    let whole = rect.offset.x == 0
        && rect.offset.y == 0
        && rect.extent.width == w
        && rect.extent.height == h;
    let single = img.vk.mip_levels == 1
        && img.vk.array_layers == 1
        && img.vk.samples <= 1
        && layers == 1
        && base_layer == 0;
    if !whole
        || !single
        || w * h < 1 << 16
        || view.format != img.vk.format
        || !crate::hw::serves_extent(w, h, false)
    {
        return false;
    }
    let pf = fmt::pipe(img.vk.format);
    let (cmds, color, zimg) = match aspect {
        VK_IMAGE_ASPECT_COLOR_BIT => {
            let bgra = match img.vk.format {
                VK_FORMAT_B8G8R8A8_UNORM => true,
                VK_FORMAT_R8G8B8A8_UNORM => false,
                _ => return false,
            };
            let mut px = [0u8; 16];
            pack_clear_color(img.vk.format, pf, &mut px, value.color());
            let c = value.color().float32();
            let mut rgb = [0u8; 3];
            for (k, v) in rgb.iter_mut().enumerate() {
                let Some(q) = quantize8(crate::list::f32_to_fp16(c[k].to_bits())) else {
                    return false;
                };
                *v = q;
            }
            let stored = if bgra { [rgb[2], rgb[1], rgb[0]] } else { rgb };
            if stored != px[..3] {
                return false;
            }
            let f = crate::format::flush_format(img.vk.format);
            (
                vec![
                    Cmd::Pass(f, 0),
                    Cmd::Target(f, c),
                    Cmd::ClearPass(0xff00 & (px[3] as u32) << 8, 1f32.to_bits()),
                ],
                Some(img),
                None,
            )
        }
        VK_IMAGE_ASPECT_DEPTH_BIT => {
            let d = value.depth_stencil().depth;
            let d32 = crate::format::depth_is_d32(img.vk.format);
            let mut t: Texel = [0; 32];
            write_depth_stencil(pf, &mut t, aspect, d, 0);
            let same = match img.vk.format {
                VK_FORMAT_D16_UNORM | VK_FORMAT_D16_UNORM_S8_UINT => {
                    quantize16(d).to_le_bytes() == t[..2]
                }
                VK_FORMAT_D32_SFLOAT | VK_FORMAT_D32_SFLOAT_S8_UINT => d.to_le_bytes() == t[..4],
                _ => false,
            };
            if !same {
                return false;
            }
            (
                vec![
                    Cmd::Pass(0, 1 | (d32 as u8) << 2 | 8),
                    Cmd::ClearPass(0xff00, d.to_bits()),
                ],
                None,
                Some(img),
            )
        }
        _ => return false,
    };
    let Some((at, pitch)) = crate::host::placement(color, &[], zimg, None, [w, h]) else {
        return false;
    };
    let mut b = crate::list::Batch::new();
    b.pending = cmds;
    b.pending.insert(1, Cmd::Place(at, pitch));
    crate::render::ring_pass(b, alloc, color, &[], zimg, None, [w, h])
}
