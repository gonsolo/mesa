// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! Dynamic rendering: the attachments, their load clears and resolves. Render passes are the
//! runtime's, which call these.

use crate::clear::{clear_rect, quantize16};
use crate::cmd_buffer::{CommandBuffer, Placed, Rendering, Step};
use crate::format::{depth_is_d32, flush_format, FLUSH_SRGB};
use crate::hw::serves_extent;
use crate::list::{fp16_of_byte, fp16_of_srgb, Batch, Cmd, TileClear};
use crate::sim::{extent, placement};
use crate::texel::{pack_clear_color, write_depth_stencil, Texel};
use crate::texels::depth_planes;
use crate::fmt;
use crate::copy::{resolve_region, Region, Sub};
use crate::entrypoint::{entrypoint, pointee, Handle};
use crate::ffi::*;
use crate::vk::*;
use crate::image::Image;
use crate::image::{blocks, shape, ViewImage};
use borg_layout::image::Blocks;
use std::ptr::null_mut;

/// A single-level, single-layer copy of an attachment's image, for rendering into one level.
pub struct Target {
    next: *mut Target,
    orig: *const vk_image_view,
    image: Image,
    view: vk_image_view,
}

pub fn free_targets(c: &mut CommandBuffer) {
    while !c.targets.is_null() {
        let t = c.targets;
        c.targets = unsafe { (*t).next };
        unsafe { vk_free(&(*c.vk.pool).alloc, t.cast()) };
    }
}

/// A view of a mip level or layer above 0 renders as the single-level, single-layer image it
/// is: a copy of the image placed at that level, kept with the command buffer.
fn target_view(c: &mut CommandBuffer, view: Option<&vk_image_view>) -> *mut vk_image_view {
    let Some(v) = view else { return null_mut() };
    let view = std::ptr::from_ref(v).cast_mut();
    // A colour view of another format (VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) renders as that format.
    let recast = |i: &Image| v.format != i.vk.format
        && !crate::fmt::is_depth_or_stencil(crate::fmt::pipe(v.format));
    let Some(img) = v.image().filter(|i| v.base_mip_level != 0 || v.base_array_layer != 0
        || recast(i)) else { return view };
    if img.mem.is_null() {
        return view;
    }
    let mut t = c.targets;
    while let Some(target) = unsafe { t.as_mut() } {
        if target.orig == view.cast_const() {
            return &mut target.view;
        }
        t = target.next;
    }
    let Some(image) = at_level(img, v.base_mip_level, v.base_array_layer, v.format)
        else { return view };
    let alloc = unsafe { &(*c.vk.pool).alloc };
    let p = unsafe { vk_alloc(alloc, size_of::<Target>(), align_of::<Target>(),
        VK_SYSTEM_ALLOCATION_SCOPE_OBJECT) }.cast::<Target>();
    if p.is_null() {
        unsafe { __vk_command_buffer_set_error(&mut c.vk, VK_ERROR_OUT_OF_HOST_MEMORY,
            c"render.rs".as_ptr(), line!() as i32) };
        return view;
    }
    unsafe { p.write(Target { next: c.targets, orig: view, image, view: std::ptr::read(v) }) };
    let t = unsafe { &mut *p };
    t.view.image = &mut t.image.vk;
    (t.view.base_mip_level, t.view.base_array_layer) = (0, 0);
    c.targets = p;
    &mut t.view
}

/// One level and layer (a 3D image's slice) of `img` as the single-level, single-layer image of
/// `format` placed there.
pub fn at_level(img: &Image, level: u32, layer: u32, format: VkFormat) -> Option<Image> {
    let b = blocks(img.vk.format);
    if b.bw != 1 || b.bh != 1 {
        return None;
    }
    let (off, plane1) = match crate::texels::tiled_of(img) {
        Some((t, _)) => {
            let (layer, z) = if img.vk.image_type == VK_IMAGE_TYPE_3D { (0, layer) }
                else { (layer, 0) };
            let off = t.texel(0, level, layer, [0, 0, z], 0);
            (off, if t.planes[1].bs != 0 { t.texel(1, level, layer,
                [0, 0, z], 0) - off } else { 0 })
        }
        None => (shape(img).level_offset(level, layer, Blocks { bw: 1, bh: 1, bd: 1, ..b }).0, 0),
    };
    let mut i = unsafe { std::ptr::read(img) };
    (i.offset, i.plane1) = (i.offset + off, plane1);
    i.size = img.size.saturating_sub(off);
    i.vk.extent.width = img.vk.extent.width.checked_shr(level).unwrap_or(0).max(1);
    i.vk.extent.height = img.vk.extent.height.checked_shr(level).unwrap_or(0).max(1);
    (i.vk.mip_levels, i.vk.array_layers, i.vk.extent.depth, i.vk.image_type) =
        (1, 1, 1, VK_IMAGE_TYPE_2D);
    i.vk.format = format;
    Some(i)
}

/// A load op's clear: on Borg where that pays, else on the CPU.
fn load_clear(c: &mut CommandBuffer, view: &vk_image_view, aspect: VkImageAspectFlags,
    value: &VkClearValue, layers: u32) {
    let alloc = unsafe { &(*c.vk.pool).alloc } as *const VkAllocationCallbacks;
    let area = c.render_area;
    if !crate::clear::on_gpu(view, aspect, value, area, 0, layers, alloc) {
        clear_rect(view, aspect, value, c.render_area, 0, layers);
    }
}

/// The batch as a pass in the ring after the commands it holds; nothing waits for it.
pub fn ring_pass(mut b: Box<Batch>, alloc: *const VkAllocationCallbacks, color: Option<&Image>,
    z: Option<&Image>, s: Option<&Image>, [w, h]: [u32; 2]) -> bool {
    crate::sim::ring_arena(|a| {
        b.build(Some(((w + 3) & !3, (h + 3) & !3)), alloc, a);
        let (Some(prog), _) = b.end(a) else { return false };
        let Some(cp) = prog.ok.then(|| crate::draw::stream(a, &prog, &[])).flatten() else {
            return false;
        };
        crate::sim::render(&prog, Some(cp), color, &[], z, s, [w, h], &[], true);
        !crate::sim::lost()
    })
}

/// A load op clear: the attachment's view, the aspect and the value.
#[derive(Clone, Copy)]
pub struct Att {
    view: *const vk_image_view,
    aspect: VkImageAspectFlags,
    value: VkClearValue,
}

/// The load op clears a pass's first render takes into its tiles; a pass without one runs them
/// on their own (`load_clears`).
#[derive(Clone)]
pub struct LoadClear {
    pub tile: TileClear,
    atts: Vec<Att>,
    rect: VkRect2D,
    images: [*mut Image; 3], // colour, depth, stencil
    alloc: *const VkAllocationCallbacks,
}

impl LoadClear {
    /// On Borg when the cleared attachments are in device memory, else on the CPU.
    pub fn run(&self) {
        if !self.on_gpu() {
            for a in &self.atts {
                clear_rect(unsafe { &*a.view }, a.aspect, &a.value, self.rect, 0, 1);
            }
        }
    }

    fn on_gpu(&self) -> bool {
        let img = |k: usize| unsafe { self.images[k].as_ref() }
            .filter(|_| self.tile.aspects >> k & 1 != 0);
        let (color, z, s) = (img(0), img(1), img(2));
        let Some((w, h)) = extent(color, z, s, [0, 0]) else { return false };
        let Some((at, pitch)) = placement(color, &[], z, s, [w, h])
            .filter(|_| serves_extent(w, h, false)) else { return false };
        let d32 = z.is_some_and(|i| depth_is_d32(i.vk.format));
        let flags = z.is_some() as u8 | (s.is_some() as u8) << 1 | (d32 as u8) << 2
            | (color.is_none() as u8) << 3;
        let f = color.map_or(0, |i| flush_format(i.vk.format));
        let mut b = Batch::new();
        b.pending = vec![Cmd::Pass(f, flags), Cmd::Place(at, pitch), Cmd::Clear(self.tile)];
        ring_pass(b, self.alloc, color, z, s, [w, h])
    }
}

/// Runs the pass's load clears no render took, before something else reaches the attachments.
pub fn load_clears(c: &mut CommandBuffer) {
    let Some(lc) = c.load_clear.take() else { return };
    if !c.recording() {
        return lc.run();
    }
    let r = c.rec();
    if r.active {
        r.steps.push(Placed { at: r.cur, first: r.first, step: Step::Load(lc) });
    }
}

/// The flusher stores what the CPU's clear writes: colour as bytes, k/255 in FP16 or an sRGB
/// code's linear value (BGRA8 swaps R and B), the alpha byte and the RAW64 and RAW128 words.
fn color_clear(t: &mut TileClear, f: VkFormat, value: &VkClearValue) -> bool {
    let code = flush_format(f);
    if code == 0 {
        return false;
    }
    let mut px = [0u8; 16];
    pack_clear_color(f, fmt::pipe(f), &mut px, value.color());
    let w = |i: usize| u32::from_le_bytes([px[i], px[i + 1], px[i + 2], px[i + 3]]);
    let rgb = if code & !FLUSH_SRGB == 2 { [px[2], px[1], px[0]] } else { [px[0], px[1], px[2]] };
    let [r, g, b] = rgb.map(if code & FLUSH_SRGB != 0 { fp16_of_srgb } else { fp16_of_byte });
    (t.rg, t.b, t.words) = ((r as u32) << 16 | g as u32, b, [w(4), w(8), w(12)]);
    t.plane |= (px[3] as u32) << 8;
    true
}

/// Depth as the tile holds it (FP32; D16 flushes as round(d * 65535)), stencil as the byte.
fn depth_stencil_clear(t: &mut TileClear, f: VkFormat, aspect: VkImageAspectFlags,
    value: &VkClearValue) -> bool {
    let (pf, ds) = (fmt::pipe(f), value.depth_stencil());
    let mut tx: Texel = [0; 32];
    write_depth_stencil(pf, &mut tx, aspect, ds.depth, ds.stencil as u8);
    let (z, s) = depth_planes(pf, &tx);
    if aspect == VK_IMAGE_ASPECT_STENCIL_BIT {
        t.plane |= s as u32;
    } else if depth_is_d32(f) {
        t.depth = u32::from_le_bytes(z);
    } else {
        let u = u16::from_le_bytes([z[0], z[1]]);
        let d = u as f32 / 65535.0;
        if quantize16(d) != u {
            return false;
        }
        t.depth = d.to_bits();
    }
    true
}

/// The pass's load op clears: those the tiles can start from go to `c.load_clear`, the others
/// are returned. In the tiles: one sample, one layer, one colour attachment, a render area of
/// whole tiles (or reaching the image's edge) and values the flusher stores as the CPU would.
fn tile_clears(c: &mut CommandBuffer, atts: Vec<Att>) -> Vec<Att> {
    let r = c.rendering;
    let images = [r.color[0], r.depth, r.stencil];
    let size = images.iter().find_map(|&i| unsafe { i.as_ref() });
    let ra = c.render_area;
    let fits = |off: i32, len: u32, e: u32| {
        let (a, b) = (off.max(0) as u32, (off.max(0) as u32).saturating_add(len).min(e));
        (a % 4 == 0 && (b % 4 == 0 || b == e) && a < b).then_some([a / 4, b.div_ceil(4)])
    };
    let tiles = size.and_then(|i| Some((fits(ra.offset.x, ra.extent.width, i.vk.extent.width)?,
        fits(ra.offset.y, ra.extent.height, i.vk.extent.height)?)));
    let single = images.iter().all(|&i| unsafe { i.as_ref() }.is_none_or(|i| i.vk.samples <= 1));
    let Some(([x0, x1], [y0, y1])) =
        tiles.filter(|_| single && c.layer_count == 1 && c.color_attachment_count <= 1)
        else { return atts };
    // A clear of the whole render area replaces the pending one's values of its aspects.
    let base = c.load_clear.take();
    let mut t = base.as_ref().map_or(TileClear { tiles: [x0, y0, x1, y1], ..Default::default() },
        |l| l.tile);
    let (mut taken, mut rest) = (base.map_or(Vec::new(), |l| l.atts), Vec::new());
    for a in atts {
        let k = match a.aspect {
            VK_IMAGE_ASPECT_COLOR_BIT => 0,
            VK_IMAGE_ASPECT_DEPTH_BIT => 1,
            _ => 2,
        };
        let mut n = t;
        n.plane &= [!0xff00, !0, !0xff][k];
        let f = unsafe { images[k].as_ref() }.map(|i| i.vk.format);
        let ok = f.is_some_and(|f| if k == 0 { color_clear(&mut n, f, &a.value) }
            else { depth_stencil_clear(&mut n, f, a.aspect, &a.value) });
        if ok {
            n.aspects |= 1 << k;
            t = n;
            taken.retain(|b: &Att| b.aspect != a.aspect);
            taken.push(a);
        } else {
            rest.push(a);
        }
    }
    if t.aspects & 1 == 0 {
        t.plane |= 0xff00;
    }
    if !taken.is_empty() {
        let alloc = unsafe { &(*c.vk.pool).alloc } as *const VkAllocationCallbacks;
        c.load_clear = Some(Box::new(LoadClear { tile: t, atts: taken, rect: ra, images,
            alloc }));
    }
    rest
}

/// A vkCmdClearAttachments of the whole render area as a load clear in the tiles: the next
/// render starts from it, else it runs as the pass's load clears do. False where they cannot.
pub fn clear_as_load(c: &mut CommandBuffer, atts: &[VkClearAttachment], rects: &[VkClearRect])
    -> bool {
    let ra = c.render_area;
    let whole = |r: &VkClearRect| r.baseArrayLayer == 0 && r.layerCount == 1
        && (r.rect.offset.x, r.rect.offset.y) == (ra.offset.x, ra.offset.y)
        && (r.rect.extent.width, r.rect.extent.height) == (ra.extent.width, ra.extent.height);
    if rects.is_empty() || !rects.iter().all(whole) {
        return false;
    }
    let mut clears = Vec::new();
    for att in atts {
        let mut add = |v: Option<&vk_image_view>, aspect| if att.aspectMask & aspect != 0 {
            if let Some(view) = v {
                clears.push(Att { view, aspect, value: att.clearValue });
            }
        };
        if att.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT != 0 {
            add((att.colorAttachment < c.color_attachment_count)
                .then(|| c.color_view(att.colorAttachment as usize)).flatten(),
                VK_IMAGE_ASPECT_COLOR_BIT);
            continue;
        }
        add(c.depth_view(), VK_IMAGE_ASPECT_DEPTH_BIT);
        add(c.stencil_view(), VK_IMAGE_ASPECT_STENCIL_BIT);
    }
    let prev = c.load_clear.clone();
    if !tile_clears(c, clears).is_empty() {
        c.load_clear = prev;
        return false;
    }
    true
}

pointee!(VkRenderingInfo);

entrypoint! {
    fn borgvk_CmdBeginRendering(c: &mut CommandBuffer, ri: &VkRenderingInfo) {
        // Load clears write memory: at submit. A pass built while recording replays as its steps.
        let rec = c.recording();
        if !rec {
            let key = std::ptr::from_ref(ri) as usize;
            let r = c.rec();
            (r.skip, r.rseq, r.cursor) = (r.passes.iter().position(|p| p.key == key), 0, 0);
        }
        c.in_rendering = true;
        c.render_area = ri.renderArea;
        c.layer_count = ri.layerCount.max(1);
        c.color_attachment_count = ri.colorAttachmentCount.min(BORGVK_MAX_COLOR_ATTACHMENTS);
        // A subpass without colour must not draw into the previous one's attachment.
        (c.color_views, c.color_resolve_views) = (Default::default(), Default::default());
        let layers = c.layer_count;
        let mut clears = Vec::new();
        let atts = &ri.color_attachments()[..c.color_attachment_count as usize];
        for (i, att) in atts.iter().enumerate() {
            let view = unsafe { att.imageView.get_ref() };
            c.color_views[i] = target_view(c, view);
            c.color_resolve_views[i] = target_view(c, unsafe { att.resolveImageView.get_ref() });
            if let Some(view) = view.filter(|_| att.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
                clears.push(Att { view, aspect: VK_IMAGE_ASPECT_COLOR_BIT,
                    value: att.clearValue });
                if i == 0 {
                    c.has_clear = true;
                    c.clear_color = att.clearValue.color().float32();
                }
            }
        }
        let mut ds = |att: Option<&VkRenderingAttachmentInfo>, aspect| {
            let att = att?;
            let view = unsafe { att.imageView.get_ref() };
            if let Some(view) = view.filter(|_| att.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
                clears.push(Att { view, aspect, value: att.clearValue });
            }
            view
        };
        let (dv, sv) = (ds(ri.depth_attachment(), VK_IMAGE_ASPECT_DEPTH_BIT),
            ds(ri.stencil_attachment(), VK_IMAGE_ASPECT_STENCIL_BIT));
        (c.depth_view, c.stencil_view) = (target_view(c, dv), target_view(c, sv));
        let image = |v: *mut vk_image_view| unsafe { v.as_ref() }.map_or(null_mut(),
            |v| v.image.cast::<Image>());
        let ra = c.render_area;
        c.rendering = Rendering {
            color: std::array::from_fn(|i| image(c.color_views[i])),
            depth: image(c.depth_view),
            stencil: image(c.stencil_view),
            offset: [ra.offset.x, ra.offset.y],
            extent: [ra.extent.width, ra.extent.height],
        };
        c.load_clear = None;
        for a in tile_clears(c, clears).into_iter().filter(|_| !rec) {
            load_clear(c, unsafe { &*a.view }, a.aspect, &a.value, layers);
        }
    }
}

fn layers(view: &vk_image_view, count: u32) -> Sub {
    Sub { aspect: VK_IMAGE_ASPECT_COLOR_BIT, level: view.base_mip_level,
        layer: view.base_array_layer, layers: count }
}

entrypoint! {
    fn borgvk_CmdEndRendering2EXT(c: &mut CommandBuffer, _info: *const VkRenderingEndInfoEXT) {
        if c.recording() && c.rec().active {
            let r = c.rec();
            r.cur = r.seq;
        }
        crate::draw::flush_draws(c);
        if c.recording() {
            crate::render::load_clears(c);
            let r = c.rec();
            if r.active {
                let pass = crate::cmd_buffer::Pass { key: r.key,
                    steps: std::mem::take(&mut r.steps), lives: std::mem::take(&mut r.lives) };
                r.passes.push(pass);
            }
            r.active = false;
            return end_pass(c);
        }
        if c.skipping() {
            crate::record::steps_until(c, u32::MAX);
            c.rec().skip = None;
        }
        load_clears(c);
        let ra = c.render_area;
        let at = [ra.offset.x, ra.offset.y, 0];
        for i in 0..c.color_attachment_count as usize {
            let (Some(v), Some(r)) = (c.color_view(i), c.resolve_view(i)) else { continue };
            let (Some(src), Some(dst)) = (v.image(), r.image()) else { continue };
            crate::sim::cp_finish();
            let region = Region {
                src: layers(v, c.layer_count),
                src_offset: at,
                dst: layers(r, c.layer_count),
                dst_offset: at,
                extent: [ra.extent.width, ra.extent.height, 1],
            };
            resolve_region(src, dst, &region);
        }
        end_pass(c);
    }
}

fn end_pass(c: &mut CommandBuffer) {
    c.in_rendering = false;
    c.color_attachment_count = 0;
    (c.depth_view, c.stencil_view) = (null_mut(), null_mut());
    (c.rendering.depth, c.rendering.stencil) = (null_mut(), null_mut());
}

// By hand: bindgen leaves out vk_common_entrypoints.h's hidden declarations.
extern "C" {
    fn vk_common_CmdEndRendering(cb: VkCommandBuffer);
    fn vk_common_CmdBeginRenderPass(cb: VkCommandBuffer, info: *const VkRenderPassBeginInfo,
        contents: VkSubpassContents);
    fn vk_common_CmdBeginRenderPass2(cb: VkCommandBuffer, info: *const VkRenderPassBeginInfo,
        subpass: *const VkSubpassBeginInfo);
    fn vk_common_CmdNextSubpass(cb: VkCommandBuffer, contents: VkSubpassContents);
    fn vk_common_CmdNextSubpass2(cb: VkCommandBuffer, begin: *const VkSubpassBeginInfo,
        end: *const VkSubpassEndInfo);
    fn vk_common_CmdEndRenderPass(cb: VkCommandBuffer);
    fn vk_common_CmdEndRenderPass2(cb: VkCommandBuffer, end: *const VkSubpassEndInfo);
}

// Recorded commands replay through the device's cmd_dispatch, which holds only borgvk's entry
// points; these forward to the runtime's render passes.
entrypoint! {
    unsafe fn borgvk_CmdEndRendering(command_buffer: VkCommandBuffer) {
        vk_common_CmdEndRendering(command_buffer);
    }
}

entrypoint! {
    unsafe fn borgvk_CmdBeginRenderPass(command_buffer: VkCommandBuffer,
        info: *const VkRenderPassBeginInfo, contents: VkSubpassContents) {
        vk_common_CmdBeginRenderPass(command_buffer, info, contents);
    }
}

entrypoint! {
    unsafe fn borgvk_CmdBeginRenderPass2(command_buffer: VkCommandBuffer,
        info: *const VkRenderPassBeginInfo, subpass: *const VkSubpassBeginInfo) {
        vk_common_CmdBeginRenderPass2(command_buffer, info, subpass);
    }
}

entrypoint! {
    unsafe fn borgvk_CmdNextSubpass(command_buffer: VkCommandBuffer, contents: VkSubpassContents) {
        vk_common_CmdNextSubpass(command_buffer, contents);
    }
}

entrypoint! {
    unsafe fn borgvk_CmdNextSubpass2(command_buffer: VkCommandBuffer,
        begin: *const VkSubpassBeginInfo, end: *const VkSubpassEndInfo) {
        vk_common_CmdNextSubpass2(command_buffer, begin, end);
    }
}

entrypoint! {
    unsafe fn borgvk_CmdEndRenderPass(command_buffer: VkCommandBuffer) {
        vk_common_CmdEndRenderPass(command_buffer);
    }
}

entrypoint! {
    unsafe fn borgvk_CmdEndRenderPass2(command_buffer: VkCommandBuffer,
        end: *const VkSubpassEndInfo) {
        vk_common_CmdEndRenderPass2(command_buffer, end);
    }
}
