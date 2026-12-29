// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! Draws: the bound pipeline, vertex, index and descriptor state, and each draw as commands into
//! the open batch's lists, which the simulator runs at submit.

use crate::arena::Arena;
use crate::cmd_buffer::CommandBuffer;
use crate::corpus::{borgvk_corpus_log, borgvk_corpus_on, hash_image};
use crate::descriptor_set::{DescriptorSet, MAX_SETS, find_flat, in_layout};
use crate::device::Device;
use crate::entrypoint::{Handle, entrypoint};
use crate::ffi::*;
use crate::fmt;
use crate::format::{Fetch, depth_is_d32, flush_format, raw32, vertex_fetch};
use crate::host::{Stage, extent};
use crate::hw::{enabled, serves_extent};
use crate::image::Image;
use crate::list::Cmd;
use crate::memory::Buffer;
use crate::pipeline::{Pipeline, Topology, target_format};
use crate::query::OccRun;
use crate::state_upload::{DEFAULT_SAMPLER, send_draw_state};
use crate::texel::Texel;
use crate::texture_upload::{send_buffer_texture, send_generic_texture};
use crate::transport::{borgvk_transport_capture_begin, capture_end};
use crate::util::log;
use crate::wire::{
    Draw, blend_const_pack, send_att, send_clear, send_draw, send_pass, send_place, send_shader,
    send_target, send_texture_slot, send_vattr,
};
use std::ptr::{null, null_mut};
use std::sync::atomic::Ordering;

entrypoint! {
    fn borgvk_CmdBindPipeline(c: &mut CommandBuffer, bind_point: VkPipelineBindPoint,
        pipeline: VkPipeline) {
        match bind_point {
            VK_PIPELINE_BIND_POINT_GRAPHICS => c.gfx_pipeline = pipeline.ptr(),
            VK_PIPELINE_BIND_POINT_COMPUTE => c.cs_pipeline = pipeline.ptr(),
            _ => {}
        }
    }
}

entrypoint! {
    fn borgvk_CmdBindVertexBuffers(c: &mut CommandBuffer, first: u32,
        _count: u32, buffers: &[VkBuffer], offsets: &[VkDeviceSize]) {
        for (i, (b, &off)) in buffers.iter().zip(offsets).enumerate() {
            let slot = first as usize + i;
            if slot >= BORGVK_MAX_VERTEX_BINDINGS as usize {
                continue;
            }
            let buf = unsafe { b.get_ref() };
            c.vb[slot] = buf.and_then(|b| b.host()?.ptr(0, 0)).map_or(null(),
                |p| p.wrapping_add(off as usize));
            c.vb_avail[slot] = buf.filter(|b| b.vk.size > off).map_or(0, |b| b.vk.size - off);
            let gpu = buf.and_then(|b| Some((b.memory()?.gpu, b.offset))).filter(|&(g, _)| g != 0);
            c.vb_gpu[slot] = gpu.map_or(0, |(g, o)| g + (o + off) as u32);
        }
    }
}

entrypoint! {
    fn borgvk_CmdBindDescriptorSets(c: &mut CommandBuffer, bind_point: VkPipelineBindPoint,
        _layout: VkPipelineLayout, first_set: u32, _count: u32, sets: &[VkDescriptorSet],
        _dyn_count: u32, dyn_offsets: &[u32]) {
        let cs = bind_point == VK_PIPELINE_BIND_POINT_COMPUTE;
        let mut k = 0;
        for (i, &h) in sets.iter().enumerate() {
            let si = first_set as usize + i;
            let Some(set) = (unsafe { h.get_ref() }) else { continue };
            if si >= MAX_SETS {
                continue;
            }
            let dyn_off = if cs {
                c.cs_sets[si] = h.ptr();
                &mut c.cs_dyn_offs[si]
            } else if si != 0 {
                c.desc_sets[si] = h.ptr();
                &mut c.dyn_offs[si]
            } else {
                c.desc_set = h.ptr();
                &mut c.dyn_off
            };
            *dyn_off = [0; BORGVK_MAX_BINDINGS as usize];
            for (b, d) in dyn_off.iter_mut().enumerate() {
                if k == dyn_offsets.len() {
                    break;
                }
                if set.dyn_mask >> b & 1 != 0 {
                    *d = dyn_offsets[k] as u64;
                    k += 1;
                }
            }
        }
    }
}

entrypoint! {
    fn borgvk_CmdBindIndexBuffer(c: &mut CommandBuffer, buffer: Option<&Buffer>,
        offset: VkDeviceSize, index_type: VkIndexType) {
        (c.index_ptr, c.index_avail, c.index_gpu) = (null(), 0, 0);
        c.index_size = match index_type {
            VK_INDEX_TYPE_UINT16 => 2,
            VK_INDEX_TYPE_UINT32 => 4,
            _ => 0,
        };
        let Some(b) = buffer else { return };
        if let Some(p) = b.host().and_then(|h| h.ptr(0, 0)).filter(|_| b.vk.size > offset) {
            (c.index_ptr, c.index_avail) = (p.wrapping_add(offset as usize), b.vk.size - offset);
            c.index_gpu = b.memory().map(|m| m.gpu).filter(|&g| g != 0).map_or(0,
                |g| g + (b.offset + offset) as u32);
        }
    }
}

const PUSH_WINDOW_SLOT: u32 = 33; // borgc: PUSH_WINDOW_WORDS
const SPILL_SLOT: u32 = 34; // borgc: spill.rs SCRATCH_WORDS
const SLOT_BYTES: u32 = BORGVK_SSBO_SLOT_BYTES;

/// The region slot of a flat descriptor; slots 33 and 34 are the push words and the spills.
const fn window_slot(flat: u32) -> u32 {
    // borgc: window_slot
    if flat < 32 { 1 + flat } else { 3 + flat }
}
const VB: usize = BORGVK_MAX_VERTEX_BINDINGS as usize;
const BINDINGS: usize = BORGVK_MAX_BINDINGS as usize;

#[derive(Clone, Copy, Debug)]
enum Reject {
    Undrawable = 3,
    NoShader = 4,
    NoTargetMemory = 5,
    NoIndexBuffer = 6,
    VertexInput = 8,
    Upload = 10,
    NoGpuAddress = 11,
    MrtFormats = 12,
    MrtExtent = 13,
    MrtNotServed = 14,
}

fn reject(why: Reject) -> bool {
    if std::env::var_os("BORGVK_DEBUG").is_some() {
        log(
            MESA_LOG_INFO,
            format!("borgvk: generic sim draw rejected (reason {})", why as u32),
        );
    }
    false
}

fn bytes_of<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
}

fn corpus_state(
    h: u64,
    img: Option<&Image>,
    extra: &[&Image],
    depth: Option<&Image>,
    stencil: Option<&Image>,
) -> u64 {
    extra
        .iter()
        .copied()
        .chain(depth)
        .chain(stencil)
        .fold(hash_image(h, img), |h, e| hash_image(h, Some(e)))
}

/// A batch of draws, taken at its end: its lists, attachments and query runs.
pub struct Run {
    prog: Option<crate::list::Prog>,
    cp: Option<(u32, u32)>, // the command processor's stream of it: address and words
    key: u64,
    img: *mut Image,
    extra: Vec<*mut Image>,
    depth: *mut Image,
    stencil: *mut Image,
    serve: bool,
    area: [u32; 2],
    placed: bool,
    occ: Vec<OccRun>,
    pub clears: bool, // takes the pass's load clears
    stages: Vec<crate::host::Stage>,
}

/// Runs the draws batched so far.
pub fn flush_draws(c: &mut CommandBuffer) {
    let Some(r) = take_run(c) else { return };
    if c.recording() {
        let rec = c.rec();
        if !rec.live {
            rec.steps.push(crate::cmd_buffer::Placed {
                at: rec.cur,
                first: rec.first,
                step: crate::cmd_buffer::Step::Run(r),
            });
        }
        (rec.live, rec.first) = (false, rec.cur);
    } else {
        run(&r);
        // What a batch built at submit wrote is read only while it runs: kept to the next
        // replay unless it grows large.
        if c.mem.as_ref().is_some_and(|m| m.run.large()) {
            crate::host::cp_finish();
            c.mem.as_mut().unwrap().run.reset();
        }
    }
}

/// Ends the batch.
pub fn take_run(c: &mut CommandBuffer) -> Option<Run> {
    c.list.as_ref()?;
    if c.occ_open {
        close_query(c, false);
    }
    build(c);
    let mut b = c.list.take().unwrap();
    let stages = std::mem::take(&mut b.stages);
    let (prog, key) = b.end(c.arena());
    let occ = c.occ[..c.nocc as usize].to_vec();
    let cp = prog
        .as_ref()
        .filter(|p| p.ok)
        .and_then(|p| stream(c.arena(), p, &occ));
    let r = Run {
        prog,
        cp,
        key,
        img: c.batch_img,
        extra: c.batch_extra[..c.batch_nextra as usize].to_vec(),
        depth: c.batch_depth,
        stencil: c.batch_stencil,
        serve: c.batch_serve,
        area: c.batch_area,
        placed: c.batch_in_place,
        occ,
        clears: std::mem::take(&mut c.batch_clears),
        stages,
    };
    c.nocc = 0;
    c.region_set = null_mut();
    (c.batch_draws, c.batch_img, c.batch_nextra) = (0, null_mut(), 0);
    Some(r)
}

/// The batch's program as a command processor stream in device memory, after the pass that
/// fills its indirect draws' parameters, then the availability of the queries that end in it.
pub(crate) fn stream(a: &mut Arena, p: &crate::list::Prog, occ: &[OccRun]) -> Option<(u32, u32)> {
    let mut w = crate::cp::Words(Vec::new());
    if !p.prepare.is_empty() {
        let pushes: Vec<Vec<u32>> = p.prepare.iter().map(|k| k.to_vec()).collect();
        let Some(pre) = crate::meta::free_stream(a, crate::meta::Kind::Indirect, &pushes) else {
            crate::host::lose("the indirect draws' parameters cannot be filled");
            return None;
        };
        w.0 = pre;
    }
    w.0.extend(p.stream());
    for o in occ.iter().filter(|o| o.end) {
        w.write(unsafe { &*o.pool }.avail(o.query)?, 1);
    }
    let at = a.alloc(4 * w.0.len() as u32, 4)?;
    a.write(at, unsafe {
        std::slice::from_raw_parts(w.0.as_ptr().cast(), 4 * w.0.len())
    });
    Some((at, w.0.len() as u32))
}

/// The batch's commands so far into its lists.
fn build(c: &mut CommandBuffer) {
    let (img, depth, stencil) = unsafe {
        (
            c.batch_img.as_ref(),
            c.batch_depth.as_ref(),
            c.batch_stencil.as_ref(),
        )
    };
    let size = extent(img, depth, stencil, c.batch_area)
        .filter(|_| c.batch_serve)
        .map(|size| ((size.width + 3) & !3, (size.height + 3) & !3));
    let alloc = unsafe { &(*c.vk.pool).alloc } as *const VkAllocationCallbacks;
    if let Some(mut l) = c.list.take() {
        l.build(size, alloc, c.arena());
        c.list = Some(l);
    }
}

/// The open batch, started if there is none.
fn batch(c: &mut CommandBuffer) -> &mut crate::list::Batch {
    c.list.get_or_insert_with(crate::list::Batch::new)
}

/// Renders a batch; its attachments live until the pass ends.
pub fn run(r: &Run) {
    let img = unsafe { r.img.as_ref() };
    let extra: Vec<&Image> = r
        .extra
        .iter()
        .filter_map(|&e| unsafe { e.as_ref() })
        .collect();
    let (depth, stencil) = unsafe { (r.depth.as_ref(), r.stencil.as_ref()) };
    let rec = borgvk_corpus_on();
    let seed = BORGVK_CORPUS_SEED as u64;
    let state = |h| corpus_state(h, img, &extra, depth, stencil);
    let key = if rec { state(r.key) } else { seed };
    let words: Vec<u32> = r.occ.iter().map(|o| o.off).collect();
    let counts = if r.serve {
        let n = match &r.prog {
            Some(p) if p.ok && Stage::run(&r.stages, false) => {
                let n = crate::host::render(
                    p, r.cp, img, &extra, depth, stencil, r.area, &words, r.placed,
                );
                Stage::run(&r.stages, true);
                n
            }
            _ => Some(vec![0; r.occ.len()]),
        };
        if let (Some(path), Some(i)) = (
            std::env::var_os("BORGVK_DUMP_PPM").filter(|p| !p.is_empty()),
            img,
        ) {
            crate::host::cp_finish();
            dump_ppm(i, std::path::Path::new(&path));
        }
        n
    } else {
        if enabled() || std::env::var_os("BORGVK_SIM_DIRECT").is_some_and(|d| !d.is_empty()) {
            let (w, h) = img.map_or((0, 0), |i| (i.vk.extent.width, i.vk.extent.height));
            log(
                MESA_LOG_WARN,
                format!("borgvk: a pass of {w}x{h} is too large to render"),
            );
        }
        Some(vec![0; r.occ.len()])
    };
    // Through the command processor the stream added the counts and set the availability.
    for (o, n) in r.occ.iter().zip(counts.into_iter().flatten()) {
        unsafe { &*o.pool }.add(o.query, n, o.end);
    }
    if rec {
        borgvk_corpus_log(b'F' as _, key, state(seed));
    }
}

/// `data` into the command buffer's device memory, padded to words: its address.
fn upload(a: &mut Arena, data: &[u8]) -> Result<u32, Reject> {
    let n = data.len() as u32;
    let padded = (n + 3) & !3;
    // Slack for the typed fetch's over-read.
    let at = a.alloc(padded + 16, 16).ok_or(Reject::Upload)?;
    a.write(at, data);
    a.write(at + n, &[0; 3][..(padded - n) as usize]);
    Ok(at)
}

#[derive(Clone, Copy, Default)]
struct Params {
    indexed: bool,
    index_size: u32,
    count: u32,
    instances: u32,
    first: u32,
    vertex_offset: i32,
    first_instance: u32,
    viewport: Option<[f32; 6]>, // dynamic state, if set
    scissor: Option<[u32; 4]>,  // x0, y0, x1, y1
    indirect: Option<u32>,      // the command's address: the GPU reads the counts
}

fn fetch(f: VkFormat) -> Result<Fetch, Reject> {
    vertex_fetch(f).ok_or(Reject::Upload)
}

struct Ctx<'a> {
    device: &'a Device,
    c: &'a mut CommandBuffer,
    p: Params,
    pl: &'a Pipeline,
    topo: u32,
    points: bool,
    lines: bool,
    color: *mut Image,
    extra: [*mut Image; 3],
    nextra: usize,
    w: u32,
    h: u32,
    first_of_batch: bool,
    takes_clear: bool,
    state: Vec<Cmd>,
    state_same: bool,
    load: u32,
    idx_off: u32,
    index_code: u32,
    voff_out: u32,
    ubo_base: u32,
    table: u32,
    /// The binding table's entries for the vertex buffers a pulling vertex shader reads.
    vb_entries: Vec<(u32, [u32; 2])>,
    draw_words: u32, // a point's or line's BORG_DRAW_FIRST word
}

/// A binding's entry in the draw's binding table: base address and offset limit (borgc reads
/// `base + min(offset, limit)`).
/// The binding table into device memory; the draw's word (its address + 1, 0 for none).
fn send_table(a: &mut Arena, table: &[[u32; 2]]) -> Result<u32, Reject> {
    if table.is_empty() {
        return Ok(0);
    }
    let words: Vec<u32> = table.iter().flatten().copied().collect();
    // Draws of one vertex buffer share their table (slot 128 makes it 1 KiB).
    if let Some(at) = a.same(bytes_of(&words)) {
        return Ok(at + 1);
    }
    let at = upload(a, bytes_of(&words))?;
    a.remember(bytes_of(&words), at);
    Ok(at + 1)
}

fn set_entry(table: &mut Vec<[u32; 2]>, slot: u32, e: [u32; 2]) {
    if table.len() <= slot as usize {
        table.resize(slot as usize + 1, [0, 0]);
    }
    table[slot as usize] = e;
}

fn entry(addr: u32, len: u64) -> [u32; 2] {
    // The last word holding a byte of the range: 16-bit accesses use whole words.
    [addr, (len.min(u32::MAX as u64).max(1) as u32 - 1) & !3]
}

impl Ctx<'_> {
    fn has_ds(&self) -> bool {
        !self.c.rendering.depth.is_null() || !self.c.rendering.stencil.is_null()
    }

    /// The pass's attachments in device memory, in place or staged (host::staged).
    fn placement(&mut self, stage: bool) -> Option<([u32; 6], u32, Vec<Stage>)> {
        let r = self.c.rendering;
        let extra: Vec<&Image> = self.extra[..self.nextra]
            .iter()
            .filter_map(|&e| unsafe { e.as_ref() })
            .collect();
        let (c, z, s) = unsafe { (self.color.as_ref(), r.depth.as_ref(), r.stencil.as_ref()) };
        if stage {
            crate::host::staged(self.c.arena(), c, &extra, z, s, [self.w, self.h])
        } else {
            crate::host::placeable(c, &extra, z, s, [self.w, self.h])
                .then(|| ([0; 6], 0, Vec::new()))
        }
    }

    /// Whether the simulator or the device renders the pass: at its attachments in device memory.
    fn served(&self, _has_ds: bool) -> bool {
        let r = &self.c.rendering;
        let extra: Vec<&Image> = self.extra[..self.nextra]
            .iter()
            .filter_map(|&e| unsafe { e.as_ref() })
            .collect();
        let (c, z, s) = unsafe { (self.color.as_ref(), r.depth.as_ref(), r.stencil.as_ref()) };
        serves_extent(self.w, self.h, false)
            && crate::host::placeable(c, &extra, z, s, [self.w, self.h])
    }

    fn validate(&mut self) -> Result<(), Reject> {
        let pl = self.pl;
        if self.p.indirect.is_none() && (self.p.count == 0 || self.p.instances == 0) {
            return Err(Reject::Undrawable);
        }
        self.topo = match pl.topology {
            Topology::Strip => 1,
            Topology::Fan => 2,
            Topology::Triangles | Topology::Points | Topology::Lines | Topology::LineStrip => 0,
            Topology::Unsupported => return Err(Reject::Undrawable),
        };
        if pl.code.iter().any(|c| c.addr == 0) {
            return Err(Reject::NoShader);
        }
        self.points = pl.topology == Topology::Points;
        self.lines = matches!(pl.topology, Topology::Lines | Topology::LineStrip);
        if self.lines && self.p.count < 2 && self.p.indirect.is_none() {
            return Err(Reject::Undrawable);
        }

        let c = &mut *self.c;
        let r = c.rendering;
        // Several targets: the locations with an attachment, in order, are the pass's.
        let used: Vec<*mut Image> = if pl.mrt {
            (0..pl.color_count as usize)
                .filter(|&k| pl.used >> k & 1 != 0)
                .map(|k| r.color[k])
                .collect()
        } else {
            vec![r.color[0]]
        };
        self.color = used[0];
        // Depth only: no colour attachment, the depth or stencil image gives the size.
        let ds = if r.depth.is_null() {
            r.stencil
        } else {
            r.depth
        };
        let size_img = if self.color.is_null() { ds } else { self.color };
        if let Some(s) = unsafe { size_img.as_ref() } {
            if !s.backed() {
                return Err(Reject::NoTargetMemory);
            }
            (self.w, self.h) = (s.vk.extent.width, s.vk.extent.height);
            let [ew, eh] = r.extent;
            if r.offset == [0, 0] && ew != 0 && ew <= self.w && eh <= self.h {
                (self.w, self.h) = (ew, eh);
            }
        } else {
            [self.w, self.h] = r.extent;
        }
        self.nextra = used.len() - 1;
        if pl.color_count >= 2 && !pl.mrt && pl.used != 0 {
            return Err(Reject::MrtFormats);
        }
        for k in 0..self.nextra {
            let e = used[k + 1];
            self.extra[k] = e;
            match unsafe { e.as_ref() } {
                Some(e)
                    if e.backed()
                        && e.vk.extent.width >= self.w
                        && e.vk.extent.height >= self.h => {}
                _ => return Err(Reject::MrtExtent),
            }
        }
        let has_ds = self.has_ds();
        if self.color.is_null() && !self.served(true) {
            return Err(Reject::NoTargetMemory);
        }
        // Several targets render in place only.
        if self.nextra != 0 && !self.served(has_ds) {
            return Err(Reject::MrtNotServed);
        }
        let c = &mut *self.c;
        let same_extra = c.batch_nextra as usize == self.nextra
            && c.batch_extra[..self.nextra] == self.extra[..self.nextra];
        if c.batch_draws != 0
            && (!same_extra
                || c.batch_img != self.color
                || c.batch_area != [self.w, self.h]
                || c.batch_depth != r.depth
                || c.batch_stencil != r.stencil)
        {
            flush_draws(c);
        }
        Ok(())
    }

    fn index_range(&mut self) -> Result<(), Reject> {
        let p = self.p;
        if p.indexed
            && (self.c.index_ptr.is_null()
                || p.indirect.is_none()
                    && p.first.wrapping_add(p.count) as u64 * p.index_size as u64
                        > self.c.index_avail)
        {
            return Err(Reject::NoIndexBuffer);
        }
        if p.indexed && self.c.index_gpu == 0 {
            return Err(Reject::NoGpuAddress);
        }
        // The vertex shader pulls every attribute, and a point's or line's vertices.
        if !self.pl.pulled && (self.pl.attr_count != 0 || self.points || self.lines) {
            return Err(Reject::VertexInput);
        }
        Ok(())
    }

    fn reserve(&mut self) {
        // A draw reading a target it renders to (an input attachment) reads memory: the batch's
        // earlier draws must have stored there.
        let r = self.c.rendering;
        let target = |i: *mut Image| {
            !i.is_null() && (r.color.contains(&i) || i == r.depth || i == r.stencil)
        };
        let reads = (0..MAX_SETS)
            .filter_map(|k| self.c.gfx_set(k))
            .any(|s| s.images.iter().any(|&i| target(i)));
        if reads && self.c.batch_draws != 0 {
            flush_draws(self.c);
        }
        crate::host::STAGE_ALL.store(reads, Ordering::Relaxed);
        if reads {
            crate::render::load_clears(self.c);
        }
        let c = &mut *self.c;
        let full = !c.occ_pool.is_null() && !c.occ_open && c.nocc as usize == c.occ.len();
        if c.batch_draws != 0 && full {
            flush_draws(c);
        }
    }

    fn state(&mut self) {
        let (c, pl) = (&*self.c, self.pl);
        let mut d = self.device.scratch.lock().unwrap();
        borgvk_transport_capture_begin();
        (d.blend_cfg, d.blend_const, d.state_reg, d.state_valid, d.vp) = (
            pl.blend_cfg,
            pl.blend_const,
            pl.state_reg,
            pl.state_valid,
            pl.vp,
        );
        // Without a stencil attachment the stencil test always passes.
        if c.rendering.stencil.is_null() {
            d.state_reg[0] = 0;
        }
        if let Some(v) = self.p.viewport.filter(|_| pl.vp_dyn) {
            (d.vp.v, d.vp.valid) = (v, true);
        }
        if let Some(sc) = self.p.scissor.filter(|_| pl.sc_dyn) {
            (d.vp.sc, d.vp.valid) = (sc, true);
        }
        let g = &c.vk.dynamic_graphics_state;
        if pl.bc_dyn && c.dyn_set(MESA_VK_DYNAMIC_CB_BLEND_CONSTANTS) {
            d.blend_const = blend_const_pack(g.cb.blend_constants);
        }
        d.bias = match pl.bias {
            Some(_) if pl.bias_dyn && c.dyn_set(MESA_VK_DYNAMIC_RS_DEPTH_BIAS_FACTORS) => [
                g.rs.depth_bias.constant_factor,
                g.rs.depth_bias.slope_factor,
            ],
            b => b.unwrap_or_default(),
        };
        // STENCIL_FRONT/BACK: compare mask, write mask and reference, a byte each.
        let st = [
            MESA_VK_DYNAMIC_DS_STENCIL_COMPARE_MASK,
            MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK,
            MESA_VK_DYNAMIC_DS_STENCIL_REFERENCE,
        ];
        for (k, s) in st.into_iter().enumerate() {
            if pl.st_dyn >> k & 1 == 0 || !c.dyn_set(s) {
                continue;
            }
            for (r, f) in [(1, &g.ds.stencil.front), (2, &g.ds.stencil.back)] {
                let v = [f.compare_mask, f.write_mask, f.reference][k] as u32;
                d.state_reg[r] = d.state_reg[r] & !(0xFF << (8 * k)) | v << (8 * k);
            }
        }
        for (st, &code) in pl.code.iter().enumerate() {
            send_shader(st as u8, code);
        }
        send_draw_state(&d, c.push_range());
        self.state = capture_end();
        self.state_same =
            !self.state.is_empty() && c.list.as_ref().is_some_and(|b| b.sent == self.state);
    }

    fn begin_pass(&mut self) {
        let has_ds = self.has_ds();
        let served = self.served(has_ds);
        let place = if self.first_of_batch && served {
            self.placement(true)
        } else {
            None
        };
        let (c, first) = (&mut *self.c, self.first_of_batch);
        borgvk_transport_capture_begin();
        if first {
            c.batch_serve = served;
            (c.batch_area, c.batch_in_place) = ([self.w, self.h], false);
        }
        let color = unsafe { self.color.as_ref() };
        self.load = if first { 0 } else { 1 };
        if c.batch_serve {
            let r = c.rendering;
            let (has_z, has_s) = (!r.depth.is_null(), !r.stencil.is_null());
            self.load = 1 | (has_z as u32) << 1 | (has_s as u32) << 2 | 8;
            if first {
                let code = |i: *mut Image| {
                    unsafe { i.as_ref() }
                        .and_then(|i| target_format(i.vk.format))
                        .map_or(0, |t| t.0)
                };
                let fmt = if self.nextra != 0 {
                    code(self.color)
                } else {
                    color.map_or(0, |i| flush_format(i.vk.format))
                };
                let zf = has_z.then(|| unsafe { (*r.depth).vk.format });
                let d32 = zf.is_some_and(depth_is_d32);
                // D24 renders as FP32 and needs Vulkan's clamp to [0, 1].
                let d24 = zf.is_some_and(|f| {
                    f == VK_FORMAT_X8_D24_UNORM_PACK32 || f == VK_FORMAT_D24_UNORM_S8_UINT
                });
                let zs = if has_z { r.depth } else { r.stencil };
                let samples = color
                    .map(|i| i.vk.samples)
                    .or_else(|| (has_z || has_s).then(|| unsafe { (*zs).vk.samples }))
                    .unwrap_or(1);
                let ms = samples == 4;
                send_pass(
                    fmt,
                    has_z as u8
                        | (has_s as u8) << 1
                        | if color.is_none() { 8 } else { 0 }
                        | if d32 { 4 } else { 0 }
                        | (ms as u8) << 4
                        | (d24 as u8) << 5,
                );
                send_att(self.nextra as u8 + 1, &self.extra.map(code));
                c.batch_in_place = place.is_some();
                let (at, pitch, stages) = place.unwrap_or(([0; 6], 0, Vec::new()));
                send_place(&at, pitch);
                batch(c).stages = stages;
                if let Some(l) = &c.load_clear {
                    send_clear(&l.tile);
                    self.takes_clear = true;
                }
            }
        } else if first {
            let fmt = color.map_or(0, |i| match i.vk.format {
                VK_FORMAT_R8G8B8A8_UNORM => 1,
                VK_FORMAT_B8G8R8A8_UNORM => 2,
                f if raw32(f) => 3, // RAW32
                _ => 0,
            });
            send_target(fmt, &if c.has_clear { c.clear_color } else { [0.0; 4] });
        }
    }

    /// A pulling vertex shader's draw words: each vertex buffer's address and size, and a point
    /// or line draw's vertices and pixel size (borgc: borg_prim_vertices).
    fn pulled_buffers(&mut self) -> Result<(), Reject> {
        let (pl, p) = (self.pl, self.p);
        // An attribute past the end reads the last 16 bytes (borgc: borg_pull_attr).
        let mut words = [0u32, 16].repeat(VB);
        for at in &pl.attrs[..pl.attr_count as usize] {
            let b = at.binding as usize;
            if self.c.vb[b].is_null() {
                continue;
            }
            let (avail, gpu) = (self.c.vb_avail[b], self.c.vb_gpu[b]);
            if gpu == 0 {
                return Err(Reject::NoGpuAddress);
            }
            words[2 * b..][..2].copy_from_slice(&[gpu, avail.clamp(16, u32::MAX as u64) as u32]);
        }
        let n = pl.attrs[..pl.attr_count as usize]
            .iter()
            .map(|a| 2 * a.binding as usize + 2)
            .max()
            .unwrap_or(0);
        if self.points || self.lines {
            let at = self
                .c
                .arena()
                .alloc(4 * BORG_DRAW_WORDS + 16, 16)
                .ok_or(Reject::Upload)?;
            let (mask, size, index) = match p.index_size {
                _ if !p.indexed => (0, 0, at),
                2 => (0xffff, 2, self.c.index_gpu),
                _ => (u32::MAX, 4, self.c.index_gpu),
            };
            let restart = pl.restart && p.indexed && pl.topology == Topology::LineStrip;
            let (w, h) = (self.w as f32, self.h as f32);
            words.resize(BORG_DRAW_WORDS as usize, 0);
            words[BORG_DRAW_FIRST as usize..].copy_from_slice(&[
                p.first,
                if p.indexed { p.vertex_offset as u32 } else { 0 },
                mask,
                size,
                index,
                restart as u32,
                (1.0 / w).to_bits(),
                (1.0 / h).to_bits(),
                w.to_bits(),
                h.to_bits(),
            ]);
            self.c.arena().write(at, bytes_of(&words));
            self.draw_words = at + 4 * BORG_DRAW_FIRST;
            self.vb_entries
                .push((BORG_DRAW_SLOT, entry(at, 4 * words.len() as u64)));
            return Ok(());
        }
        if n == 0 {
            return Ok(());
        }
        // Draws of the same vertex buffers share their words, and so their binding table.
        let a = self.c.arena();
        let off = match a.same(bytes_of(&words[..n])) {
            Some(at) => at,
            None => {
                let at = upload(a, bytes_of(&words[..n]))?;
                a.remember(bytes_of(&words[..n]), at);
                at
            }
        };
        self.vb_entries
            .push((BORG_DRAW_SLOT, entry(off, 4 * n as u64)));
        Ok(())
    }

    /// The stage's constant data, where its pipeline put it.
    fn constant_data(&mut self, vert: bool) -> Result<(), Reject> {
        let stage = if vert {
            BORGVK_STAGE_VERT
        } else {
            BORGVK_STAGE_FRAG
        };
        let code = self.pl.code[stage as usize];
        if code.rows > 0 {
            let f = fetch(VK_FORMAT_R32G32B32A32_UINT)?;
            send_vattr(
                if vert {
                    BORGVK_VCDATA_SLOT
                } else {
                    BORGVK_CDATA_SLOT
                },
                f.code,
                code.cdata,
                code.rows,
                f.read_bytes,
                f.swz,
            );
        }
        Ok(())
    }

    fn indices(&mut self) -> Result<(), Reject> {
        let p = self.p;
        (self.idx_off, self.index_code, self.voff_out) = (
            0,
            if p.index_size == 2 { 1 } else { 2 },
            p.vertex_offset as u32,
        );
        // The hardware reads the indices where they are; a point's or line's vertex shader does.
        if p.indexed && !self.points && !self.lines {
            self.idx_off = self.c.index_gpu + p.first * p.index_size;
        }
        Ok(())
    }

    fn buffers(&mut self) -> Result<(), Reject> {
        let vbe = std::mem::take(&mut self.vb_entries);
        self.buffer_table(&vbe)?;
        if self.table == 0 && !vbe.is_empty() {
            let mut table = Vec::new();
            vbe.iter()
                .for_each(|&(slot, e)| set_entry(&mut table, slot, e));
            self.table = send_table(self.c.arena(), &table)?;
        }
        Ok(())
    }

    /// The draw's buffers: the binding table, the windows of the copied ones; `vbe` the vertex
    /// buffer entries to add.
    fn buffer_table(&mut self, vbe: &[(u32, [u32; 2])]) -> Result<(), Reject> {
        let pl = self.pl;
        let set = self.c.desc_set;
        let (sets, c) = self.c.split_sets();
        let sets = in_layout(sets, &pl.set_base);
        let (mut smask, mut any_dyn, mut images) = (0u128, false, false);
        for (si, s) in sets.iter().enumerate() {
            let Some(s) = s else { continue };
            any_dyn |= s.dyn_mask != 0;
            for b in 0..BINDINGS {
                let buf =
                    s.storage_mask >> b & 1 != 0 && s.buffer(b).is_some_and(|u| u.host().is_some());
                let img = storage_image(s, b).is_some() || storage_texels(s, b).is_some();
                if buf || img {
                    smask |= 1 << (pl.set_base[si] as usize + b);
                }
                images |= img;
            }
        }
        let umask = pl.ubo_mask & !1 | pl.ubo_window_mask;
        if smask != 0 || umask != 0 || pl.push_window || pl.spills {
            let high = 128 - (smask | umask).leading_zeros();
            let fixed = if pl.spills {
                SPILL_SLOT + 1
            } else if pl.push_window {
                PUSH_WINDOW_SLOT + 1
            } else {
                1
            };
            let slots = fixed.max(if high > 0 {
                1 + window_slot(high - 1)
            } else {
                1
            });
            let reuse = c.region_set == set
                && c.batch_draws != 0
                && umask == 0
                && !any_dyn
                && sets[1].is_none()
                && !pl.spills
                && !pl.push_window
                && vbe.is_empty();
            let mut base = c.region_base;
            self.table = c.region_table;
            if !reuse {
                let mut table = Vec::new();
                // Without images only the push window is read or written: the region is its
                // 128 bytes, the windows below are never touched.
                base = if images {
                    c.arena().alloc(slots * SLOT_BYTES + 16, 64)
                } else {
                    let (pw, n) = (PUSH_WINDOW_SLOT * SLOT_BYTES, size_of_val(&c.pc) as u32);
                    c.arena().alloc(n, 16).map(|a| a.wrapping_sub(pw))
                }
                .ok_or(Reject::Upload)?;
                for (si, ds) in sets.iter().enumerate() {
                    let Some(ds) = ds else { continue };
                    for b in 0..BINDINGS {
                        let fb = pl.set_base[si] as u32 + b as u32;
                        // Storage texel buffers and images: their descriptor words in the window.
                        let words = match (storage_texels(ds, b), storage_image(ds, b)) {
                            (Some(bv), _) => Some(crate::texels::texel_words(bv)),
                            (_, Some(img)) => Some(image_words(ds, b, img)),
                            _ => None,
                        };
                        match words {
                            Some(Some(w)) => {
                                let at = base + window_slot(fb) * SLOT_BYTES;
                                c.arena().write(at, bytes_of(&w));
                                set_entry(&mut table, fb, entry(at, 32));
                                continue;
                            }
                            Some(None) => continue,
                            None => {}
                        }
                        let Some(ub) = ds.buffer(b) else { continue };
                        let Some(mem) = ub.memory() else { continue };
                        let st = smask >> fb & 1 != 0;
                        if !st && pl.ubo_mask != 0 && pl.ubo_mask >> fb & 1 == 0 {
                            continue;
                        }
                        let dyn_off = if si != 0 { &c.dyn_offs[si] } else { &c.dyn_off };
                        let off = ds.offsets[b].wrapping_add(if ds.dyn_mask >> b & 1 != 0 {
                            dyn_off[b]
                        } else {
                            0
                        });
                        let size = ub.vk.size;
                        if off >= size {
                            continue;
                        }
                        let range = ds.ranges[b];
                        let len = if range == VK_WHOLE_SIZE as u64 || range == 0 {
                            size - off
                        } else {
                            range
                        };
                        // The shader reads and writes the buffer where it is.
                        if mem.gpu == 0 {
                            return Err(Reject::NoGpuAddress);
                        }
                        set_entry(
                            &mut table,
                            fb,
                            entry(mem.gpu + (ub.offset + off) as u32, len.min(size - off)),
                        );
                    }
                }
                if pl.push_window {
                    let pc = c.pc;
                    c.arena()
                        .write(base + PUSH_WINDOW_SLOT * SLOT_BYTES, bytes_of(&pc));
                }
                vbe.iter()
                    .for_each(|&(slot, e)| set_entry(&mut table, slot, e));
                self.table = send_table(c.arena(), &table)?;
                (c.region_set, c.region_base, c.region_table) = (set, base, self.table);
            }
            self.ubo_base = base + 1;
        }
        let set = sets[0];
        if smask != 0 || umask != 0 || pl.spills || (pl.push_used && pl.ubo_mask == 0) {
            return Ok(());
        }
        for b in 0..BINDINGS {
            let Some(s) = set else { break };
            let Some(ub) = s.buffer(b) else { continue };
            let Some(uhost) = ub.host() else { continue };
            if pl.ubo_mask != 0 && pl.ubo_mask >> b & 1 == 0 {
                continue;
            }
            let off = s.offsets[b].wrapping_add(if s.dyn_mask >> b & 1 != 0 {
                c.dyn_off[b]
            } else {
                0
            });
            let size = ub.vk.size;
            if off >= size {
                break;
            }
            let range = s.ranges[b];
            let len = if range == VK_WHOLE_SIZE as u64 || range == 0 {
                size - off
            } else {
                range
            };
            let mut table = Vec::new();
            if let Some(gpu) = ub.memory().map(|m| m.gpu).filter(|&g| g != 0) {
                set_entry(
                    &mut table,
                    b as u32,
                    entry(gpu + (ub.offset + off) as u32, len.min(size - off)),
                );
                vbe.iter()
                    .for_each(|&(slot, e)| set_entry(&mut table, slot, e));
                self.table = send_table(c.arena(), &table)?;
                break;
            }
            let len = len.min((size - off).min(65536)) as usize;
            let at = uhost
                .with_bytes(off as usize, len, |b| upload(c.arena(), b))
                .ok_or(Reject::Upload)??;
            self.ubo_base = at + 1;
            set_entry(&mut table, b as u32, entry(at, len as u64));
            vbe.iter()
                .for_each(|&(slot, e)| set_entry(&mut table, slot, e));
            self.table = send_table(c.arena(), &table)?;
            break;
        }
        Ok(())
    }

    /// Descriptor k from the pipeline's pair k of flat slots, its texels after the previous one's.
    fn texture_slots(&self) {
        let pl = self.pl;
        let sets: [Option<&DescriptorSet>; MAX_SETS] = std::array::from_fn(|i| self.c.gfx_set(i));
        let at = |flat| find_flat(&sets, &pl.set_base, flat);
        let mut base = 0u32;
        for (k, &[ft, fs]) in pl.tex_pairs[..pl.tex_npairs as usize].iter().enumerate() {
            let Some((s, b)) = at(ft) else { continue };
            let sampler = at(fs).map_or(&DEFAULT_SAMPLER, |(ss, sb)| ss.sampler(sb));
            send_texture_slot(k as u8, k as u8, base);
            let n = s
                .view(b)
                .and_then(|v| send_generic_texture(v, s.image(b), sampler));
            if let Some(n) = n.or_else(|| s.buffer_view(b).and_then(send_buffer_texture)) {
                base += (n + 255) & !255;
            }
        }
    }

    fn textures(&self) {
        if self.pl.tex_npairs != 0 {
            return self.texture_slots();
        }
        let Some(set) = self.c.desc_set() else { return };
        let tb = self.pl.tex_binding;
        let mut want = -1;
        if tb >= 0 {
            want = if set.map.n != 0 { -2 } else { tb };
            for j in 0..set.map.n as usize {
                if set.map.num[j] as i32 == tb {
                    want = set.map.slot[j] as i32;
                }
            }
            if want < 0 || want >= BINDINGS as i32 {
                want = -1;
            }
        }
        for b in 0..BINDINGS {
            if want >= 0 && b as i32 != want {
                continue;
            }
            if set
                .view(b)
                .and_then(|v| send_generic_texture(v, set.image(b), set.sampler(b)))
                .is_some()
            {
                break;
            }
            if set.buffer_view(b).and_then(send_buffer_texture).is_some() {
                break;
            }
        }
    }

    fn emit(&self) {
        let (p, pl) = (self.p, self.pl);
        let bits = self.load << 1 | (pl.push_stage as u32) << 5 | (self.points as u32) << 7;
        // An indirect draw's counts: one vertex here, its kernel writes them before the pass.
        let count = if p.indirect.is_some() { 1 } else { p.count };
        let mut d = if self.points || self.lines {
            let n = match pl.topology {
                _ if p.indirect.is_some() => 1,
                Topology::Points => p.count * 3,
                Topology::LineStrip => (p.count - 1) * 6,
                _ => p.count / 2 * 6,
            };
            let words = [
                n,
                p.instances,
                0,
                p.first_instance,
                0,
                0,
                self.ubo_base,
                self.table,
            ];
            Draw {
                topology: 0,
                index_type: 0,
                restart: bits,
                words,
                ..Default::default()
            }
        } else {
            let first = if p.indexed { 0 } else { p.first };
            let words = [
                count,
                p.instances,
                first,
                p.first_instance,
                self.voff_out,
                self.idx_off,
                self.ubo_base,
                self.table,
            ];
            Draw {
                topology: self.topo,
                index_type: if p.indexed { self.index_code } else { 0 },
                restart: pl.restart as u32 | bits,
                words,
                ..Default::default()
            }
        };
        if let Some(cmd) = p.indirect {
            let kind = match pl.topology {
                Topology::Points => 2,
                Topology::Lines => 3,
                Topology::LineStrip => 4,
                _ => p.indexed as u32,
            } | if (self.points || self.lines) && p.indexed {
                16
            } else {
                0
            };
            let shift = if p.index_size == 2 { 1 } else { 2 };
            d.indirect = Some([cmd, 0, kind, self.c.index_gpu, shift, self.draw_words, 0]);
        }
        send_draw(&d);
    }

    fn record(&mut self) -> Result<(), Reject> {
        if self.pl.pulled {
            self.pulled_buffers()?;
        }
        self.constant_data(false)?;
        self.constant_data(true)?;
        self.indices()?;
        self.buffers()?;
        self.textures();
        self.emit();
        Ok(())
    }

    fn finish(&mut self, ok: bool) -> bool {
        let bytes = capture_end();
        let c = &mut *self.c;
        let state = std::mem::take(&mut self.state);
        if !ok || bytes.is_empty() {
            return ok;
        }
        if self.takes_clear {
            (c.load_clear, c.batch_clears) = (None, true);
        }
        if !c.occ_pool.is_null() && !c.occ_open && (c.nocc as usize) < c.occ.len() {
            // Its count's word: the query's result.
            let off = unsafe { &*c.occ_pool }
                .result(c.occ_query)
                .unwrap_or(u32::MAX - c.nocc);
            c.occ[c.nocc as usize] = OccRun {
                off,
                pool: c.occ_pool,
                query: c.occ_query,
                end: false,
            };
            (c.nocc, c.occ_open) = (c.nocc + 1, true);
            batch(c).pending.push(Cmd::Occ(true, off));
        }
        let b = batch(c);
        if !self.state_same && !state.is_empty() {
            b.pending.extend_from_slice(&state);
            b.sent = state;
        }
        b.pending.extend(bytes);
        c.batch_draws += 1;
        (c.batch_img, c.batch_nextra, c.batch_extra) = (self.color, self.nextra as u32, self.extra);
        (c.batch_depth, c.batch_stencil) = (c.rendering.depth, c.rendering.stencil);
        build(c);
        true
    }
}

/// Stops counting the active query in the open batch.
pub fn close_query(c: &mut CommandBuffer, end: bool) {
    let r = &mut c.occ[c.nocc as usize - 1];
    r.end = end;
    let off = r.off;
    batch(c).pending.push(Cmd::Occ(false, off));
    c.occ_open = false;
}

fn storage_texels(set: &DescriptorSet, b: usize) -> Option<&vk_buffer_view> {
    set.buffer_view(b)
        .filter(|_| set.storage_mask >> b & 1 != 0)
}

fn storage_image(set: &DescriptorSet, b: usize) -> Option<&Image> {
    if !set.buffers[b].is_null() || !set.buffer_views[b].is_null() || set.sampled_mask >> b & 1 != 0
    {
        return None;
    }
    set.image(b)
}

/// A storage image's descriptor words (texels::storage_words), for a view format the shader
/// addresses in place.
fn image_words(set: &DescriptorSet, b: usize, img: &Image) -> Option<[u32; 8]> {
    let view = set.view(b);
    let vf = view.map_or(img.vk.format, |v| v.format);
    unsafe { borg_lower_image_in_place(fmt::pipe(vf)) }
        .then(|| crate::texels::storage_words(img, view))?
}

fn draw_one(device: &Device, c: &mut CommandBuffer, p: &Params) -> bool {
    let r = match draw_batched(device, c, p) {
        // The heap is full: run the batch, then the draw on its own.
        Err(Reject::Upload) if c.batch_draws != 0 => {
            flush_draws(c);
            draw_batched(device, c, p)
        }
        r => r,
    };
    match r {
        Err(Reject::Upload) => draw_split(device, c, p).unwrap_or_else(|| reject(Reject::Upload)),
        r => r.unwrap_or_else(reject),
    }
}

/// A draw too large for the heap runs as two, in primitive order: instances, then lists.
fn draw_split(device: &Device, c: &mut CommandBuffer, p: &Params) -> Option<bool> {
    let (a, b) = if p.instances > 1 {
        let n = p.instances / 2;
        (
            Params { instances: n, ..*p },
            Params {
                instances: p.instances - n,
                first_instance: p.first_instance + n,
                ..*p
            },
        )
    } else {
        let per = match c.split_gfx_pipeline().0?.topology {
            Topology::Points => 1,
            Topology::Lines => 2,
            Topology::Triangles => 3,
            _ => return None,
        };
        let n = p.count / per / 2 * per;
        if n == 0 {
            return None;
        }
        (
            Params { count: n, ..*p },
            Params {
                count: p.count - n,
                first: p.first + n,
                ..*p
            },
        )
    };
    Some(draw_one(device, c, &a) && draw_one(device, c, &b))
}

fn draw_batched(device: &Device, c: &mut CommandBuffer, p: &Params) -> Result<bool, Reject> {
    let (Some(pl), c) = c.split_gfx_pipeline() else {
        return Err(Reject::Undrawable);
    };
    let mut g = Ctx {
        device,
        c,
        p: *p,
        pl,
        topo: 0,
        points: false,
        lines: false,
        color: null_mut(),
        extra: [null_mut(); 3],
        nextra: 0,
        w: 0,
        h: 0,
        first_of_batch: false,
        takes_clear: false,
        state: Vec::new(),
        state_same: false,
        load: 0,
        idx_off: 0,
        index_code: 0,
        voff_out: 0,
        ubo_base: 0,
        table: 0,
        vb_entries: Vec::new(),
        draw_words: 0,
    };
    g.validate().and_then(|_| g.index_range())?;
    g.reserve();
    // A first render that cannot start from the load clears runs after them.
    if g.c.batch_draws == 0
        && g.c
            .load_clear
            .as_ref()
            .is_some_and(|l| !g.served(g.has_ds()) || l.tile.extras >> g.nextra != 0)
    {
        crate::render::load_clears(g.c);
    }
    g.first_of_batch = g.c.batch_draws == 0;
    g.state();
    g.begin_pass();
    let r = g.record();
    let ok = g.finish(r.is_ok());
    r.map(|_| ok)
}

/// A draw; a fragment shader reading gl_SampleID is one pipeline per sample, drawn in turn.
fn generic_draw(device: &Device, c: &mut CommandBuffer, p: &Params) -> bool {
    let first = c.gfx_pipeline;
    let (fp, c) = c.split_gfx_pipeline();
    // One sample per pass: each touches only its own sample, so no pass sees another's writes.
    if let Some(sp) = fp.filter(|f| f.sample_n != 0) {
        let (n, pls) = (sp.sample_n as usize, sp.sample_pl);
        let mut ok = true;
        for k in 0..n {
            if k != 0 {
                c.gfx_pipeline = pls[k - 1].ptr();
            }
            ok &= draw_one(device, c, p);
        }
        c.gfx_pipeline = first;
        return ok;
    }
    draw_one(device, c, p)
}

fn sim_draw(c: &mut CommandBuffer, mut p: Params) {
    let (device, c) = c.split_device();
    // Only the simulator or the device renders.
    if !(std::env::var_os("BORGVK_SIM_DIRECT").is_some() || enabled()) {
        return;
    }
    p.index_size = c.index_size;
    (p.viewport, p.scissor) = (c.dyn_viewport(), c.dyn_scissor());
    if p.indexed && p.index_size == 0 {
        return;
    }
    generic_draw(device, c, &p);
}

entrypoint! {
    fn borgvk_CmdDraw(c: &mut CommandBuffer, count: u32, instances: u32,
        first: u32, first_instance: u32) {
        if !crate::record::gate(c) {
            return;
        }
        sim_draw(c, Params { count, instances, first, first_instance, ..Default::default() });
    }
}

entrypoint! {
    fn borgvk_CmdDrawIndexed(c: &mut CommandBuffer, count: u32, instances: u32,
        first: u32, vertex_offset: i32, first_instance: u32) {
        if !crate::record::gate(c) {
            return;
        }
        sim_draw(c, Params { indexed: true, count, instances, first,
            vertex_offset, first_instance, ..Default::default() });
    }
}

/// The `count` commands of type `T` in `buffer`; zeros for one past the memory.
pub(crate) fn indirect<T: Copy + Default>(
    buffer: Option<&Buffer>,
    offset: VkDeviceSize,
    count: u32,
    stride: u32,
) -> Vec<T> {
    let Some(h) = buffer.and_then(|b| b.host()) else {
        return Vec::new();
    };
    let stride = if stride != 0 {
        stride as usize
    } else {
        size_of::<T>()
    };
    (0..count as usize)
        .map(|i| {
            let mut v = T::default();
            // T is a plain struct of integers: any bytes are a valid T.
            h.read(offset as usize + i * stride, unsafe {
                std::slice::from_raw_parts_mut(std::ptr::from_mut(&mut v).cast(), size_of::<T>())
            });
            v
        })
        .collect()
}

/// The addresses of `count` commands in `buffer` when the GPU can read them: its kernel fills
/// each draw's parameters from its command in the ring, before the pass.
fn on_gpu(
    buffer: Option<&Buffer>,
    offset: VkDeviceSize,
    count: u32,
    stride: u32,
    size: usize,
) -> Option<Vec<u32>> {
    let b = buffer?;
    let gpu = b.memory().map(|m| m.gpu).filter(|&g| g != 0)? as u64 + b.offset + offset;
    let stride = if stride != 0 {
        stride as u64
    } else {
        size as u64
    };
    (crate::host::cp_on() && crate::meta::kernel(crate::meta::Kind::Indirect, 0).is_some())
        .then(|| {
            (0..count as u64)
                .map(|i| u32::try_from(gpu + i * stride).ok())
                .collect()
        })
        .flatten()
}

entrypoint! {
    fn borgvk_CmdDrawIndirect(c: &mut CommandBuffer, buffer: Option<&Buffer>,
        offset: VkDeviceSize, count: u32, stride: u32) {
        if !crate::record::gate(c) {
            return;
        }
        let size = size_of::<VkDrawIndirectCommand>();
        if let Some(cmds) = on_gpu(buffer, offset, count, stride, size) {
            for a in cmds {
                sim_draw(c, Params { indirect: Some(a), ..Default::default() });
            }
            return;
        }
        for d in indirect::<VkDrawIndirectCommand>(buffer, offset, count, stride) {
            let p = Params { count: d.vertexCount, instances: d.instanceCount,
                first: d.firstVertex, first_instance: d.firstInstance, ..Default::default() };
            sim_draw(c, p);
        }
    }
}

entrypoint! {
    fn borgvk_CmdDrawIndexedIndirect(c: &mut CommandBuffer, buffer: Option<&Buffer>,
        offset: VkDeviceSize, count: u32, stride: u32) {
        if !crate::record::gate(c) {
            return;
        }
        let size = size_of::<VkDrawIndexedIndirectCommand>();
        if let Some(cmds) = on_gpu(buffer, offset, count, stride, size) {
            for a in cmds {
                sim_draw(c, Params { indexed: true, indirect: Some(a), ..Default::default() });
            }
            return;
        }
        for d in indirect::<VkDrawIndexedIndirectCommand>(buffer, offset, count, stride) {
            let p = Params {
                indexed: true,
                count: d.indexCount,
                instances: d.instanceCount,
                first: d.firstIndex,
                vertex_offset: d.vertexOffset,
                first_instance: d.firstInstance,
                ..Default::default()
            };
            sim_draw(c, p);
        }
    }
}

/// `BORGVK_DUMP_PPM`: the colour attachment after each pass, as a binary PPM.
fn dump_ppm(img: &Image, path: &std::path::Path) {
    let Some(t) = crate::texels::Texels::of(img) else {
        return;
    };
    let (w, h) = (img.vk.extent.width, img.vk.extent.height);
    let pf = crate::fmt::pipe(img.vk.format);
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    let mut texel: Texel = [0; 32];
    for y in 0..h {
        for x in 0..w {
            let mut v = [0f32; 4];
            if t.read(0, 0, [x, y, 0], 0, &mut texel) {
                crate::fmt::unpack_rgba(pf, &texel, &mut v);
            }
            out.extend(
                v[..3]
                    .iter()
                    .map(|c| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8),
            );
        }
    }
    let _ = std::fs::write(path, out);
}
