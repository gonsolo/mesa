// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! Command buffers: the runtime's, with the open batch's lists and draw state, and the C
//! recorders; push constants.

use crate::arena::Arena;
use crate::descriptor_set::{DescriptorSet, MAX_SETS};
use crate::device::Device;
use crate::draw::Run;
use crate::entrypoint::{entrypoint, handle, pointee};
use crate::ffi::*;
use crate::image::Image;
use crate::object::{Owned, Zeroed, allocate};
use crate::pipeline::Pipeline;
use crate::query::{OccRun, QueryPool};
use crate::render::Target;
use std::ffi::c_void;
use std::mem::zeroed;
use std::ptr::{null, null_mut};

handle!(
    VkCommandBuffer,
    vk_command_buffer,
    VK_OBJECT_TYPE_COMMAND_BUFFER
);

/// What the draws render to, as images: set at the start of rendering.
#[derive(Clone, Copy)]
pub struct Rendering {
    pub color: [*mut Image; 4],
    pub depth: *mut Image,
    pub stencil: *mut Image,
    pub offset: [i32; 2],
    pub extent: [u32; 2],
}

#[repr(C)]
pub struct CommandBuffer {
    pub vk: vk_command_buffer,

    pub in_rendering: bool,
    pub render_area: VkRect2D,
    pub layer_count: u32,
    pub targets: *mut Target,
    pub color_attachment_count: u32,
    pub color_views: [*mut vk_image_view; BORGVK_MAX_COLOR_ATTACHMENTS as usize],
    pub depth_view: *mut vk_image_view,
    pub stencil_view: *mut vk_image_view,
    pub color_resolve_views: [*mut vk_image_view; BORGVK_MAX_COLOR_ATTACHMENTS as usize],
    pub color_store: u32, // the colour attachments with storeOp STORE
    pub rendering: Rendering,
    pub has_clear: bool,
    pub clear_color: [f32; 4],
    pub load_clear: Option<Box<crate::render::LoadClear>>, // the pass's, until a render takes it
    pub batch_clears: bool,                                // the open batch takes it
    // Draw state, tracked as the recorded commands replay at submit.
    pub gfx_pipeline: *mut Pipeline,
    pub vb: [*const u8; BORGVK_MAX_VERTEX_BINDINGS as usize],
    // bytes from vb[] to the buffer's end
    pub vb_avail: [VkDeviceSize; BORGVK_MAX_VERTEX_BINDINGS as usize],
    // vb[]'s GPU address in the device heap, or 0
    pub vb_gpu: [u32; BORGVK_MAX_VERTEX_BINDINGS as usize],
    pub desc_set: *mut DescriptorSet,
    pub cs_pipeline: *const Pipeline,
    pub dispatched: bool, // ran a compute dispatch at replay
    pub list: Option<Box<crate::list::Batch>>, // the open batch
    pub mem: Option<Box<Mem>>,

    pub batch_draws: u32,
    pub batch_img: *mut Image,
    pub batch_extra: [*mut Image; 3], // colour attachments 1-3 of the batch
    pub batch_nextra: u32,
    pub batch_serve: bool,
    pub batch_in_place: bool, // the batch renders at its attachments' device addresses
    pub batch_area: [u32; 2], // the pass size when it has no attachment
    pub batch_depth: *mut Image,
    pub batch_stencil: *mut Image,
    pub occ_pool: *const QueryPool, // the active occlusion query
    pub occ_query: u32,
    pub occ_open: bool, // counted in the open batch, its run is the last
    pub occ: [OccRun; 16],
    pub nocc: u32,
    pub region_set: *mut DescriptorSet, // the set whose buffer region is at region_base
    pub region_base: u32,
    pub region_table: u32,    // its binding table
    pub index_ptr: *const u8, // bound index buffer, at its offset
    pub index_gpu: u32,       // its GPU address in the device heap, or 0
    pub index_avail: VkDeviceSize,
    pub index_size: u32, // 2, 4, or 0 for an unsupported type
    pub pc: [u32; 32],   // push-constant bytes
    pub push_lo: u32,    // word range written so far; empty when lo >= hi
    pub push_hi: u32,
    pub record: Option<Box<Recorded>>, // passes built while recording
    pub dyn_off: [VkDeviceSize; BORGVK_MAX_BINDINGS as usize], // dynamic offsets of desc_set
    pub cs_sets: [*mut DescriptorSet; MAX_SETS], // the compute bind point's own sets
    pub cs_dyn_offs: [[VkDeviceSize; BORGVK_MAX_BINDINGS as usize]; MAX_SETS],
    pub desc_sets: [*mut DescriptorSet; MAX_SETS], // [0] is desc_set; dyn_offs[0] unused (dyn_off)
    pub dyn_offs: [[VkDeviceSize; BORGVK_MAX_BINDINGS as usize]; MAX_SETS],
}

/// Device memory for lists and their data: built while recording, kept until a reset; built at
/// submit, kept for that submit.
pub struct Mem {
    pub rec: Arena,
    pub run: Arena,
}

/// Passes built while recording (record.rs), and the one replay runs.
#[derive(Default)]
pub struct Recorded {
    pub key: usize, // the open pass's recorded VkRenderingInfo
    pub active: bool,
    pub seq: u32,   // its draws, clears and secondaries so far
    pub cur: u32,   // the one being recorded
    pub first: u32, // the open batch's first
    pub live: bool, // the open batch replays live
    pub steps: Vec<Placed>,
    pub lives: Vec<bool>, // per command: replays live
    pub passes: Vec<Pass>,
    pub skip: Option<usize>, // replay: the pass whose steps replace its draws and clears
    pub rseq: u32,           // replay: its next command
    pub cursor: usize,       // replay: its next step
    pub nested: bool,        // replay: a secondary's command, part of a live one
    pub cmds: Vec<Option<(u32, u32)>>, // record.rs ring_commands: each one's stream, if built
    pub rcmd: usize,         // replay: the next of them
}

/// A step and the command it runs before; a batch's first command.
pub struct Placed {
    pub at: u32,
    pub first: u32,
    pub step: Step,
}

pub struct Pass {
    pub key: usize,
    pub steps: Vec<Placed>,
    pub lives: Vec<bool>,
}

/// What a pass built while recording does at submit, in order.
pub enum Step {
    Run(Run),
    Clear {
        view: *const vk_image_view,
        aspect: VkImageAspectFlags,
        value: VkClearValue,
        rect: VkRect2D,
        layer: u32,
        layers: u32,
    },
    Avail(*const QueryPool, u32), // a query that ended without a draw
    Load(Box<crate::render::LoadClear>),
    Pending(Option<Box<crate::render::LoadClear>>), // the load clear from here on
    Store(Box<crate::render::StorePass>),           // a pass's resolves on store after its draws
}

impl Step {
    pub fn run(&self) {
        match self {
            Step::Run(r) => crate::draw::run(r),
            Step::Clear {
                view,
                aspect,
                value,
                rect,
                layer,
                layers,
            } => {
                crate::clear::clear_rect(unsafe { &**view }, *aspect, value, *rect, *layer, *layers)
            }
            Step::Load(l) => l.run(),
            Step::Store(s) => {
                s.run();
            }
            Step::Avail(pool, q) => unsafe { &**pool }.make_available(*q),
            Step::Pending(_) => {}
        }
    }
}

impl Step {
    /// Runs the pass's load clears.
    pub fn clears(&self) -> bool {
        match self {
            Step::Run(r) => r.clears,
            Step::Load(_) => true,
            _ => false,
        }
    }
}

impl CommandBuffer {
    pub fn recording(&self) -> bool {
        self.vk.state == MESA_VK_COMMAND_BUFFER_STATE_RECORDING
    }

    /// Replay of a pass built while recording.
    pub fn skipping(&self) -> bool {
        !self.recording() && self.record.as_ref().is_some_and(|r| r.skip.is_some())
    }

    pub fn rec(&mut self) -> &mut Recorded {
        self.record.get_or_insert_with(Default::default)
    }

    /// Device memory for what is built now: while recording, or at submit.
    pub fn arena(&mut self) -> &mut Arena {
        let rec = self.recording();
        let fd = unsafe { (*self.vk.base.device.cast::<Device>()).drm_fd };
        let m = self.mem.get_or_insert_with(|| {
            Box::new(Mem {
                rec: Arena::new(fd),
                run: Arena::new(fd),
            })
        });
        if rec { &mut m.rec } else { &mut m.run }
    }

    /// The push-constant words written so far and the first one's index.
    pub fn push_range(&self) -> Option<(u32, &[u32])> {
        (self.push_lo < self.push_hi).then(|| {
            (
                self.push_lo,
                &self.pc[self.push_lo as usize..self.push_hi as usize],
            )
        })
    }

    /// The device next to the command buffer, for as long as it is borrowed.
    pub fn split_device(&mut self) -> (&Device, &mut Self) {
        (unsafe { &*self.vk.base.device.cast::<Device>() }, self)
    }

    // What is bound stays alive while the command buffer records and runs.
    pub fn split_gfx_pipeline(&mut self) -> (Option<&Pipeline>, &mut Self) {
        (unsafe { self.gfx_pipeline.as_ref() }, self)
    }

    pub fn cs_pipeline(&self) -> Option<&Pipeline> {
        unsafe { self.cs_pipeline.as_ref() }
    }

    pub fn dyn_set(&self, s: mesa_vk_dynamic_graphics_state) -> bool {
        self.vk.dynamic_graphics_state.set[s as usize / 32] >> (s % 32) & 1 != 0
    }

    /// Viewport 0 as x, y, width, height, min and max depth, if set as dynamic state.
    pub fn dyn_viewport(&self) -> Option<[f32; 6]> {
        let v = &self.vk.dynamic_graphics_state.vp.viewports[0];
        self.dyn_set(MESA_VK_DYNAMIC_VP_VIEWPORTS)
            .then(|| [v.x, v.y, v.width, v.height, v.minDepth, v.maxDepth])
    }

    /// Scissor 0 as x0, y0, x1, y1, clamped at 0, if set as dynamic state.
    pub fn dyn_scissor(&self) -> Option<[u32; 4]> {
        let r = &self.vk.dynamic_graphics_state.vp.scissors[0];
        self.dyn_set(MESA_VK_DYNAMIC_VP_SCISSORS)
            .then(|| crate::pipeline::scissor_box(r))
    }

    pub fn desc_set(&self) -> Option<&DescriptorSet> {
        unsafe { self.desc_set.as_ref() }
    }

    pub fn cs_set(&self, i: usize) -> Option<&DescriptorSet> {
        unsafe { self.cs_sets[i].as_ref() }
    }

    pub fn gfx_set(&self, i: usize) -> Option<&DescriptorSet> {
        unsafe {
            if i == 0 {
                self.desc_set
            } else {
                self.desc_sets[i]
            }
            .as_ref()
        }
    }

    /// The graphics sets next to the command buffer, for as long as it is borrowed.
    pub fn split_sets(&mut self) -> ([Option<&DescriptorSet>; MAX_SETS], &mut Self) {
        let sets: [_; MAX_SETS] = std::array::from_fn(|i| unsafe {
            if i == 0 {
                self.desc_set
            } else {
                self.desc_sets[i]
            }
            .as_ref()
        });
        (sets, self)
    }

    // The open pass's attachments; a view of a target lives as long as the command buffer.
    pub fn color_view(&self, i: usize) -> Option<&vk_image_view> {
        unsafe { self.color_views[i].as_ref() }
    }

    pub fn resolve_view(&self, i: usize) -> Option<&vk_image_view> {
        unsafe { self.color_resolve_views[i].as_ref() }
    }

    pub fn depth_view(&self) -> Option<&vk_image_view> {
        unsafe { self.depth_view.as_ref() }
    }

    pub fn stencil_view(&self) -> Option<&vk_image_view> {
        unsafe { self.stencil_view.as_ref() }
    }
}

impl crate::entrypoint::Pointee for CommandBuffer {
    type Raw = VkCommandBuffer;
    unsafe fn ptr(raw: VkCommandBuffer) -> *mut Self {
        raw.cast()
    }
}

// Raw pointers, numbers and the runtime's command buffer, which it zero-allocates itself.
unsafe impl Zeroed for CommandBuffer {}

/// # Safety
/// `c` is the `vk` of a `CommandBuffer`, which comes first.
pub unsafe fn cmd<'a>(c: *mut vk_command_buffer) -> &'a mut CommandBuffer {
    unsafe { &mut *c.cast() }
}

unsafe extern "C" fn create(
    pool: *mut vk_command_pool,
    level: VkCommandBufferLevel,
    out: *mut *mut vk_command_buffer,
) -> VkResult {
    let alloc = unsafe { &(*pool).alloc };
    let Some(c) = (unsafe {
        allocate::<CommandBuffer>(|n| vk_zalloc(alloc, n, 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT))
    }) else {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    };
    let mut c = Owned::new(c, |c| unsafe {
        vk_free(alloc, std::ptr::from_mut(c).cast())
    });
    let mut params = vk_command_buffer_init_params {
        pool,
        ops: &CMD_BUFFER_OPS,
        level,
        needs_cmd_queue: true,
        ..unsafe { zeroed() }
    };
    let r = unsafe { vk_command_buffer_init_with_params(&mut c.vk, &mut params) };
    if r != VK_SUCCESS {
        return r;
    }
    unsafe { *out = &mut c.keep().vk };
    VK_SUCCESS
}

const RELEASE_RESOURCES: u32 = 1; // VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT

unsafe extern "C" fn reset(vk: *mut vk_command_buffer, flags: VkCommandBufferResetFlags) {
    let c = unsafe { cmd(vk) };
    drop((c.record.take(), c.list.take(), c.load_clear.take()));
    // Recorded again, the lists take the same addresses: on the board unchanged pages stay.
    match c.mem.as_mut() {
        Some(m) if flags & RELEASE_RESOURCES == 0 => m.rec.reset(),
        _ => c.mem = None,
    }
    crate::render::free_targets(c);
    clear_state(c);
    unsafe { vk_command_buffer_reset(vk) };
}

/// The state commands set, as a replay starts.
pub fn clear_state(c: &mut CommandBuffer) {
    c.batch_draws = 0;
    (c.occ_pool, c.occ_open, c.nocc) = (null(), false, 0);
    (
        c.batch_img,
        c.index_ptr,
        c.gfx_pipeline,
        c.desc_set,
        c.cs_pipeline,
    ) = (null_mut(), null_mut(), null_mut(), null_mut(), null_mut());
    (c.index_gpu, c.push_lo, c.push_hi) = (0, 0, 0);
    if let Some(m) = c.mem.as_mut() {
        // The ring may still read what an earlier replay built.
        if m.run.used() {
            crate::host::cp_finish();
        }
        m.run.reset();
    }
    (c.in_rendering, c.has_clear, c.dispatched) = (false, false, false);
    if let Some(r) = c.record.as_mut() {
        r.rcmd = 0;
    }
    (c.load_clear, c.batch_clears) = (None, false);
    unsafe {
        (c.vb, c.vb_avail, c.vb_gpu, c.cs_sets, c.desc_sets) =
            (zeroed(), zeroed(), zeroed(), zeroed(), zeroed())
    };
    (c.color_attachment_count, c.depth_view, c.stencil_view) = (0, null_mut(), null_mut());
    (c.rendering.depth, c.rendering.stencil) = (null_mut(), null_mut());
}

unsafe extern "C" fn destroy(vk: *mut vk_command_buffer) {
    let c = unsafe { cmd(vk) };
    unsafe {
        vk_command_buffer_finish(&mut c.vk);
        drop((
            c.record.take(),
            c.list.take(),
            c.load_clear.take(),
            c.mem.take(),
        ));
        crate::render::free_targets(c);
        vk_free(&(*c.vk.pool).alloc, (c as *mut CommandBuffer).cast());
    }
}

pointee!(VkCommandBufferBeginInfo);

pub static CMD_BUFFER_OPS: vk_command_buffer_ops = vk_command_buffer_ops {
    create: Some(create),
    reset: Some(reset),
    destroy: Some(destroy),
    ..unsafe { zeroed() }
};

entrypoint! {
    fn borgvk_BeginCommandBuffer(c: &mut CommandBuffer,
        info: &VkCommandBufferBeginInfo) -> VkResult {
        unsafe {
            vk_command_buffer_begin(&mut c.vk, info);
            vk_command_buffer_get_record_result(&mut c.vk)
        }
    }
}

entrypoint! {
    fn borgvk_EndCommandBuffer(c: &mut CommandBuffer) -> VkResult {
        unsafe { vk_command_buffer_end(&mut c.vk) }
    }
}

/// Copies `values` to byte `offset` of `dst` when they fit.
fn put(dst: &mut [u32], offset: u32, values: &[u8]) -> bool {
    let at = offset as usize;
    let Some(d) = (at
        .checked_add(values.len())
        .filter(|&e| e <= size_of_val(dst)))
    .map(|e| at..e) else {
        return false;
    };
    for (i, &b) in d.zip(values) {
        let w = &mut dst[i / 4];
        *w = *w & !(0xff << (i % 4 * 8)) | (b as u32) << (i % 4 * 8);
    }
    true
}

entrypoint! {
    fn borgvk_CmdPushConstants(c: &mut CommandBuffer, _layout: VkPipelineLayout,
        _stages: VkShaderStageFlags, offset: u32, size: u32, values: *const c_void) {
        let values = if size == 0 { &[][..] }
            else { unsafe { std::slice::from_raw_parts(values.cast::<u8>(), size as usize) } };
        if size == 0 || !put(&mut c.pc, offset, values) {
            return;
        }
        let (lo, hi) = (offset / 4, (offset + size + 3) / 4);
        if c.push_lo >= c.push_hi {
            (c.push_lo, c.push_hi) = (lo, hi);
        } else {
            (c.push_lo, c.push_hi) = (c.push_lo.min(lo), c.push_hi.max(hi));
        }
    }
}
