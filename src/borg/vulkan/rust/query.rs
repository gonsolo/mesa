// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! VkQueryPool: occlusion queries count the samples of the draws between begin and end
//! (OCC_COUNT, added per render into the query's word in device memory by the command
//! processor), timestamps are its cycle counter; other types read as zero.

use crate::cmd_buffer::CommandBuffer;
use crate::device::Device;
use crate::entrypoint::{entrypoint, handle, pointee, vk_error, Handle};
use crate::ffi::*;
use crate::memory::Buffer;
use crate::object::{allocate, Zeroed};
use std::ffi::c_void;

/// A pool's queries in device memory, each its result's low and high word, then its
/// availability: the GPU writes them.
#[repr(C)]
pub struct QueryPool {
    base: vk_object_base,
    count: u32,
    fd: i32,
    gem: u32,
    gpu: u32,
    map: *mut u32,
}

const SLOT_WORDS: u32 = 4;
const AVAIL: u32 = 2;

#[derive(Clone, Copy)]
pub struct OccRun {
    pub off: u32, // its result's word
    pub pool: *const QueryPool,
    pub query: u32,
    pub end: bool, // the query ends in this batch
}

handle!(VkQueryPool, QueryPool, VK_OBJECT_TYPE_QUERY_POOL);
pointee!(VkQueryPoolCreateInfo);

unsafe impl Zeroed for QueryPool {}

impl QueryPool {
    /// The GPU address of query `q`'s word `k`.
    pub fn word(&self, q: u32, k: u32) -> Option<u32> {
        (q < self.count && self.gpu != 0).then(|| self.gpu + (q * SLOT_WORDS + k) * 4)
    }

    /// Query `q`'s result word, where the GPU adds what it counts.
    pub fn result(&self, q: u32) -> Option<u32> {
        self.word(q, 0)
    }

    /// Query `q`'s availability word.
    pub fn avail(&self, q: u32) -> Option<u32> {
        self.word(q, AVAIL)
    }

    /// The queries from `first` on, at most `count`.
    fn range(&self, first: u32, count: u32) -> std::ops::Range<u32> {
        first.min(self.count)..first.saturating_add(count).min(self.count)
    }

    /// The host's view of query `q`: its result and availability; what Borg wrote comes from the
    /// board first.
    fn get(&self, q: u32) -> (u64, bool) {
        if let Some(h) = crate::heap::get().filter(|_| self.gpu != 0) {
            h.access(self.gpu + q * SLOT_WORDS * 4, (SLOT_WORDS * 4) as usize);
        }
        let w = |k: u32| unsafe {
            std::ptr::read_volatile(self.map.add((q * SLOT_WORDS + k) as usize))
        };
        (w(0) as u64 | (w(1) as u64) << 32, w(AVAIL) != 0)
    }

    /// The host sets query `q`'s words.
    pub fn set(&self, q: u32, result: Option<u64>, avail: bool) {
        if q >= self.count {
            return;
        }
        let p = unsafe { self.map.add((q * SLOT_WORDS) as usize) };
        crate::heap::get().inspect(|h| h.access(self.gpu + q * SLOT_WORDS * 4, 16));
        unsafe {
            if let Some(v) = result {
                p.write_volatile(v as u32);
                p.add(1).write_volatile((v >> 32) as u32);
            }
            p.add(AVAIL as usize).write_volatile(avail as u32);
        }
        crate::heap::get().inspect(|h| h.wrote(p.cast(), 16));
    }

    /// Commands to the ring; the host does them now without a command processor.
    fn command(&self, w: crate::cp::Words, host: impl FnOnce()) {
        if self.gpu == 0 || !crate::sim::cp_push(&w.0) {
            host();
        }
    }

    /// The ring makes query `q` available.
    pub fn make_available(&self, q: u32) {
        let mut w = crate::cp::Words::default();
        w.write(self.avail(q).unwrap_or(0), 1);
        self.command(w, || self.set(q, None, true));
    }

    /// The host adds `n` to query `q`'s result.
    pub fn add(&self, q: u32, n: u64, end: bool) {
        let (v, a) = self.get(q);
        self.set(q, Some(v.wrapping_add(n)), a || end);
    }
}

fn result_words(v: (u64, bool), flags: VkQueryResultFlags) -> (bool, [u64; 2], usize) {
    let (result, avail) = v;
    let n = 1 + (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT != 0) as usize;
    let value = avail || flags & VK_QUERY_RESULT_PARTIAL_BIT != 0;
    (value, [result, avail as u64], n)
}

fn write_result(dst: &mut [u8], v: (u64, bool), flags: VkQueryResultFlags) {
    let (value, w, n) = result_words(v, flags);
    let wide = flags & VK_QUERY_RESULT_64_BIT != 0;
    let sz = if wide { 8 } else { 4 };
    for (k, &v) in w[..n].iter().enumerate() {
        if (k == 0 && !value) || dst.len() < (k + 1) * sz {
            continue;
        }
        let b = &mut dst[k * sz..(k + 1) * sz];
        if wide { b.copy_from_slice(&v.to_ne_bytes()) }
            else { b.copy_from_slice(&(v.min(u32::MAX as u64) as u32).to_ne_bytes()) }
    }
}

entrypoint! {
    fn borgvk_CreateQueryPool(device: &Device, info: &VkQueryPoolCreateInfo,
        alloc: *const VkAllocationCallbacks, out: &mut VkQueryPool) -> Result<(), VkError> {
        let p = unsafe { allocate::<QueryPool>(|n| vk_object_zalloc(device.vk_ptr(),
            alloc, n, VK_OBJECT_TYPE_QUERY_POOL)) };
        let p = p.ok_or_else(|| vk_error!(device, VK_ERROR_OUT_OF_HOST_MEMORY))?;
        let bytes = (info.queryCount.max(1) * SLOT_WORDS * 4) as usize;
        let (map, gem, gpu) = match crate::memory::back(device.drm_fd, bytes, false) {
            Ok(m) => m,
            Err(e) => {
                unsafe { vk_object_free(device.vk_ptr(), alloc, std::ptr::from_mut(p).cast()) };
                return Err(vk_error!(device, e));
            }
        };
        unsafe { std::ptr::write_bytes(map.cast::<u8>(), 0, bytes) };
        crate::heap::get().inspect(|h| h.wrote(map.cast(), bytes));
        (p.count, p.fd, p.gem, p.gpu, p.map) =
            (info.queryCount, device.drm_fd, gem, gpu, map.cast());
        *out = VkQueryPool::from_object(p);
        Ok(())
    }
}

entrypoint! {
    fn borgvk_DestroyQueryPool(device: &Device, pool: Option<&mut QueryPool>,
        alloc: *const VkAllocationCallbacks) {
        if let Some(p) = pool {
            let bytes = (p.count.max(1) * SLOT_WORDS * 4) as usize;
            crate::memory::unback(p.fd, p.map.cast(), bytes, p.gem, p.gpu);
            unsafe { vk_object_free(device.vk_ptr(), alloc, std::ptr::from_mut(p).cast()) };
        }
    }
}

entrypoint! {
    fn borgvk_GetQueryPoolResults(_device: VkDevice, pool: &QueryPool,
        first: u32, count: u32, size: usize, data: *mut c_void, stride: VkDeviceSize,
        flags: VkQueryResultFlags) -> VkResult {
        if data.is_null() {
            return VK_SUCCESS;
        }
        let out = unsafe { std::slice::from_raw_parts_mut(data.cast::<u8>(), size) };
        let mut ready = true;
        for (i, q) in pool.range(first, count).enumerate() {
            let v = pool.get(q);
            ready &= v.1;
            let at = (i as u64 * stride) as usize;
            if at < out.len() {
                write_result(&mut out[at..], v, flags);
            }
        }
        if ready || flags & VK_QUERY_RESULT_WAIT_BIT != 0 { VK_SUCCESS } else { VK_NOT_READY }
    }
}

entrypoint! {
    fn borgvk_ResetQueryPool(_device: VkDevice, pool: &QueryPool, first: u32, count: u32) {
        for q in pool.range(first, count) {
            pool.set(q, Some(0), false);
        }
    }
}

entrypoint! {
    fn borgvk_CmdResetQueryPool(c: &mut CommandBuffer, pool: &QueryPool, first: u32, count: u32) {
        crate::draw::flush_draws(c);
        let mut w = crate::cp::Words::default();
        for q in pool.range(first, count) {
            (0..SLOT_WORDS).for_each(|k| w.write(pool.word(q, k).unwrap_or(0), 0));
        }
        pool.command(w, || pool.range(first, count).for_each(|q| pool.set(q, Some(0), false)));
    }
}

entrypoint! {
    fn borgvk_CmdBeginQuery(c: &mut CommandBuffer, pool: &QueryPool,
        query: u32, _flags: VkQueryControlFlags) {
        // The next draw opens it in its batch (draw.rs).
        (c.occ_pool, c.occ_query, c.occ_open) = (std::ptr::from_ref(pool), query, false);
    }
}

entrypoint! {
    fn borgvk_CmdEndQuery(c: &mut CommandBuffer, pool: &QueryPool, query: u32) {
        if c.occ_open {
            crate::draw::close_query(c, true);
        } else if c.recording() {
            if c.in_rendering {
                let r = c.rec();
                r.steps.push(crate::cmd_buffer::Placed { at: r.seq,
                    first: r.seq, step: crate::cmd_buffer::Step::Avail(pool, query) });
            }
        } else if c.skipping() {
            // The pass's steps make it available.
        } else {
            pool.make_available(query);
        }
        c.occ_pool = std::ptr::null();
    }
}

/// The results of `n` queries from `first` on as copy lists on the ring, each written where the
/// host would: a value only when available or partial, then the availability.
fn copy_on_gpu(pool: &QueryPool, first: u32, n: u32, dst: u64, stride: u64,
    flags: VkQueryResultFlags) -> bool {
    use crate::engine::{Copy, Side};
    let (Some(src), true) = (pool.word(first, 0), n != 0) else { return false };
    let src = src as u64;
    let sz = if flags & VK_QUERY_RESULT_64_BIT != 0 { 8 } else { 4 };
    let copy = |s: u64, d: u64, h: u32| Copy { lbs: (sz as u32).trailing_zeros(),
        src: Side::linear(s, 16, 0), dst: Side::linear(d, stride, 0), extent: [1, h, 1],
        fill: None };
    let avail = (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT != 0)
        .then(|| copy(src + 8, dst + sz, n));
    // Unless partial, each value entry takes its query's availability, 0 or 1, as its width.
    let cond = flags & VK_QUERY_RESULT_PARTIAL_BIT == 0;
    let values: Vec<Copy> = if cond {
        (0..n as u64).map(|i| copy(src + 16 * i, dst + stride * i, 1)).collect()
    } else {
        vec![copy(src, dst, n)]
    };
    let entries = |c: &[Copy]| c.iter().map(Copy::entry).collect::<Option<Vec<_>>>();
    let (Some(v), Some(a)) = (entries(&values), entries(&avail.into_iter().collect::<Vec<_>>()))
        else { return false };
    crate::sim::ring_arena(|arena| {
        let Some(lv) = crate::engine::place(arena, &v) else { return false };
        let mut pre = Vec::new();
        if cond {
            let patch = Copy { lbs: 1, src: Side::linear(src + 8, 16, 0),
                dst: Side::linear(lv as u64 + 4, 64, 0), extent: [1, n, 1], fill: None };
            let Some(p) = patch.entry() else { return false };
            pre.push(p);
        }
        pre.extend(&a);
        if pre.is_empty() {
            return crate::engine::push(&[lv]);
        }
        crate::engine::place(arena, &pre).is_some_and(|la| crate::engine::push(&[la, lv]))
    })
}

entrypoint! {
    fn borgvk_CmdCopyQueryPoolResults(c: &mut CommandBuffer, pool: &QueryPool,
        first: u32, count: u32, buffer: &Buffer, offset: VkDeviceSize,
        stride: VkDeviceSize, flags: VkQueryResultFlags) {
        crate::draw::flush_draws(c);
        let r = pool.range(first, count);
        let dst = buffer.memory().map(|m| m.gpu as u64).filter(|&g| g != 0)
            .map(|g| g + buffer.offset + offset);
        if crate::engine::enabled() && dst.is_some_and(|d|
            copy_on_gpu(pool, r.start, r.end - r.start, d, stride, flags)) {
            return;
        }
        crate::sim::cp_finish();
        let Some(h) = buffer.host() else { return };
        for (i, q) in r.enumerate() {
            let mut b = [0u8; 16];
            let at = (offset + i as u64 * stride) as usize;
            let v = pool.get(q);
            let (value, _, n) = result_words(v, flags);
            let sz = if flags & VK_QUERY_RESULT_64_BIT != 0 { 8 } else { 4 };
            write_result(&mut b, v, flags);
            // An unavailable value is left as it is in the buffer.
            let skip = if value { 0 } else { sz };
            h.write(at + skip, &b[skip..n * sz]);
        }
    }
}

/// The GPU's 64-bit cycle counter at the command's turn: every command runs alone, so any stage
/// reads the same point.
fn write_timestamp(pool: &QueryPool, q: u32) {
    let (Some(at), Some(avail)) = (pool.result(q), pool.avail(q)) else { return };
    let mut w = crate::cp::Words::default();
    w.timestamp(at);
    w.write(avail, 1);
    pool.command(w, || {
        let ns = unsafe { os_time_get_nano() } as u64;
        pool.set(q, Some(ns / (1_000_000_000 / crate::cp::CLOCK_HZ as u64)), true);
    });
}

entrypoint! {
    fn borgvk_CmdWriteTimestamp(_c: VkCommandBuffer, _stage: VkPipelineStageFlagBits,
        pool: &QueryPool, query: u32) {
        write_timestamp(pool, query);
    }
}

entrypoint! {
    fn borgvk_CmdWriteTimestamp2(_c: VkCommandBuffer, _stage: VkPipelineStageFlags2,
        pool: &QueryPool, query: u32) {
        write_timestamp(pool, query);
    }
}
