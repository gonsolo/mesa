// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! Queue submission: the waits, the recorded commands replayed through the device's dispatch
//! table, the signals.

use crate::ffi::*;
use crate::device::Device;

unsafe fn work(q: &mut vk_queue, submit: &mut vk_queue_submit) -> VkResult {
    let device = unsafe { &*q.base.device.cast::<Device>() };
    for &cb in unsafe { crate::entrypoint::slice(submit.command_buffers,
        submit.command_buffer_count) } {
        unsafe {
            crate::cmd_buffer::clear_state(&mut *cb.cast());
            vk_cmd_queue_execute(&mut (*cb).cmd_queue, cb.cast(), &device.cmd_dispatch);
            crate::draw::flush_draws(&mut *cb.cast()); // draws outside a pass end
        }
    }
    crate::sim::cp_finish();
    if crate::sim::lost() { VK_ERROR_DEVICE_LOST } else { VK_SUCCESS }
}

/// # Safety
/// The runtime's queue and submit.
pub unsafe extern "C" fn borgvk_queue_submit(q: *mut vk_queue,
    submit: *mut vk_queue_submit) -> VkResult {
    let (q, s) = unsafe { (&mut *q, &mut *submit) };
    let _s = crate::stats::Span::new(crate::stats::Kind::Driver);
    let dev = q.base.device;
    for w in unsafe { crate::entrypoint::slice(s.waits, s.wait_count) } {
        let r = unsafe { vk_sync_wait(dev, w.sync, w.wait_value, VK_SYNC_WAIT_COMPLETE, u64::MAX) };
        if r != VK_SUCCESS {
            return r;
        }
    }
    let mut result = unsafe { work(q, s) };
    for sig in unsafe { crate::entrypoint::slice(s.signals, s.signal_count) } {
        let r = unsafe { vk_sync_signal(dev, sig.sync, sig.signal_value) };
        if r != VK_SUCCESS && result == VK_SUCCESS {
            result = r;
        }
    }
    result
}

extern "C" {
    static borgvk_device_entrypoints: vk_device_entrypoint_table;
}

/// Replay entries that read or write memory on the host: the work the ring holds runs first.
/// Each becomes command processor work as its stream moves it to the GPU (copy engine, meta
/// kernels, compute without staging).
macro_rules! host_steps {
    ($($name:ident($($a:ident: $t:ty),*);)*) => {
        $(#[allow(non_snake_case)]
        unsafe extern "C" fn $name(cb: VkCommandBuffer, $($a: $t),*) {
            crate::sim::cp_finish();
            unsafe { (borgvk_device_entrypoints.$name.unwrap())(cb, $($a),*) };
        })*

        /// The replay table's host steps.
        pub fn host_steps(t: &mut vk_device_entrypoint_table) {
            $(t.$name = Some($name);)*
        }
    };
}

host_steps! {
    CmdFillBuffer(b: VkBuffer, off: VkDeviceSize, size: VkDeviceSize, v: u32);
    CmdUpdateBuffer(b: VkBuffer, off: VkDeviceSize, size: VkDeviceSize,
        p: *const std::ffi::c_void);
    CmdCopyBuffer(s: VkBuffer, d: VkBuffer, n: u32, r: *const VkBufferCopy);
    CmdCopyBuffer2(i: *const VkCopyBufferInfo2);
    CmdCopyImage(s: VkImage, sl: VkImageLayout, d: VkImage, dl: VkImageLayout, n: u32,
        r: *const VkImageCopy);
    CmdCopyImage2(i: *const VkCopyImageInfo2);
    CmdCopyBufferToImage(s: VkBuffer, d: VkImage, dl: VkImageLayout, n: u32,
        r: *const VkBufferImageCopy);
    CmdCopyBufferToImage2(i: *const VkCopyBufferToImageInfo2);
    CmdCopyImageToBuffer(s: VkImage, sl: VkImageLayout, d: VkBuffer, n: u32,
        r: *const VkBufferImageCopy);
    CmdCopyImageToBuffer2(i: *const VkCopyImageToBufferInfo2);
    CmdBlitImage(s: VkImage, sl: VkImageLayout, d: VkImage, dl: VkImageLayout, n: u32,
        r: *const VkImageBlit, f: VkFilter);
    CmdBlitImage2(i: *const VkBlitImageInfo2);
    CmdResolveImage(s: VkImage, sl: VkImageLayout, d: VkImage, dl: VkImageLayout, n: u32,
        r: *const VkImageResolve);
    CmdResolveImage2(i: *const VkResolveImageInfo2);
    CmdClearColorImage(i: VkImage, l: VkImageLayout, v: *const VkClearColorValue, n: u32,
        r: *const VkImageSubresourceRange);
    CmdClearDepthStencilImage(i: VkImage, l: VkImageLayout, v: *const VkClearDepthStencilValue,
        n: u32, r: *const VkImageSubresourceRange);
    CmdDispatch(x: u32, y: u32, z: u32);
    CmdDispatchIndirect(b: VkBuffer, off: VkDeviceSize);
}
