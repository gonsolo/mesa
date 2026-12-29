// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! Queue submission: the waits, the recorded commands replayed through the device's dispatch
//! table, the signals.

use crate::device::Device;
use crate::ffi::*;

unsafe fn work(q: &mut vk_queue, submit: &mut vk_queue_submit) -> VkResult {
    let device = unsafe { &*q.base.device.cast::<Device>() };
    for &cb in
        unsafe { crate::entrypoint::slice(submit.command_buffers, submit.command_buffer_count) }
    {
        unsafe {
            crate::cmd_buffer::clear_state(&mut *cb.cast());
            vk_cmd_queue_execute(&mut (*cb).cmd_queue, cb.cast(), &device.cmd_dispatch);
            crate::draw::flush_draws(&mut *cb.cast()); // draws outside a pass end
        }
    }
    crate::host::cp_finish();
    if crate::host::lost() {
        VK_ERROR_DEVICE_LOST
    } else {
        VK_SUCCESS
    }
}

/// # Safety
/// The runtime's queue and submit.
pub unsafe extern "C" fn borgvk_queue_submit(
    q: *mut vk_queue,
    submit: *mut vk_queue_submit,
) -> VkResult {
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
