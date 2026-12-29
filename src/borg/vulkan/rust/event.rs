// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! VkEvent: a word in device memory the host and the command processor set and reset; a wait in
//! a command buffer holds the ring until it is set.

use crate::device::Device;
use crate::entrypoint::{Handle, entrypoint, handle, vk_error};
use crate::ffi::*;
use crate::object::{Zeroed, allocate};

#[repr(C)]
pub struct Event {
    base: vk_object_base,
    fd: i32,
    gem: u32,
    gpu: u32,
    map: *mut u32,
}

handle!(VkEvent, Event, VK_OBJECT_TYPE_EVENT);

impl Event {
    /// The host sets the word: on the board at once, so a ring waiting for it goes on.
    fn store(&self, set: bool) {
        unsafe { self.map.write_volatile(set as u32) };
        if let Some(h) = crate::heap::get().filter(|_| self.gpu != 0) {
            h.wrote(self.map.cast(), 4);
            if crate::hw::enabled() {
                crate::dev::with(|d| d.mem_write(self.gpu, &(set as u32).to_le_bytes()));
            }
        }
    }

    fn get(&self) -> bool {
        if let Some(h) = crate::heap::get().filter(|_| self.gpu != 0) {
            h.access(self.gpu, 4);
        }
        unsafe { self.map.read_volatile() != 0 }
    }

    /// A command: the ring writes the word, else the host does now.
    fn command(&self, set: bool) {
        let mut w = crate::cp::Words::default();
        w.write(self.gpu, set as u32);
        if (self.gpu == 0 || !crate::host::cp_push(&w.0)) && crate::host::host() {
            self.store(set);
        }
    }
}

unsafe impl Zeroed for Event {}

entrypoint! {
    fn borgvk_CreateEvent(device: &Device, _info: *const VkEventCreateInfo,
        alloc: *const VkAllocationCallbacks, out: &mut VkEvent) -> Result<(), VkError> {
        let e = unsafe { allocate::<Event>(|n| vk_object_zalloc(device.vk_ptr(),
            alloc, n, VK_OBJECT_TYPE_EVENT)) };
        let e = e.ok_or_else(|| vk_error!(device, VK_ERROR_OUT_OF_HOST_MEMORY))?;
        let (map, gem, gpu) = match crate::memory::back(device.drm_fd, 4, false) {
            Ok(m) => m,
            Err(r) => {
                unsafe { vk_object_free(device.vk_ptr(), alloc, std::ptr::from_mut(e).cast()) };
                return Err(vk_error!(device, r));
            }
        };
        (e.fd, e.gem, e.gpu, e.map) = (device.drm_fd, gem, gpu, map.cast());
        e.store(false);
        *out = VkEvent::from_object(e);
        Ok(())
    }
}

entrypoint! {
    fn borgvk_DestroyEvent(device: &Device, event: Option<&mut Event>,
        alloc: *const VkAllocationCallbacks) {
        if let Some(e) = event {
            crate::memory::unback(e.fd, e.map.cast(), 4, e.gem, e.gpu);
            unsafe { vk_object_free(device.vk_ptr(), alloc, std::ptr::from_mut(e).cast()) };
        }
    }
}

entrypoint! {
    fn borgvk_GetEventStatus(_device: VkDevice, event: &Event) -> VkResult {
        if event.get() { VK_EVENT_SET } else { VK_EVENT_RESET }
    }
}

entrypoint! {
    fn borgvk_SetEvent(_device: VkDevice, event: &Event) -> Result<(), VkError> {
        event.store(true);
        Ok(())
    }
}

entrypoint! {
    fn borgvk_ResetEvent(_device: VkDevice, event: &Event) -> Result<(), VkError> {
        event.store(false);
        Ok(())
    }
}

entrypoint! {
    fn borgvk_CmdSetEvent(_cmd: VkCommandBuffer, event: Option<&Event>,
        _stages: VkPipelineStageFlags) {
        if let Some(e) = event {
            e.command(true);
        }
    }
}

entrypoint! {
    fn borgvk_CmdResetEvent(_cmd: VkCommandBuffer, event: Option<&Event>,
        _stages: VkPipelineStageFlags) {
        if let Some(e) = event {
            e.command(false);
        }
    }
}

entrypoint! {
    fn borgvk_CmdSetEvent2(_cmd: VkCommandBuffer, event: Option<&Event>,
        _dep: *const VkDependencyInfo) {
        if let Some(e) = event {
            e.command(true);
        }
    }
}

entrypoint! {
    fn borgvk_CmdResetEvent2(_cmd: VkCommandBuffer, event: Option<&Event>,
        _stages: VkPipelineStageFlags2) {
        if let Some(e) = event {
            e.command(false);
        }
    }
}

/// The ring waits until each event is set.
fn wait(events: &[VkEvent]) {
    let mut w = crate::cp::Words::default();
    for e in events.iter().filter_map(|&e| unsafe { e.ptr().as_ref() }) {
        if e.gpu != 0 {
            w.wait_eq(e.gpu, 1);
        }
    }
    if !w.0.is_empty() {
        crate::host::cp_push(&w.0);
    }
}

entrypoint! {
    unsafe fn borgvk_CmdWaitEvents(_cmd: VkCommandBuffer, n: u32, events: *const VkEvent,
        _src: VkPipelineStageFlags, _dst: VkPipelineStageFlags, _nm: u32,
        _m: *const VkMemoryBarrier, _nb: u32, _b: *const VkBufferMemoryBarrier, _ni: u32,
        _i: *const VkImageMemoryBarrier) {
        wait(crate::entrypoint::slice(events, n));
    }
}

entrypoint! {
    unsafe fn borgvk_CmdWaitEvents2(_cmd: VkCommandBuffer, n: u32, events: *const VkEvent,
        _deps: *const VkDependencyInfo) {
        wait(crate::entrypoint::slice(events, n));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_and_commands_set_and_reset() {
        let mut word = 0u32;
        let mut e = Event {
            base: Default::default(),
            fd: -1,
            gem: 0,
            gpu: 0,
            map: &mut word,
        };
        e.base.type_ = VK_OBJECT_TYPE_EVENT;
        let h = VkEvent::from_object(&mut e);
        let dev = std::ptr::null_mut();
        unsafe {
            assert_eq!(borgvk_GetEventStatus(dev, h), VK_EVENT_RESET);
            assert_eq!(borgvk_SetEvent(dev, h), VK_SUCCESS);
            assert_eq!(borgvk_GetEventStatus(dev, h), VK_EVENT_SET);
            borgvk_CmdResetEvent2(std::ptr::null_mut(), h, 0);
            assert_eq!(borgvk_GetEventStatus(dev, h), VK_EVENT_RESET);
            borgvk_CmdSetEvent(
                std::ptr::null_mut(),
                VkEvent::from_object(std::ptr::null_mut()),
                0,
            );
        }
    }
}
