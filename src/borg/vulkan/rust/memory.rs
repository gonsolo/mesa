// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! Device memory, buffers and buffer views. Memory comes from the simulator's device heap, a GEM
//! buffer of the DRM device mapped into the process, or malloc; either way host-coherent.

use crate::device::Device;
use crate::drm::{GEM_CREATE, GEM_MMAP, gem_close, ioctl};
use crate::entrypoint::{Handle, chain, entrypoint, handle, pointee, vk_error};
use crate::ffi::*;
use crate::object::{Owned, Zeroed, allocate};
use crate::util::mmap;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr::null_mut;

handle!(VkDeviceMemory, DeviceMemory, VK_OBJECT_TYPE_DEVICE_MEMORY);
handle!(VkBuffer, Buffer, VK_OBJECT_TYPE_BUFFER);
handle!(VkBufferView, BufferView, VK_OBJECT_TYPE_BUFFER_VIEW);

#[repr(C)]
pub struct DeviceMemory {
    pub vk: vk_device_memory,
    pub map: *mut c_void, // mmap(drm_fd, gem_offset) or malloc'd
    pub size: usize,      // allocation size for munmap
    pub gem_handle: u32,  // 0 = malloc path (no DRM)
    pub gpu: u32,         // the GPU address in the device heap, 0 off it
}

#[repr(C)]
pub struct Buffer {
    pub vk: vk_buffer,
    pub mem: *mut DeviceMemory,
    pub offset: VkDeviceSize,
}

#[repr(C)]
pub struct BufferView {
    pub vk: vk_buffer_view,
}

// Numbers, raw pointers and runtime objects the runtime zero-allocates.
unsafe impl Zeroed for DeviceMemory {}
unsafe impl Zeroed for Buffer {}
unsafe impl Zeroed for BufferView {}

thread_local! {
    static TOUCHED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a `Host` read or wrote memory since the last call: a pass that does so while
/// recording builds at submit.
pub fn touched() -> bool {
    TOUCHED.replace(false)
}

fn touch() {
    TOUCHED.set(true);
}

/// The host-visible bytes of a resource: its mapping from the binding offset on. Accesses are
/// checked against the mapping, so a copy between two of them, even of the same memory, is safe.
#[derive(Clone, Copy)]
pub struct Host<'a> {
    base: *mut u8,
    len: usize,
    mem: PhantomData<&'a DeviceMemory>,
}

impl<'a> Host<'a> {
    /// The mapping of `mem` from `offset`; what Borg wrote in the `size` bytes there (the rest of
    /// the memory if 0) comes from the board first.
    pub(crate) fn of(
        mem: Option<&'a DeviceMemory>,
        offset: VkDeviceSize,
        size: VkDeviceSize,
    ) -> Option<Self> {
        let m = mem.filter(|m| !m.map.is_null())?;
        let off = offset as usize;
        if m.gpu != 0 {
            let n = if size == 0 {
                m.size.saturating_sub(off)
            } else {
                size as usize
            };
            crate::heap::get().inspect(|h| h.access(m.gpu + off as u32, n));
        }
        Some(Host {
            base: m.map.cast::<u8>().wrapping_add(off),
            len: m.size.saturating_sub(off),
            mem: PhantomData,
        })
    }

    /// Bytes the caller owns, as a mapping.
    pub fn of_bytes(b: &'a mut [u8]) -> Self {
        Host {
            base: b.as_mut_ptr(),
            len: b.len(),
            mem: PhantomData,
        }
    }

    /// The address of `n` bytes at `off`, for a call that reads or writes them.
    pub fn ptr(&self, off: usize, n: usize) -> Option<*mut u8> {
        (off.checked_add(n)? <= self.len).then(|| self.base.wrapping_add(off))
    }

    /// `ptr`, for a caller that reads or writes all `n` bytes itself.
    pub fn span(&self, off: usize, n: usize) -> Option<*mut u8> {
        let p = self.ptr(off, n)?;
        touch();
        Some(p)
    }

    pub fn read(&self, off: usize, dst: &mut [u8]) -> bool {
        let Some(p) = self.ptr(off, dst.len()) else {
            return false;
        };
        touch();
        unsafe { std::ptr::copy(p, dst.as_mut_ptr(), dst.len()) };
        true
    }

    pub fn write(&self, off: usize, src: &[u8]) -> bool {
        let Some(p) = self.ptr(off, src.len()) else {
            return false;
        };
        touch();
        unsafe { std::ptr::copy(src.as_ptr(), p, src.len()) };
        true
    }

    /// Writes `pattern` `count` times from `off` on.
    pub fn fill(&self, off: usize, pattern: &[u8], count: usize) -> bool {
        let Some(p) = self.ptr(off, pattern.len().saturating_mul(count)) else {
            return false;
        };
        touch();
        for i in 0..count {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    pattern.as_ptr(),
                    p.add(i * pattern.len()),
                    pattern.len(),
                )
            };
        }
        true
    }

    /// Runs `f` on the `n` bytes at `off`, which nothing writes meanwhile.
    pub fn with_bytes<R>(&self, off: usize, n: usize, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
        let p = self.ptr(off, n)?;
        touch();
        Some(f(unsafe { std::slice::from_raw_parts(p, n) }))
    }

    /// Copies `n` bytes at `from` to `to` at `at`; the ranges may overlap.
    pub fn copy(&self, from: usize, to: &Host<'_>, at: usize, n: usize) -> bool {
        let (Some(s), Some(d)) = (self.ptr(from, n), to.ptr(at, n)) else {
            return false;
        };
        touch();
        unsafe { std::ptr::copy(s, d, n) };
        true
    }
}

impl Buffer {
    // The memory a bind gave it, which Vulkan keeps alive while the buffer is used.
    pub fn memory(&self) -> Option<&DeviceMemory> {
        unsafe { self.mem.as_ref() }
    }

    pub fn host(&self) -> Option<Host<'_>> {
        Host::of(self.memory(), self.offset, self.vk.size)
    }
}

/// The buffer a texel buffer view was created on, which outlives the view.
pub trait ViewBuffer {
    fn buffer(&self) -> Option<&Buffer>;
}

impl ViewBuffer for vk_buffer_view {
    fn buffer(&self) -> Option<&Buffer> {
        unsafe { self.buffer.cast::<Buffer>().as_ref() }
    }
}

/// The host reads `m` from now on (heap::Heap::touch).
pub fn host_reads(m: &DeviceMemory) {
    if m.gpu != 0 {
        crate::heap::get().inspect(|h| h.touch(m.gpu, m.size));
    }
}

impl Default for DeviceMemory {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

/// Backing for `size` bytes, its GEM handle (0 for malloc'd memory) and GPU address (0 for none); a
/// GEM object for a dma-buf export. `fd`: the DRM device, or -1.
pub(crate) fn back(
    fd: i32,
    size: usize,
    export: bool,
) -> Result<(*mut c_void, u32, u32), VkResult> {
    if let Some(h) = crate::heap::get().filter(|_| !export) {
        let (map, gpu) = h.alloc(size).ok_or(VK_ERROR_OUT_OF_DEVICE_MEMORY)?;
        return Ok((map.cast(), 0, gpu));
    }
    if fd < 0 {
        let map = unsafe { malloc(size as _) };
        return if map.is_null() {
            Err(VK_ERROR_OUT_OF_HOST_MEMORY)
        } else {
            Ok((map, 0, 0))
        };
    }
    let mut create = drm_borg_gem_create {
        size: size as u64,
        ..Default::default()
    };
    if !ioctl(fd, GEM_CREATE, &mut create) {
        return Err(VK_ERROR_OUT_OF_DEVICE_MEMORY);
    }
    let mut m = drm_borg_gem_mmap {
        handle: create.handle,
        ..Default::default()
    };
    if !ioctl(fd, GEM_MMAP, &mut m) {
        gem_close(fd, create.handle);
        return Err(VK_ERROR_OUT_OF_DEVICE_MEMORY);
    }
    let map = unsafe {
        mmap(
            null_mut(),
            size,
            (PROT_READ | PROT_WRITE) as i32,
            MAP_SHARED as i32,
            fd,
            m.offset as i64,
        )
    };
    if map as isize == -1 {
        gem_close(fd, create.handle);
        return Err(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
    Ok((map, create.handle, create.gpu))
}

/// Gives back what `back` returned.
pub(crate) fn unback(fd: i32, map: *mut c_void, size: usize, gem: u32, gpu: u32) {
    unsafe {
        if let Some(h) = crate::heap::get().filter(|_| gpu != 0 && gem == 0) {
            h.free(gpu, size);
        } else if gem != 0 {
            munmap(map, size as _);
            gem_close(fd, gem);
        } else {
            free(map);
        }
    }
}

pointee!(
    VkMemoryAllocateInfo,
    VkMemoryGetFdInfoKHR,
    VkMemoryFdPropertiesKHR,
    VkMemoryMapInfo,
    VkBufferCreateInfo,
    VkBufferViewCreateInfo,
    VkDeviceBufferMemoryRequirements,
    VkMemoryRequirements2,
    *mut c_void
);

entrypoint! {
    fn borgvk_AllocateMemory(device: &Device, info: &VkMemoryAllocateInfo,
        alloc: *const VkAllocationCallbacks, out: &mut VkDeviceMemory) -> Result<(), VkError> {
        let mem = unsafe { allocate::<DeviceMemory>(|n| vk_device_memory_create(device.vk_ptr(),
            info, alloc, n)) };
        let mem = mem.ok_or_else(|| vk_error!(device, VK_ERROR_OUT_OF_HOST_MEMORY))?;
        let mut mem = Owned::new(mem,
            |m| unsafe { vk_device_memory_destroy(device.vk_ptr(), alloc, &mut m.vk) });
        let size = (info.allocationSize as usize).max(1);
        let export = unsafe { chain(info.pNext.cast_mut()) }.any(|s| unsafe {
            (*s).sType == VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO
                && (*s.cast::<VkExportMemoryAllocateInfo>()).handleTypes
                    & VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT != 0
        });
        let (map, gem_handle, gpu) =
            back(device.drm_fd, size, export).map_err(|r| vk_error!(device, r))?;
        (mem.map, mem.size, mem.gem_handle, mem.gpu) = (map, size, gem_handle, gpu);
        *out = VkDeviceMemory::from_object(mem.keep());
        Ok(())
    }
}

entrypoint! {
    fn borgvk_FreeMemory(device: &Device, memory: Option<&mut DeviceMemory>,
        alloc: *const VkAllocationCallbacks) {
        let Some(mem) = memory else { return };
        unback(device.drm_fd, mem.map, mem.size, mem.gem_handle, mem.gpu);
        unsafe { vk_device_memory_destroy(device.vk_ptr(), alloc, &mut mem.vk) };
    }
}

entrypoint! {
    fn borgvk_GetMemoryFdKHR(device: &Device, info: &VkMemoryGetFdInfoKHR,
        fd: &mut i32) -> VkResult {
        let mem = unsafe { info.memory.get() }.unwrap();
        const RDWR_CLOEXEC: u32 = 0o2 | 0o2000000; // DRM_RDWR | DRM_CLOEXEC
        if mem.gem_handle == 0
            || unsafe { drmPrimeHandleToFD(device.drm_fd, mem.gem_handle, RDWR_CLOEXEC, fd) } != 0 {
            return VK_ERROR_TOO_MANY_OBJECTS;
        }
        VK_SUCCESS
    }
}

// Memory is only exported, never imported.
entrypoint! {
    fn borgvk_GetMemoryFdPropertiesKHR(_device: VkDevice,
        _handle_type: VkExternalMemoryHandleTypeFlagBits, _fd: i32,
        _props: &mut VkMemoryFdPropertiesKHR) -> VkResult {
        VK_ERROR_INVALID_EXTERNAL_HANDLE
    }
}

// No memory type is lazily allocated, so everything allocated is committed.
entrypoint! {
    fn borgvk_GetDeviceMemoryCommitment(_device: VkDevice, memory: &DeviceMemory,
        out: &mut VkDeviceSize) {
        *out = memory.vk.size;
    }
}

entrypoint! {
    fn borgvk_MapMemory2(_device: VkDevice, info: &VkMemoryMapInfo,
        out: &mut *mut c_void) -> VkResult {
        let mem = unsafe { info.memory.get() }.unwrap();
        host_reads(mem);
        *out = mem.map.wrapping_byte_add(info.offset as usize);
        VK_SUCCESS
    }
}

entrypoint! {
    fn borgvk_UnmapMemory2(_device: VkDevice, _info: *const VkMemoryUnmapInfo) -> VkResult {
        VK_SUCCESS
    }
}

entrypoint! {
    fn borgvk_FlushMappedMemoryRanges(_device: VkDevice, _count: u32,
        _ranges: *const VkMappedMemoryRange) -> VkResult {
        VK_SUCCESS
    }
}

entrypoint! {
    fn borgvk_InvalidateMappedMemoryRanges(_device: VkDevice, count: u32,
        ranges: *const VkMappedMemoryRange) -> VkResult {
        // What Borg wrote there comes from the board.
        for r in unsafe { crate::entrypoint::slice(ranges, count) } {
            let Some(m) = (unsafe { r.memory.get() }).filter(|m| m.gpu != 0) else { continue };
            let n = if r.size == u64::MAX { m.size as u64 - r.offset } else { r.size };
            crate::heap::get().inspect(|h| h.access(m.gpu + r.offset as u32, n as usize));
        }
        VK_SUCCESS
    }
}

entrypoint! {
    fn borgvk_CreateBuffer(device: &Device, info: &VkBufferCreateInfo,
        alloc: *const VkAllocationCallbacks, out: &mut VkBuffer) -> Result<(), VkError> {
        let b = unsafe { allocate::<Buffer>(|n| vk_buffer_create(device.vk_ptr(),
            info, alloc, n)) };
        *out = VkBuffer::from_object(b.ok_or_else(|| vk_error!(device,
            VK_ERROR_OUT_OF_HOST_MEMORY))?);
        Ok(())
    }
}

entrypoint! {
    fn borgvk_DestroyBuffer(device: &Device, buffer: Option<&mut Buffer>,
        alloc: *const VkAllocationCallbacks) {
        if let Some(b) = buffer {
            unsafe { vk_buffer_destroy(device.vk_ptr(), alloc, &mut b.vk) };
        }
    }
}

entrypoint! {
    fn borgvk_CreateBufferView(device: &Device, info: &VkBufferViewCreateInfo,
        alloc: *const VkAllocationCallbacks, out: &mut VkBufferView) -> Result<(), VkError> {
        let v = unsafe { allocate::<BufferView>(|n| vk_buffer_view_create(device.vk_ptr(),
            info, alloc, n)) };
        *out = VkBufferView::from_object(v.ok_or_else(|| vk_error!(device,
            VK_ERROR_OUT_OF_HOST_MEMORY))?);
        Ok(())
    }
}

entrypoint! {
    fn borgvk_DestroyBufferView(device: &Device, view: Option<&mut BufferView>,
        alloc: *const VkAllocationCallbacks) {
        if let Some(v) = view {
            unsafe { vk_buffer_view_destroy(device.vk_ptr(), alloc, &mut v.vk) };
        }
    }
}

/// Requirements in the one memory type, 256-byte aligned, never a dedicated allocation.
pub fn requirements(size: u64, reqs: &mut VkMemoryRequirements2) {
    let r = &mut reqs.memoryRequirements;
    (r.size, r.alignment, r.memoryTypeBits) = (size, 256, 1);
    for s in unsafe { chain(reqs.pNext) } {
        if unsafe { (*s).sType } == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS {
            let d = unsafe { &mut *s.cast::<VkMemoryDedicatedRequirements>() };
            d.prefersDedicatedAllocation = VK_FALSE;
            d.requiresDedicatedAllocation = VK_FALSE;
        }
    }
}

fn buffer_size(size: u64) -> u64 {
    if size > u64::MAX - 255 {
        u64::MAX
    } else {
        size.next_multiple_of(256)
    }
}

// The common GetBufferMemoryRequirements2 delegates here (maintenance4).
entrypoint! {
    fn borgvk_GetDeviceBufferMemoryRequirements(_device: VkDevice,
        info: &VkDeviceBufferMemoryRequirements, reqs: &mut VkMemoryRequirements2) {
        requirements(buffer_size(unsafe { (*info.pCreateInfo).size }), reqs);
    }
}

entrypoint! {
    fn borgvk_BindBufferMemory2(_device: VkDevice, _count: u32,
        infos: &[VkBindBufferMemoryInfo]) -> VkResult {
        for i in infos {
            let b = unsafe { i.buffer.get() }.unwrap();
            (b.mem, b.offset) = (i.memory.ptr(), i.memoryOffset);
        }
        VK_SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffers_round_up_to_256_and_saturate() {
        let mut dedicated = VkMemoryDedicatedRequirements {
            sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
            prefersDedicatedAllocation: VK_TRUE,
            ..Default::default()
        };
        let mut r = VkMemoryRequirements2 {
            pNext: (&mut dedicated as *mut VkMemoryDedicatedRequirements).cast(),
            ..Default::default()
        };
        requirements(buffer_size(257), &mut r);
        assert_eq!(
            (
                r.memoryRequirements.size,
                r.memoryRequirements.alignment,
                r.memoryRequirements.memoryTypeBits
            ),
            (512, 256, 1)
        );
        assert_eq!(dedicated.prefersDedicatedAllocation, VK_FALSE);
        assert_eq!(buffer_size(u64::MAX - 100), u64::MAX);
    }
}
