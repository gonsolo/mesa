// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! The board's HDMI scan-out (MigScanout): on real hardware, the frame WSI copied out for a
//! present goes to one of two front buffers, and the descriptor at BORG_SCANOUT_SPI points at it.

use crate::entrypoint::{entrypoint, Handle};
use crate::ffi::*;
use crate::image::Image;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

struct Frame {
    w: u32,
    h: u32,
    pitch: u32,
    bgra: bool,
    bytes: Vec<u8>,
}

static LAST: Mutex<Option<Frame>> = Mutex::new(None);
static FRONT: AtomicU32 = AtomicU32::new(0);
/// KMS shows the frames (VK_KHR_display): the board's own scan-out stays off.
pub static KMS: AtomicBool = AtomicBool::new(false);

/// A whole BGRA8 or RGBA8 image copied to a buffer: what a present shows, if one follows.
pub fn copied(img: &Image, row_length: u32, extent: [u32; 3],
    bytes: impl FnOnce(usize) -> Option<Vec<u8>>) {
    let bgra = matches!(img.vk.format, VK_FORMAT_B8G8R8A8_UNORM | VK_FORMAT_B8G8R8A8_SRGB);
    let rgba = matches!(img.vk.format, VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_R8G8B8A8_SRGB);
    let e = img.vk.extent;
    if !(bgra || rgba) || extent != [e.width, e.height, 1] || KMS.load(Ordering::Relaxed) {
        return;
    }
    let pitch = row_length.max(e.width) * 4;
    if let Some(bytes) = bytes((pitch * e.height) as usize) {
        *LAST.lock().unwrap_or_else(|p| p.into_inner()) =
            Some(Frame { w: e.width, h: e.height, pitch, bgra, bytes });
    }
}

/// The descriptor that shows the presented image where Borg rendered it: a tiled BGRA8 or RGBA8
/// image of one sample in the device heap, at most 640x480.
fn in_place(queue: VkQueue, info: *const VkPresentInfoKHR) -> Option<[u32; 4]> {
    let info = unsafe { info.as_ref() }?;
    if info.swapchainCount != 1 {
        return None;
    }
    let device = unsafe { (*queue.cast::<vk_queue>()).base.device }.cast();
    let (sc, idx) = unsafe { (*info.pSwapchains, *info.pImageIndices) };
    let mut n = 0u32;
    unsafe { wsi_GetSwapchainImagesKHR(device, sc, &mut n, std::ptr::null_mut()) };
    let mut images = vec![VkImage::default(); n as usize];
    unsafe { wsi_GetSwapchainImagesKHR(device, sc, &mut n, images.as_mut_ptr()) };
    let img: &Image = unsafe { images.get(idx as usize)?.get_ref() }?;
    let bgra = matches!(img.vk.format, VK_FORMAT_B8G8R8A8_UNORM | VK_FORMAT_B8G8R8A8_SRGB);
    let rgba = matches!(img.vk.format, VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_R8G8B8A8_SRGB);
    let (w, h) = (img.vk.extent.width, img.vk.extent.height);
    let gpu = img.memory().map(|m| m.gpu).filter(|&g| g != 0)?;
    let tiled = crate::texels::Texels::of(img)?.tiled()
        .is_some_and(|(_, p)| matches!(p, crate::texels::Planes::Color));
    ((bgra || rgba) && tiled && img.vk.samples <= 1 && w <= 640 && h <= 480)
        .then(|| [gpu + img.offset as u32, w.div_ceil(4) * 64, w | h << 16,
            if bgra { 1 } else { 2 } | 4])
}

thread_local! {
    static IN_PLACE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Inside a present the scan-out shows in place: the window system's copy of the image is not
/// needed, and reading the image would fetch it over the link.
pub fn presenting_in_place() -> bool {
    IN_PLACE.with(|c| c.get())
}

fn shown(queue: VkQueue, info: *const VkPresentInfoKHR) -> Option<[u32; 4]> {
    // Under KMS the kernel owns the scan-out.
    (crate::hw::enabled() && !KMS.load(Ordering::Relaxed)).then(|| in_place(queue, info)).flatten()
}

/// After a present: the image itself when the scan-out can show it in place, else the last copied
/// frame, centred and cut to 640x480, to the next front buffer.
pub fn present(in_place: Option<[u32; 4]>) {
    let last = LAST.lock().unwrap_or_else(|p| p.into_inner()).take();
    if !crate::hw::enabled() || KMS.load(Ordering::Relaxed) {
        return;
    }
    if let Some(desc) = in_place {
        crate::dev::with(|d| d.mem_write(BORG_SCANOUT_SPI,
            &desc.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()));
        return;
    }
    let Some(f) = last else { return };
    let (w, h) = (f.w.min(640), f.h.min(480));
    let (x0, y0) = ((f.w - w) / 2, (f.h - h) / 2);
    let pitch = (w * 4).next_multiple_of(16);
    let mut out = vec![0u8; (pitch * h) as usize];
    for y in 0..h {
        let s = ((y0 + y) * f.pitch + x0 * 4) as usize;
        out[(y * pitch) as usize..][..(w * 4) as usize]
            .copy_from_slice(&f.bytes[s..s + (w * 4) as usize]);
    }
    let k = FRONT.fetch_xor(1, Ordering::Relaxed);
    let base = BORG_SCANOUT_FB + k * BORG_SCANOUT_FB_BYTES;
    let desc = [base, pitch, w | h << 16, if f.bgra { 1 } else { 2 }];
    crate::dev::with(|d| {
        d.mem_write(base, &out);
        d.mem_write(BORG_SCANOUT_SPI,
            &desc.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    });
}

#[allow(unsafe_code)]
unsafe extern "C" {
    fn wsi_QueuePresentKHR(queue: VkQueue, info: *const std::ffi::c_void) -> VkResult;
    fn wsi_GetSwapchainImagesKHR(device: VkDevice, sc: VkSwapchainKHR,
        n: *mut u32, images: *mut VkImage) -> VkResult;
}

entrypoint! {
    unsafe fn borgvk_QueuePresentKHR(queue: VkQueue, info: *const std::ffi::c_void) -> VkResult {
        let desc = shown(queue, info.cast());
        IN_PLACE.with(|c| c.set(desc.is_some()));
        let r = wsi_QueuePresentKHR(queue, info);
        IN_PLACE.with(|c| c.set(false));
        present(desc);
        if crate::hw::env_set("BORGVK_FRAMETIME") {
            frame_time();
        }
        r
    }
}

/// BORGVK_FRAMETIME: per present, the wall time since the last one and how much of it the driver
/// waited for Borg's windows (trigger to end, register writes queued before them included).
fn frame_time() {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let now = std::time::Instant::now();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (wait, n) = (crate::list::WAIT_US.swap(0, Relaxed), crate::list::WINDOWS.swap(0, Relaxed));
    if let Some(t) = last.replace(now) {
        eprintln!("[frame] {} ms, waiting on Borg {} ms in {n} windows",
            (now - t).as_millis(), wait / 1000);
        let parts: Vec<String> = crate::sim::PHASES.iter().zip(crate::sim::PHASE_NAMES)
            .map(|(p, name)| {
            let [us, up, down] = [0, 1, 2].map(|i| p[i].swap(0, Relaxed));
            format!("{name} {} ms {} KB up {} KB down", us / 1000, up / 1024, down / 1024)
        }).collect();
        eprintln!("[frame]   {}", parts.join(", "));
    } else {
        crate::sim::PHASES.iter().flatten().for_each(|c| { c.swap(0, Relaxed); });
    }
}
