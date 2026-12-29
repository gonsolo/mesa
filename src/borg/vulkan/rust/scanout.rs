// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! The board's HDMI scan-out (MigScanout): on real hardware, the frame WSI copied out for a
//! present goes to one of two front buffers, and the descriptor at BORG_SCANOUT_SPI points at it.

use crate::entrypoint::{Handle, entrypoint};
use crate::ffi::*;
use crate::image::Image;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

struct Frame {
    w: u32,
    h: u32,
    pitch: u32,
    bgra: bool,
    at: u32, // in device memory
}

static LAST: Mutex<Option<Frame>> = Mutex::new(None);
static FRONT: AtomicU32 = AtomicU32::new(0);
/// KMS shows the frames (VK_KHR_display): the board's own scan-out stays off.
pub static KMS: AtomicBool = AtomicBool::new(false);

fn bgra(img: &Image) -> bool {
    matches!(
        img.vk.format,
        VK_FORMAT_B8G8R8A8_UNORM | VK_FORMAT_B8G8R8A8_SRGB
    )
}

/// Whether a copy of `extent` of `img` to a buffer may be what a present shows: all of a BGRA8
/// or RGBA8 image, on the board.
pub fn wants(img: &Image, extent: [u32; 3]) -> bool {
    let rgba = matches!(
        img.vk.format,
        VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_R8G8B8A8_SRGB
    );
    let e = img.vk.extent;
    crate::hw::enabled()
        && (bgra(img) || rgba)
        && extent == [e.width, e.height, 1]
        && !KMS.load(Ordering::Relaxed)
}

/// The image copied to device memory at `at`: what a present shows, if one follows.
pub fn copied(img: &Image, row_length: u32, at: u32) {
    let e = img.vk.extent;
    let pitch = row_length.max(e.width) * 4;
    *LAST.lock().unwrap_or_else(|p| p.into_inner()) = Some(Frame {
        w: e.width,
        h: e.height,
        pitch,
        bgra: bgra(img),
        at,
    });
}

/// The descriptor that shows the presented image where Borg rendered it: a tiled BGRA8 or RGBA8
/// image of one sample in the device heap, at most 640x480.
fn in_place(queue: VkQueue, info: *const VkPresentInfoKHR) -> Result<[u32; 4], &'static str> {
    let info = unsafe { info.as_ref() }.ok_or("no info")?;
    if info.swapchainCount != 1 {
        return Err("swapchains");
    }
    let device = unsafe { (*queue.cast::<vk_queue>()).base.device }.cast();
    let (sc, idx) = unsafe { (*info.pSwapchains, *info.pImageIndices) };
    let mut n = 0u32;
    unsafe { wsi_GetSwapchainImagesKHR(device, sc, &mut n, std::ptr::null_mut()) };
    let mut images = vec![VkImage::default(); n as usize];
    unsafe { wsi_GetSwapchainImagesKHR(device, sc, &mut n, images.as_mut_ptr()) };
    let img: &Image =
        unsafe { images.get(idx as usize).and_then(|i| i.get_ref()) }.ok_or("image")?;
    let bgra = matches!(
        img.vk.format,
        VK_FORMAT_B8G8R8A8_UNORM | VK_FORMAT_B8G8R8A8_SRGB
    );
    let rgba = matches!(
        img.vk.format,
        VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_R8G8B8A8_SRGB
    );
    let (w, h) = (img.vk.extent.width, img.vk.extent.height);
    let gpu = img
        .memory()
        .map(|m| m.gpu)
        .filter(|&g| g != 0)
        .ok_or("memory")?;
    let tiled = crate::texels::tiled_of(img)
        .is_some_and(|(_, p)| matches!(p, crate::texels::Planes::Color));
    match () {
        _ if !(bgra || rgba) => Err("format"),
        _ if !tiled => Err("not tiled"),
        _ if img.vk.samples > 1 => Err("samples"),
        _ if w > 640 || h > 480 => Err("size"),
        _ => Ok([
            gpu + img.offset as u32,
            w.div_ceil(4) * 64,
            w | h << 16,
            if bgra { 1 } else { 2 } | 4,
        ]),
    }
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
    if !crate::hw::enabled() || KMS.load(Ordering::Relaxed) {
        return None;
    }
    let r = in_place(queue, info);
    *crate::stats::PRESENT
        .lock()
        .unwrap_or_else(|p| p.into_inner()) = r.err().unwrap_or("in place");
    r.ok()
}

/// After a present: the image itself when the scan-out can show it in place, else the last copied
/// frame, centred and cut to 640x480, to the next front buffer.
pub fn present(in_place: Option<[u32; 4]>) {
    let last = LAST.lock().unwrap_or_else(|p| p.into_inner()).take();
    if !crate::hw::enabled() || KMS.load(Ordering::Relaxed) {
        return;
    }
    let _s = crate::stats::Span::new(crate::stats::Kind::Present);
    if let Some(desc) = in_place {
        crate::dev::with(|d| {
            d.mem_write(
                BORG_SCANOUT_SPI,
                &desc
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
        });
        return;
    }
    let Some(f) = last else { return };
    let (w, h) = (f.w.min(640), f.h.min(480));
    let (x0, y0) = ((f.w - w) / 2, (f.h - h) / 2);
    let pitch = (w * 4).next_multiple_of(16);
    let k = FRONT.fetch_xor(1, Ordering::Relaxed);
    let base = BORG_SCANOUT_FB + k * BORG_SCANOUT_FB_BYTES;
    // The copy engine moves the frame, after what the ring holds.
    use crate::engine::{Copy, Side};
    let from = f.at as u64 + ((y0 * f.pitch) + x0 * 4) as u64;
    let c = Copy {
        lbs: 2,
        src: Side::linear(from, f.pitch as u64, 0),
        dst: Side::linear(base as u64, pitch as u64, 0),
        extent: [w, h, 1],
        fill: None,
    };
    if !crate::engine::run(&[c], &[]) {
        return;
    }
    crate::host::cp_finish();
    let desc = [base, pitch, w | h << 16, if f.bgra { 1 } else { 2 }];
    crate::dev::with(|d| {
        d.mem_write(
            BORG_SCANOUT_SPI,
            &desc
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    });
}

#[allow(unsafe_code)]
unsafe extern "C" {
    fn wsi_QueuePresentKHR(queue: VkQueue, info: *const std::ffi::c_void) -> VkResult;
    fn wsi_GetSwapchainImagesKHR(
        device: VkDevice,
        sc: VkSwapchainKHR,
        n: *mut u32,
        images: *mut VkImage,
    ) -> VkResult;
}

entrypoint! {
    unsafe fn borgvk_QueuePresentKHR(queue: VkQueue, info: *const std::ffi::c_void) -> VkResult {
        let desc = shown(queue, info.cast());
        IN_PLACE.with(|c| c.set(desc.is_some()));
        let r = wsi_QueuePresentKHR(queue, info);
        IN_PLACE.with(|c| c.set(false));
        present(desc);
        if crate::stats::on() {
            crate::stats::frame();
        }
        r
    }
}
