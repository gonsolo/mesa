// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! The driver's own kernels, as Mesa's vk_meta: shaders built with the NIR builder
//! (borgvk_meta.c), compiled by borgc once per variant and drawn as rectangles in a pass of
//! their own on one level and layer of an image in device memory.

use crate::arena::Arena;
use crate::ffi::*;
use crate::image::Image;
use crate::list::{Batch, Cmd, Code};
use crate::wire::Draw;
use std::sync::{Arc, Mutex};

/// A kernel's fragment shader.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Texture 0 at the scaled and offset position, written as `out` (a nir_alu_type); integers
    /// clamped to [lo, hi] per channel; packed as B10G11R11 with `pack`.
    Blit {
        is3d: bool,
        out: u32,
        lo: [i32; 4],
        hi: [i32; 4],
        pack: bool,
    },
    /// The pushed words into a raw attachment.
    Fill,
    /// The texel of an ETC2 or EAC level (a VkFormat) at the fragment.
    Etc2(u32),
    /// A D24 texel between X8_D24 words and its depth plane's FP32, towards the plane if set.
    D24(bool),
    /// An indirect draw's parameters from its command.
    Indirect,
    /// A query's result as vkCmdCopyQueryPoolResults writes it.
    Query,
}

/// A kernel's vertex and fragment shader, compiled with the fragment options `opt`.
pub struct Kernel {
    pub spills: bool,    // to the scratch slot of a region at the pass heap's start
    pub code: [Code; 2], // in device memory
}

type Cache = Vec<((Kind, u32), Option<Arc<Kernel>>)>;
static CACHE: Mutex<Cache> = Mutex::new(Vec::new());
/// The kernels' code, in the device heap, which lives as long as the process.
static CODE: Mutex<crate::arena::Pool> = Mutex::new(crate::arena::Pool::new());

/// The stages into device memory.
fn upload(vs: &[u8], fs: &[u8]) -> Option<[Code; 2]> {
    let mut blobs: [crate::types::ShaderBlob; BORGVK_SHADER_STAGE_COUNT as usize] =
        Default::default();
    for (b, s) in blobs.iter_mut().zip([vs, fs]) {
        b.data[..s.len()].copy_from_slice(s);
        b.len = s.len() as u32;
    }
    // On a DRM device its buffer objects; else the device heap.
    let fd = if crate::host::cp_on() {
        crate::host::ring_fd()
    } else {
        -1
    };
    let mut pool = CODE.lock().unwrap_or_else(|e| e.into_inner());
    crate::list::upload_code(&mut pool, fd, &blobs)
        .map(|(c, _)| c)
        .filter(|c| c[0].addr != 0 && c[1].addr != 0)
}

/// The kernel of `kind` for an attachment taking the fragment options `opt`.
pub fn kernel(kind: Kind, opt: u32) -> Option<Arc<Kernel>> {
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, k)) = cache.iter().find(|(key, _)| *key == (kind, opt)) {
        return k.clone();
    }
    let k = build(kind, opt).map(Arc::new);
    cache.push(((kind, opt), k.clone()));
    k
}

#[cfg(borgc)]
fn build(kind: Kind, opt: u32) -> Option<Kernel> {
    use borgc_rs::{BorgcInfo, borgc_compile_nir};
    const MAX: u32 = BORGVK_SHADER_BLOB_MAX;
    // Branches stay branches where flattening them would spill.
    let compile = |nir: *mut nir_shader, opt: u32, no_flatten: bool, pack: bool| {
        let mut out = vec![0u8; MAX as usize];
        let (mut len, mut info) = (
            0,
            BorgcInfo {
                spill_slots: 0,
                push_window: 0,
                sample_mask: 0,
            },
        );
        unsafe {
            let o = borg_lower_opts {
                no_flatten,
                pack_r11g11b10: pack as u8,
                ..crate::device::NO_LOWER_OPTS
            };
            borg_lower_nir_for_borgc_hoist(nir, std::ptr::null(), std::ptr::null_mut(), &o);
            let cdata = (*nir).constant_data_size;
            borgc_compile_nir(
                nir,
                out.as_mut_ptr(),
                MAX,
                &mut len,
                opt,
                std::ptr::null(),
                &mut info,
            );
            ralloc_free(nir.cast());
            if cdata != 0 {
                return None;
            }
        }
        out.truncate(len as usize);
        (len > 0 && len <= MAX && info.push_window == 0).then_some((out, info.spill_slots > 0))
    };
    let fs = unsafe {
        match kind {
            Kind::Blit {
                is3d, out, lo, hi, ..
            } => borgvk_meta_blit_fs(is3d, out, lo.as_ptr(), hi.as_ptr()),
            Kind::Fill => borgvk_meta_fill_fs(),
            Kind::Etc2(f) => borgvk_meta_etc2_fs(f),
            Kind::D24(to_plane) => borgvk_meta_d24_fs(to_plane),
            Kind::Indirect => borgvk_meta_indirect_fs(),
            Kind::Query => borgvk_meta_query_fs(),
        }
    };
    let no_flatten = matches!(kind, Kind::Etc2(_));
    let pack = matches!(kind, Kind::Blit { pack: true, .. });
    let ((vs, _), (fs, spills)) = (
        compile(unsafe { borgvk_meta_rect_vs() }, 0, false, false)?,
        compile(fs, opt, no_flatten, pack)?,
    );
    let code = upload(&vs, &fs)?;
    Some(Kernel { spills, code })
}

#[cfg(not(borgc))]
fn build(_kind: Kind, _opt: u32) -> Option<Kernel> {
    None
}

/// A rectangle [x0, y0, x1, y1) and the words its draw pushes.
pub type Rect = ([u32; 4], Vec<u32>);

/// Draws the rectangles with `k` into `target`, a single-level, single-layer image tiled in
/// device memory rendered with the flush format `flush`; `tex` the texture and sampler
/// descriptor of slot 0. The tiles the rectangles touch load first. Whether it ran.
pub fn run(
    target: &Image,
    flush: u8,
    k: &Kernel,
    tex: Option<([u32; 16], [u32; 4])>,
    rects: &[Rect],
) -> bool {
    let (w, h) = (target.vk.extent.width, target.vk.extent.height);
    let (wp, hp) = ((w + 3) & !3, (h + 3) & !3);
    let Some((at, pitch)) = crate::host::placement(Some(target), &[], None, None, [w, h])
        .filter(|_| crate::hw::serves_extent(w, h, false))
    else {
        return false;
    };
    let ms = target.vk.samples == 4;
    let mut b = Batch::new();
    b.pending = vec![
        Cmd::Pass(flush, (ms as u8) << 4),
        Cmd::Att(1, [5, 5, 5]),
        Cmd::Place(at, pitch),
        Cmd::State([0, 0, 0, 7, 0]),
        Cmd::Blend(0xF << 27, 0),
        Cmd::Shader(0, k.code[0]),
        Cmd::Shader(1, k.code[1]),
    ];
    if let Some((d, s)) = tex {
        b.pending
            .extend([Cmd::TexSlot(0, 0, 0), Cmd::TexDesc(d, s)]);
    }
    for &([x0, y0, x1, y1], ref push) in rects {
        if x0 >= x1.min(w) || y0 >= y1.min(h) {
            continue;
        }
        let r = [x0, y0, x1.min(w), y1.min(h)];
        b.pending.push(Cmd::Viewport(
            [
                x0 as f32,
                y0 as f32,
                (r[2] - x0) as f32,
                (r[3] - y0) as f32,
                0.0,
                1.0,
            ],
            r,
        ));
        if !push.is_empty() {
            b.pending.push(Cmd::Push(0, push.clone()));
        }
        // Six vertices; the tiles keep what is outside the rectangle; pushed words at the
        // fragment stage's load base.
        b.pending.push(Cmd::Draw(Draw {
            topology: 0,
            index_type: 0,
            restart: 9 << 1 | 2 << 5,
            words: [6, 1, 0, 0, 0, 0, k.spills as u32, 0],
            ..Default::default()
        }));
    }
    render(b, (wp, hp), Some(target), [w, h])
}

/// The batch as a pass of its own, in the ring with the passes around it.
fn render(mut b: Box<Batch>, size: (u32, u32), target: Option<&Image>, area: [u32; 2]) -> bool {
    crate::host::ring_arena(|a| {
        b.build(Some(size), std::ptr::null(), a);
        let (Some(prog), _) = b.end(a) else {
            return false;
        };
        let Some(cp) = prog
            .ok
            .then(|| crate::draw::stream(a, &prog, &[]))
            .flatten()
        else {
            return false;
        };
        if crate::host::recording() {
            // In place and without memory words the pass is only its stream.
            let mut w = crate::cp::Words::default();
            w.call(cp.0, cp.1);
            return (!prog.write_mem(None) || crate::host::host()) && crate::host::cp_push(&w.0);
        }
        crate::host::render(&prog, Some(cp), target, &[], None, None, area, &[], true);
        !crate::host::lost()
    })
}

/// The pass of the rectangles drawn with `k` in a `w` x `h` pass without attachments: its
/// fragments load and store memory themselves.
fn free_batch(k: &Kernel, [w, h]: [u32; 2], rects: &[Rect]) -> Option<Box<Batch>> {
    if !crate::hw::serves_extent(w, h, false) {
        return None;
    }
    let mut b = Batch::new();
    b.pending = vec![
        Cmd::Pass(0, 8),
        Cmd::State([0, 0, 0, 7, 0]),
        Cmd::Shader(0, k.code[0]),
        Cmd::Shader(1, k.code[1]),
    ];
    for &([x0, y0, x1, y1], ref push) in rects {
        let r = [x0, y0, x1.min(w), y1.min(h)];
        if r[0] >= r[2] || r[1] >= r[3] {
            continue;
        }
        b.pending.push(Cmd::Viewport(
            [
                x0 as f32,
                y0 as f32,
                (r[2] - x0) as f32,
                (r[3] - y0) as f32,
                0.0,
                1.0,
            ],
            r,
        ));
        b.pending.push(Cmd::Push(0, push.clone()));
        b.pending.push(Cmd::Draw(Draw {
            topology: 0,
            index_type: 0,
            restart: 2 << 5,
            words: [6, 1, 0, 0, 0, 0, k.spills as u32, 0],
            ..Default::default()
        }));
    }
    Some(b)
}

/// Draws the rectangles with `k` in a `w` x `h` pass without attachments. Whether it ran.
pub fn run_free(k: &Kernel, [w, h]: [u32; 2], rects: &[Rect]) -> bool {
    let size = ((w + 3) & !3, (h + 3) & !3);
    free_batch(k, [w, h], rects).is_some_and(|b| render(b, size, None, [w, h]))
}

/// The command processor words of a pass of `kind`'s kernel without attachments, in `a`: a
/// fragment each for `pushes`, its pushed words.
pub fn free_stream(a: &mut Arena, kind: Kind, pushes: &[Vec<u32>]) -> Option<Vec<u32>> {
    const ROW: u32 = 64;
    let k = kernel(kind, 0)?;
    let n = pushes.len() as u32;
    let (w, h) = (n.min(ROW), n.div_ceil(ROW));
    let rects: Vec<Rect> = pushes
        .iter()
        .zip(0..)
        .map(|(p, i)| {
            let (x, y) = (i % ROW, i / ROW);
            ([x, y, x + 1, y + 1], p.clone())
        })
        .collect();
    let mut b = free_batch(&k, [w, h], &rects)?;
    b.build(Some(((w + 3) & !3, (h + 3) & !3)), std::ptr::null(), a);
    let (Some(prog), _) = b.end(a) else {
        return None;
    };
    (prog.ok && !prog.write_mem(None)).then(|| prog.stream())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(borgc)]
    #[test]
    fn kernels_compile() {
        for kind in [
            Kind::Fill,
            Kind::D24(true),
            Kind::D24(false),
            Kind::Etc2(VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK),
            Kind::Etc2(VK_FORMAT_EAC_R11G11_SNORM_BLOCK),
            Kind::Blit {
                is3d: false,
                out: nir_type_float32 as u32,
                lo: [0; 4],
                hi: [0; 4],
                pack: false,
            },
            Kind::Blit {
                is3d: true,
                out: nir_type_uint32 as u32,
                lo: [0; 4],
                hi: [255; 4],
                pack: false,
            },
            Kind::Blit {
                is3d: false,
                out: nir_type_float32 as u32,
                lo: [0; 4],
                hi: [0; 4],
                pack: true,
            },
            Kind::Indirect,
            Kind::Query,
        ] {
            let k = kernel(kind, 0).unwrap();
            assert!(k.code.iter().all(|c| c.n > 0));
        }
    }
}
