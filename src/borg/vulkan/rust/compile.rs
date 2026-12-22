// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! Pipeline stages through SPIR-V to NIR, Borg's NIR passes and borgc.

use crate::compiler::set_base;
use crate::device::{Device, Scratch};
use crate::ffi::*;
use crate::nir_info::*;
use crate::nir_passes::{compact_windows, lower_lines, lower_tex_slots, remap_array_bindings};
use crate::pipeline::Pipeline;
use crate::shader_cache;
use crate::util::{MESA_LOG_INFO, MESA_LOG_WARN, log};
use borgc_rs::{BorgcInfo, borgc_compile_compute, borgc_compile_nir};
use std::ptr::{null, null_mut};

const VERT: usize = BORGVK_STAGE_VERT as usize;
const FRAG: usize = BORGVK_STAGE_FRAG as usize;
const BLOB_MAX: u32 = BORGVK_SHADER_BLOB_MAX;

fn to_nir(dev: &Device, si: &VkPipelineShaderStageCreateInfo) -> Result<*mut nir_shader, VkResult> {
    let mut nir = null_mut();
    let r = unsafe {
        vk_pipeline_shader_stage_to_nir(
            dev.vk_ptr(),
            0,
            si,
            &borg_spirv_options,
            &borg_nir_options,
            null_mut(),
            &mut nir,
        )
    };
    if r != VK_SUCCESS || nir.is_null() {
        Err(r)
    } else {
        Ok(nir)
    }
}

fn empty_info() -> BorgcInfo {
    BorgcInfo {
        spill_slots: 0,
        push_window: 0,
        sample_mask: 0,
    }
}

/// A pipeline without a fragment stage (depth only): a shader that writes nothing.
pub fn compile_empty_frag(sc: &mut Scratch, opt: u32) {
    let b = &mut sc.shader_blob[FRAG];
    let nb = unsafe {
        nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT,
            &borg_nir_options,
            c"borgvk_empty_fs".as_ptr(),
        )
    };
    let mut len = 0;
    unsafe {
        borg_lower_nir_for_borgc(nb.shader);
        borgc_compile_nir(
            nb.shader,
            b.data.as_mut_ptr(),
            BLOB_MAX,
            &mut len,
            opt,
            null(),
            null_mut(),
        );
    }
    b.len = if len <= BLOB_MAX { len } else { 0 };
    sc.frag_reads_pntc = false;
    sc.frag_tex_binding = -1;
    sc.stage_ubo[1] = 0;
    sc.stage_ubo_window[1] = 0;
    sc.stage_push = [false; 2];
    sc.stage_pwin[1] = false;
    sc.stage_spill[1] = false;
    sc.frag_sample_mask = false;
    unsafe { ralloc_free(nb.shader.cast()) };
}

/// The blob from the shader cache, which does not know the blend state.
fn from_cache(
    sc: &mut Scratch,
    si: &VkPipelineShaderStageCreateInfo,
    vfetch: u32,
    slot: usize,
) -> bool {
    let Some(pntc) = shader_cache::get(si, vfetch, &mut sc.shader_blob[slot]).filter(|_| !sc.pull)
    else {
        return false;
    };
    let fs = slot == FRAG;
    if fs {
        sc.frag_reads_pntc = pntc;
        sc.frag_reads_sample_id = false;
        sc.frag_tex_binding = -1;
    } else {
        sc.vert_tex_binding = -1;
    }
    sc.stage_ubo[fs as usize] = 0;
    sc.stage_ubo_window[fs as usize] = 0;
    sc.stage_push[fs as usize] = false;
    sc.stage_pwin[fs as usize] = false;
    sc.stage_spill[fs as usize] = false;
    if fs {
        sc.frag_sample_mask = false;
    }
    log(
        MESA_LOG_INFO,
        format!(
            "borgvk: shader blob from the cache ({} bytes)",
            sc.shader_blob[slot].len
        ),
    );
    true
}

pub fn compile_stage(
    dev: &Device,
    sc: &mut Scratch,
    vfetch: u32,
    si: &VkPipelineShaderStageCreateInfo,
) {
    let (vs, fs) = (
        si.stage == VK_SHADER_STAGE_VERTEX_BIT,
        si.stage == VK_SHADER_STAGE_FRAGMENT_BIT,
    );
    let slot = if vs {
        Some(VERT)
    } else if fs {
        Some(FRAG)
    } else {
        None
    };
    let blend = if fs { sc.blend_lower } else { null() };
    // A per-sample or discarding variant is not the SPIR-V's blob: no cache.
    if let Some(slot) =
        slot.filter(|_| blend.is_null() && !(fs && (sc.frag_sample >= 0 || sc.frag_a2c_discard)))
    {
        if from_cache(sc, si, vfetch, slot) {
            return;
        }
    }
    let nir = match to_nir(dev, si) {
        Ok(nir) => nir,
        Err(r) => {
            log(
                MESA_LOG_WARN,
                format!("borgvk: SPIR-V→NIR failed for stage 0x{:x} ({r})", si.stage),
            );
            return;
        }
    };
    if vs {
        link_flat(nir, sc.frag_flat);
    } else if fs {
        sc.frag_flat = flat_inputs(unsafe { &*nir });
        sc.frag_reads_sample_id = unsafe { borg_lower_sample_id(nir, -1) };
        if sc.frag_sample >= 0 {
            unsafe { borg_lower_sample_id(nir, sc.frag_sample) };
        }
        if sc.frag_a2c_discard {
            unsafe { borg_lower_a2c_discard(nir) };
        }
    }
    if let Some(p) = unsafe { sc.lower_opts.vertex_pull.as_ref() }
        .filter(|p| vs && matches!(p.prim, BORG_PRIM_LINES | BORG_PRIM_LINE_STRIP))
    {
        let instanced = (0..16)
            .filter(|&l| p.attr[l].instance)
            .fold(0, |m, l| m | 1 << l);
        lower_lines(nir, instanced);
    }
    let retry = if vs || fs {
        unsafe { nir_shader_clone(null_mut(), nir) }
    } else {
        null_mut()
    };
    // After the lowering: a fragment shader's storage images become buffer accesses there.
    let hoist = if vs || fs { hoist(sc) } else { null_mut() };
    unsafe { borg_lower_nir_for_borgc_hoist(nir, blend, hoist, &sc.lower_opts) };
    if fs && !hoist.is_null() {
        sc.frag_flat |= sc.hoist.slots;
    }
    remap_array_bindings(sc, unsafe { &*nir });
    let n = unsafe { &*nir };
    sc.frag_reads_pntc = fs && reads_point_coord(n);
    if fs {
        sc.frag_tex_binding = sampled_binding(n);
    } else if vs {
        sc.vert_tex_binding = sampled_binding(n);
    }
    if vs || fs {
        let mut pairs = std::mem::take(&mut sc.tex_pairs);
        lower_tex_slots(sc, nir, &mut pairs);
        sc.tex_pairs = pairs;
        sc.stage_ubo[fs as usize] = ubo_mask(n);
        sc.stage_ubo_window[fs as usize] = ubo_window_mask(n);
        sc.stage_push[fs as usize] = uses_push_constants(n);
    }
    match slot {
        Some(slot) => compile_blob(sc, si, vfetch, slot, nir, retry, blend),
        None => unsafe {
            // diagnostics only
            borgc_compile_nir(nir, null_mut(), 0, null_mut(), 0, null(), null_mut());
        },
    }
    unsafe {
        ralloc_free(retry.cast());
        ralloc_free(nir.cast());
    }
}

/// Where a stage's lowering keeps or takes the fragment shader's per-draw work; none with a shader
/// cache, whose blobs are one stage's.
fn hoist(sc: &mut Scratch) -> *mut borg_hoist {
    if shader_cache::active() {
        null_mut()
    } else {
        &raw mut sc.hoist
    }
}

pub fn clear_hoist(sc: &mut Scratch) {
    unsafe { ralloc_free(sc.hoist.pre.cast()) };
    sc.hoist = borg_hoist {
        pre: null_mut(),
        first_slot: 0,
        slots: 0,
    };
}

/// borgc's blob for `slot`; a shader that does not fit is retried from `retry`, its unlowered
/// clone: a vertex shader with rematerialized inputs, a fragment shader without flattened ifs.
fn compile_blob(
    sc: &mut Scratch,
    si: &VkPipelineShaderStageCreateInfo,
    vfetch: u32,
    slot: usize,
    nir: *mut nir_shader,
    retry: *mut nir_shader,
    blend: *const borg_blend,
) {
    let fs = slot == FRAG;
    let targets = sc
        .frag_targets
        .as_ref()
        .filter(|_| fs)
        .map_or(null(), |t| t.as_ptr());
    let (mut len, mut info) = (0, empty_info());
    unsafe {
        borgc_compile_nir(
            nir,
            sc.shader_blob[slot].data.as_mut_ptr(),
            BLOB_MAX,
            &mut len,
            vfetch,
            targets,
            &mut info,
        )
    };
    let mut used = nir;
    if (len == 0 || len > BLOB_MAX) && !retry.is_null() {
        used = retry;
        unsafe {
            let mut opts = sc.lower_opts;
            if fs {
                opts.no_flatten = true;
            } else {
                opts.vertex_remat = true;
            }
            borg_lower_nir_for_borgc_hoist(retry, blend, hoist(sc), &opts);
            if fs {
                sc.frag_flat |= sc.hoist.slots;
            }
            remap_array_bindings(sc, &*retry);
            let mut pairs = std::mem::take(&mut sc.tex_pairs);
            lower_tex_slots(sc, retry, &mut pairs);
            sc.tex_pairs = pairs;
            borgc_compile_nir(
                retry,
                sc.shader_blob[slot].data.as_mut_ptr(),
                BLOB_MAX,
                &mut len,
                vfetch,
                targets,
                &mut info,
            );
        }
    }
    let b = &mut sc.shader_blob[slot];
    let kind = if fs { "fragment" } else { "vertex" };
    if len > 0 && len <= BLOB_MAX {
        b.len = len;
        let cdata = match unsafe { ((*used).constant_data as *const u8).as_ref() } {
            Some(d) => borgc_rs::words(unsafe {
                std::slice::from_raw_parts(d, (*used).constant_data_size as usize)
            }),
            None => Vec::new(),
        };
        if cdata.len() > BORGVK_CDATA_MAX as usize {
            b.len = 0;
            log(
                MESA_LOG_WARN,
                format!(
                    "borgvk: {kind} shader constant data of {} words not captured",
                    cdata.len()
                ),
            );
            return;
        }
        b.ncdata = cdata.len() as u32;
        b.cdata[..cdata.len()].copy_from_slice(&cdata);
        if blend.is_null() && cdata.is_empty() && !(fs && sc.frag_sample >= 0) {
            if !sc.pull {
                shader_cache::record(si, vfetch, b, sc.frag_reads_pntc);
            }
        }
        log(
            MESA_LOG_INFO,
            format!("borgvk: captured {kind} shader blob ({len} bytes) for upload"),
        );
    } else {
        b.len = 0;
        log(
            MESA_LOG_WARN,
            format!("borgvk: {kind} shader blob not captured (size {len}, max {BLOB_MAX})"),
        );
    }
    sc.stage_pwin[fs as usize] = info.push_window != 0;
    sc.stage_spill[fs as usize] = info.spill_slots > 0;
    if fs {
        sc.frag_sample_mask = info.sample_mask != 0;
    }
}

/// Compute pipeline: SPIR-V to NIR to borgc's compute backend.
pub fn compile_compute_stage(
    dev: &Device,
    sc: &mut Scratch,
    si: &VkPipelineShaderStageCreateInfo,
    p: &mut Pipeline,
) {
    let nir = match to_nir(dev, si) {
        Ok(nir) => nir,
        Err(r) => {
            log(
                MESA_LOG_WARN,
                format!("borgvk: SPIR-V->NIR failed for compute stage ({r})"),
            );
            return;
        }
    };
    // After the lowering: texel buffers and images become buffer accesses there.
    unsafe { borg_lower_nir_for_borgc(nir) };
    remap_array_bindings(sc, unsafe { &*nir });
    if let Some(w) = compact_windows(unsafe { &*nir }) {
        if w.len() > p.cs_windows.len() {
            log(
                MESA_LOG_WARN,
                format!(
                    "borgvk: compute shader uses {} descriptors, the last are unbound",
                    w.len()
                ),
            );
        }
        let n = w.len().min(p.cs_windows.len());
        p.cs_windows[..n].copy_from_slice(&w[..n]);
        (p.cs_nwindows, p.cs_compact) = (n as u8, true);
    }
    let mut pairs = Vec::new();
    lower_tex_slots(sc, nir, &mut pairs);
    p.tex_npairs = pairs.len() as u8;
    p.tex_pairs[..pairs.len()].copy_from_slice(&pairs);
    let rc = unsafe {
        borgc_compile_compute(
            nir,
            p.cs_words.as_mut_ptr(),
            BORGVK_CS_WORDS_MAX,
            &mut p.cs_nwords,
            p.cs_regs.as_mut_ptr(),
            32,
            &mut p.cs_nregs,
            p.cs_local.as_mut_ptr(),
            &mut p.cs_flags,
        )
    };
    p.cs_ok = rc == 0;
    p.set_base = set_base(sc);
    let what = if rc == 0 { "compiled" } else { "REFUSED" };
    log(
        MESA_LOG_INFO,
        format!(
            "borgvk: compute shader {what} ({} words, {} presets)",
            p.cs_nwords, p.cs_nregs
        ),
    );
    unsafe { ralloc_free(nir.cast()) };
}
