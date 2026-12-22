// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! Shaders for pipelines: from the shader cache, or through NIR and borgc.

#[cfg(borgc)]
pub use crate::compile::{clear_hoist, compile_compute_stage, compile_empty_frag, compile_stage};
#[cfg(borgc)]
use crate::descriptor_set::{DescriptorSetLayout, MAX_SETS, NO_SET};
#[cfg(not(borgc))]
use crate::device::Device;
use crate::device::Scratch;
use crate::ffi::*;
#[cfg(not(borgc))]
use crate::pipeline::Pipeline;

/// The number of varyings a vertex shader blob writes, from its header (docs/spirb.md).
pub fn num_varyings(b: &[u8]) -> u32 {
    b.get(2).map_or(0, |&n| n as u32)
}

/// The pipeline layout being compiled for, from its handle.
#[cfg(borgc)]
pub fn compile_layout(sc: &Scratch) -> Option<&vk_pipeline_layout> {
    unsafe { (sc.compile_layout as *const vk_pipeline_layout).as_ref() }
}

/// The map of set `s` of a layout: its bindings' flat slots.
#[cfg(borgc)]
pub fn set_map(pl: &vk_pipeline_layout, s: usize) -> Option<&DescMap> {
    let l = pl.set_layouts[s];
    if l.is_null() {
        return None;
    }
    // container_of
    let l = unsafe { (l as *const u8).sub(std::mem::offset_of!(DescriptorSetLayout, vk)) };
    Some(unsafe { &(*l.cast::<DescriptorSetLayout>()).map })
}

/// The first flat descriptor slot of each set; NO_SET for a set the layout
/// lacks.
#[cfg(borgc)]
pub fn set_base(sc: &Scratch) -> [u8; MAX_SETS] {
    let Some(pl) = compile_layout(sc) else {
        return [0; MAX_SETS];
    };
    let mut base = [NO_SET; MAX_SETS];
    let mut at = 0u32;
    for (s, b) in base.iter_mut().enumerate().take(pl.set_count as usize) {
        if let Some(m) = set_map(pl, s) {
            *b = at.min(NO_SET as u32 - 1) as u8;
            at += m.total as u32;
        }
    }
    base
}

/// Without the compiler the shaders come from the cache, which numbers slots per set.
#[cfg(not(borgc))]
pub fn set_base(_sc: &Scratch) -> [u8; MAX_SETS] {
    [0; MAX_SETS]
}

#[cfg(not(borgc))]
pub fn compile_stage(
    _dev: &Device,
    sc: &mut Scratch,
    vfetch: u32,
    si: &VkPipelineShaderStageCreateInfo,
) {
    let slot = match si.stage {
        VK_SHADER_STAGE_VERTEX_BIT => BORGVK_STAGE_VERT,
        VK_SHADER_STAGE_FRAGMENT_BIT => BORGVK_STAGE_FRAG,
        _ => return,
    } as usize;
    if let Some(pntc) = crate::shader_cache::get(si, vfetch, &mut sc.shader_blob[slot]) {
        if slot == BORGVK_STAGE_FRAG as usize {
            sc.frag_reads_pntc = pntc;
        }
        return;
    }
    sc.shader_blob[slot].len = 0;
    crate::util::log(
        crate::util::MESA_LOG_WARN,
        "borgvk: shader not in the cache and no compiler in this build".into(),
    );
}

#[cfg(not(borgc))]
pub fn compile_compute_stage(
    _dev: &Device,
    _sc: &mut Scratch,
    _si: &VkPipelineShaderStageCreateInfo,
    pipeline: &mut Pipeline,
) {
    pipeline.cs_ok = false;
}

#[cfg(not(borgc))]
pub fn clear_hoist(_sc: &mut Scratch) {}

#[cfg(not(borgc))]
pub fn compile_empty_frag(sc: &mut Scratch, _opt: u32) {
    sc.shader_blob[BORGVK_STAGE_FRAG as usize].len = 0;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varyings_are_the_third_header_byte() {
        assert_eq!(num_varyings(&[44, 1, 7, 0, 1, 2, 3, 4]), 7);
        assert_eq!(num_varyings(&[0, 0]), 0);
    }
}
