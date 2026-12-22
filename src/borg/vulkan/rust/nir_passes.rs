// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! NIR passes the driver runs before borgc.

use crate::compiler::{compile_layout, set_base, set_map};
use crate::descriptor_set::MAX_SETS;
use crate::device::Scratch;
use crate::ffi::vk_pipeline_layout;
use crate::types::BORGVK_TEX_PAIRS;
use compiler::bindings::*;

/// Descriptor (set, binding, array element) to the flat slot borgc addresses: set 0, binding
/// base of the set plus the element's slot.
pub fn remap_array_bindings(sc: &Scratch, nir: &nir_shader) {
    let Some(pl) = compile_layout(sc) else {
        return;
    };
    let base = set_base(sc);
    let intrs = nir
        .iter_functions()
        .filter_map(|f| f.get_impl())
        .flat_map(|i| i.iter_blocks())
        .flat_map(|b| b.iter_instr_list());
    for intr in intrs.filter_map(|i| i.as_intrinsic()) {
        if intr.intrinsic != nir_intrinsic_vulkan_resource_index {
            continue;
        }
        let (set, binding) = (
            intr.get_const_index(NIR_INTRINSIC_DESC_SET),
            intr.get_const_index(NIR_INTRINSIC_BINDING),
        );
        let src = *intr.get_src(0);
        let is_const = unsafe { nir_src_is_const(src) };
        let elem = if is_const {
            (unsafe { nir_src_as_uint(src) }) as u32
        } else {
            0
        };
        let Some(slot) = flat_slot(pl, &base, set, binding, elem) else {
            continue;
        };
        let intr = intr as *const nir_intrinsic_instr as *mut nir_intrinsic_instr;
        unsafe {
            nir_intrinsic_set_binding(intr, slot);
            nir_intrinsic_set_desc_set(intr, 0);
        }
    }
}

/// Numbers a compute shader's windows by use, so that unused descriptors take none: the flat
/// slots in window order, or None when a run-time array index needs them in sequence.
pub fn compact_windows(nir: &nir_shader) -> Option<Vec<u8>> {
    let res: Vec<_> = nir
        .iter_functions()
        .filter_map(|f| f.get_impl())
        .flat_map(|i| i.iter_blocks())
        .flat_map(|b| b.iter_instr_list())
        .filter_map(|i| i.as_intrinsic())
        .filter(|i| i.intrinsic == nir_intrinsic_vulkan_resource_index)
        .collect();
    if !res
        .iter()
        .all(|i| unsafe { nir_src_is_const(*i.get_src(0)) })
    {
        return None;
    }
    let mut used: Vec<u8> = res
        .iter()
        .map(|i| i.get_const_index(NIR_INTRINSIC_BINDING) as u8)
        .collect();
    used.sort_unstable();
    used.dedup();
    for i in &res {
        let window = used
            .binary_search(&(i.get_const_index(NIR_INTRINSIC_BINDING) as u8))
            .ok()?;
        unsafe { nir_intrinsic_set_binding(std::ptr::from_ref(*i).cast_mut(), window as u32) };
    }
    Some(used)
}

fn flat_slot(
    pl: &vk_pipeline_layout,
    base: &[u8; MAX_SETS],
    set: u32,
    binding: u32,
    elem: u32,
) -> Option<u32> {
    if set >= pl.set_count || set as usize >= MAX_SETS {
        return None;
    }
    let m = set_map(pl, set as usize)?;
    let slot = (0..m.n as usize)
        .find(|&j| m.num[j] == binding)
        .map_or(binding, |j| {
            m.slot[j] as u32 + elem.min((m.count[j] as u32).wrapping_sub(1))
        });
    Some(base[set as usize] as u32 + slot)
}

/// The flat slot of a texture or sampler deref, the run-time element of an array and the slots it
/// may reach.
fn deref_slot(
    pl: &vk_pipeline_layout,
    base: &[u8; MAX_SETS],
    src: nir_src,
) -> Option<(u32, Option<*mut nir_def>, u32)> {
    let d = unsafe { &*nir_src_as_deref(src) };
    let (elem, dynamic) = if d.deref_type == nir_deref_type_var {
        (0, None)
    } else if d.deref_type == nir_deref_type_array {
        let index = unsafe { d.__bindgen_anon_2.arr.index };
        if unsafe { nir_src_is_const(index) } {
            ((unsafe { nir_src_as_uint(index) }) as u32, None)
        } else {
            (0, Some(index.ssa))
        }
    } else {
        return None;
    };
    let var = unsafe { &*nir_deref_instr_get_variable(d) };
    let (set, binding) = (var.data.descriptor_set, var.data.binding);
    let slot = flat_slot(pl, base, set, binding, elem)?;
    let n = match dynamic {
        Some(_) => flat_slot(pl, base, set, binding, u32::MAX)? + 1 - slot,
        None => 1,
    };
    Some((slot, dynamic, n))
}

/// Texture and sampler derefs to descriptor indices: index k is entry k of `pairs`, the (texture,
/// sampler) flat slots the pipeline's stages sample, and an array indexed at run time takes
/// consecutive entries. A pipeline that samples one texture uses index 0.
pub fn lower_tex_slots(sc: &Scratch, nir: *mut nir_shader, pairs: &mut Vec<[u8; 2]>) {
    let Some(pl) = compile_layout(sc) else {
        return;
    };
    let base = set_base(sc);
    let n = unsafe { &*nir };
    let texs: Vec<_> = n
        .iter_functions()
        .filter_map(|f| f.get_impl())
        .flat_map(|i| i.iter_blocks())
        .flat_map(|b| b.iter_instr_list())
        .filter_map(|i| i.as_tex())
        .map(|t| t as *const nir_tex_instr as *mut nir_tex_instr)
        .collect();
    for t in texs {
        let tex = unsafe { &mut *t };
        let src = |ty| match unsafe { nir_tex_instr_src_index(tex, ty) } {
            i if i < 0 => None,
            i => Some(tex.get_src(i as usize).src),
        };
        let Some((ft, tdyn, tn)) =
            src(nir_tex_src_texture_deref).and_then(|s| deref_slot(pl, &base, s))
        else {
            continue;
        };
        let (fs, sdyn, sn) = match src(nir_tex_src_sampler_deref) {
            Some(s) => match deref_slot(pl, &base, s) {
                Some(f) => f,
                None => continue,
            },
            None => (ft, tdyn, tn),
        };
        let want: Vec<[u8; 2]> = (0..tn.max(sn))
            .map(|k| [(ft + k.min(tn - 1)) as u8, (fs + k.min(sn - 1)) as u8])
            .collect();
        let k = match pairs.windows(want.len()).position(|w| w == &want[..]) {
            Some(k) => k,
            None if pairs.len() + want.len() <= BORGVK_TEX_PAIRS => {
                pairs.extend_from_slice(&want);
                pairs.len() - want.len()
            }
            None => continue,
        };
        (tex.texture_index, tex.sampler_index) = (k as u32, k as u32);
        for (ty, d) in [
            (nir_tex_src_texture_offset, tdyn),
            (nir_tex_src_sampler_offset, sdyn),
        ] {
            if let Some(d) = d {
                unsafe { nir_tex_instr_add_src(tex, ty, d) };
            }
        }
        for ty in [nir_tex_src_sampler_deref, nir_tex_src_texture_deref] {
            let i = unsafe { nir_tex_instr_src_index(tex, ty) };
            if i >= 0 {
                unsafe { nir_tex_instr_remove_src(tex, i as u32) };
            }
        }
    }
}

/// Lines as quads: the vertex shader runs a second time for the line's other end, in a copy of
/// itself, and moves its position along the minor axis by `line_step`, the half width in clip
/// units. The copy reads per-vertex attributes at BORG_LINE_OTHER locations and its VertexIndex
/// at BORG_LINE_VID; `line_kill` is added to w (borgc: borg_prim_vertices).
pub fn lower_lines(nir: *mut nir_shader, instance_mask: u32) {
    use crate::ffi::{
        BORG_LINE_KILL, BORG_LINE_OTHER, BORG_LINE_STEP, BORG_LINE_VID, nir_after_impl, nir_bcsel,
        nir_before_impl, nir_build_call, nir_builder_at, nir_channel, nir_channels, nir_fabs,
        nir_fadd, nir_fdiv, nir_fge, nir_fmul, nir_fsub, nir_function_set_impl, nir_imm_float,
        nir_load_var, nir_progress, nir_store_var, nir_trim_vector, nir_vec4,
    };
    unsafe {
        let pos = nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_POS);
        if pos.is_null() {
            return;
        }
        // One function, so the copy holds every use of the inputs and of gl_Position.
        nir_lower_variable_initializers(nir, nir_var_function_temp);
        nir_lower_returns(nir);
        nir_inline_functions(nir);
        nir_remove_non_entrypoints(nir);
        let imp = nir_shader_get_entrypoint(nir);
        let vec4 = glsl_vec4_type();
        let own = nir_variable_create(nir, nir_var_shader_temp, vec4, c"line_own".as_ptr());
        let other = nir_variable_create(nir, nir_var_shader_temp, vec4, c"line_other".as_ptr());
        let input = |ty, name: &std::ffi::CStr, loc: u32| {
            let v = nir_variable_create(nir, nir_var_shader_in, ty, name.as_ptr());
            (*v).data.location = (VERT_ATTRIB_GENERIC0 + loc) as i32;
            v
        };
        let line = input(vec4, c"line_step", BORG_LINE_STEP);
        let kill = input(glsl_float_type(), c"line_kill", BORG_LINE_KILL);
        let other_vid = input(glsl_int_type(), c"line_vid", BORG_LINE_VID);

        let f = nir_function_create(nir, c"line_other_end".as_ptr());
        let copy = nir_function_impl_clone(nir, imp);
        nir_function_set_impl(f, copy);

        let mut remap = std::collections::HashMap::new();
        for d in derefs(copy) {
            let v = (*d).__bindgen_anon_1.var;
            if v == pos {
                (*d).__bindgen_anon_1.var = other;
                continue;
            }
            let mode = (*v).data.mode();
            if mode == nir_var_system_value && (*v).data.location == SYSTEM_VALUE_VERTEX_ID as i32 {
                (*d).__bindgen_anon_1.var = other_vid;
                continue;
            }
            let (is_in, is_out) = (mode == nir_var_shader_in, mode == nir_var_shader_out);
            let loc = (*v).data.location - VERT_ATTRIB_GENERIC0 as i32;
            let per_vertex = is_in && (0..16).contains(&loc) && instance_mask >> loc & 1 == 0;
            if !is_out && !per_vertex {
                continue;
            }
            (*d).__bindgen_anon_1.var = *remap.entry(v).or_insert_with(|| {
                let n = nir_variable_create(
                    nir,
                    if is_in {
                        nir_var_shader_in
                    } else {
                        nir_var_shader_temp
                    },
                    (*v).type_,
                    c"line_end".as_ptr(),
                );
                if is_in {
                    (*n).data = std::ptr::read(&(*v).data); // a C struct copy, not Copy in Rust
                    (*n).data.location = (*v).data.location + BORG_LINE_OTHER as i32;
                }
                n
            });
        }
        for d in derefs(imp) {
            if (*d).__bindgen_anon_1.var == pos {
                (*d).__bindgen_anon_1.var = own;
            }
        }

        let mut b = nir_builder_at(nir_before_impl(imp));
        nir_build_call(&mut b, f, 0, std::ptr::null_mut());
        b.cursor = nir_after_impl(imp);
        let (a, o, l) = (
            nir_load_var(&mut b, own),
            nir_load_var(&mut b, other),
            nir_load_var(&mut b, line),
        );
        // The builder calls in the order GCC emitted the C version's nested arguments: right to
        // left, so the instructions come out in the same order.
        let aw = nir_channel(&mut b, a, 3);
        let ta = nir_trim_vector(&mut b, a, 2);
        let na = nir_fdiv(&mut b, ta, aw);
        let ow = nir_channel(&mut b, o, 3);
        let to = nir_trim_vector(&mut b, o, 2);
        let nb = nir_fdiv(&mut b, to, ow);
        let step = nir_channels(&mut b, l, 0xc);
        let diff = nir_fsub(&mut b, nb, na);
        let d = nir_fmul(&mut b, diff, step);
        let dy = nir_channel(&mut b, d, 1);
        let ady = nir_fabs(&mut b, dy);
        let dx = nir_channel(&mut b, d, 0);
        let adx = nir_fabs(&mut b, dx);
        let xmajor = nir_fge(&mut b, adx, ady);
        let zero = nir_imm_float(&mut b, 0.0);
        let lx = nir_channel(&mut b, l, 0);
        let sx = nir_bcsel(&mut b, xmajor, zero, lx);
        let ly = nir_channel(&mut b, l, 1);
        let sy = nir_bcsel(&mut b, xmajor, ly, zero);
        let az = nir_channel(&mut b, a, 2);
        let my = nir_fmul(&mut b, sy, aw);
        let ay = nir_channel(&mut b, a, 1);
        let py = nir_fadd(&mut b, ay, my);
        let mx = nir_fmul(&mut b, sx, aw);
        let ax = nir_channel(&mut b, a, 0);
        let px = nir_fadd(&mut b, ax, mx);
        let k = nir_load_var(&mut b, kill);
        let kw = nir_fadd(&mut b, aw, k);
        let out = nir_vec4(&mut b, px, py, az, kw);
        nir_store_var(&mut b, pos, out, 0xf);
        nir_progress(true, imp, nir_metadata_none);
        nir_fixup_deref_modes(nir);
        nir_inline_functions(nir);
        nir_remove_non_entrypoints(nir);
    }
}

/// The variable derefs of a function, as pointers to change.
unsafe fn derefs(imp: *mut nir_function_impl) -> Vec<*mut nir_deref_instr> {
    let imp = unsafe { &*imp };
    imp.iter_blocks()
        .flat_map(|b| b.iter_instr_list())
        .filter(|i| i.type_ == nir_instr_type_deref)
        .map(|i| unsafe { nir_instr_as_deref(i as *const nir_instr as *mut nir_instr) })
        .filter(|&d| unsafe { (*d).deref_type } == nir_deref_type_var)
        .collect()
}
