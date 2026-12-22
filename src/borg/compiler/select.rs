// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! Instruction selection: NIR ALU, texture and intrinsic instructions to BorgInstr.
use crate::Comp;
use crate::HashMap;
use crate::compute::Val;
use crate::isel::borg_isel;
use crate::opcodes::{CSR_DISCARD, CSR_OUT_C0, CSR_OUT_DEPTH, CSR_OUT_POS0, CSR_SAMPLE_MASK};
use crate::opt::classify_uniform;
use crate::state::{Selection, ShaderState, Stage};

use crate::Mnem;
use crate::cf::{CfMark, collect_cf_marks};
use crate::epilogue::packed_layout;
use crate::isel::resolve_vm;
use crate::opcodes::Op;
use crate::{BorgInstr, Loc, NO_DST};
use compiler::bindings::*;
use compiler::nir::AsDef;

/// Where a window shader finds its push words: the
/// heap region's slot 33, past the 32 binding slots.
const PUSH_WINDOW_WORDS: u32 = 16384 * 33;

/// What a texture instruction asks for besides its coordinate.
struct TexForm {
    coord: u32,
    /// texelFetch, single or multisampled.
    fetch: bool,
    ms: bool,
    txl: bool,
    tg4: bool,
    /// textureQueryLod.
    lod: bool,
    /// A third coordinate that is a layer or a 3D w, not a cube face.
    w: bool,
    bias: bool,
    lod_src: Option<u32>,
    fetch_lod: bool,
    fetch_w: bool,
    /// The comparison reference of a shadow sampler.
    dref: Option<u32>,
}

/// Whether borgc selects texture op `op` in `stage`: what needs derivatives only in fragment
/// shaders, compute only what it has been measured with.
fn tex_op_ok(op: nir_texop, stage: Stage) -> bool {
    match op {
        nir_texop_txs | nir_texop_query_levels | nir_texop_texture_samples => true,
        nir_texop_txl | nir_texop_txf | nir_texop_txf_ms => stage != Stage::Other,
        nir_texop_tex => stage != Stage::Compute,
        nir_texop_txb | nir_texop_tg4 | nir_texop_lod => stage == Stage::Fragment,
        _ => false,
    }
}

impl Selection<'_> {
    /// The texture and sampler descriptor indices; a vertex shader's table is its attributes', so
    /// its textures are borg_core's BORG_VTEX_SLOT copies.
    fn tex_slot(&self, tex: &nir_tex_instr) -> u32 {
        let t = tex.texture_index
            + if self.stage == Stage::Vertex {
                128 + 43
            } else {
                0
            };
        t | tex.sampler_index << 8
    }

    /// Run-time array elements: the texture and sampler offsets added to the control word.
    unsafe fn tex_dyn_slot(&mut self, tex: &nir_tex_instr, mut ctl: u32) -> u32 {
        for (ty, scale) in [
            (nir_tex_src_texture_offset, 1u32),
            (nir_tex_src_sampler_offset, 256),
        ] {
            let Some(s) = tex.srcs_as_slice().iter().find(|s| s.src_type == ty) else {
                continue;
            };
            let (mut v, mut c) = resolve_vm(&self.sel.vec_map, s.src.as_def().index, 0);
            if scale != 1 {
                let (k, m) = (self.konst(scale), self.prog.fresh());
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Mul.into(),
                    dst: m,
                    srcs: vec![v, k],
                    swz: vec![c, 0],
                    imm: 0,
                });
                (v, c) = (m, 0);
            }
            let sum = self.prog.fresh();
            self.prog.instrs.push(BorgInstr {
                mnem: Op::Add.into(),
                dst: sum,
                srcs: vec![ctl, v],
                swz: vec![0, c],
                imm: 0,
            });
            ctl = sum;
        }
        ctl
    }

    pub unsafe fn load_const(&mut self, lc: &nir_load_const_instr) {
        let n = lc.def.num_components as usize;
        // A graphics condition is 1.0 or 0.0, also a constant one.
        let float_bool = lc.def.bit_size == 1 && self.stage != Stage::Compute;
        let value = |c: usize| unsafe {
            if float_bool {
                if lc.values()[c].b {
                    1.0f32.to_bits()
                } else {
                    0
                }
            } else {
                lc.values()[c].u32_
            }
        };
        if n == 1 {
            self.sel.nir.consts.insert(lc.def.index, value(0));
        } else {
            let comps: Vec<Comp> = (0..n).map(|c| (self.konst(value(c)), 0u8)).collect();
            self.sel.vec_map.insert(lc.def.index, comps);
        }
    }

    /// textureSize: TEX operation 3 at the level in TEXA's lod; the result block holds width,
    /// height, depth or layers and levels.
    unsafe fn tex_size(&mut self, tex: &nir_tex_instr) {
        let srcs = tex.srcs_as_slice();
        let ld = srcs
            .iter()
            .find(|s| s.src_type == nir_tex_src_lod)
            .map(|s| s.src.as_def().index);
        let wz = self.prog.next_vreg;
        self.prog.next_vreg += 1;
        let l = self.sys_loc(30);

        self.prog.loc.insert(wz, l);
        self.frag.per_pixel_fixed.insert(wz);
        let (lv, lc) = match ld {
            Some(ld) => {
                if let Some(&bits) = self.sel.nir.consts.get(&ld) {
                    if !self.sel.vec_map.contains_key(&ld) {
                        let v = self.konst(bits);
                        self.sel.vec_map.insert(ld, vec![(v, 0u8)]);
                    }
                }
                resolve_vm(&self.sel.vec_map, ld, 0)
            }
            None => (self.konst(0), 0u8),
        };
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Texa.into(),
            dst: NO_DST,
            srcs: vec![wz, lv, wz],
            swz: vec![0, lc, 0],
            imm: 0,
        });
        let slot = self.tex_slot(tex);
        let ctl = self.konst(3u32 << 16 | slot);
        let ctl = self.tex_dyn_slot(tex, ctl);
        let tex_v = self.prog.next_vreg;
        self.prog.next_vreg += 1;
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Tex.into(),
            dst: tex_v,
            srcs: vec![wz, wz, ctl],
            swz: vec![0, 0, 0],
            imm: 0,
        });
        self.prog.tex_dsts.insert(tex_v);
        if tex.op == nir_texop_query_levels {
            self.sel.vec_map.insert(tex.def.index, vec![(tex_v, 3)]);
            return;
        }
        let n = tex.def.num_components as usize;
        // A 1D array's second size component is its layer count, the third word.
        let one_d_array = tex.sampler_dim == GLSL_SAMPLER_DIM_1D && tex.is_array;
        let mut c: Vec<Comp> = (0..n)
            .map(|k| (tex_v, if one_d_array && k == 1 { 2 } else { k as u8 }))
            .collect();
        // An MS array stores a layer per sample.
        if tex.sampler_dim == GLSL_SAMPLER_DIM_MS && tex.is_array {
            let two = self.konst(2);
            c[2] = (self.prog.opc(Op::Srl, &[(tex_v, 2), (two, 0)]), 0);
        }
        self.sel.vec_map.insert(tex.def.index, c);
    }

    pub unsafe fn tex(&mut self, tex: &nir_tex_instr) {
        if tex.op == nir_texop_txs || tex.op == nir_texop_query_levels {
            self.tex_size(tex);
            return;
        }
        // An MS image has 4 samples: the only multisampled count the device offers.
        if tex.op == nir_texop_texture_samples {
            let v = self.konst(4);
            self.sel.vec_map.insert(tex.def.index, vec![(v, 0u8)]);
            return;
        }
        if !tex_op_ok(tex.op, self.stage) {
            self.refuse(format!("texture op {}", tex.op));
            return;
        }
        let Some(f) = self.tex_form(tex) else { return };
        let (ud, uc) = resolve_vm(&self.sel.vec_map, f.coord, 0);
        // A 1D coordinate has no v: a fetch reuses u, a sample takes the centre of the one row.
        let (vd, vc) = match (f.fetch, tex.coord_components) {
            (true, 1) => (ud, uc),
            (false, 1) => (self.konst(0.5f32.to_bits()), 0),
            _ => resolve_vm(&self.sel.vec_map, f.coord, 1),
        };
        if f.txl || f.w || f.bias || f.ms || f.fetch_lod || f.fetch_w || f.dref.is_some() {
            self.texa(tex, &f);
        }
        let Some(off) = self.tex_offset(tex) else {
            return;
        };
        let ctl = self.tex_ctl(tex, &f, off);
        let tex_v = self.prog.next_vreg;
        self.prog.next_vreg += 1;
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Tex.into(),
            dst: tex_v,
            srcs: vec![ud, vd, ctl],
            swz: vec![uc, vc, 0],
            imm: 0,
        });
        self.prog.tex_dsts.insert(tex_v);
        self.sel.vec_map.insert(
            tex.def.index,
            vec![(tex_v, 0), (tex_v, 1), (tex_v, 2), (tex_v, 3)],
        );
    }

    /// The shape of a texture instruction with a coordinate; None without one.
    unsafe fn tex_form(&self, tex: &nir_tex_instr) -> Option<TexForm> {
        let srcs = tex.srcs_as_slice();
        let coord = srcs
            .iter()
            .find(|s| s.src_type == nir_tex_src_coord)?
            .src
            .as_def()
            .index;
        let (txl, txb) = (tex.op == nir_texop_txl, tex.op == nir_texop_txb);
        let ms = tex.op == nir_texop_txf_ms;
        let fetch = tex.op == nir_texop_txf || ms;
        let lod_src = srcs
            .iter()
            .find(|s| s.src_type == nir_tex_src_lod)
            .map(|s| s.src.as_def().index);
        Some(TexForm {
            coord,
            fetch,
            ms,
            txl,
            tg4: tex.op == nir_texop_tg4,
            lod: tex.op == nir_texop_lod,
            w: !fetch && tex.coord_components >= 3 && tex.sampler_dim != GLSL_SAMPLER_DIM_CUBE,
            bias: (txb || tex.op == nir_texop_tex)
                && !fetch
                && srcs.iter().any(|s| s.src_type == nir_tex_src_bias),
            lod_src,
            // texelFetch's level and its array layer (or 3D slice) reach the unit through TEXA.
            fetch_lod: fetch && !ms && lod_src.is_some_and(|l| self.scalar_const(l) != Some(0)),
            fetch_w: fetch && !ms && tex.coord_components == 3,
            dref: srcs
                .iter()
                .find(|s| s.src_type == nir_tex_src_comparator && !fetch)
                .map(|s| s.src.as_def().index),
        })
    }

    /// TEXA's operands: the w or layer, the LOD or bias, and the reference value.
    unsafe fn texa(&mut self, tex: &nir_tex_instr, f: &TexForm) {
        let srcs = tex.srcs_as_slice();
        let ld = srcs
            .iter()
            .find(|s| s.src_type == nir_tex_src_lod || s.src_type == nir_tex_src_bias)
            .map(|s| s.src.as_def().index)
            .unwrap_or(f.coord);
        if let Some(&bits) = self.sel.nir.consts.get(&ld).filter(|_| f.txl || f.bias) {
            if !self.sel.vec_map.contains_key(&ld) {
                let v = self.konst(bits);
                self.sel.vec_map.insert(ld, vec![(v, 0u8)]);
            }
        }
        let wz = self.prog.next_vreg;
        self.prog.next_vreg += 1;
        let l = self.sys_loc(30);

        self.prog.loc.insert(wz, l);
        self.frag.per_pixel_fixed.insert(wz);
        let (lv, lc) = if f.txl || f.bias {
            resolve_vm(&self.sel.vec_map, ld, 0)
        } else if let Some(l) = f.lod_src.filter(|_| f.fetch_lod) {
            self.scalar_of(l, 0)
                .unwrap_or_else(|bits| (self.konst(bits), 0))
        } else if f.fetch {
            (self.konst(0), 0)
        } else {
            (wz, 0u8)
        };
        let (wv, wc) = if f.w {
            resolve_vm(&self.sel.vec_map, f.coord, 2)
        } else if f.fetch_w {
            self.scalar_of(f.coord, 2)
                .unwrap_or_else(|bits| (self.konst(bits), 0))
        } else if let Some(m) = srcs
            .iter()
            .find(|s| f.ms && s.src_type == nir_tex_src_ms_index)
        {
            self.ms_layer(tex, f.coord, m.src.as_def().index)
        } else {
            (wz, 0u8)
        };
        let (dv, dc) = match f.dref {
            Some(d) => self
                .scalar_of(d, 0)
                .unwrap_or_else(|bits| (self.konst(bits), 0)),
            None => (wz, 0u8),
        };
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Texa.into(),
            dst: NO_DST,
            srcs: vec![wv, lv, dv],
            swz: vec![wc, lc, dc],
            imm: 0,
        });
    }

    /// A multisampled image is an array of its sample planes: layer = array layer * 4 + sample.
    unsafe fn ms_layer(&mut self, tex: &nir_tex_instr, cd: u32, m: u32) -> Comp {
        let layer = (tex.coord_components == 3).then(|| self.scalar_of(cd, 2));
        match (layer, self.scalar_const(m)) {
            (Some(Err(l)), Some(s)) => (self.konst(l * 4 + s), 0),
            (Some(l), _) => {
                let l = l.unwrap_or_else(|bits| (self.konst(bits), 0));
                let s = self
                    .scalar_of(m, 0)
                    .unwrap_or_else(|bits| (self.konst(bits), 0));
                let (four, t, ls) = (self.konst(4), self.prog.fresh(), self.prog.fresh());
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Mul.into(),
                    dst: t,
                    srcs: vec![l.0, four],
                    swz: vec![l.1, 0],
                    imm: 0,
                });
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Add.into(),
                    dst: ls,
                    srcs: vec![t, s.0],
                    swz: vec![0, s.1],
                    imm: 0,
                });
                (ls, 0)
            }
            (None, _) => self
                .scalar_of(m, 0)
                .unwrap_or_else(|bits| (self.konst(bits), 0)),
        }
    }

    /// Constant texel offsets: u in bits 26:23, v in 30:27, a 3D image's w in 31 and 20:18.
    unsafe fn tex_offset(&mut self, tex: &nir_tex_instr) -> Option<u32> {
        Some(
            match tex
                .srcs_as_slice()
                .iter()
                .find(|s| s.src_type == nir_tex_src_offset)
            {
                None => 0,
                Some(s) => {
                    let d = s.src.as_def();
                    let Some(lc) = d.parent_instr().as_load_const() else {
                        self.refuse("a texel offset that is not constant");
                        return None;
                    };
                    (0..d.num_components as usize).fold(0u32, |b, c| {
                        let o = unsafe { lc.values()[c].u32_ } & 15;
                        b | match c {
                            0 => o << 23,
                            1 => o << 27,
                            _ => (o & 8) << 28 | (o & 7) << 18,
                        }
                    })
                }
            },
        )
    }

    /// The control word: the operation, its LOD mode, the offsets and the slots.
    unsafe fn tex_ctl(&mut self, tex: &nir_tex_instr, f: &TexForm, off: u32) -> u32 {
        let off = off | self.tex_slot(tex) | (f.dref.is_some() as u32) << 20;
        let ctl = if f.tg4 {
            // Operation 2 (gather) of the component in bits 19:18.
            let bits = 2u32 << 16 | (tex.component() & 3) << 18;
            self.konst(bits | off)
        } else if f.lod {
            // LOD mode 3: the level and lambda instead of texels.
            self.konst(3u32 << 21 | off)
        } else if f.bias {
            // LOD mode 1: implicit LOD plus TEXA's bias.
            self.konst(1u32 << 21 | off)
        } else if f.fetch || f.txl {
            self.konst(if f.txl { 2u32 << 21 } else { 1u32 << 16 } | off)
        } else {
            self.konst(off)
        };
        self.tex_dyn_slot(tex, ctl)
    }

    /// A def's constant bits, if it is a scalar constant.
    fn scalar_const(&self, d: u32) -> Option<u32> {
        self.sel
            .nir
            .consts
            .get(&d)
            .copied()
            .filter(|_| !self.sel.vec_map.contains_key(&d))
    }

    /// Component `c` of `d` as (register, component), or the constant's bits.
    fn scalar_of(&self, d: u32, c: u8) -> Result<Comp, u32> {
        let (v, vc) = resolve_vm(&self.sel.vec_map, d, c);
        match self.scalar_const(v) {
            Some(bits) => Err(bits),
            None => Ok((v, vc)),
        }
    }

    pub unsafe fn alu(&mut self, alu: &nir_alu_instr) {
        if matches!(alu.op, nir_op_fadd | nir_op_fmul)
            && alu.fp_math_ctrl() as u32 & nir_fp_no_contract as u32 != 0
        {
            self.prog.no_contract.insert(alu.def.index);
        }
        let half = alu.def.bit_size == 16
            || alu
                .srcs_as_slice()
                .iter()
                .any(|s| s.src.as_def().bit_size == 16);
        if half
            && !matches!(
                alu.op,
                nir_op_mov
                    | nir_op_vec2
                    | nir_op_vec3
                    | nir_op_vec4
                    | nir_op_bcsel
                    | nir_op_u2u32
                    | nir_op_i2i32
                    | nir_op_u2u16
                    | nir_op_i2i16
                    | nir_op_f2f32
                    | nir_op_f2f16
                    | nir_op_pack_32_2x16_split
                    | nir_op_unpack_32_2x16_split_x
                    | nir_op_unpack_32_2x16_split_y
            )
        {
            self.refuse(format!("16-bit {}", alu.info().name()));
            return;
        }
        if self.stage == Stage::Compute && self.fold_const(alu) {
            return;
        }
        if self.consts_in_registers(alu.op) {
            self.alu_consts(alu);
        }
        match alu.op {
            nir_op_vec2 | nir_op_vec3 | nir_op_vec4 => self.gather(alu),
            nir_op_u2u32 | nir_op_i2i32 if alu.srcs_as_slice()[0].src.as_def().bit_size == 16 => {
                self.widen16(alu)
            }
            nir_op_f2f32 | nir_op_f2f16 | nir_op_unpack_32_2x16_split_y => {
                self.half_conversion(alu)
            }
            nir_op_pack_32_2x16_split => self.pack_2x16_split(alu),
            nir_op_mov
            | nir_op_b2f16
            | nir_op_b2f32
            | nir_op_i2i16
            | nir_op_i2i32
            | nir_op_u2u16
            | nir_op_u2u32
            | nir_op_unpack_32_2x16_split_x => self.alias(alu),
            nir_op_ineg => self.negate(alu),
            nir_op_b2i32 => self.bool_to_int(alu),
            // slt and friends are the same compares with a float result, which a condition is here.
            nir_op_flt | nir_op_fge | nir_op_fneu | nir_op_feq | nir_op_slt | nir_op_sge
            | nir_op_sne | nir_op_seq => self.exact_compare(alu),
            nir_op_fmax | nir_op_fmin => self.exact_minmax(alu),
            nir_op_ieq | nir_op_ine | nir_op_ilt | nir_op_ige | nir_op_ult | nir_op_uge => {
                self.int_compare(alu)
            }
            // Bit for bit: a blend c*(t-e)+e turns an unselected infinity or NaN into NaN.
            nir_op_bcsel => self.exact_bcsel(alu),
            // max/min of integers: a + (a < b) * (b - a) for max, b + (a < b) * (a - b) for min.
            nir_op_umax | nir_op_umin | nir_op_imax | nir_op_imin => self.int_minmax(alu),
            nir_op_fpow => self.fpow(alu),
            nir_op_fadd if self.fneg_source(alu).is_some() => self.fsub(alu),
            nir_op_bit_count | nir_op_ufind_msb | nir_op_ifind_msb | nir_op_find_lsb
            | nir_op_umul_high | nir_op_imul_high => self.bit_op(alu),
            nir_op_pack_half_2x16 => self.pack_half(alu),
            nir_op_unpack_half_2x16 => self.unpack_half(alu),
            nir_op_fabs => self.fabs(alu),
            nir_op_inot if alu.def.bit_size == 1 => self.bool_not(alu),
            nir_op_inot => self.int_not(alu),
            nir_op_u2f16 | nir_op_u2f32 => self.u2f(alu),
            _ => self.direct(alu),
        }
    }

    /// Whether `op` takes its constant sources in registers; vertex address math keeps them as
    /// constants for the offset analysis.
    fn consts_in_registers(&self, op: nir_op) -> bool {
        self.stage == Stage::Compute
            || (matches!(op, nir_op_fadd | nir_op_fmul | nir_op_ffma
            | nir_op_flt | nir_op_fge | nir_op_feq | nir_op_fneu | nir_op_bcsel | nir_op_fmin
            | nir_op_fmax | nir_op_slt | nir_op_sge | nir_op_seq | nir_op_sne
            | nir_op_ieq | nir_op_ine | nir_op_ilt | nir_op_ige | nir_op_ult | nir_op_uge)
            || (self.stage == Stage::Fragment && matches!(op, nir_op_iadd | nir_op_imul
                | nir_op_ishl | nir_op_ishr | nir_op_ushr | nir_op_isub | nir_op_iand | nir_op_ior
                | nir_op_ixor))
            // Vertex bit operations are never address math (gl_VertexIndex & 2, say).
            || (self.stage == Stage::Vertex && matches!(op, nir_op_ishr | nir_op_ushr
                | nir_op_iand | nir_op_ior | nir_op_ixor)))
    }

    /// The constant sources of `alu` as registers.
    unsafe fn alu_consts(&mut self, alu: &nir_alu_instr) {
        let first = if alu.op == nir_op_bcsel { 1 } else { 0 };
        for sr in &alu.srcs_as_slice()[first..] {
            let d = sr.src.as_def().index;
            let bits = match self.sel.nir.consts.get(&d) {
                Some(&b) if !self.sel.vec_map.contains_key(&d) => b,
                _ => continue,
            };
            let v = self.konst(bits);
            self.sel.vec_map.insert(d, vec![(v, 0u8)]);
        }
    }

    /// vecN: the def's components are its sources', no code.
    unsafe fn gather(&mut self, alu: &nir_alu_instr) {
        let c: Vec<Comp> = alu
            .srcs_as_slice()
            .iter()
            .map(|s| (s.src.as_def().index, s.swizzle[0]))
            .collect();
        self.sel.vec_map.insert(alu.def.index, c);
    }

    /// A 16-bit value is the low half of its register, the upper half undefined.
    unsafe fn widen16(&mut self, alu: &nir_alu_instr) {
        let s = &alu.srcs_as_slice()[0];
        let x = resolve_vm(&self.sel.vec_map, s.src.as_def().index, s.swizzle[0]);
        let c16 = self.konst(16);
        let (op, srcs, swz) = if alu.op == nir_op_u2u32 {
            (Op::And, vec![x.0, self.konst(0xffff)], vec![x.1, 0])
        } else {
            (
                Op::Sra,
                vec![self.prog.opc(Op::Sll, &[x, (c16, 0)]), c16],
                vec![0, 0],
            )
        };
        self.prog.instrs.push(BorgInstr {
            mnem: op.into(),
            dst: alu.def.index,
            srcs,
            swz,
            imm: 0,
        });
    }

    /// f2f32, f2f16 and the high half of a 32-bit word.
    unsafe fn half_conversion(&mut self, alu: &nir_alu_instr) {
        let s = &alu.srcs_as_slice()[0];
        let x = resolve_vm(&self.sel.vec_map, s.src.as_def().index, s.swizzle[0]);
        let (op, srcs, swz) = match alu.op {
            nir_op_f2f32 => (Op::FcvtSH, vec![x.0], vec![x.1]),
            nir_op_f2f16 => (Op::FcvtHS, vec![x.0], vec![x.1]),
            _ => (Op::Srl, vec![x.0, self.konst(16)], vec![x.1, 0]),
        };
        self.prog.instrs.push(BorgInstr {
            mnem: op.into(),
            dst: alu.def.index,
            srcs,
            swz,
            imm: 0,
        });
    }

    /// Two 16-bit values in one word, the first in the low half.
    unsafe fn pack_2x16_split(&mut self, alu: &nir_alu_instr) {
        let sl = alu.srcs_as_slice();
        let lo = resolve_vm(
            &self.sel.vec_map,
            sl[0].src.as_def().index,
            sl[0].swizzle[0],
        );
        let hi = resolve_vm(
            &self.sel.vec_map,
            sl[1].src.as_def().index,
            sl[1].swizzle[0],
        );
        let m = self.konst(0xffff);
        let c16 = self.konst(16);
        let lo = self.prog.opc(Op::And, &[lo, (m, 0)]);
        let hi = self.prog.opc(Op::Sll, &[hi, (c16, 0)]);
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Or.into(),
            dst: alu.def.index,
            srcs: vec![lo, hi],
            swz: vec![0, 0],
            imm: 0,
        });
    }

    /// A graphics condition already is 1.0 or 0.0 (comparisons below), so b2f is a copy.
    unsafe fn alias(&mut self, alu: &nir_alu_instr) {
        let s = &alu.srcs_as_slice()[0];
        let n = alu.def.num_components as usize;
        let c: Vec<Comp> = (0..n)
            .map(|k| (s.src.as_def().index, s.swizzle[k]))
            .collect();
        self.sel.vec_map.insert(alu.def.index, c);
    }

    /// -x as 0 - x.
    unsafe fn negate(&mut self, alu: &nir_alu_instr) {
        let s = &alu.srcs_as_slice()[0];
        let x = resolve_vm(&self.sel.vec_map, s.src.as_def().index, s.swizzle[0]);
        let zero = self.prog.pair(Op::Sub, x, x);
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Sub.into(),
            dst: alu.def.index,
            srcs: vec![zero.0, x.0],
            swz: vec![0, x.1],
            imm: 0,
        });
    }

    /// A condition is 1.0 or 0.0, so the integer 0 or 1 is its truncation.
    unsafe fn bool_to_int(&mut self, alu: &nir_alu_instr) {
        let s = &alu.srcs_as_slice()[0];
        let (v, c) = resolve_vm(&self.sel.vec_map, s.src.as_def().index, s.swizzle[0]);
        self.prog.instrs.push(BorgInstr {
            mnem: Op::FcvtWS.into(),
            dst: alu.def.index,
            srcs: vec![v],
            swz: vec![c],
            imm: 0,
        });
    }

    /// F2H leaves the half in the low 16 bits, H2F reads only those.
    unsafe fn pack_half(&mut self, alu: &nir_alu_instr) {
        let s = &alu.srcs_as_slice()[0];
        let x = resolve_vm(&self.sel.vec_map, s.src.as_def().index, s.swizzle[0]);
        let y = resolve_vm(&self.sel.vec_map, s.src.as_def().index, s.swizzle[1]);
        let lo = self.prog.opc(Op::FcvtHS, &[x]);
        let hi = self.prog.opc(Op::FcvtHS, &[y]);
        let c16 = self.konst(16);
        let hi = self.prog.op0(Op::Sll, vec![hi, c16]);
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Or.into(),
            dst: alu.def.index,
            srcs: vec![lo, hi],
            swz: vec![0, 0],
            imm: 0,
        });
    }

    /// Two halves of a word as floats.
    unsafe fn unpack_half(&mut self, alu: &nir_alu_instr) {
        let s = &alu.srcs_as_slice()[0];
        let x = resolve_vm(&self.sel.vec_map, s.src.as_def().index, s.swizzle[0]);
        let c16 = self.konst(16);
        let lo = self.prog.opc(Op::FcvtSH, &[x]);
        let y = self.prog.opc(Op::Srl, &[x, (c16, 0)]);
        let hi = self.prog.op0(Op::FcvtSH, vec![y]);
        self.sel
            .vec_map
            .insert(alu.def.index, vec![(lo, 0), (hi, 0)]);
    }

    /// |x|: clear the sign bit.
    unsafe fn fabs(&mut self, alu: &nir_alu_instr) {
        let sl = &alu.srcs_as_slice()[0];
        let (x, xc) = resolve_vm(&self.sel.vec_map, sl.src.as_def().index, sl.swizzle[0]);
        let m = self.konst(0x7fff_ffff);
        self.prog.instrs.push(BorgInstr {
            mnem: Op::And.into(),
            dst: alu.def.index,
            srcs: vec![x, m],
            swz: vec![xc, 0],
            imm: 0,
        });
    }

    /// A condition is 1.0 or 0.0: its inverse is 1.0 - c.
    unsafe fn bool_not(&mut self, alu: &nir_alu_instr) {
        let sl = &alu.srcs_as_slice()[0];
        let (x, xc) = resolve_vm(&self.sel.vec_map, sl.src.as_def().index, sl.swizzle[0]);
        let one = self.konst(1.0f32.to_bits());
        let n = self.prog.next_vreg;
        self.prog.next_vreg += 1;
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Fneg.into(),
            dst: n,
            srcs: vec![x],
            swz: vec![xc],
            imm: 0,
        });
        self.prog.instrs.push(BorgInstr {
            mnem: Op::FaddS.into(),
            dst: alu.def.index,
            srcs: vec![n, one],
            swz: vec![0, 0],
            imm: 0,
        });
    }

    /// ~x as x ^ 0xffffffff.
    unsafe fn int_not(&mut self, alu: &nir_alu_instr) {
        let sl = &alu.srcs_as_slice()[0];
        let x = resolve_vm(&self.sel.vec_map, sl.src.as_def().index, sl.swizzle[0]);
        let m = self.konst(u32::MAX);
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Xor.into(),
            dst: alu.def.index,
            srcs: vec![x.0, m],
            swz: vec![x.1, 0],
            imm: 0,
        });
    }

    /// u2f: (x >> 1) * 2.0 + (x & 1), each half through I2F.
    unsafe fn u2f(&mut self, alu: &nir_alu_instr) {
        let s = &alu.srcs_as_slice()[0];
        let (x, xc) = resolve_vm(&self.sel.vec_map, s.src.as_def().index, s.swizzle[0]);
        let c1 = self.konst(1);
        let k = self.konst(2.0f32.to_bits());
        let v = self.prog.next_vreg;
        self.prog.next_vreg += 5;
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Srl.into(),
            dst: v,
            srcs: vec![x, c1],
            swz: vec![xc, 0],
            imm: 0,
        });
        self.prog.instrs.push(BorgInstr {
            mnem: Op::And.into(),
            dst: v + 2,
            srcs: vec![x, c1],
            swz: vec![xc, 0],
            imm: 0,
        });
        self.prog.instrs.push(BorgInstr {
            mnem: Op::FcvtSW.into(),
            dst: v + 3,
            srcs: vec![v],
            swz: vec![0],
            imm: 0,
        });
        self.prog.instrs.push(BorgInstr {
            mnem: Op::FcvtSW.into(),
            dst: v + 4,
            srcs: vec![v + 2],
            swz: vec![0],
            imm: 0,
        });
        self.prog.instrs.push(BorgInstr {
            mnem: Op::FmaddS.into(),
            dst: alu.def.index,
            srcs: vec![v + 3, k, v + 4],
            swz: vec![0, 0, 0],
            imm: 0,
        });
    }

    /// An op with one Borg opcode (borg_isel); one without is recorded as skipped.
    unsafe fn direct(&mut self, alu: &nir_alu_instr) {
        if let Some(mnem) = borg_isel(alu.op) {
            if mnem != Mnem::Mov {
                let (mut srcs, mut swz, mut pairs) = (Vec::new(), Vec::new(), Vec::new());
                for s in alu.srcs_as_slice() {
                    let (d, c) = resolve_vm(&self.sel.vec_map, s.src.as_def().index, s.swizzle[0]);
                    pairs.push((d, c));
                    // A descriptor's offset (.z) is 0: the driver
                    // places each binding at its slot's start.
                    let (d, c) = if c == 2 && self.vert.descriptor_defs.contains(&d) {
                        (self.konst(0), 0)
                    } else if let Some(bits) = self.scalar_const(d) {
                        (self.konst(bits), 0)
                    } else {
                        (d, c)
                    };
                    srcs.push(d);
                    swz.push(c);
                }
                let zero =
                    |k: usize| pairs[k].1 == 2 && self.vert.descriptor_defs.contains(&pairs[k].0);
                let keep = (srcs.len() == 2
                    && matches!(alu.op, nir_op_iadd | nir_op_ior | nir_op_ixor))
                .then(|| (0..2).find(|&k| zero(1 - k) && !zero(k)))
                .flatten()
                .map(|k| pairs[k]);
                self.sel.nir.prod.insert(alu.def.index, (alu.op, pairs));
                match keep {
                    Some(v) => {
                        self.sel.vec_map.insert(alu.def.index, vec![v]);
                    }
                    None => self.prog.instrs.push(BorgInstr {
                        mnem,
                        dst: alu.def.index,
                        srcs,
                        swz,
                        imm: 0,
                    }),
                }
            }
        } else if !self.sel.skipped.contains(&alu.info().name()) {
            self.sel.skipped.push(alu.info().name());
        }
    }

    /// The source of an fadd that is an fneg, if one is.
    unsafe fn fneg_source(&self, alu: &nir_alu_instr) -> Option<usize> {
        let sl = alu.srcs_as_slice();
        (0..2).find(|&k| {
            sl[k]
                .src
                .as_def()
                .parent_instr()
                .as_alu()
                .is_some_and(|p| p.op == nir_op_fneg)
        })
    }

    /// a + -b as one FSUB: the FMA negates its addend
    /// exactly, and a NaN result is canonical either way.
    unsafe fn fsub(&mut self, alu: &nir_alu_instr) {
        let sl = alu.srcs_as_slice();
        let k = self.fneg_source(alu).unwrap();
        let neg = sl[k].src.as_def().parent_instr().as_alu().unwrap();
        let ns = &neg.srcs_as_slice()[0];
        let a = self.operand(sl[1 - k].src.as_def().index, sl[1 - k].swizzle[0]);
        let b = self.operand(ns.src.as_def().index, ns.swizzle[sl[k].swizzle[0] as usize]);
        self.prog.instrs.push(BorgInstr {
            mnem: Op::FsubS.into(),
            dst: alu.def.index,
            srcs: vec![a.0, b.0],
            swz: vec![a.1, b.1],
            imm: 0,
        });
    }

    /// An integer comparison, from ISLT, ISLTU and ISEQ.
    unsafe fn int_compare(&mut self, alu: &nir_alu_instr) {
        let sl = alu.srcs_as_slice();
        let a = self.operand(sl[0].src.as_def().index, sl[0].swizzle[0]);
        let b = self.operand(sl[1].src.as_def().index, sl[1].swizzle[0]);
        let lt = if matches!(alu.op, nir_op_ult | nir_op_uge) {
            Op::Sltu
        } else {
            Op::Slt
        };
        let not = |s: &mut Self, v: Comp| {
            let d = s.prog.fresh();
            s.prog.instrs.push(BorgInstr {
                mnem: Op::Xori.into(),
                dst: d,
                srcs: vec![v.0],
                swz: vec![v.1],
                imm: 1,
            });
            (d, 0u8)
        };
        let bits = match alu.op {
            nir_op_ieq => self.iseq(a, b),
            nir_op_ilt | nir_op_ult => self.prog.pair(lt, a, b),
            nir_op_ine => {
                let e = self.iseq(a, b);
                not(self, e)
            }
            _ => {
                let l = self.prog.pair(lt, a, b);
                not(self, l)
            }
        };
        self.prog.instrs.push(BorgInstr {
            mnem: Op::FcvtSW.into(),
            dst: alu.def.index,
            srcs: vec![bits.0],
            swz: vec![bits.1],
            imm: 0,
        });
        self.sel.int_bool.insert(alu.def.index, bits);
    }

    /// Integer min and max: Zbb MIN, MINU, MAX, MAXU.
    /// pow(x, y) = FEXP2(y * FLOG2(x)), Vulkan's definition of its precision.
    unsafe fn fpow(&mut self, alu: &nir_alu_instr) {
        let sl = alu.srcs_as_slice();
        let x = self.operand(sl[0].src.as_def().index, sl[0].swizzle[0]);
        let y = self.operand(sl[1].src.as_def().index, sl[1].swizzle[0]);
        let l = self.prog.opc(Op::Flog2, &[x]);
        let m = self.prog.pair(Op::FmulS, y, (l, 0));
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Fexp2.into(),
            dst: alu.def.index,
            srcs: vec![m.0],
            swz: vec![m.1],
            imm: 0,
        });
    }

    unsafe fn int_minmax(&mut self, alu: &nir_alu_instr) {
        let sl = alu.srcs_as_slice();
        let a = self.operand(sl[0].src.as_def().index, sl[0].swizzle[0]);
        let b = self.operand(sl[1].src.as_def().index, sl[1].swizzle[0]);
        let op = match alu.op {
            nir_op_umax => Op::Maxu,
            nir_op_umin => Op::Minu,
            nir_op_imax => Op::Max,
            _ => Op::Min,
        };
        self.prog.instrs.push(BorgInstr {
            mnem: op.into(),
            dst: alu.def.index,
            srcs: vec![a.0, b.0],
            swz: vec![a.1, b.1],
            imm: 0,
        });
    }

    /// bitCount, findMSB, findLSB and the high halves of products: Zbb and Zmmul.
    unsafe fn bit_op(&mut self, alu: &nir_alu_instr) {
        let sl = alu.srcs_as_slice();
        let x = self.operand(sl[0].src.as_def().index, sl[0].swizzle[0]);
        let op = |s: &mut Self, mnem: Op, srcs: &[Comp], imm: u32| {
            let d = s.prog.fresh();
            s.prog.instrs.push(BorgInstr {
                mnem: mnem.into(),
                dst: d,
                srcs: srcs.iter().map(|v| v.0).collect(),
                swz: srcs.iter().map(|v| v.1).collect(),
                imm,
            });
            (d, 0u8)
        };
        let zero = self.x0();
        // findMSB: 31 - CLZ, which is -1 for 0 (CLZ 32);
        // a negative signed value counts its first 0.
        let msb = |s: &mut Self, v: Comp| {
            let c = op(s, Op::Clz, &[v], 0);
            let k = op(s, Op::Addi, &[zero], 31);
            op(s, Op::Sub, &[k, c], 0)
        };
        let r = match alu.op {
            nir_op_bit_count => op(self, Op::Cpop, &[x], 0),
            nir_op_ufind_msb => msb(self, x),
            nir_op_ifind_msb => {
                let sg = op(self, Op::Srai, &[x], 31);
                let v = op(self, Op::Xor, &[x, sg], 0);
                msb(self, v)
            }
            // findLSB: CTZ, and -1 for 0 (CTZ 32: bit 5 is set only then).
            nir_op_find_lsb => {
                let t = op(self, Op::Ctz, &[x], 0);
                let b5 = op(self, Op::Srli, &[t], 5);
                let m = op(self, Op::Sub, &[zero, b5], 0);
                op(self, Op::Or, &[t, m], 0)
            }
            _ => {
                let y = self.operand(sl[1].src.as_def().index, sl[1].swizzle[0]);
                op(
                    self,
                    if alu.op == nir_op_umul_high {
                        Op::Mulhu
                    } else {
                        Op::Mulh
                    },
                    &[x, y],
                    0,
                )
            }
        };
        self.sel.vec_map.insert(alu.def.index, vec![r]);
    }

    pub unsafe fn intrinsic(&mut self, intr: &nir_intrinsic_instr) {
        if self.stage == Stage::Compute {
            self.compute_intrinsic(intr);
            return;
        }
        match intr.intrinsic {
            nir_intrinsic_ddx | nir_intrinsic_ddx_coarse | nir_intrinsic_ddx_fine => {
                self.derivative(intr, Op::Ddx)
            }
            nir_intrinsic_ddy | nir_intrinsic_ddy_coarse | nir_intrinsic_ddy_fine => {
                self.derivative(intr, Op::Ddy)
            }
            nir_intrinsic_load_input | nir_intrinsic_load_point_coord
                if self.stage != Stage::Vertex =>
            {
                self.frag_input(intr)
            }
            nir_intrinsic_load_push_constant => self.push_constant(intr),
            nir_intrinsic_vulkan_resource_index => {
                self.sel
                    .nir
                    .res_binding
                    .insert(intr.def.index, intr.get_const_index(NIR_INTRINSIC_BINDING));
            }
            nir_intrinsic_load_vulkan_descriptor => {
                self.vert.descriptor_defs.insert(intr.def.index);
                if let Some(&b) = self
                    .sel
                    .nir
                    .res_binding
                    .get(&intr.get_src(0).as_def().index)
                {
                    self.sel.nir.res_binding.insert(intr.def.index, b);
                }
            }
            nir_intrinsic_load_ssbo
            | nir_intrinsic_store_ssbo
            | nir_intrinsic_ssbo_atomic
            | nir_intrinsic_ssbo_atomic_swap => self.ssbo(intr),
            nir_intrinsic_load_global | nir_intrinsic_load_global_constant => {
                let a = self.val(intr.get_src(0), 0);
                let comps = (0..intr.def.num_components as u32)
                    .map(|c| match self.load_at(a, c) {
                        Val::R(r, k) => (r, k),
                        Val::K(_) => unreachable!(),
                    })
                    .collect();
                self.sel.vec_map.insert(intr.def.index, comps);
            }
            nir_intrinsic_store_global => {
                let a = self.val(intr.get_src(1), 0);
                for c in (0..intr.get_src(0).num_components() as u32)
                    .filter(|c| intr.write_mask() & (1 << c) != 0)
                {
                    let v = self.val(intr.get_src(0), c as u8);
                    self.store_at(a, c, v);
                }
            }
            nir_intrinsic_load_constant => self.constant_load(intr),
            nir_intrinsic_load_frag_coord if self.stage == Stage::Fragment => self.frag_coord(intr),
            nir_intrinsic_load_vertex_id => {
                let l = self.sys_loc(30);

                self.prog.loc.insert(intr.def.index, l);
                self.vert.vertex_id_def = Some(intr.def.index);
            }
            nir_intrinsic_load_instance_id => {
                let l = self.sys_loc(31);

                self.prog.loc.insert(intr.def.index, l);
            }
            nir_intrinsic_load_ubo => self.ssbo(intr),
            nir_intrinsic_load_input if self.stage == Stage::Vertex => self.vertex_input(intr),
            nir_intrinsic_store_output => self.store_output(intr),
            nir_intrinsic_load_scratch | nir_intrinsic_store_scratch => self.scratch(intr),
            nir_intrinsic_load_front_face => {
                let bit = self.prog.fresh();
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Csrrs.into(),
                    dst: bit,
                    srcs: vec![],
                    swz: vec![],
                    imm: crate::opcodes::CSR_FRONT_FACING,
                });
                let b = self.prog.op0(Op::FcvtSW, vec![bit]);
                self.sel.vec_map.insert(intr.def.index, vec![(b, 0)]);
            }
            nir_intrinsic_terminate
            | nir_intrinsic_demote
            | nir_intrinsic_terminate_if
            | nir_intrinsic_demote_if
                if self.stage == Stage::Fragment =>
            {
                self.discard(intr)
            }
            nir_intrinsic_load_output
                if self.stage == Stage::Fragment
                    && intr.get_const_index(NIR_INTRINSIC_IO_SEMANTICS) >> 14 & 1 != 0 =>
            {
                self.dst_read(intr)
            }
            nir_intrinsic_load_output => {
                let loc = intr.get_const_index(NIR_INTRINSIC_IO_SEMANTICS) & 0x7F;
                match self.outs.stores.get(&loc) {
                    Some(v) => {
                        self.sel.vec_map.insert(intr.def.index, v.clone());
                    }
                    None => self.refuse(format!(
                        "load_output of location {loc} before any store to it"
                    )),
                }
            }
            // Only invalid shaders reach this (atomics
            // without the stores-and-atomics features, say).
            _ => self.refuse(format!("unsupported intrinsic {}", intr.info().name())),
        }
    }

    /// A private array in the lane's spill slots: word w at 16·w from the lane's base.
    unsafe fn scratch(&mut self, intr: &nir_intrinsic_instr) {
        let store = intr.intrinsic == nir_intrinsic_store_scratch;
        let base = self.spill.base.unwrap();
        let off = intr.get_src(store as usize);
        let (addr, imm) = match off.comp_as_uint(0) {
            Some(o) => (base, 4 * o as u32),
            None => {
                let o = self.operand(off.as_def().index, 0);
                let c2 = self.konst(2);
                let s = self.prog.opc(Op::Sll, &[o, (c2, 0)]);
                (self.prog.op0(Op::Add, vec![base, s]), 0)
            }
        };
        let n = if store {
            intr.get_src(0).as_def().num_components
        } else {
            intr.def.num_components
        } as u32;
        // Past the immediate's reach the word's address is added in.
        let (addr, imm) = if imm + 16 * n > 2047 {
            let k = self.konst(imm);
            (self.prog.op0(Op::Add, vec![addr, k]), 0)
        } else {
            (addr, imm)
        };
        if store {
            let v = intr.get_src(0).as_def().index;
            let mask = intr.get_const_index(NIR_INTRINSIC_WRITE_MASK) as u32;
            // SWS as a spill: a helper lane keeps its own array too.
            let sw = if self.stage == Stage::Compute {
                Op::Sw
            } else {
                Op::Sws
            };
            for c in (0..n).filter(|c| mask >> c & 1 != 0) {
                let x = self.operand(v, c as u8);
                self.prog.instrs.push(BorgInstr {
                    mnem: sw.into(),
                    dst: NO_DST,
                    srcs: vec![addr, x.0],
                    swz: vec![0, x.1],
                    imm: imm + 16 * c,
                });
            }
        } else {
            let comps = (0..n)
                .map(|c| {
                    let t = self.prog.fresh();
                    self.prog.instrs.push(BorgInstr {
                        mnem: Op::Lw.into(),
                        dst: t,
                        srcs: vec![addr],
                        swz: vec![0],
                        imm: imm + 16 * c,
                    });
                    (t, 0u8)
                })
                .collect();
            self.sel.vec_map.insert(intr.def.index, comps);
        }
    }

    /// The discard CSR is sticky: the lane keeps running as a helper, its writes dropped.
    unsafe fn discard(&mut self, intr: &nir_intrinsic_instr) {
        let (v, c) = if matches!(
            intr.intrinsic,
            nir_intrinsic_terminate | nir_intrinsic_demote
        ) {
            (self.konst(1), 0)
        } else {
            let d = resolve_vm(&self.sel.vec_map, intr.get_src(0).as_def().index, 0);
            match self.sel.nir.consts.get(&d.0) {
                Some(&b) if !self.sel.vec_map.contains_key(&d.0) => (self.konst(b), 0),
                _ => d,
            }
        };
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Csrrw.into(),
            dst: NO_DST,
            srcs: vec![v],
            swz: vec![c],
            imm: CSR_DISCARD,
        });
    }

    /// A blend's read of the destination: the colour attachment's current value at this pixel,
    /// decoded as its target's format (each target's in turn with several).
    unsafe fn dst_read(&mut self, intr: &nir_intrinsic_instr) {
        let k = ((intr.get_const_index(NIR_INTRINSIC_IO_SEMANTICS) & 0x7F).saturating_sub(4)
            + self
                .scalar_const(intr.get_src(0).as_def().index)
                .unwrap_or(0))
        .min(3) as usize;
        let flags = self.flags;
        if let Some(&t) = self.frag.targets.get(k).filter(|_| flags.multi_target()) {
            self.flags = t;
        }
        self.dst_decode(intr, k);
        self.flags = flags;
    }

    unsafe fn dst_decode(&mut self, intr: &nir_intrinsic_instr, k: usize) {
        let desc = if self.flags.packed() && !self.flags.multi_target() {
            Some(packed_layout(self.flags))
        } else if self.flags.r8_unorm() {
            Some((0, vec![(0usize, 0u32, 8u32)]))
        } else if self.flags.raw_word() {
            Some((3, vec![(0usize, 0u32, 32u32)]))
        } else {
            None
        };
        match desc {
            Some((kind, layout)) if layout.iter().all(|&(_, sh, b)| sh % 32 + b <= 32) => {
                let w0 = self.prog.op0(Op::Tld, vec![]);
                let w1 = if layout.iter().any(|&(_, sh, _)| sh >= 32) {
                    self.prog.op0(Mnem::Tld1, vec![])
                } else {
                    w0
                };
                let zero = self.prog.op0(Op::Sub, vec![w0, w0]);
                let mut rgba: [Option<u32>; 4] = [None; 4];
                for &(comp, sh, bits) in layout.iter() {
                    // A RAW128 slice holds words 0-1 or 2-3: the other slice's are not resident.
                    let w = if sh / 32 % 2 == 1 { w1 } else { w0 };
                    let sh = sh % 32;
                    let mut f = w;
                    if sh != 0 {
                        let s = self.konst(sh);
                        f = self.prog.op0(Op::Srl, vec![f, s]);
                    }
                    if bits < 32 && (kind != 1) && sh + bits < 32 {
                        let m = self.konst((1u32 << bits) - 1);
                        f = self.prog.op0(Op::And, vec![f, m]);
                    }
                    let v = match kind {
                        0 => {
                            let i = self.prog.op0(Op::FcvtSW, vec![f]);
                            let inv = self.konst((1.0f32 / ((1u64 << bits) - 1) as f32).to_bits());
                            self.prog.op0(Op::FmulS, vec![i, inv])
                        }
                        1 => {
                            // Sign-extend the field from the word itself.
                            let up = self.konst(32 - bits - sh);
                            let a = if 32 - bits - sh != 0 {
                                self.prog.op0(Op::Sll, vec![w, up])
                            } else {
                                w
                            };
                            let dn = self.konst(32 - bits);
                            let s = self.prog.op0(Op::Sra, vec![a, dn]);
                            let i = self.prog.op0(Op::FcvtSW, vec![s]);
                            let inv =
                                self.konst((1.0f32 / ((1u64 << (bits - 1)) - 1) as f32).to_bits());
                            self.prog.op0(Op::FmulS, vec![i, inv])
                        }
                        _ => f,
                    };
                    rgba[comp] = Some(v);
                }
                let one = self.konst(1.0f32.to_bits());
                let comp0 = intr.get_const_index(NIR_INTRINSIC_COMPONENT) as usize;
                let nc = intr.def.num_components as usize;
                let comps: Vec<Comp> = (0..nc)
                    .map(|c| {
                        let c = c + comp0;
                        (rgba[c].unwrap_or(if c == 3 { one } else { zero }), 0u8)
                    })
                    .collect();
                self.sel.vec_map.insert(intr.def.index, comps);
            }
            _ if self.flags.half() || self.flags.dst_half() => {
                let nch = self.flags.half_channels();
                let (rgba, zero) = if let Some(c) = self.frag.dst_half[k] {
                    c
                } else {
                    let w0 = self.prog.op0(Op::Tld, vec![]);
                    let w1 = if nch > 2 {
                        self.prog.op0(Mnem::Tld1, vec![])
                    } else {
                        w0
                    };
                    let zero = self.prog.op0(Op::Sub, vec![w0, w0]);
                    let mut rgba: [Option<u32>; 4] = [None; 4];
                    for k in 0..nch {
                        let mut h = if k < 2 { w0 } else { w1 };
                        if k % 2 == 1 {
                            let c16 = self.konst(16);
                            h = self.prog.op0(Op::Srl, vec![h, c16]);
                        }
                        rgba[k] = Some(self.prog.op0(Op::FcvtSH, vec![h]));
                    }
                    self.frag.dst_half[k] = Some((rgba, zero));
                    (rgba, zero)
                };
                let one = self.konst(1.0f32.to_bits());
                let comp0 = intr.get_const_index(NIR_INTRINSIC_COMPONENT) as usize;
                let nc = intr.def.num_components as usize;
                let comps: Vec<Comp> = (0..nc)
                    .map(|c| {
                        let c = c + comp0;
                        (rgba[c].unwrap_or(if c == 3 { one } else { zero }), 0u8)
                    })
                    .collect();
                self.sel.vec_map.insert(intr.def.index, comps);
            }
            _ => eprintln!(
                "borgc: ERROR blending on this attachment format is not implemented \
                (flags {:#x}, target {k}, options {:#x})",
                self.flags.0,
                self.frag.targets.iter().map(|t| t.0).fold(0, |a, t| a ^ t)
            ),
        }
    }

    /// Derivatives across the quad, one instruction per component.
    /// DDX or DDY per component; the fine forms take each lane's own row or column (imm 1).
    unsafe fn derivative(&mut self, intr: &nir_intrinsic_instr, mnem: Op) {
        let fine = matches!(
            intr.intrinsic,
            nir_intrinsic_ddx_fine | nir_intrinsic_ddy_fine
        ) as u32;
        let src = intr.srcs_as_slice()[0].as_def().index;
        let n = intr.def.num_components as usize;
        let raw: Vec<u32> = (0..n)
            .map(|c| {
                let (sd, sc) = resolve_vm(&self.sel.vec_map, src, c as u8);
                let v = self.prog.next_vreg;
                self.prog.next_vreg += 1;
                self.prog.instrs.push(BorgInstr {
                    mnem: mnem.into(),
                    dst: v,
                    srcs: vec![sd],
                    swz: vec![sc],
                    imm: fine,
                });
                v
            })
            .collect();
        let comps: Vec<Comp> = raw.into_iter().map(|v| (v, 0u8)).collect();
        self.sel.vec_map.insert(intr.def.index, comps);
    }

    /// A fragment input: a varying interpolated with the barycentrics, or gl_PointCoord.
    unsafe fn frag_input(&mut self, intr: &nir_intrinsic_instr) {
        let is_pc = intr.intrinsic == nir_intrinsic_load_point_coord;
        let loc = if is_pc {
            25
        } else {
            intr.get_const_index(NIR_INTRINSIC_IO_SEMANTICS) & 0x7F
        };
        let base_index = if loc == 25 {
            self.flags.pntc_base()
        } else {
            4 * loc.wrapping_sub(VARYING_SLOT_VAR0)
                + intr.get_const_index(NIR_INTRINSIC_COMPONENT) as u32
        };
        let centroid =
            !is_pc && self.frag.centroid >> loc.wrapping_sub(VARYING_SLOT_VAR0).min(63) & 1 != 0;
        let noperspective = !is_pc
            && self.frag.noperspective >> loc.wrapping_sub(VARYING_SLOT_VAR0).min(63) & 1 != 0;
        let bary = if centroid {
            self.frag.centroid_bary
        } else if noperspective {
            self.frag.noperspective_bary
        } else {
            [5u8, 6, 7].map(|r| {
                let v = self.prog.next_vreg;
                self.prog.next_vreg += 1;
                let l = self.sys_loc(r);

                self.prog.loc.insert(v, l);
                self.frag.per_pixel_fixed.insert(v);
                v
            })
        };
        let n = intr.def.num_components as usize;
        // Integer varyings are flat (Vulkan): the provoking vertex's bits, not a blend.
        let dtype = if is_pc {
            0x80
        } else {
            intr.get_const_index(NIR_INTRINSIC_DEST_TYPE)
        };
        let flat = dtype != 0 && dtype & 0x80 == 0;
        let comps: Vec<Comp> = (0..n)
            .map(|c| {
                let fattr_rd = self.prog.next_vreg;
                self.prog.next_vreg += 1;
                self.prog.fattr_dsts.insert(fattr_rd);
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Fattr.into(),
                    dst: fattr_rd,
                    srcs: vec![],
                    swz: vec![],
                    imm: base_index + c as u32,
                });
                if flat {
                    let res = self.prog.next_vreg;
                    self.prog.next_vreg += 1;
                    self.prog.instrs.push(BorgInstr {
                        mnem: Op::Or.into(),
                        dst: res,
                        srcs: vec![fattr_rd, fattr_rd],
                        swz: vec![0, 0],
                        imm: 0,
                    });
                    return (res, 0u8);
                }
                // The record holds a0, a1 - a0 and a2 - a0 (sout_varying): v = a0 + l1*d1 + l2*d2.
                let t1 = self.prog.next_vreg;
                self.prog.next_vreg += 1;
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::FmaddS.into(),
                    dst: t1,
                    srcs: vec![bary[1], fattr_rd, fattr_rd],
                    swz: vec![0, 1, 0],
                    imm: 0,
                });
                let res = self.prog.next_vreg;
                self.prog.next_vreg += 1;
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::FmaddS.into(),
                    dst: res,
                    srcs: vec![bary[2], fattr_rd, t1],
                    swz: vec![0, 2, 0],
                    imm: 0,
                });
                (res, 0u8)
            })
            .collect();
        self.sel.vec_map.insert(intr.def.index, comps);
    }

    /// Push constants, from the LS base or, with a buffer in the shader, the heap's push window.
    unsafe fn push_constant(&mut self, intr: &nir_intrinsic_instr) {
        let dyn_off = intr.get_src(0).comp_as_uint(0);
        if let Some(dyn_off) = dyn_off {
            let base = intr.base()
                + dyn_off as i32
                + if self.frag.push_window {
                    PUSH_WINDOW_WORDS as i32 * 4
                } else {
                    0
                };
            let n = intr.def.num_components as usize;
            let comps: Vec<Comp> = (0..n)
                .map(|c| {
                    let byte_off = base + 4 * (c as i32);
                    if byte_off % 4 != 0 {
                        self.refuse(format!(
                            "push constant field at byte {byte_off} is not word-aligned"
                        ));
                    }
                    let word_idx = (byte_off / 4) as u32;
                    // A constant per run (a pinned GPR is clobbered by the fragment pass).
                    let idx_reg = match self.sel.push_const_reg.get(&word_idx) {
                        Some(&r) => r,
                        None => {
                            let r = self.konst(word_idx);
                            self.sel.push_const_reg.insert(word_idx, r);
                            r
                        }
                    };
                    let dst = self.prog.next_vreg;
                    self.prog.next_vreg += 1;
                    self.prog.instrs.push(BorgInstr {
                        mnem: Op::Load.into(),
                        dst,
                        srcs: vec![idx_reg],
                        swz: vec![0],
                        imm: 0,
                    });
                    (dst, 0u8)
                })
                .collect();
            self.sel.vec_map.insert(intr.def.index, comps);
        } else if matches!(self.stage, Stage::Vertex | Stage::Fragment) {
            let o = resolve_vm(&self.sel.vec_map, intr.get_src(0).as_def().index, 0);
            let two = self.konst(2);
            let w = self.prog.next_vreg;
            self.prog.next_vreg += 1;
            self.prog.instrs.push(BorgInstr {
                mnem: Op::Srl.into(),
                dst: w,
                srcs: vec![o.0, two],
                swz: vec![o.1, 0],
                imm: 0,
            });
            let base_word = (intr.base() / 4) as u32
                + if self.frag.push_window {
                    PUSH_WINDOW_WORDS
                } else {
                    0
                };
            let comps: Vec<Comp> = (0..intr.def.num_components as u32)
                .map(|c| {
                    let k = self.konst(base_word + c);
                    let addr = self.prog.next_vreg;
                    self.prog.next_vreg += 1;
                    self.prog.instrs.push(BorgInstr {
                        mnem: Op::Add.into(),
                        dst: addr,
                        srcs: vec![w, k],
                        swz: vec![0, 0],
                        imm: 0,
                    });
                    let dst = self.prog.next_vreg;
                    self.prog.next_vreg += 1;
                    self.prog.instrs.push(BorgInstr {
                        mnem: Op::Load.into(),
                        dst,
                        srcs: vec![addr],
                        swz: vec![0],
                        imm: 0,
                    });
                    (dst, 0u8)
                })
                .collect();
            self.sel.vec_map.insert(intr.def.index, comps);
        } else {
            self.refuse(format!(
                "push constant at base {} read with a dynamic offset",
                intr.base()
            ));
        }
    }

    /// A uniform or storage buffer load, store or atomic, at the binding's base from the draw's
    /// binding table (root table word 3) plus the offset clamped to its limit (robustBufferAccess).
    unsafe fn ssbo(&mut self, intr: &nir_intrinsic_instr) {
        let store = intr.intrinsic == nir_intrinsic_store_ssbo;
        let atomic = matches!(
            intr.intrinsic,
            nir_intrinsic_ssbo_atomic | nir_intrinsic_ssbo_atomic_swap
        );
        let (bsrc, osrc) = if store { (1, 2) } else { (0, 1) };
        let mut bd = resolve_vm(&self.sel.vec_map, intr.get_src(bsrc).as_def().index, 0).0;
        for _ in 0..8 {
            if self.sel.nir.res_binding.contains_key(&bd) {
                break;
            }
            match self.sel.nir.prod.get(&bd) {
                Some((_, srcs)) if !srcs.is_empty() => {
                    bd = resolve_vm(&self.sel.vec_map, srcs[0].0, 0).0
                }
                _ => break,
            }
        }
        let binding = self.sel.nir.res_binding.get(&bd).copied().unwrap_or(0);
        let n = if store {
            intr.get_src(0).num_components() as u32
        } else if atomic {
            1
        } else {
            intr.def.num_components as u32
        };
        let (base, lim) = self.binding_regs(binding);
        // The descriptor's own offset component (a dynamic buffer's) is in the table's base: 0.
        let off_is_descriptor = self
            .vert
            .descriptor_defs
            .contains(&resolve_vm(&self.sel.vec_map, intr.get_src(osrc).as_def().index, 0).0);
        let o = if off_is_descriptor {
            Val::K(0)
        } else {
            self.val(intr.get_src(osrc), 0)
        };
        let a0 = match o {
            Val::K(0) => Val::R(base, 0),
            o => {
                let lim = if n > 1 {
                    self.add(Val::R(lim, 0), Val::K((4 * (n - 1)).wrapping_neg()))
                } else {
                    Val::R(lim, 0)
                };
                let w = self.bin(Op::Minu, o, lim);
                self.add(Val::R(base, 0), w)
            }
        };
        if atomic {
            self.amo(intr, a0, 2);
            return;
        }
        if store {
            for c in (0..n).filter(|c| intr.write_mask() & (1 << c) != 0) {
                let v = self.val(intr.get_src(0), c as u8);
                self.store_at(a0, c, v);
            }
            return;
        }
        let comps = (0..n)
            .map(|c| match self.load_at(a0, c) {
                Val::R(r, k) => (r, k),
                Val::K(_) => unreachable!(),
            })
            .collect();
        self.sel.vec_map.insert(intr.def.index, comps);
    }

    /// A binding's base and offset limit, loaded once in the shader's prologue.
    fn binding_regs(&mut self, slot: u32) -> (u32, u32) {
        if let Some(&r) = self.cs.slots.get(&slot) {
            return r;
        }
        let table = match self.cs.slots.get(&u32::MAX) {
            Some(&(t, _)) => t,
            None => {
                let (root, t) = (self.prog.fresh(), self.prog.fresh());
                self.cs.prologue.push(BorgInstr {
                    mnem: Op::Csrrs.into(),
                    dst: root,
                    srcs: vec![],
                    swz: vec![],
                    imm: crate::opcodes::CSR_ROOT,
                });
                self.cs.prologue.push(BorgInstr {
                    mnem: Op::Lw.into(),
                    dst: t,
                    srcs: vec![root],
                    swz: vec![0],
                    imm: 12,
                });
                self.cs.slots.insert(u32::MAX, (t, 0));
                t
            }
        };
        let (base, lim) = (self.prog.fresh(), self.prog.fresh());
        self.cs.prologue.push(BorgInstr {
            mnem: Op::Lw.into(),
            dst: base,
            srcs: vec![table],
            swz: vec![0],
            imm: 8 * slot,
        });
        self.cs.prologue.push(BorgInstr {
            mnem: Op::Lw.into(),
            dst: lim,
            srcs: vec![table],
            swz: vec![0],
            imm: 8 * slot + 4,
        });
        self.cs.slots.insert(slot, (base, lim));
        (base, lim)
    }

    /// gl_FragCoord.
    unsafe fn frag_coord(&mut self, intr: &nir_intrinsic_instr) {
        let comps: Vec<Comp> = [30u8, 31, 29, 8]
            .iter()
            .map(|&r| {
                let v = self.prog.next_vreg;
                self.prog.next_vreg += 1;
                let l = self.sys_loc(r);

                self.prog.loc.insert(v, l);
                self.frag.per_pixel_fixed.insert(v);
                (v, 0u8)
            })
            .collect();
        self.frag.coord_w = true;
        self.sel.vec_map.insert(intr.def.index, comps);
    }

    /// nir_opt_large_constants' data: a constant offset is immediates, else the 16-byte row
    /// (every element starts one, vec4 layout) by TEX from vertex slot 23 or 41.
    unsafe fn constant_load(&mut self, intr: &nir_intrinsic_instr) {
        let n = intr.def.num_components as usize;
        let base = intr.get_const_index(NIR_INTRINSIC_BASE) as u32;
        if intr.def.bit_size != 32 {
            self.refuse("load_constant of a non-32-bit value");
            return;
        }
        let comps: Vec<Comp> = match intr.get_src(0).comp_as_uint(0) {
            Some(off) => (0..n)
                .map(|c| {
                    let w = self
                        .sel
                        .cdata
                        .get(((base + off as u32) / 4) as usize + c)
                        .copied()
                        .unwrap_or(0);
                    (self.konst(w), 0)
                })
                .collect(),
            None => {
                let (mul, at) = (
                    intr.get_const_index(NIR_INTRINSIC_ALIGN_MUL) as u32,
                    intr.get_const_index(NIR_INTRINSIC_ALIGN_OFFSET) as u32,
                );
                let c0 = (base + at) % 16 / 4;
                if mul % 16 != 0 || c0 as usize + n > 4 {
                    self.refuse("load_constant across a 16-byte row");
                    return;
                }
                let o = resolve_vm(&self.sel.vec_map, intr.get_src(0).as_def().index, 0);
                let four = self.konst(4);
                let mut row = self.prog.fresh();
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Srl.into(),
                    dst: row,
                    srcs: vec![o.0, four],
                    swz: vec![o.1, 0],
                    imm: 0,
                });
                if base / 16 != 0 {
                    let k = self.konst(base / 16);
                    let r = self.prog.fresh();
                    self.prog.instrs.push(BorgInstr {
                        mnem: Op::Add.into(),
                        dst: r,
                        srcs: vec![row, k],
                        swz: vec![0, 0],
                        imm: 0,
                    });
                    row = r;
                }
                let slot = if self.stage == Stage::Vertex { 23 } else { 41 };
                let ctl = self.konst((1 << 16) | (128 + slot));
                let f = self.prog.fresh();
                let l = self.sys_loc(30);

                self.prog.loc.insert(f, l);
                if self.stage == Stage::Fragment {
                    self.frag.per_pixel_fixed.insert(f);
                }
                let zero = self.prog.fresh();
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Sub.into(),
                    dst: zero,
                    srcs: vec![f, f],
                    swz: vec![0, 0],
                    imm: 0,
                });
                let t = self.prog.fresh();
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Tex.into(),
                    dst: t,
                    srcs: vec![row, zero, ctl],
                    swz: vec![0, 0, 0],
                    imm: 0,
                });
                self.prog.tex_dsts.insert(t);
                (0..n as u8)
                    .map(|c| {
                        let m = self.prog.fresh();
                        let k = c0 as u8 + c;
                        self.prog.instrs.push(BorgInstr {
                            mnem: Op::Or.into(),
                            dst: m,
                            srcs: vec![t, t],
                            swz: vec![k, k],
                            imm: 0,
                        });
                        (m, 0)
                    })
                    .collect()
            }
        };
        self.sel.vec_map.insert(intr.def.index, comps);
    }

    /// A vertex input in the fixed layout: four words per vertex at word 16 + 144 * location.
    unsafe fn vertex_input(&mut self, intr: &nir_intrinsic_instr) {
        const VERT_ATTRIB_GENERIC0: u32 = 15;
        let loc = intr.get_const_index(NIR_INTRINSIC_IO_SEMANTICS) & 0x7F;
        let base_words = 16 + 144 * loc.wrapping_sub(VERT_ATTRIB_GENERIC0) as i32;
        if base_words >= 0 {
            let n = intr.def.num_components as usize;
            let addr = self.load_address(base_words, 4, n);
            let comps = self.load_words(addr, n, base_words, 4);
            self.sel.vec_map.insert(intr.def.index, comps);
        }
    }

    /// The first word's address: a constant, the last constant load's continuation, or
    /// vertex index * stride + base.
    fn load_address(&mut self, base_words: i32, stride_words: i32, n: usize) -> u32 {
        match (stride_words, self.sel.const_addr_chain) {
            (0, Some((next, a))) if next == base_words => a,
            (0, _) if self.stage != Stage::Vertex && base_words > 0 => {
                self.konst(base_words as u32)
            }
            (0, _) if self.stage != Stage::Vertex => self.konst(base_words as u32),
            // A single constant word: the address is a constant, no chain.
            (0, _) if n == 1 => self.konst(base_words as u32),
            _ => {
                let vid = match self.vert.vertex_id_def {
                    Some(v) => v,
                    None => {
                        let v = self.prog.next_vreg;
                        self.prog.next_vreg += 1;
                        let l = self.sys_loc(30);

                        self.prog.loc.insert(v, l);
                        v
                    }
                };
                let stride_v = self.konst(stride_words as u32);
                let tmp = self.prog.next_vreg;
                self.prog.next_vreg += 1;
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Mul.into(),
                    dst: tmp,
                    srcs: vec![vid, stride_v],
                    swz: vec![0, 0],
                    imm: 0,
                });
                let base_v = self.konst(base_words as u32);
                let a = self.prog.next_vreg;
                self.prog.next_vreg += 1;
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Add.into(),
                    dst: a,
                    srcs: vec![tmp, base_v],
                    swz: vec![0, 0],
                    imm: 0,
                });
                a
            }
        }
    }

    /// `n` consecutive words from `addr`; a constant load leaves its continuation for the next.
    fn load_words(&mut self, addr: u32, n: usize, base_words: i32, stride_words: i32) -> Vec<Comp> {
        let mut cur = addr;
        let comps: Vec<Comp> = (0..n)
            .map(|c| {
                let dst = self.prog.next_vreg;
                self.prog.next_vreg += 1;
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Load.into(),
                    dst,
                    srcs: vec![cur],
                    swz: vec![0],
                    imm: 0,
                });
                if c + 1 < n {
                    let one_v = self.konst(1);
                    let next_a = self.prog.next_vreg;
                    self.prog.next_vreg += 1;
                    self.prog.instrs.push(BorgInstr {
                        mnem: Op::Add.into(),
                        dst: next_a,
                        srcs: vec![cur, one_v],
                        swz: vec![0, 0],
                        imm: 0,
                    });
                    cur = next_a;
                }
                (dst, 0u8)
            })
            .collect();
        if stride_words == 0 && n > 1 {
            let one_v = self.konst(1);
            let past = self.prog.next_vreg;
            self.prog.next_vreg += 1;
            self.prog.instrs.push(BorgInstr {
                mnem: Op::Add.into(),
                dst: past,
                srcs: vec![cur, one_v],
                swz: vec![0, 0],
                imm: 0,
            });
            self.sel.const_addr_chain = Some((base_words + n as i32, past));
        }
        comps
    }

    /// An output store: position, varyings, colour targets.
    unsafe fn store_output(&mut self, intr: &nir_intrinsic_instr) {
        let mut loc = intr.get_const_index(NIR_INTRINSIC_IO_SEMANTICS) & 0x7F;
        // An element of a colour output array: its own target.
        if self.stage == Stage::Fragment && loc >= 4 {
            loc += self
                .scalar_const(intr.get_src(1).as_def().index)
                .unwrap_or(0);
        }
        let src = intr.get_src(0).as_def().index;
        let ncomp = intr.get_src(0).num_components() as usize;
        self.output_consts(src, ncomp);
        let comps: Vec<Comp> = (0..ncomp)
            .map(|c| resolve_vm(&self.sel.vec_map, src, c as u8))
            .collect();
        if self.stage == Stage::Vertex && loc == VARYING_SLOT_POS {
            self.store_position(&comps);
        } else if self.stage == Stage::Fragment && loc == FRAG_RESULT_DEPTH {
            let v = comps[0];
            self.outs.depth = Some(v);
            self.outs.roots.push(v.0);
        } else if self.stage == Stage::Fragment && loc == FRAG_RESULT_SAMPLE_MASK {
            let v = comps[0];
            self.outs.mask = Some(v);
            self.outs.roots.push(v.0);
        } else if self.stage == Stage::Fragment && loc == FRAG_RESULT_STENCIL {
            self.sel.skipped.push("stencil export");
        } else if self.stage == Stage::Fragment
            && self.flags.multi_target()
            && (4..8).contains(&loc)
        {
            let first = intr.get_const_index(NIR_INTRINSIC_COMPONENT) as usize;
            for (c, &v) in comps.iter().enumerate().filter(|&(c, _)| first + c < 4) {
                self.outs.mrt[(loc - 4) as usize][first + c] = Some(v);
            }
        } else if self.stage == Stage::Fragment {
            self.store_colour(intr, &comps);
        } else if self.stage == Stage::Vertex && loc == 12 {
            self.outs.psize = comps.first().copied(); // VARYING_SLOT_PSIZ
        } else if loc < VARYING_SLOT_VAR0 {
            // gl_PointSize and the other built-in outputs: triangles ignore them.
        } else {
            self.store_varying(intr, loc, &comps);
        }
        self.outs.stores.insert(loc, comps);
    }

    /// A scalar constant stored directly has no register yet: give it a constant.
    fn output_consts(&mut self, src: u32, ncomp: usize) {
        for c in 0..ncomp {
            let d = resolve_vm(&self.sel.vec_map, src, c as u8).0;
            let bits = match self.sel.nir.consts.get(&d) {
                Some(&b) if !self.sel.vec_map.contains_key(&d) => b,
                _ => continue,
            };
            let v = self.konst(bits);
            self.sel.vec_map.insert(d, vec![(v, 0u8)]);
        }
    }

    /// gl_Position.
    fn store_position(&mut self, comps: &[Comp]) {
        for (c, &v) in comps.iter().enumerate().take(4) {
            self.outs.pos[c] = Some(v);
            self.outs.roots.push(v.0);
        }
    }

    /// The colour output's components, up to the ones the target stores.
    unsafe fn store_colour(&mut self, intr: &nir_intrinsic_instr, comps: &[Comp]) {
        let ncomp2 = if self.frag.alpha || self.flags.bytes_packed() {
            4
        } else {
            3
        };
        let first = intr.get_const_index(NIR_INTRINSIC_COMPONENT) as usize;
        for (c, &v) in comps
            .iter()
            .enumerate()
            .filter(|&(c, _)| first + c < ncomp2)
        {
            self.outs.frag[first + c] = Some(v);
            self.outs.roots.push(v.0);
        }
    }

    /// A varying, one SOUT per component; a smooth one through sout_varying.
    unsafe fn store_varying(&mut self, intr: &nir_intrinsic_instr, loc: u32, comps: &[Comp]) {
        let base_index = 4 * loc.wrapping_sub(VARYING_SLOT_VAR0)
            + intr.get_const_index(NIR_INTRINSIC_COMPONENT) as u32;
        for (c, &(vd0, vc)) in comps.iter().enumerate() {
            let mut vd = vd0;
            // SOUT stores a whole register: a block element (a texture result) needs a copy.
            if vc != 0 {
                // An integer add keeps the bits of an integer
                // constant (a float move changes a NaN or denormal).
                let cx = &mut *self.cx;
                let r30 = cx.sys_loc(30);
                let zero = cx.consts.cp.zero(&mut cx.prog, r30);
                let out = self.prog.next_vreg;
                self.prog.next_vreg += 1;
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Add.into(),
                    dst: out,
                    srcs: vec![zero, vd],
                    swz: vec![0, vc],
                    imm: 0,
                });
                vd = out;
            }
            let index = base_index + c as u32;
            if index >= 256 {
                self.refuse(format!("SOUT index {index} does not fit a byte"));
            }
            if self.vert.flat_out >> loc.wrapping_sub(VARYING_SLOT_VAR0).min(63) & 1 != 0 {
                // A flat input reads the provoking vertex, corner 0, alone.
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Sout.into(),
                    dst: NO_DST,
                    srcs: vec![vd],
                    swz: vec![0],
                    imm: index | 1 << 8,
                });
                self.outs.roots.push(vd);
            } else {
                self.sout_varying(vd, index);
            }
        }
    }

    /// A loop runs while EXANY sees an alive lane: `go` masks one trip, a jump clears it. In a
    /// uniform loop the pushes of `go` are branches (imm 1).
    fn loop_mark(
        &mut self,
        mnem: Mnem,
        id: usize,
        (alive, go, any): (u32, u32, u32),
        uniform: bool,
    ) {
        let one = if mnem == Mnem::LoopHead {
            self.konst(1)
        } else {
            0
        };
        let i = |mnem: Mnem, dst: u32, srcs: Vec<u32>, swz: Vec<u8>| BorgInstr {
            mnem,
            dst,
            srcs,
            swz,
            imm: 0,
        };
        let label = BorgInstr {
            mnem: Mnem::Label,
            dst: NO_DST,
            srcs: vec![],
            swz: vec![],
            imm: id as u32,
        };
        let seq = match mnem {
            Mnem::LoopHead => vec![
                i(Op::Or.into(), alive, vec![one, one], vec![0, 0]),
                label,
                i(Op::Or.into(), go, vec![alive, alive], vec![0, 0]),
                BorgInstr {
                    imm: uniform as u32,
                    ..i(Op::Expush.into(), NO_DST, vec![go], vec![0])
                },
            ],
            Mnem::LoopEnd => vec![
                i(Op::Expop.into(), NO_DST, vec![], vec![]),
                i(Op::Expush.into(), NO_DST, vec![alive], vec![0]),
                i(Op::Exany.into(), any, vec![], vec![]),
                i(Op::Expop.into(), NO_DST, vec![], vec![]),
                BorgInstr {
                    mnem: Op::Brnz.into(),
                    dst: NO_DST,
                    srcs: vec![any],
                    swz: vec![0],
                    imm: id as u32,
                },
            ],
            _ => vec![BorgInstr {
                imm: uniform as u32,
                ..i(Op::Expush.into(), NO_DST, vec![go], vec![0])
            }],
        };
        self.prog.instrs.extend(seq);
    }

    /// Selects Borg instructions for the entry function in virtual registers, one NIR instruction
    /// at a time.
    pub unsafe fn select_entry(&mut self, entry: *mut nir_function_impl) {
        let mut cf_marks: crate::HashMap<usize, Vec<CfMark>> = crate::HashMap::default();
        let mut loops = crate::cf::Loops::default();
        // A quad may hold several workgroups, and lanes load at different times.
        nir_divergence_analysis_impl(
            entry,
            nir_divergence_multiple_workgroup_per_compute_subgroup
                | nir_divergence_uniform_load_tears,
        );
        collect_cf_marks((*entry).iter_body(), &mut cf_marks, &mut loops, None);
        if loops.count > 256 {
            loops.err = Some(format!("{} loops; labels are 8 bits", loops.count));
        }
        if let Some(e) = loops.err.take() {
            self.refuse(e);
        }
        // A vertex shader computes its zero once (consts.rs):
        // here, before a branch could mask lanes off.
        if self.stage == Stage::Vertex {
            self.konst(0);
        }
        // Per loop: lanes still looping, lanes going round this time, and whether any lane is.
        let lv: Vec<(u32, u32, u32)> = (0..loops.count)
            .map(|_| (self.prog.fresh(), self.prog.fresh(), self.prog.fresh()))
            .collect();
        let (redirect, phi_copies) = self.phi_webs(entry);
        for block in (*entry).iter_blocks() {
            let key = block as *const nir_block as usize;
            // A chained address is only valid in the lanes of the block that computed it.
            self.sel.const_addr_chain = None;
            self.sel.cond_int.clear();
            if let Some(ms) = cf_marks.get(&key) {
                self.block_marks(ms, &lv, &loops);
            }
            let mut jump = None;
            for instr in block.iter_instr_list() {
                if let Some(j) = instr.as_jump() {
                    if let Some(&id) = loops.jumps.get(&key) {
                        jump = Some(self.jump(j, id, lv[id]));
                    }
                    continue;
                }
                self.select_instr(instr, &redirect);
            }
            if let Some(c) = phi_copies.get(&key) {
                self.parallel_copy(c);
            }
            // After the copies, so the block's last run stays as it was.
            self.prog.instrs.extend(jump);
        }
        if self.stage == Stage::Compute {
            crate::cf::skip_idle_sides(&mut self.prog, 16);
        }
    }

    /// A phi web is a register per component: its phis read it, its other values are written
    /// to it, and a source outside it is copied at the end of the predecessor. Returns the web
    /// register of each member that is not a phi, and each predecessor block's copies.
    unsafe fn phi_webs(
        &mut self,
        entry: *mut nir_function_impl,
    ) -> (HashMap<u32, Vec<u32>>, HashMap<usize, Vec<(u32, u32, u8)>>) {
        let webs = crate::phis::Webs::new(entry);
        let mut web_regs: HashMap<usize, Vec<u32>> = HashMap::default();
        let mut redirect: HashMap<u32, Vec<u32>> = HashMap::default();
        for (k, members) in webs.webs.iter().enumerate() {
            if !members
                .iter()
                .any(|&d| (*d).parent_instr().as_phi().is_some())
            {
                continue;
            }
            let regs: Vec<u32> = (0..(*members[0]).num_components)
                .map(|_| self.prog.fresh())
                .collect();
            for &d in members {
                if (*d).parent_instr().as_phi().is_some() {
                    self.sel
                        .vec_map
                        .insert((*d).index, regs.iter().map(|&r| (r, 0)).collect());
                } else {
                    redirect.insert((*d).index, regs.clone());
                }
            }
            web_regs.insert(k, regs);
        }
        let mut phi_copies: HashMap<usize, Vec<(u32, u32, u8)>> = HashMap::default();
        for block in (*entry).iter_blocks() {
            for phi in block.iter_instr_list().map_while(|i| i.as_phi()) {
                let regs = &web_regs[&webs.of[&phi.def.index]];
                for s in phi.iter_srcs() {
                    let pred = phi_copies
                        .entry(s.pred() as *const nir_block as usize)
                        .or_default();
                    pred.extend(
                        regs.iter()
                            .enumerate()
                            .map(|(c, &d)| (d, s.src.as_def().index, c as u8)),
                    );
                }
            }
        }
        (redirect, phi_copies)
    }

    /// A block's control-flow markers: the loop marks,
    /// and EXPUSH/EXELSE/EXPOP with their conditions.
    unsafe fn block_marks(
        &mut self,
        ms: &[CfMark],
        lv: &[(u32, u32, u32)],
        loops: &crate::cf::Loops,
    ) {
        for m in ms {
            if let Some(id) = m.lp {
                self.loop_mark(m.mnem, id, lv[id], loops.uniform[id]);
                continue;
            }
            // A compare's integer serves as well as its float: EXPUSH and BEQ test for zero.
            let cond = m
                .cond
                .map(|c| match self.sel.nir.consts.get(&c) {
                    Some(&b) if !self.sel.vec_map.contains_key(&c) => (self.konst(b), 0),
                    _ => resolve_vm(&self.sel.vec_map, c, 0),
                })
                .map(|c| {
                    self.sel
                        .int_bool
                        .get(&c.0)
                        .copied()
                        .filter(|_| c.1 == 0)
                        .unwrap_or(c)
                });
            self.prog.instrs.push(BorgInstr {
                mnem: m.mnem,
                dst: NO_DST,
                srcs: cond.map(|c| vec![c.0]).unwrap_or_default(),
                swz: cond.map(|c| vec![c.1]).unwrap_or_default(),
                imm: m.uniform as u32,
            });
        }
    }

    /// A break or continue: clears the loop's lane masks; the jump goes after the phi copies.
    fn jump(&mut self, j: &nir_jump_instr, id: usize, lv: (u32, u32, u32)) -> BorgInstr {
        let (alive, go, _) = lv;
        let zero = self.konst(0);
        let (clear, mnem) = if j.type_ == nir_jump_break {
            (vec![alive, go], Mnem::Break)
        } else {
            (vec![go], Mnem::Continue)
        };
        for d in clear {
            self.prog.instrs.push(BorgInstr {
                mnem: Op::Or.into(),
                dst: d,
                srcs: vec![zero, zero],
                swz: vec![0, 0],
                imm: 0,
            });
        }
        BorgInstr {
            mnem,
            dst: NO_DST,
            srcs: vec![],
            swz: vec![],
            imm: id as u32,
        }
    }

    /// Selects one NIR instruction; a phi web member is then written to its web's register.
    unsafe fn select_instr(&mut self, instr: &nir_instr, redirect: &HashMap<u32, Vec<u32>>) {
        let (start, base) = (self.prog.instrs.len(), self.prog.next_vreg);
        if let Some(alu) = instr.as_alu() {
            self.alu(alu);
        } else if let Some(intr) = instr.as_intrinsic() {
            self.intrinsic(intr);
        } else if let Some(tex) = instr.as_tex() {
            if self.stage == Stage::Compute && !tex_op_ok(tex.op, self.stage) {
                self.sel.skipped.push("tex");
                return;
            }
            self.tex(tex);
        } else if let Some(lc) = instr.as_load_const() {
            self.load_const(lc);
        } else if let Some(u) = instr.as_undef() {
            self.undef(u);
        }
        let def = nir_instr_def(instr as *const nir_instr as *mut nir_instr);
        if let Some(regs) = def.as_ref().and_then(|d| redirect.get(&d.index)) {
            self.into_web((*def).index, regs, start, base);
        }
    }
    /// A value of a phi web, selected from `start` with registers from `base`: its own register
    /// becomes the web's, or it is copied there when it is shared or a result block.
    fn into_web(&mut self, d: u32, regs: &[u32], start: usize, base: u32) {
        // Together: a vec's sources can be this web's own registers (t = t.zyx).
        let mut copies = vec![];
        for (c, &w) in regs.iter().enumerate() {
            let (v, vc) = self.operand(d, c as u8);
            let fixed = self.prog.tex_dsts.contains(&v)
                || self.prog.fattr_dsts.contains(&v)
                || self.prog.loc.contains_key(&v);
            let cached =
                self.consts.cp.zero == Some(v) || self.sel.push_const_reg.values().any(|&r| r == v);
            let own = (v == d || v >= base)
                && self.prog.instrs[start..]
                    .iter()
                    .filter(|i| i.dst == v)
                    .count()
                    == 1;
            if vc == 0 && own && !fixed && !cached {
                for i in &mut self.prog.instrs[start..] {
                    if i.dst == v {
                        i.dst = w;
                    }
                    i.srcs.iter_mut().filter(|s| **s == v).for_each(|s| *s = w);
                }
            } else {
                copies.push((w, (v, vc)));
            }
        }
        for (dst, (v, c)) in crate::block::sequence_copies(copies, &mut || self.prog.fresh()) {
            self.prog.instrs.push(BorgInstr {
                mnem: Op::Or.into(),
                dst,
                srcs: vec![v, v],
                swz: vec![c, c],
                imm: 0,
            });
        }
        self.sel
            .vec_map
            .insert(d, regs.iter().map(|&w| (w, 0)).collect());
        self.sel.const_addr_chain = None;
    }
    /// Phi copies on one edge: the pairs (destination, source) as one sequence of copies.
    fn parallel_copy(&mut self, copies: &[(u32, u32, u8)]) {
        let pairs = copies
            .iter()
            .map(|&(d, s, c)| (d, self.operand(s, c)))
            .collect();
        for (dst, (v, c)) in crate::block::sequence_copies(pairs, &mut || self.prog.fresh()) {
            self.prog.instrs.push(BorgInstr {
                mnem: Op::Or.into(),
                dst,
                srcs: vec![v, v],
                swz: vec![c, c],
                imm: 0,
            });
        }
    }
}

impl ShaderState {
    /// x0, the zero register of ISA v2 instructions (only they may read it).
    pub(crate) fn x0(&mut self) -> Comp {
        let z = *self.prog.x0.get_or_insert_with(|| self.prog.next_vreg);
        if z == self.prog.next_vreg {
            self.prog.next_vreg += 1;
        }
        self.prog.loc.insert(z, Loc::Fixed(0));
        (z, 0)
    }

    /// Where ISA v1's role register `r` lives in this stage: the CSR that holds the system value,
    /// or the register itself where no CSR does.
    pub(crate) fn sys_loc(&self, r: u8) -> Loc {
        use crate::opcodes::{CSR_BARY0, CSR_FRAG_X, CSR_LOCAL_INDEX, CSR_VERTEX_INDEX};
        let csr = match (self.stage, r) {
            (Stage::Fragment, 30 | 31) => Some(CSR_FRAG_X + r as u32 - 30),
            (Stage::Fragment, 29) => Some(CSR_FRAG_X + 2),
            (Stage::Fragment, 8) => Some(CSR_FRAG_X + 3),
            (Stage::Fragment, 5..=7) => Some(CSR_BARY0 + r as u32 - 5),
            (Stage::Vertex, 30 | 31) => Some(CSR_VERTEX_INDEX + r as u32 - 30),
            (Stage::Compute, 30 | 31) => Some(CSR_LOCAL_INDEX + r as u32 - 30),
            _ => None,
        };
        csr.map_or(Loc::Fixed(r), Loc::Csr)
    }

    /// a == b as an integer 0 or 1: SLTIU 1 of their XOR (RISC-V's seqz), XORI with a small
    /// constant, or of one against 0.
    pub(crate) fn iseq(&mut self, a: Comp, b: Comp) -> Comp {
        let small = |b: Option<u32>| b.filter(|&b| (b as i32) >= -2048 && (b as i32) < 2048);
        let x = match (small(self.bits_of(a.0)), small(self.bits_of(b.0))) {
            (_, Some(0)) => a,
            (Some(0), _) => b,
            (_, Some(k)) | (Some(k), None) => {
                let x = if small(self.bits_of(b.0)).is_some() {
                    a
                } else {
                    b
                };
                let d = self.prog.fresh();
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Xori.into(),
                    dst: d,
                    srcs: vec![x.0],
                    swz: vec![x.1],
                    imm: k & 0xFFF,
                });
                (d, 0)
            }
            (None, None) => self.prog.pair(Op::Xor, a, b),
        };
        let d = self.prog.fresh();
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Sltiu.into(),
            dst: d,
            srcs: vec![x.0],
            swz: vec![x.1],
            imm: 1,
        });
        (d, 0)
    }

    /// 1.0 where x is above zero, else 0.0: a float is, exactly when its bits as a signed word are
    /// (SLT x0 < x, then I2F).
    pub(crate) fn fstep_into(&mut self, dst: u32, x: Comp) {
        let (z, t) = (self.x0().0, self.prog.fresh());
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Slt.into(),
            dst: t,
            srcs: vec![z, x.0],
            swz: vec![0, x.1],
            imm: 0,
        });
        self.prog.instrs.push(BorgInstr {
            mnem: Op::FcvtSW.into(),
            dst,
            srcs: vec![t],
            swz: vec![0],
            imm: 0,
        });
    }

    pub(crate) fn fstep(&mut self, x: Comp) -> u32 {
        let d = self.prog.fresh();
        self.fstep_into(d, x);
        d
    }

    /// Varying `index` of the three corners as a0, a1 - a0 and a2 - a0: the corners are lanes 0-2,
    /// so the coarse derivatives are the differences, and a constant interpolates exactly.
    pub(crate) fn sout_varying(&mut self, v: u32, index: u32) {
        let dx = self.prog.op0(Op::Ddx, vec![v]);
        let dy = self.prog.op0(Op::Ddy, vec![v]);
        for (src, corner) in [(v, 1 << 8), (dx, 2 << 8), (dy, 3 << 8)] {
            self.prog.instrs.push(BorgInstr {
                mnem: Op::Sout.into(),
                dst: NO_DST,
                srcs: vec![src],
                swz: vec![0],
                imm: index | corner,
            });
            self.outs.roots.push(src);
        }
    }

    pub fn log_uniformity(&self) {
        let uniform_roots: crate::HashSet<u32> = self
            .prog
            .loc
            .iter()
            .filter_map(|(&v, u)| match u {
                Loc::Fixed(_) | Loc::Csr(_) if !self.frag.per_pixel_fixed.contains(&v) => Some(v),
                _ => None,
            })
            .collect();
        let uniform = classify_uniform(&self.prog.instrs, &uniform_roots);
        if crate::config::env().dump_isa {
            let n_uniform = self
                .prog
                .instrs
                .iter()
                .filter(|i| uniform.contains(&i.dst))
                .count();
            eprintln!(
                "borgc: uniformity — {} of {} instr(s) are primitive-uniform (hoistable)",
                n_uniform,
                self.prog.instrs.len()
            );
            for i in &self.prog.instrs {
                if uniform.contains(&i.dst) {
                    let s: Vec<String> = i.srcs.iter().map(|v| format!("v{v}")).collect();
                    eprintln!("borgc:   [uniform] {} v{}, {}", i.mnem, i.dst, s.join(", "));
                }
            }
        }
    }

    /// Varying `index` at the pixel, perspective-correct with r5-r7.
    pub(crate) fn interpolated(&mut self, index: u32) -> u32 {
        let bary = [5u8, 6, 7].map(|r| {
            let v = self.prog.fresh();
            let l = self.sys_loc(r);

            self.prog.loc.insert(v, l);
            self.frag.per_pixel_fixed.insert(v);
            v
        });
        let a = self.prog.fresh();
        self.prog.fattr_dsts.insert(a);
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Fattr.into(),
            dst: a,
            srcs: vec![],
            swz: vec![],
            imm: index,
        });
        let t1 = self.prog.op(Op::FmaddS, vec![bary[1], a, a], vec![0, 1, 0]);
        self.prog
            .op(Op::FmaddS, vec![bary[2], a, t1], vec![0, 2, 0])
    }

    /// gl_Position through out_pos0..out_pos3.
    pub fn csr_vert_outputs(&mut self) {
        for c in 0..4 {
            if let Some((v, comp)) = self.outs.pos[c] {
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Csrrw.into(),
                    dst: NO_DST,
                    srcs: vec![v],
                    swz: vec![comp],
                    imm: CSR_OUT_POS0 + c as u32,
                });
            }
        }
    }

    /// ISA v2 (B8 step 8): each fragment output also through its CSR, out_c0..out_c3.
    pub fn csr_frag_outputs(&mut self) {
        for c in 0..4 {
            if let Some((v, comp)) = self.outs.frag[c] {
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Csrrw.into(),
                    dst: NO_DST,
                    srcs: vec![v],
                    swz: vec![comp],
                    imm: CSR_OUT_C0 + c as u32,
                });
            }
        }
        for (o, csr) in [
            (self.outs.depth, CSR_OUT_DEPTH),
            (self.outs.mask, CSR_SAMPLE_MASK),
        ] {
            if let Some((v, comp)) = o {
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Csrrw.into(),
                    dst: NO_DST,
                    srcs: vec![v],
                    swz: vec![comp],
                    imm: csr,
                });
            }
        }
    }

    /// Gives each fragment output a register of its own where the value lives elsewhere (a
    /// uniform, a TEX or FATTR result block), so it can be placed in the output register.
    pub unsafe fn copy_frag_outputs(&mut self) {
        let mut seen = crate::HashSet::default();
        for c in 0..4 {
            let Some((v, comp)) = self.outs.frag[c] else {
                continue;
            };
            // A TEX result block (r20-r23) or FATTR block is not the output register: copy that
            // too; so is a value that already is another channel's output.
            if seen.insert(v)
                && self.prog.instrs.iter().any(|i| i.dst == v)
                && !self.prog.tex_dsts.contains(&v)
                && !self.prog.fattr_dsts.contains(&v)
            {
                continue;
            }
            let out = self.prog.next_vreg;
            self.prog.next_vreg += 1;
            if self.prog.tex_dsts.contains(&v) || self.prog.fattr_dsts.contains(&v) {
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Or.into(),
                    dst: out,
                    srcs: vec![v, v],
                    swz: vec![comp, comp],
                    imm: 0,
                });
            } else {
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Fmov.into(),
                    dst: out,
                    srcs: vec![v],
                    swz: vec![comp],
                    imm: 0,
                });
            }
            self.outs.frag[c] = Some((out, 0));
            self.prog.out_roots.push(out);
        }
    }

    /// Barycentrics inside both the pixel and the triangle: the centre's when the centre is inside
    /// all three edges, else the first covered sample's (`Ek` there, normalized).
    pub(crate) fn centroid_barycentrics(&mut self) -> [u32; 3] {
        let fixed = |st: &mut Self, r: u8| {
            let v = st.prog.fresh();
            let l = st.sys_loc(r);
            st.prog.loc.insert(v, l);
            st.frag.per_pixel_fixed.insert(v);
            v
        };
        let one = self.konst(1.0f32.to_bits());
        let not = |st: &mut Self, x: u32| {
            let n = st.prog.op0(Op::Fneg, vec![x]);
            st.prog.op0(Op::FaddS, vec![one, n])
        };
        // Inside by the barycentrics (r5-r7): the planes' sign depends on the winding.
        let lam = [5u8, 6, 7].map(|r| fixed(self, r));
        let mut rest = one;
        for &lk in &lam {
            let n = self.prog.op0(Op::Fneg, vec![lk]);
            let out = self.fstep((n, 0));
            let inn = not(self, out);
            rest = self.prog.op0(Op::FmulS, vec![rest, inn]);
        }
        rest = not(self, rest);
        let outside = rest;
        let mask = self.prog.fresh();
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Csrrs.into(),
            dst: mask,
            srcs: vec![],
            swz: vec![],
            imm: crate::opcodes::CSR_SAMPLE_MASK,
        });
        let bit1 = self.konst(1);
        let (mut ox, mut oy) = (None, None);
        for (i, (x, y)) in [
            (-0.125f32, -0.375f32),
            (0.375, -0.125),
            (-0.375, 0.125),
            (0.125, 0.375),
        ]
        .into_iter()
        .enumerate()
        {
            let shifted = if i == 0 {
                mask
            } else {
                let k = self.konst(i as u32);
                self.prog.op0(Op::Srl, vec![mask, k])
            };
            let b = self.prog.op0(Op::And, vec![shifted, bit1]);
            let b = self.prog.op0(Op::FcvtSW, vec![b]);
            let w = self.prog.op0(Op::FmulS, vec![b, rest]);
            if i < 3 {
                let nb = not(self, b);
                rest = self.prog.op0(Op::FmulS, vec![rest, nb]);
            }
            let (kx, ky) = (self.konst(x.to_bits()), self.konst(y.to_bits()));
            ox = Some(match ox {
                None => self.prog.op0(Op::FmulS, vec![w, kx]),
                Some(o) => self.prog.op0(Op::FmaddS, vec![w, kx, o]),
            });
            oy = Some(match oy {
                None => self.prog.op0(Op::FmulS, vec![w, ky]),
                Some(o) => self.prog.op0(Op::FmaddS, vec![w, ky, o]),
            });
        }
        // The planes at the sample, from the record as the raster ROM evaluates them.
        let (px, py) = (fixed(self, 30), fixed(self, 31));
        let x = self.prog.op0(Op::FaddS, vec![px, ox.unwrap()]);
        let y = self.prog.op0(Op::FaddS, vec![py, oy.unwrap()]);
        let es = [0u8, 1, 2].map(|k| {
            let (a, b, c) = (
                self.record_word(3 * k),
                self.record_word(3 * k + 1),
                self.record_word(3 * k + 2),
            );
            let t = self.prog.op0(Op::FmaddS, vec![b, y, c]);
            self.prog.op0(Op::FmaddS, vec![a, x, t])
        });
        let s01 = self.prog.op0(Op::FaddS, vec![es[0], es[1]]);
        let sum = self.prog.op0(Op::FaddS, vec![s01, es[2]]);
        // One Newton step, as the raster ROM's:
        // 1 - l1 - l2 must not dip below 0 inside the triangle.
        let r = self.prog.op0(Op::Frcp, vec![sum]);
        let ns = self.prog.op0(Op::Fneg, vec![sum]);
        let err = self.prog.op0(Op::FmaddS, vec![ns, r, one]);
        let r = self.prog.op0(Op::FmaddS, vec![r, err, r]);
        // A centre inside keeps the raster ROM's barycentrics bit for bit.
        [0usize, 1, 2].map(|k| {
            let c = self.prog.op0(Op::FmulS, vec![es[k], r]);
            let nl = self.prog.op0(Op::Fneg, vec![lam[k]]);
            let d = self.prog.op0(Op::FaddS, vec![c, nl]);
            self.prog.op0(Op::FmaddS, vec![outside, d, lam[k]])
        })
    }

    /// Screen-space barycentrics `lk wk / sum(lj wj)` from the perspective-correct ones (r5-r7).
    /// The corners' w, up to a common factor, is the last row of the planes' inverse:
    /// `wk ~ a(k+1) b(k+2) - b(k+1) a(k+2)`.
    pub(crate) fn noperspective_barycentrics(&mut self) -> [u32; 3] {
        let lam = [5u8, 6, 7].map(|r| {
            let v = self.prog.fresh();
            let l = self.sys_loc(r);

            self.prog.loc.insert(v, l);
            self.frag.per_pixel_fixed.insert(v);
            v
        });
        let ab = [0u8, 1, 2].map(|k| [0u8, 1].map(|c| self.record_word(3 * k + c)));
        let p = [0usize, 1, 2].map(|k| {
            let ([a1, b1], [a2, b2]) = (ab[(k + 1) % 3], ab[(k + 2) % 3]);
            let t = self.prog.op0(Op::FmulS, vec![b1, a2]);
            let nt = self.prog.op0(Op::Fneg, vec![t]);
            let w = self.prog.op0(Op::FmaddS, vec![a1, b2, nt]);
            self.prog.op0(Op::FmulS, vec![lam[k], w])
        });
        let s01 = self.prog.op0(Op::FaddS, vec![p[0], p[1]]);
        let sum = self.prog.op0(Op::FaddS, vec![s01, p[2]]);
        let one = self.konst(1.0f32.to_bits());
        let r = self.prog.op0(Op::Frcp, vec![sum]);
        let ns = self.prog.op0(Op::Fneg, vec![sum]);
        let err = self.prog.op0(Op::FmaddS, vec![ns, r, one]);
        let r = self.prog.op0(Op::FmaddS, vec![r, err, r]);
        p.map(|x| self.prog.op0(Op::FmulS, vec![x, r]))
    }

    /// A word of the triangle's record (u0-u19), through its CSR as the raster ROM reads it.
    fn record_word(&mut self, u: u8) -> u32 {
        let t = self.prog.fresh();
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Csrrs.into(),
            dst: t,
            srcs: vec![],
            swz: vec![],
            imm: crate::opcodes::CSR_UNIFORM0 + u as u32,
        });
        t
    }
}
