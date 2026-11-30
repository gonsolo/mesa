// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! ShaderState, the compile state of one shader, and the Selector that creates its instructions.
use crate::{Comp, CompMap, Producers};
use crate::config::Flags;
use crate::opcodes::Op;
use crate::Mnem;
use crate::consts::{ConstPool, Window};
use compiler::bindings::*;
use crate::{HashMap, HashSet};
#[derive(Default)]
/// What the shader writes, by kind of output.
pub struct DrawOutputs {
    /// Vertex outputs by varying location.
    pub stores: HashMap<u32, Vec<Comp>>,
    /// gl_Position.
    pub pos: [Option<Comp>; 4],
    /// gl_PointSize.
    pub psize: Option<Comp>,
    /// Each colour target's output (FRAG_RESULT_DATA0 + k), by its first component.
    pub mrt: [Option<Comp>; 4],
    /// The colour output's four components.
    pub frag: [Option<Comp>; 4],
    /// gl_FragDepth.
    pub depth: Option<Comp>,
    /// gl_SampleMask.
    pub mask: Option<Comp>,
    /// Further values the outputs keep live.
    pub roots: Vec<u32>,
}
/// Creates virtual registers and instructions, and holds the program.
pub struct Selector {
    /// Each NIR def's components as values.
    pub vec_map: CompMap,
    /// The selected program.
    pub prog: Vec<crate::BorgInstr>,
    /// The next virtual register; they start at 1,000,000, above the NIR def indices.
    pub next_vreg: u32,
    /// FADD and FMUL results the shader forbids fusing (NoContraction).
    pub no_contract: crate::HashSet<u32>,
    /// Values that live outside the allocated registers.
    pub loc: HashMap<u32, crate::Loc>,
    /// x0 of the RISC-V forms (Fixed(0), not the raster ROM's r0).
    pub x0: Option<u32>,
    /// A compare's 0/1 integer, by the float boolean I2F made of it.
    pub int_bool: HashMap<u32, Comp>,
    /// F2I of a select's condition in the current block.
    pub cond_int: HashMap<Comp, Comp>,
    /// 1.0, once built.
    pub one_vreg: Option<u32>,
    /// Each push constant word's index, built once.
    pub push_const_reg: HashMap<u32, u32>,
    /// After a constant-data load in this block: the word that follows and its address.
    pub const_addr_chain: Option<(i32, u32)>,
}

impl Selector {
    pub fn new() -> Self {
        Selector { vec_map: HashMap::default(), prog: Vec::new(), next_vreg: 1_000_000, no_contract: Default::default(), loc: HashMap::default(), x0: None, int_bool: HashMap::default(), cond_int: HashMap::default(),
            one_vreg: None, push_const_reg: HashMap::default(), const_addr_chain: None }
    }
}

impl Selector {
    pub fn fresh(&mut self) -> u32 {
        let v = self.next_vreg;
        self.next_vreg += 1;
        v
    }
    pub fn op(&mut self, mnem: impl Into<Mnem>, srcs: Vec<u32>, swz: Vec<u8>) -> u32 {
        let dst = self.fresh();
        self.prog.push(crate::BorgInstr { mnem: mnem.into(), dst, srcs, swz, imm: 0 });
        dst
    }
    pub fn op0(&mut self, mnem: impl Into<Mnem>, srcs: Vec<u32>) -> u32 {
        let swz = vec![0; srcs.len()];
        self.op(mnem, srcs, swz)
    }
}

impl Selector {
    pub fn opc(&mut self, mnem: impl Into<Mnem>, s: &[Comp]) -> u32 {
        let srcs = s.iter().map(|x| x.0).collect();
        let swz = s.iter().map(|x| x.1).collect();
        self.op(mnem, srcs, swz)
    }

    pub fn pair(&mut self, mnem: impl Into<Mnem>, x: Comp, y: Comp) -> Comp {
        (self.opc(mnem, &[x, y]), 0)
    }

    pub fn fsub(&mut self, hi: Comp, lo: Comp) -> u32 {
        let neg = self.opc(Op::Fneg, &[lo]);
        self.opc(Op::Fadd, &[hi, (neg, 0)])
    }

    pub fn reg(&mut self, v: Comp) -> Comp {
        if matches!(self.loc.get(&v.0), Some(crate::Loc::Uniform(_))) {
            (self.opc(Op::Fmov, &[(v.0, 0)]), 0)
        } else {
            v
        }
    }
}

/// The shader stage; Other is compiled for its diagnostics only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Vertex,
    Fragment,
    Compute,
    Other,
}

impl Stage {
    pub fn of(stage: mesa_shader_stage) -> Self {
        match stage {
            MESA_SHADER_VERTEX => Stage::Vertex,
            MESA_SHADER_FRAGMENT => Stage::Fragment,
            MESA_SHADER_COMPUTE => Stage::Compute,
            _ => Stage::Other,
        }
    }
}

/// What selection learns about NIR defs: their constants, producers and bindings.
#[derive(Default)]
pub struct NirFacts {
    /// The bits of each NIR def that is a constant.
    pub consts: HashMap<u32, u32>,
    /// The ALU op behind each def, for address and offset analysis.
    pub prod: Producers,
    /// The descriptor binding behind each resource-index def.
    pub res_binding: HashMap<u32, u32>,
}

/// Compile state of one shader: selector, constant pool, window and output bookkeeping.
pub struct ShaderState {
    /// Creates the instructions and holds the program.
    pub sel: Selector,
    /// The stage's preset registers and the constants they hold.
    pub cp: ConstPool,
    /// The uniform window: constants and push words read through funct3.
    pub win: Window,
    /// What the shader writes.
    pub outs: DrawOutputs,
    /// What selection learns about NIR defs.
    pub nir: NirFacts,
    /// Values the outputs read: the roots of dead-code removal and scheduling.
    pub out_roots: Vec<u32>,
    /// Which kind of shader.
    pub stage: Stage,
    /// The driver's option word.
    pub flags: Flags,
    /// NIR ops selection has no rule for; the shader is refused if there are any.
    pub skipped: Vec<&'static str>,
    /// Window words that did not fit, staged in memory by the driver (BorgcInfo.pool).
    pub pool: Vec<u32>,
    /// nir_opt_large_constants' data, fetched a row of four words per TEX.
    pub cdata: Vec<u32>,
    /// TEX results: each takes a block of four registers.
    pub tex_dsts: HashSet<u32>,
    /// FATTR results: like TEX's, component c is register rd + c.
    pub fattr_dsts: HashSet<u32>,
    /// Why the shader is refused: the first reason, reported when the phase ends.
    pub refused: Option<String>,
    pub frag: Frag,
    pub vert: Vert,
    pub spill: Spill,
    pub cs: crate::compute::ComputeState,
}

/// What only a fragment shader has.
pub struct Frag {
    /// The colour target stores alpha.
    pub alpha: bool,
    /// The colour output's components as values, for the blob.
    pub out: [Option<u32>; 4],
    /// Fixed-register values that differ per pixel (gl_FragCoord, the edge functions).
    pub per_pixel_fixed: HashSet<u32>,
    /// The shader reads gl_FragCoord, whose w is in r8.
    pub coord_w: bool,
    /// Push constants live in the uniform window.
    pub push_window: bool,
    /// The one colour output kept for a target drawn on its own, -1 for all.
    pub out_select: i32,
    /// The destination texel of a half-float target, read once: its channels and a zero.
    pub dst_half: Option<([Option<u32>; 4], u32)>,
    /// Input slots qualified `centroid`, and their barycentrics.
    pub centroid: u64,
    pub centroid_bary: [u32; 3],
    /// Input slots qualified `noperspective`, and their screen-space barycentrics.
    pub noperspective: u64,
    pub noperspective_bary: [u32; 3],
}

/// What only a vertex shader has.
#[derive(Default)]
pub struct Vert {
    /// The def of gl_VertexIndex.
    pub vertex_id_def: Option<u32>,
    /// Defs of load_vulkan_descriptor: a buffer address offsets are relative to.
    pub descriptor_defs: HashSet<u32>,
    /// Varying slots written flat: the fragment shader reads only the provoking corner.
    pub flat_out: u64,
}

/// Spilling: its outcome and the scratch slots used.
#[derive(Default)]
pub struct Spill {
    /// Scratch words per lane: private arrays first, then spills.
    pub slots: u32,
    /// The byte address of the lane's spill slot 0.
    pub base: Option<u32>,
    /// Values never spilled: the spill code's own.
    pub exempt: HashSet<u32>,
    /// Values a slot holds too, by the slot's byte offset: late reloads and stored definitions.
    pub held: HashMap<u32, u32>,
    /// Constants built near their reads, by their bits: spilling one builds it again.
    pub remat: HashMap<u32, u32>,
    /// Compute's preset constants, most read first: value, register, bits.
    pub pinned: Vec<(u32, u8, u32)>,
}

impl ShaderState {
    pub fn refuse(&mut self, why: impl Into<String>) {
        self.refused.get_or_insert_with(|| why.into());
    }

    /// Ends a phase: the reason the shader is refused, if it is.
    pub fn refusal(&mut self) -> Result<(), String> {
        self.refused.take().map_or(Ok(()), Err)
    }
}

impl ShaderState {
    pub fn new(regs: &'static [u8], stage: Stage, flags: Flags) -> Self {
        ShaderState {
            sel: Selector::new(),
            cp: ConstPool::new(regs),
            win: if stage == Stage::Vertex { Window::vertex() } else { Window::fragment() },
            outs: DrawOutputs::default(),
            nir: NirFacts::default(),
            out_roots: Vec::new(),
            stage,
            flags,
            skipped: Default::default(),
            pool: Vec::new(),
            cdata: Vec::new(),
            tex_dsts: Default::default(),
            fattr_dsts: Default::default(),
            refused: None,
            frag: Frag {
                alpha: crate::config::env().frag_alpha || (stage == Stage::Fragment && flags.alpha_output()),
                out: [None; 4],
                per_pixel_fixed: Default::default(),
                coord_w: false,
                push_window: false,
                out_select: -1,
                dst_half: None,
                centroid: 0,
                centroid_bary: [0; 3],
                noperspective: 0,
                noperspective_bary: [0; 3],
            },
            vert: Default::default(),
            spill: Default::default(),
            cs: Default::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_hands_out_vregs_from_a_million() {
        let mut s = Selector::new();
        assert_eq!((s.fresh(), s.fresh()), (1_000_000, 1_000_001));
    }

    #[test]
    fn op0_reads_component_zero_of_every_source() {
        let mut s = Selector::new();
        let d = s.op0(Op::Fadd, vec![3, 4]);
        assert_eq!((s.prog[0].dst, s.prog[0].swz.clone()), (d, vec![0, 0]));
    }

    #[test]
    fn fsub_negates_then_adds() {
        let mut s = Selector::new();
        let d = s.fsub((7, 2), (8, 1));
        let mnems: Vec<_> = s.prog.iter().map(|i| i.mnem).collect();
        assert_eq!(mnems, [Op::Fneg, Op::Fadd]);
        assert_eq!((s.prog[1].dst, s.prog[1].srcs[0], s.prog[1].swz[0]), (d, 7, 2));
    }

    #[test]
    fn reg_copies_only_uniform_operands() {
        let mut s = Selector::new();
        s.loc.insert(5, crate::Loc::Uniform(20));
        assert_eq!(s.reg((6, 1)), (6, 1));
        let (v, c) = s.reg((5, 0));
        assert!(v != 5 && c == 0 && s.prog[0].mnem == Op::Fmov);
    }
}
