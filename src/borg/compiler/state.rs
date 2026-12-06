// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! ShaderState, the compile state of one shader, and the state selection keeps to itself.
use crate::{Comp, CompMap, Producers, Program};
use crate::config::Flags;
use crate::consts::Consts;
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
    /// Each colour target's output (FRAG_RESULT_DATA0 + k).
    pub mrt: [[Option<Comp>; 4]; 4],
    /// The colour output's four components.
    pub frag: [Option<Comp>; 4],
    /// gl_FragDepth.
    pub depth: Option<Comp>,
    /// gl_SampleMask.
    pub mask: Option<Comp>,
    /// Further values the outputs keep live.
    pub roots: Vec<u32>,
}
/// Selection's own state: what it learns about NIR defs and the caches that build a value once.
#[derive(Default)]
pub struct Selector {
    /// Each NIR def's components as values.
    pub vec_map: CompMap,
    /// A compare's 0/1 integer, by the float boolean I2F made of it.
    pub int_bool: HashMap<u32, Comp>,
    /// F2I of a select's condition in the current block.
    pub cond_int: HashMap<Comp, Comp>,
    /// Each push constant word's index, built once.
    pub push_const_reg: HashMap<u32, u32>,
    /// After a constant-data load in this block: the word that follows and its address.
    pub const_addr_chain: Option<(i32, u32)>,
    /// What selection learns about NIR defs.
    pub nir: NirFacts,
    /// NIR ops selection has no rule for; the shader is refused if there are any.
    pub skipped: Vec<&'static str>,
    /// nir_opt_large_constants' data, fetched a row of four words per TEX.
    pub cdata: Vec<u32>,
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

/// Compile state of one shader: its program, selection's
/// state, its constants, outputs and per-stage parts.
pub struct ShaderState {
    /// The instructions and where their values live.
    pub prog: Program,
    /// Where its constants live.
    pub consts: Consts,
    /// What the shader writes.
    pub outs: DrawOutputs,
    /// Which kind of shader.
    pub stage: Stage,
    /// The driver's option word.
    pub flags: Flags,
    /// Why the shader is refused: the first reason, reported when the phase ends.
    pub refused: Option<String>,
    pub frag: Frag,
    pub vert: Vert,
    pub spill: Spill,
    pub cs: crate::compute::ComputeState,
}

/// Selection: the shader's state and what only selection keeps, dropped when selection ends.
pub struct Selection<'a> {
    pub cx: &'a mut ShaderState,
    pub sel: Selector,
}

impl std::ops::Deref for Selection<'_> {
    type Target = ShaderState;
    fn deref(&self) -> &ShaderState {
        self.cx
    }
}

impl std::ops::DerefMut for Selection<'_> {
    fn deref_mut(&mut self) -> &mut ShaderState {
        self.cx
    }
}

/// What only a fragment shader has.
pub struct Frag {
    /// The colour target stores alpha.
    pub alpha: bool,
    /// Fixed-register values that differ per pixel (gl_FragCoord, the edge functions).
    pub per_pixel_fixed: HashSet<u32>,
    /// The shader reads gl_FragCoord, whose w is in r8.
    pub coord_w: bool,
    /// Push constants live in the heap's push window, slot 33 of the buffer region.
    pub push_window: bool,
    /// Each colour target's option word, with several targets.
    pub targets: Vec<Flags>,
    /// The destination texel of a half-float target, read once: its channels and a zero.
    pub dst_half: [Option<([Option<u32>; 4], u32)>; 4],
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
    /// Compute's words of the dispatch block, by their byte offset: spilling one loads it again.
    pub rooted: HashMap<u32, u32>,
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
            prog: Program::new(),
            consts: Consts::new(regs),
            outs: DrawOutputs::default(),
            stage,
            flags,
            refused: None,
            frag: Frag {
                alpha: crate::config::env().frag_alpha
                    || (stage == Stage::Fragment && flags.alpha_output()),
                per_pixel_fixed: Default::default(),
                coord_w: false,
                push_window: false,
                targets: Vec::new(),
                dst_half: [None; 4],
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
