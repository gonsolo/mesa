// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! The IR selection produces: BorgInstr on virtual registers, its Mnem, and Loc.

use crate::opcodes::Op;

pub(crate) const NO_DST: u32 = u32::MAX;

/// Component c of value v: a NIR def index or a virtual register, which share one numbering.
pub(crate) type Comp = (u32, u8);

/// Per NIR def, the value component each of its components stands for.
pub(crate) type CompMap = crate::HashMap<u32, Vec<Comp>>;

/// Per NIR def, the ALU op that produced it and that op's sources.
pub(crate) type Producers = crate::HashMap<u32, (compiler::bindings::nir_op, Vec<Comp>)>;

/// An instruction that changes memory or state: kept without a used result, never reordered.
pub(crate) fn has_effect(i: &BorgInstr) -> bool {
    i.dst == NO_DST || matches!(i.mnem, Mnem::Op(Op::AmoaddW | Op::AmoswapW | Op::AmoxorW | Op::AmoandW | Op::AmoorW
        | Op::AmominW | Op::AmomaxW | Op::AmominuW | Op::AmomaxuW | Op::AmocasW))
}

/// What a BorgInstr is: a Borg instruction, or a marker the emitter resolves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Mnem {
    Op(Op),
    /// A register copy, coalesced or emitted as a move.
    Mov,
    Label,
    /// The end of a block that leaves its loop, or goes round it again.
    Break,
    Continue,
    LoopHead,
    LoopEnd,
    Repush,
    /// TLD of word 1 of a RAW64 texel.
    Tld1,
}

impl From<Op> for Mnem {
    fn from(op: Op) -> Self {
        Mnem::Op(op)
    }
}

impl PartialEq<Op> for Mnem {
    fn eq(&self, op: &Op) -> bool {
        *self == Mnem::Op(*op)
    }
}

impl std::fmt::Display for Mnem {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(match self {
            Mnem::Op(op) => op.name(),
            Mnem::Mov => "mov",
            Mnem::Label => "LABEL",
            Mnem::Break => "BREAK",
            Mnem::Continue => "CONTINUE",
            Mnem::LoopHead => "LOOP_HEAD",
            Mnem::LoopEnd => "LOOP_END",
            Mnem::Repush => "REPUSH",
            Mnem::Tld1 => "TLD1",
        })
    }
}

#[derive(Clone)]
pub(crate) struct BorgInstr {
    pub(crate) mnem: Mnem,
    pub(crate) dst: u32,
    pub(crate) srcs: Vec<u32>,
    pub(crate) swz: Vec<u8>,
    /// SOUT and FATTR: the component index; LABEL, BREAK, CONTINUE and a loop's BRNZ: the label.
    pub(crate) imm: u32,
}

/// Where a value lives that the register allocator does not place.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Loc {
    /// A word of the uniform window, read through funct3.
    Uniform(u8),
    /// A fixed register: an invocation ID, a preset or the edge functions.
    Fixed(u8),
}
