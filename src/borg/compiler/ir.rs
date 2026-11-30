// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! The IR selection produces: BorgInstr on virtual registers, its Mnem, Loc, and the Program that holds them.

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

/// The program the phases hand on: its instructions, virtual registers and where values live.
pub(crate) struct Program {
    pub(crate) instrs: Vec<BorgInstr>,
    /// The next virtual register; they start at 1,000,000, above the NIR def indices.
    pub(crate) next_vreg: u32,
    /// Values that live outside the allocated registers.
    pub(crate) loc: crate::HashMap<u32, Loc>,
    /// FADD and FMUL results the shader forbids fusing (NoContraction).
    pub(crate) no_contract: crate::HashSet<u32>,
    /// x0 of the RISC-V forms (Fixed(0), not the raster ROM's r0).
    pub(crate) x0: Option<u32>,
    /// TEX results: each takes a block of four registers.
    pub(crate) tex_dsts: crate::HashSet<u32>,
    /// FATTR results: like TEX's, component c is register rd + c.
    pub(crate) fattr_dsts: crate::HashSet<u32>,
    /// Values the outputs read: the roots of dead-code removal and scheduling.
    pub(crate) out_roots: Vec<u32>,
}

impl Program {
    pub(crate) fn new() -> Self {
        Program { instrs: Vec::new(), next_vreg: 1_000_000, loc: Default::default(), no_contract: Default::default(), x0: None,
            tex_dsts: Default::default(), fattr_dsts: Default::default(), out_roots: Vec::new() }
    }

    pub(crate) fn fresh(&mut self) -> u32 {
        let v = self.next_vreg;
        self.next_vreg += 1;
        v
    }

    pub(crate) fn op(&mut self, mnem: impl Into<Mnem>, srcs: Vec<u32>, swz: Vec<u8>) -> u32 {
        let dst = self.fresh();
        self.instrs.push(BorgInstr { mnem: mnem.into(), dst, srcs, swz, imm: 0 });
        dst
    }

    pub(crate) fn op0(&mut self, mnem: impl Into<Mnem>, srcs: Vec<u32>) -> u32 {
        let swz = vec![0; srcs.len()];
        self.op(mnem, srcs, swz)
    }

    pub(crate) fn opc(&mut self, mnem: impl Into<Mnem>, s: &[Comp]) -> u32 {
        let srcs = s.iter().map(|x| x.0).collect();
        let swz = s.iter().map(|x| x.1).collect();
        self.op(mnem, srcs, swz)
    }

    pub(crate) fn pair(&mut self, mnem: impl Into<Mnem>, x: Comp, y: Comp) -> Comp {
        (self.opc(mnem, &[x, y]), 0)
    }

    pub(crate) fn fsub(&mut self, hi: Comp, lo: Comp) -> u32 {
        let neg = self.opc(Op::Fneg, &[lo]);
        self.opc(Op::Fadd, &[hi, (neg, 0)])
    }

    /// A window operand copied into a register; anything else as it is.
    pub(crate) fn reg(&mut self, v: Comp) -> Comp {
        if matches!(self.loc.get(&v.0), Some(Loc::Uniform(_))) {
            (self.opc(Op::Fmov, &[(v.0, 0)]), 0)
        } else {
            v
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn program_hands_out_vregs_from_a_million() {
        let mut p = Program::new();
        assert_eq!((p.fresh(), p.fresh()), (1_000_000, 1_000_001));
    }

    #[test]
    fn op0_reads_component_zero_of_every_source() {
        let mut p = Program::new();
        let d = p.op0(Op::Fadd, vec![3, 4]);
        assert_eq!((p.instrs[0].dst, p.instrs[0].swz.clone()), (d, vec![0, 0]));
    }

    #[test]
    fn fsub_negates_then_adds() {
        let mut p = Program::new();
        let d = p.fsub((7, 2), (8, 1));
        let mnems: Vec<_> = p.instrs.iter().map(|i| i.mnem).collect();
        assert_eq!(mnems, [Op::Fneg, Op::Fadd]);
        assert_eq!((p.instrs[1].dst, p.instrs[1].srcs[0], p.instrs[1].swz[0]), (d, 7, 2));
    }

    #[test]
    fn reg_copies_only_uniform_operands() {
        let mut p = Program::new();
        p.loc.insert(5, Loc::Uniform(20));
        assert_eq!(p.reg((6, 1)), (6, 1));
        let (v, c) = p.reg((5, 0));
        assert!(v != 5 && c == 0 && p.instrs[0].mnem == Op::Fmov);
    }
}
