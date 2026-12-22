// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! The check after allocation: every instruction's operands fit its encoding.
use crate::HashMap;
use crate::opcodes::Op;
use crate::state::ShaderState;
use crate::{BorgInstr, Loc, Mnem};

/// An instruction's first three operands as registers.
pub(crate) struct Operands {
    pub r: [u8; 3],
    missing: bool,
}

/// RISC-V forms with an immediate: r0 is x0 there.
pub(crate) fn imm_form(m: Mnem) -> Option<Op> {
    match m {
        Mnem::Op(
            op @ (Op::Lw
            | Op::Sw
            | Op::Sws
            | Op::Slli
            | Op::Srli
            | Op::Srai
            | Op::Addi
            | Op::Andi
            | Op::Ori
            | Op::Xori
            | Op::Slti
            | Op::Sltiu
            | Op::Lui
            | Op::Csrrs),
        ) => Some(op),
        _ => None,
    }
}

pub(crate) fn operands(cx: &ShaderState, alloc: &HashMap<u32, u8>, i: &BorgInstr) -> Operands {
    let mut o = Operands {
        r: [0; 3],
        missing: false,
    };
    for (k, (s, &c)) in i.srcs.iter().zip(i.swz.iter()).take(3).enumerate() {
        // TEX and FATTR results: component c is rd + c.
        if cx.prog.tex_dsts.contains(s) || cx.prog.fattr_dsts.contains(s) {
            o.r[k] = alloc.get(s).map_or(0, |&r| r + c);
            continue;
        }
        match cx.prog.loc.get(s) {
            Some(&Loc::Fixed(r)) => o.r[k] = r,
            // sys_reads has read every CSR value into a register by now.
            Some(&Loc::Csr(_)) => o.missing = true,
            None => match alloc.get(s) {
                Some(&r) => o.r[k] = r,
                None => o.missing = true,
            },
        }
    }
    o
}

/// Why the encoder cannot take `i` with these registers, if it cannot.
fn illegal(cx: &ShaderState, alloc: &HashMap<u32, u8>, i: &BorgInstr) -> Option<&'static str> {
    let rd = *alloc.get(&i.dst).unwrap_or(&0);
    match i.mnem {
        Mnem::Mov | Mnem::Label | Mnem::Break | Mnem::Continue => None,
        Mnem::Op(Op::Expush | Op::Exelse | Op::Expop | Op::Sout | Op::Fattr) => None,
        // BNE and CSRRW read a register, and r0 is x0.
        Mnem::Op(Op::Brnz | Op::Csrrw) => {
            let o = operands(cx, alloc, i);
            (o.missing || o.r[0] == 0).then_some("reads x0")
        }
        m => {
            let o = operands(cx, alloc, i);
            if o.missing {
                return Some("has an operand without a register");
            }
            if let Some(op) = imm_form(m) {
                return if matches!(op, Op::Lw | Op::Sw | Op::Sws) && o.r[0] == 0 {
                    Some("has x0 as base")
                } else if matches!(op, Op::Sw | Op::Sws) && o.r[1] == 0 {
                    Some("stores x0")
                } else if !matches!(op, Op::Sw | Op::Sws) && rd == 0 {
                    Some("writes x0")
                } else {
                    None
                };
            }
            None
        }
    }
}

/// Every instruction is one the encoder takes with its registers; else the first that is not.
pub(crate) fn check(cx: &ShaderState, alloc: &HashMap<u32, u8>) -> Result<(), String> {
    match cx
        .prog
        .instrs
        .iter()
        .find_map(|i| illegal(cx, alloc, i).map(|why| (i.mnem, why)))
    {
        Some((m, why)) => Err(format!("{m} {why}")),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::Stage;
    use crate::{Flags, NO_DST};

    fn op(o: Op, dst: u32, srcs: Vec<u32>) -> BorgInstr {
        BorgInstr {
            mnem: o.into(),
            dst,
            swz: vec![0; srcs.len()],
            srcs,
            imm: 0,
        }
    }

    #[test]
    fn each_rule_names_the_instruction() {
        let mut c = ShaderState::new(&[17, 18, 19], Stage::Fragment, Flags(0));
        let (a, b, d, z) = (
            c.prog.fresh(),
            c.prog.fresh(),
            c.prog.fresh(),
            c.prog.fresh(),
        );
        let alloc: HashMap<u32, u8> = HashMap::from_iter([(a, 1), (b, 2), (d, 3), (z, 0)]);
        let case = |c: &mut ShaderState, i: BorgInstr| {
            c.prog.instrs = vec![i];
            check(c, &alloc)
        };
        assert_eq!(case(&mut c, op(Op::FaddS, d, vec![a, b])), Ok(()));
        assert_eq!(
            case(&mut c, op(Op::FaddS, d, vec![a, 99])),
            Err("FADD.S has an operand without a register".into())
        );
        assert_eq!(
            case(&mut c, op(Op::Lw, d, vec![z])),
            Err("LW has x0 as base".into())
        );
        assert_eq!(
            case(&mut c, op(Op::Sw, NO_DST, vec![a, 99])),
            Err("SW has an operand without a register".into())
        );
        assert_eq!(
            case(&mut c, op(Op::Addi, 99, vec![a])),
            Err("ADDI writes x0".into())
        );
        assert_eq!(
            case(&mut c, op(Op::Brnz, NO_DST, vec![z])),
            Err("BRNZ reads x0".into())
        );
    }
}
