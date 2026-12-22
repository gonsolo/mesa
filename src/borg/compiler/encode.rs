// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! The bits of each instruction form, and the blob's layout.

use crate::Mnem;
use crate::opcodes::{Fields, Op};

/// The SPIR-B blob (docs/spirb.md): the instruction count (u16), the number of varying
/// components the shader writes, a zero byte, then the words, little-endian.
pub(crate) fn emit_blob(words: &[u32], num_varyings: u8) -> Vec<u8> {
    let mut b = Vec::with_capacity(4 + 4 * words.len());
    b.extend_from_slice(&(words.len() as u16).to_le_bytes());
    b.extend_from_slice(&[num_varyings, 0]);
    for &w in words {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b
}

pub(crate) fn encode(mnem: Mnem, rd: u8, rs1: u8, rs2: u8, rs3: u8) -> Option<u32> {
    let (op, word) = match mnem {
        Mnem::Op(op) => (op, 0),
        Mnem::Tld1 => (Op::Tld, 1),
        _ => return None,
    };
    let (rd, rs1, rs2, rs3) = (rd as u32, rs1 as u32, rs2 as u32, rs3 as u32);
    // Zfinx (B8 step 4): FNEG and FMOV are sign injections of rs1 with itself, and a float to
    // integer conversion rounds toward zero.
    let (op, rs2, rm) = match op {
        Op::Fneg => (Op::FsgnjnS, rs1, 0),
        Op::Fmov => (Op::FsgnjS, rs1, 0),
        Op::FcvtWS | Op::FcvtWuS => (op, 0, 1),
        Op::FcvtSW | Op::FcvtHS | Op::FcvtSH => (op, 0, 0),
        _ => (op, rs2, 0),
    };
    // TLD's word goes into its fine bit.
    if op == Op::Tld {
        return Some(Op::Tld.encode(&Fields {
            rd,
            fine: word,
            ..Default::default()
        }));
    }
    // borgc's own operations (ir_ops) encode as 0: they are no instruction.
    let w = op.encode(&Fields {
        rd,
        rs1,
        rs2,
        rs3,
        rm,
        ..Default::default()
    });
    (!matches!(w & 0x7f, 0x00 | 0x04)).then_some(w)
}

/// LW, SW, SLLI and CSRRS: the RISC-V forms with an immediate (a CSR for CSRRS).
pub(crate) fn encode_imm(op: Op, rd: u8, rs1: u8, rs2: u8, imm: u32) -> Option<u32> {
    let (rd, rs1, rs2) = (rd as u32, rs1 as u32, rs2 as u32);
    let f = match op {
        Op::Lw => Fields {
            rd,
            rs1,
            imm12: imm,
            ..Default::default()
        },
        Op::Sw | Op::Sws => Fields {
            rs1,
            rs2,
            simm: imm,
            ..Default::default()
        },
        Op::Slli | Op::Srli | Op::Srai => Fields {
            rd,
            rs1,
            shamtw: imm,
            ..Default::default()
        },
        Op::Addi | Op::Andi | Op::Ori | Op::Xori | Op::Slti | Op::Sltiu => Fields {
            rd,
            rs1,
            imm12: imm,
            ..Default::default()
        },
        Op::Lui => Fields {
            rd,
            imm20: imm,
            ..Default::default()
        },
        Op::Csrrs => Fields {
            rd,
            csr: imm,
            ..Default::default()
        },
        _ => return None,
    };
    Some(op.encode(&f))
}

/// CSRRW x0, csr, rs1.
pub(crate) fn encode_csrw(rs1: u8, csr: u32) -> Option<u32> {
    Some(Op::Csrrw.encode(&Fields {
        rs1: rs1 as u32,
        csr,
        ..Default::default()
    }))
}

pub(crate) fn encode_sout(rs2: u8, index: u16) -> Option<u32> {
    if index >= 1024 {
        return None; // 10 bits
    }
    Some(Op::Sout.encode(&Fields {
        rs2: rs2 as u32,
        index: index as u32,
        ..Default::default()
    }))
}

pub(crate) fn encode_fattr(rd: u8, index: u16) -> Option<u32> {
    if index >= 1024 {
        return None; // 10 bits
    }
    Some(Op::Fattr.encode(&Fields {
        rd: rd as u32,
        aindex: index as u32,
        ..Default::default()
    }))
}

/// ISA v2: BEQ or BNE rs1, x0 by `offset` words (B-type: 1024 words either way).
pub(crate) fn encode_rv_branch(op: Op, rs1: u8, offset: i32) -> Option<u32> {
    if !(-1024..1024).contains(&offset) {
        return None;
    }
    Some(op.encode(&Fields {
        rs1: rs1 as u32,
        boff: (offset * 4) as u32,
        ..Default::default()
    }))
}

/// ISA v2: JAL x0 by `offset` words (J-type: 2^18 words either way).
pub(crate) fn encode_jal(offset: i32) -> Option<u32> {
    if !(-(1 << 18)..1 << 18).contains(&offset) {
        return None;
    }
    Some(Op::Jal.encode(&Fields {
        joff: (offset * 4) as u32,
        ..Default::default()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_is_a_count_the_varyings_and_the_words() {
        let b = emit_blob(&[0x0403_0201; 300], 7);
        assert_eq!(
            &b[..8],
            &[44, 1, 7, 0, 1, 2, 3, 4],
            "300 = 0x12c, 7 varyings, then the first word"
        );
        assert_eq!(b.len(), 4 + 300 * 4);
    }

    #[test]
    fn extended_isa_bases_match_hardware() {
        // Custom-2 (0x5B) and custom-3 (0x7B), from hardware/borg/isa/rv_i.
        assert_eq!(
            encode(Op::Expush.into(), 0, 5, 0, 0).unwrap(),
            5 << 15 | 0x7B
        );
        assert_eq!(
            encode(Op::Exelse.into(), 0, 0, 0, 0).unwrap(),
            1 << 25 | 0x7B
        );
        assert_eq!(
            encode(Op::Expop.into(), 0, 0, 0, 0).unwrap(),
            2 << 25 | 0x7B
        );
        assert_eq!(
            encode(Op::Barrier.into(), 0, 0, 0, 0).unwrap(),
            1 << 12 | 0x7B
        );
        assert_eq!(
            encode(Op::Exany.into(), 3, 0, 0, 0).unwrap(),
            3 << 25 | 3 << 7 | 0x7B
        );
        assert_eq!(encode_sout(0, 0).unwrap(), 0x5B);
        assert_eq!(encode_fattr(0, 0).unwrap(), 1 << 12 | 0x5B);
    }

    #[test]
    fn sout_and_fattr_split_the_index_over_two_5_bit_fields() {
        let s = encode_sout(9, 515).unwrap();
        assert_eq!((s >> 20) & 0x1F, 9, "rs2 = the stored value");
        assert_eq!((s >> 15) & 0x1F, 16, "index high 5 bits");
        assert_eq!((s >> 7) & 0x1F, 3, "index low 5 bits");

        let f = encode_fattr(20, 515).unwrap();
        assert_eq!((f >> 20) & 0x1F, 16, "index high 5 bits");
        assert_eq!((f >> 15) & 0x1F, 3, "index low 5 bits");
        assert_eq!((f >> 7) & 0x1F, 20, "rd");

        assert!(
            encode_sout(0, 1024).is_none(),
            "index out of range must not encode"
        );
        assert!(
            encode_fattr(0, 1024).is_none(),
            "index out of range must not encode"
        );
    }

    #[test]
    fn texd_is_custom_1_r4_with_the_descriptor_address_in_rs3() {
        let w = encode(Op::Texd.into(), 20, 15, 7, 9).unwrap();
        assert_eq!(w & 0x7F, 0x2B, "custom-1");
        assert_eq!((w >> 25) & 0x3, 0, "funct2 = TEXD");
        assert_eq!(
            (w >> 27, (w >> 20) & 0x1F, (w >> 15) & 0x1F, (w >> 7) & 0x1F),
            (9, 7, 15, 20),
            "rs3 descriptor, rs2 v, rs1 u, rd"
        );
    }

    #[test]
    fn the_replaced_v1_forms_have_no_encoding() {
        for m in [Op::Load, Op::Store, Op::Tex, Op::Texa] {
            assert!(encode(m.into(), 7, 5, 6, 0).is_none(), "{m:?}");
        }
    }

    #[test]
    fn half_conversions_are_zhinxmin() {
        // FCVT.H.S: funct7 0x22, rs2 0; FCVT.S.H: funct7 0x20, rs2 2; OP-FP.
        for (m, f7, rs2) in [(Op::FcvtHS, 0x22u32, 0u32), (Op::FcvtSH, 0x20, 2)] {
            let w = encode(m.into(), 7, 5, 0, 0).unwrap();
            assert_eq!(
                (
                    w >> 25,
                    (w >> 20) & 0x1F,
                    (w >> 15) & 0x1F,
                    (w >> 7) & 0x1F,
                    w & 0x7F
                ),
                (f7, rs2, 5, 7, 0x53),
                "{m:?}"
            );
        }
    }

    #[test]
    fn load_places_operands_where_the_hardware_reads_them() {
        let w = encode_imm(Op::Lw, 7, 5, 0, 8).unwrap();
        assert_eq!(w >> 20, 8, "imm12");
        assert_eq!((w >> 15) & 0x1F, 5, "rs1 = address");
        assert_eq!((w >> 7) & 0x1F, 7, "rd = destination");
    }

    #[test]
    fn store_and_mask_ops_leave_no_destination() {
        assert_eq!((encode_imm(Op::Sw, 31, 5, 7, 0).unwrap() >> 7) & 0x1F, 0);
        assert_eq!(
            (encode(Op::Expush.into(), 31, 5, 0, 0).unwrap() >> 7) & 0x1F,
            0
        );
        // SW's data operand is rs2.
        assert_eq!((encode_imm(Op::Sw, 0, 5, 7, 0).unwrap() >> 20) & 0x1F, 7);
    }

    #[test]
    fn rv_branch_and_jal_offsets_round_trip() {
        // B-type: imm[12|10:5] in 31:25, imm[4:1|11] in 11:7;
        // J-type: imm[20|10:1|11|19:12] in 31:12.
        for t in -1024..1024i32 {
            let w = encode_rv_branch(Op::Bne, 5, t).unwrap();
            let b = ((w >> 31) << 12
                | ((w >> 7) & 1) << 11
                | ((w >> 25) & 0x3F) << 5
                | ((w >> 8) & 0xF) << 1) as i32;
            assert_eq!((b << 19 >> 19) / 4, t, "branch offset {t}");
            assert_eq!((w >> 15) & 0x1F, 5);
        }
        assert!(
            encode_rv_branch(Op::Beq, 5, 1024).is_none()
                && encode_rv_branch(Op::Beq, 5, -1025).is_none()
        );
        for t in [-(1 << 18), -1, 0, 1, (1 << 18) - 1] {
            let w = encode_jal(t).unwrap();
            let j = ((w >> 31) << 20
                | ((w >> 12) & 0xFF) << 12
                | ((w >> 20) & 1) << 11
                | ((w >> 21) & 0x3FF) << 1) as i32;
            assert_eq!((j << 11 >> 11) / 4, t, "jal offset {t}");
            assert_eq!((w >> 7) & 0x1F, 0);
        }
        assert!(encode_jal(1 << 18).is_none());
    }
}
