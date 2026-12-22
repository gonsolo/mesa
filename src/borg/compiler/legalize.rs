// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! Rewrites before allocation that leave only operand forms the hardware has.
use crate::HashSet;
use crate::opcodes::Op;
use crate::state::{Selection, ShaderState, Stage};
use crate::{BorgInstr, Mnem};

/// What makes a program one `legal::check` takes.
impl ShaderState {
    /// Between the pressure and the latency schedule: TEX results a later TEX would overwrite.
    pub(crate) fn legalize(&mut self) {
        self.copy_tex_results();
    }

    /// Every TEX writes the same register block: a result still read after the next TEX is copied
    /// out right after its own.
    fn copy_tex_results(&mut self) {
        let is_tex = |i: &BorgInstr, d: &HashSet<u32>| {
            matches!(i.mnem, Mnem::Op(Op::Tex | Op::Texd)) && d.contains(&i.dst)
        };
        let texs: Vec<usize> = (0..self.prog.instrs.len())
            .filter(|&i| is_tex(&self.prog.instrs[i], &self.prog.tex_dsts))
            .collect();
        let prog = &self.prog.instrs;
        // A loop's label and its back jump: a read in the loop also follows a TEX later in it.
        let loops: Vec<(usize, usize)> = (0..prog.len())
            .filter(|&h| prog[h].mnem == Mnem::Label)
            .filter_map(|h| {
                (h..prog.len())
                    .rev()
                    .find(|&e| {
                        matches!(prog[e].mnem, Mnem::Op(Op::Brnz)) && prog[e].imm == prog[h].imm
                    })
                    .map(|e| (h, e))
            })
            .collect();
        for w in texs.windows(2).rev() {
            let (p, next) = (w[0], w[1]);
            let t = self.prog.instrs[p].dst;
            let back = loops
                .iter()
                .filter(|&&(h, e)| p < h && h <= next && next <= e)
                .map(|&(h, _)| h)
                .min();
            let from = back.unwrap_or(next + 1);
            let mut comps: Vec<u8> = self.prog.instrs[from..]
                .iter()
                .flat_map(|i| {
                    i.srcs
                        .iter()
                        .zip(&i.swz)
                        .filter(|(s, _)| **s == t)
                        .map(|(_, &c)| c)
                })
                .collect();
            comps.sort();
            comps.dedup();
            let copies: Vec<(u8, u32)> = comps.iter().map(|&c| (c, self.prog.fresh())).collect();
            for i in &mut self.prog.instrs[from..] {
                for (s, c) in i.srcs.iter_mut().zip(i.swz.iter_mut()) {
                    if let Some(&(_, v)) = copies.iter().find(|(k, _)| *s == t && k == c) {
                        (*s, *c) = (v, 0);
                    }
                }
            }
            for (k, &(c, v)) in copies.iter().enumerate() {
                self.prog.instrs.insert(
                    p + 1 + k,
                    BorgInstr {
                        mnem: Op::Or.into(),
                        dst: v,
                        srcs: vec![t, t],
                        swz: vec![c, c],
                        imm: 0,
                    },
                );
            }
        }
    }
}

impl Selection<'_> {
    /// A constant a live instruction reads without a register (integer math the selector left as an
    /// immediate, a vertex shader's `% 3`, say): the register it got later, or one of its own.
    pub(crate) fn place_const_operands(&mut self) {
        let mut live = self.prog.instrs.clone();
        crate::opt::dce(&mut live, &self.prog.out_roots);
        let defs: HashSet<u32> = self.prog.instrs.iter().map(|i| i.dst).collect();
        let mut need: Vec<u32> = live
            .iter()
            .flat_map(|i| i.srcs.iter().copied())
            .filter(|s| {
                !defs.contains(s)
                    && !self.prog.loc.contains_key(s)
                    && self.sel.nir.consts.contains_key(s)
            })
            .filter(|s| !self.prog.tex_dsts.contains(s) && !self.prog.fattr_dsts.contains(s))
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        need.sort();
        let mut front = Vec::new();
        for d in need {
            let (v, c) = match self.sel.vec_map.get(&d) {
                Some(_) => crate::isel::resolve_vm(&self.sel.vec_map, d, 0),
                // A vertex shader's konst(0) is built where selection stands: here, after the uses.
                None if self.sel.nir.consts[&d] == 0 && self.stage == Stage::Vertex => {
                    (self.materialize(&mut front, 0), 0)
                }
                None => {
                    let bits = self.sel.nir.consts[&d];
                    (self.konst(bits), 0)
                }
            };
            for ins in self.prog.instrs.iter_mut() {
                for (s, sc) in ins.srcs.iter_mut().zip(ins.swz.iter_mut()) {
                    if *s == d {
                        (*s, *sc) = (v, c);
                    }
                }
            }
        }
        self.prog.instrs.splice(0..0, front);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Flags, NO_DST};

    fn op(m: Mnem, dst: u32, srcs: Vec<u32>, imm: u32) -> BorgInstr {
        BorgInstr {
            mnem: m,
            dst,
            swz: vec![0; srcs.len()],
            srcs,
            imm,
        }
    }

    #[test]
    fn tex_result_read_in_a_loop_survives_its_next_tex() {
        let mut c = ShaderState::new(&[17, 18, 19], Stage::Fragment, Flags(0));
        let (u, size, i, t, go) = (
            c.prog.fresh(),
            c.prog.fresh(),
            c.prog.fresh(),
            c.prog.fresh(),
            c.prog.fresh(),
        );
        c.prog.tex_dsts.extend([size, t]);
        c.prog.instrs = vec![
            op(Op::Tex.into(), size, vec![u], 0),
            op(Mnem::Label, NO_DST, vec![], 0),
            op(Op::Mul.into(), i, vec![u, size], 0),
            op(Op::Tex.into(), t, vec![i], 0),
            op(Op::Brnz.into(), NO_DST, vec![go], 0),
        ];
        c.copy_tex_results();
        let p = &c.prog.instrs;
        assert!(matches!(p[1].mnem, Mnem::Op(Op::Or)) && p[1].srcs == [size, size]);
        assert_eq!(p[3].srcs, [u, p[1].dst]);
    }
}
