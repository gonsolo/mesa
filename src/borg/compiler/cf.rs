// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! Structured control flow as exec-mask markers: EXPUSH/EXELSE/EXPOP and the loop marks.

use crate::Mnem;
use crate::opcodes::Op;
use compiler::bindings::*;
use compiler::nir::AsDef;

pub(crate) struct CfMark {
    pub(crate) mnem: Mnem,
    /// Condition def index, for EXPUSH only.
    pub(crate) cond: Option<u32>,
    /// The loop of a LOOP_HEAD, LOOP_END or REPUSH.
    pub(crate) lp: Option<usize>,
    /// EXPUSH: every active lane has the same condition, so the emitter branches instead.
    pub(crate) uniform: bool,
}

/// Compute loops: the loop each break or continue block jumps out of.
#[derive(Default)]
pub(crate) struct Loops {
    pub(crate) count: usize,
    pub(crate) jumps: crate::HashMap<usize, usize>,
    pub(crate) err: Option<String>,
    /// Per loop: no lane leaves it or goes round without the others.
    pub(crate) uniform: Vec<bool>,
}

/// EXPUSH/EXELSE/EXPOP at the blocks an `if` starts, switches and ends at. A loop
/// runs while any lane is alive: LOOP_HEAD masks to the lanes going round, a jump clears them,
/// and after an `if` holding a jump REPUSH masks the rest of the list again (popped at its end).
/// Returns whether the list holds a jump and whether it needs that extra pop.
pub(crate) unsafe fn collect_cf_marks(
    nodes: compiler::nir::ExecListIter<'_, nir_cf_node>,
    marks: &mut crate::HashMap<usize, Vec<CfMark>>,
    loops: &mut Loops,
    cur: Option<usize>,
) -> (bool, bool) {
    let key = |b: &nir_block| b as *const nir_block as usize;
    let mark = |mnem, cond, lp| CfMark {
        mnem,
        cond,
        lp,
        uniform: false,
    };
    let (mut jumps, mut repushed) = (false, false);
    for node in nodes {
        if let Some(b) = node.as_block() {
            if b.iter_instr_list().any(|i| i.as_jump().is_some()) {
                match cur {
                    Some(c) => {
                        loops.jumps.insert(key(b), c);
                        jumps = true;
                    }
                    None => loops.err = Some("a jump outside a loop".into()),
                }
            }
            continue;
        }
        if let Some(nif) = node.as_if() {
            let (tj, tr) = collect_cf_marks(nif.iter_then_list(), marks, loops, cur);
            let (ej, er) = collect_cf_marks(nif.iter_else_list(), marks, loops, cur);
            let c = nif.condition.as_def();
            marks
                .entry(key(nif.first_then_block()))
                .or_default()
                .push(CfMark {
                    uniform: !c.divergent,
                    ..mark(Op::Expush.into(), Some(c.index), None)
                });
            let e = marks.entry(key(nif.first_else_block())).or_default();
            if tr {
                e.push(mark(Op::Expop.into(), None, None));
            }
            e.push(mark(Op::Exelse.into(), None, None));
            let f = marks.entry(key(nif.following_block())).or_default();
            if er {
                f.push(mark(Op::Expop.into(), None, None));
            }
            f.push(mark(Op::Expop.into(), None, None));
            if tj || ej {
                if repushed {
                    f.push(mark(Op::Expop.into(), None, None));
                }
                f.push(mark(Mnem::Repush, None, cur));
                (jumps, repushed) = (true, true);
            }
        } else if let Some(nloop) = node.as_loop() {
            let id = loops.count;
            loops.count += 1;
            loops
                .uniform
                .push(!nloop.divergent_break && !nloop.divergent_continue);
            let cl = &nloop.continue_list;
            if !std::ptr::eq(cl.head_sentinel.next, &cl.tail_sentinel) {
                loops.err = Some("a loop with a continue construct".into());
            }
            marks
                .entry(key(nloop.first_block()))
                .or_default()
                .push(mark(Mnem::LoopHead, None, Some(id)));
            let (_, br) = collect_cf_marks(nloop.iter_body(), marks, loops, Some(id));
            let f = marks.entry(key(nloop.following_block())).or_default();
            if br {
                f.push(mark(Op::Expop.into(), None, None));
            }
            f.push(mark(Mnem::LoopEnd, None, Some(id)));
        }
    }
    (jumps, repushed)
}

/// A divergent push (an `if`'s side, a loop's trip, the rest after a jump) issues its words even
/// when no lane is on. Around a side of at least `min` words without a BARRIER: EXANY, then a
/// uniform push of it, which branches over the side.
pub(crate) fn skip_idle_sides(prog: &mut crate::ir::Program, min: usize) {
    use crate::{BorgInstr, NO_DST};
    // Per open push: where its side starts, whether it is divergent, its words, a BARRIER in it.
    let mut open: Vec<(usize, bool, usize, bool)> = vec![];
    let mut sides: Vec<(usize, usize)> = vec![];
    for (k, i) in prog.instrs.iter().enumerate() {
        match i.mnem {
            Mnem::Op(Op::Expush) => {
                open.push((k, i.imm == 0, 0, false));
                continue;
            }
            Mnem::Op(Op::Exelse | Op::Expop) => {
                let Some(top) = open.last_mut() else { continue };
                if top.1 && top.2 >= min && !top.3 {
                    sides.push((top.0, k));
                }
                if i.mnem == Op::Expop {
                    open.pop();
                } else {
                    (top.0, top.2, top.3) = (k, 0, false);
                    continue;
                }
            }
            _ => {}
        }
        let barrier = i.mnem == Op::Barrier;
        for o in open.iter_mut() {
            o.2 += crate::emit::emits(i.mnem) as usize;
            o.3 |= barrier;
        }
    }
    if sides.is_empty() {
        return;
    }
    let mut after: crate::HashMap<usize, u32> = crate::HashMap::default();
    for &(p, _) in &sides {
        after.insert(p, prog.fresh());
    }
    let ends: std::collections::HashSet<usize> = sides.iter().map(|s| s.1).collect();
    let mk = |mnem: Op, dst: u32, srcs: Vec<u32>, imm: u32| BorgInstr {
        mnem: mnem.into(),
        dst,
        swz: vec![0; srcs.len()],
        srcs,
        imm,
    };
    let old = std::mem::take(&mut prog.instrs);
    for (k, i) in old.into_iter().enumerate() {
        if ends.contains(&k) {
            prog.instrs.push(mk(Op::Expop, NO_DST, vec![], 0));
        }
        prog.instrs.push(i);
        if let Some(&any) = after.get(&k) {
            prog.instrs.push(mk(Op::Exany, any, vec![], 0));
            prog.instrs.push(mk(Op::Expush, NO_DST, vec![any], 1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BorgInstr, NO_DST};

    fn m(mnem: impl Into<Mnem>, dst: u32, srcs: &[u32], imm: u32) -> BorgInstr {
        BorgInstr {
            mnem: mnem.into(),
            dst,
            srcs: srcs.to_vec(),
            swz: vec![0; srcs.len()],
            imm,
        }
    }

    fn mnems(p: &crate::ir::Program) -> Vec<Mnem> {
        p.instrs.iter().map(|i| i.mnem).collect()
    }

    #[test]
    fn a_long_divergent_side_is_branched_over() {
        let mut p = crate::ir::Program::new();
        p.instrs = vec![
            m(Op::Expush, NO_DST, &[1], 0),
            m(Op::FaddS, 2, &[], 0),
            m(Op::FaddS, 3, &[], 0),
            m(Op::Exelse, NO_DST, &[], 0),
            m(Op::FaddS, 4, &[], 0),
            m(Op::Expop, NO_DST, &[], 0),
        ];
        skip_idle_sides(&mut p, 2);
        assert_eq!(
            mnems(&p),
            [
                Op::Expush,
                Op::Exany,
                Op::Expush,
                Op::FaddS,
                Op::FaddS,
                Op::Expop,
                Op::Exelse,
                Op::FaddS,
                Op::Expop
            ]
            .map(Mnem::from)
        );
        assert_eq!((p.instrs[2].imm, p.instrs[2].srcs[0]), (1, p.instrs[1].dst));
    }

    #[test]
    fn short_uniform_and_barrier_sides_stay() {
        let mut p = crate::ir::Program::new();
        p.instrs = vec![
            m(Op::Expush, NO_DST, &[1], 0),
            m(Op::FaddS, 2, &[], 0),
            m(Op::Expop, NO_DST, &[], 0),
            m(Op::Expush, NO_DST, &[1], 1),
            m(Op::FaddS, 2, &[], 0),
            m(Op::FaddS, 2, &[], 0),
            m(Op::Expop, NO_DST, &[], 0),
            m(Op::Expush, NO_DST, &[1], 0),
            m(Op::Barrier, NO_DST, &[], 0),
            m(Op::FaddS, 2, &[], 0),
            m(Op::Expop, NO_DST, &[], 0),
        ];
        let before = mnems(&p);
        skip_idle_sides(&mut p, 2);
        assert_eq!(mnems(&p), before);
    }
}
