// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! Structured control flow as exec-mask markers: EXPUSH/EXELSE/EXPOP and the loop marks.

use crate::opcodes::Op;
use crate::Mnem;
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
    let mark = |mnem, cond, lp| CfMark { mnem, cond, lp, uniform: false };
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
            marks.entry(key(nif.first_then_block())).or_default().push(CfMark {
                uniform: !c.divergent, ..mark(Op::Expush.into(), Some(c.index), None) });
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
            loops.uniform.push(!nloop.divergent_break && !nloop.divergent_continue);
            let cl = &nloop.continue_list;
            if !std::ptr::eq(cl.head_sentinel.next, &cl.tail_sentinel) {
                loops.err = Some("a loop with a continue construct".into());
            }
            marks.entry(key(nloop.first_block())).or_default()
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
