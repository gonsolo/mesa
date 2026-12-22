// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! Spilling to the lane's scratch slots when registers run out, and rebuilding constants instead.

use crate::opcodes::{CSR_SLOT, Op};
use crate::state::{ShaderState, Stage};
use crate::{BorgInstr, Loc, NO_DST};
use crate::{HashMap, HashSet};
use borgc_flags::BORG_SCRATCH_SPI;

// Each of the 4 quad slots has a 16 KB cell of the 64 KB scratch slot:
// 4-word late slots, then the key.
const CELL_SHIFT: u32 = 14;
const MAX_LATE_SLOTS: u32 = (1 << CELL_SHIFT) / 16 - 1;
// The vertex lane key's two words, after the slots;
// the word after the second takes the other lanes' store.
const KEY_BYTES: u32 = 16 * MAX_LATE_SLOTS;

impl ShaderState {
    fn op(&mut self, at: &mut Vec<BorgInstr>, op: Op, srcs: &[u32]) -> u32 {
        let dst = self.prog.fresh();
        at.push(BorgInstr {
            mnem: op.into(),
            dst,
            srcs: srcs.to_vec(),
            swz: vec![0; srcs.len()],
            imm: 0,
        });
        self.spill.exempt.insert(dst);
        dst
    }

    /// Once the passes ran: while more values are live than the free registers, or any
    /// across a BARRIER, one leaves its register. First a constant (`remat_later`),
    /// then a preset constant for the whole program, then the value with the furthest
    /// next use (`spill_late`). A forced value takes no free register, unless its
    /// register is `soft` (a draw shader's TEX block, 4 while live).
    pub(crate) fn spill_to_fit(
        &mut self,
        forced: &HashMap<u32, u8>,
        reserved: &mut Vec<u8>,
        soft: &[u8],
        margin: usize,
    ) -> Result<(), String> {
        let hard: Vec<u8> = forced
            .values()
            .chain(reserved.iter())
            .copied()
            .filter(|r| !soft.contains(r))
            .collect();
        let free = (1..30u8)
            .filter(|r| !hard.contains(r))
            .count()
            .saturating_sub(margin);
        // Compute slots fill the rest of slot WINDOWS + 2 after the unused pool words.
        let max = if self.stage == Stage::Compute {
            self.compute_slots()
        } else {
            MAX_LATE_SLOTS
        };
        let mut freed = 0;
        if self.stage == Stage::Compute {
            self.find_rooted();
        }
        loop {
            let ranges = crate::block::live_ranges(&self.prog.instrs);
            let weight = |v: &u32| match forced.get(v) {
                Some(r) if soft.contains(r) => 4,
                Some(_) => 0,
                None => !self.prog.loc.contains_key(v) as usize,
            };
            let vals: Vec<(u32, usize, usize)> = ranges
                .iter()
                .filter(|(v, _)| weight(v) > 0)
                .map(|(&v, &(d, l))| (v, d, l))
                .collect();
            let mut live = vec![0isize; self.prog.instrs.len() + 2];
            for &(v, d, l) in &vals {
                live[d] += weight(&v) as isize;
                live[l + 1] -= weight(&v) as isize;
            }
            let live: Vec<usize> = live
                .iter()
                .scan(0, |n, &x| {
                    *n += x;
                    Some(*n as usize)
                })
                .collect();
            let pressure = live.iter().position(|&n| n > free + freed);
            // Every quad of a workgroup runs up to a BARRIER
            // on the same registers before any goes on.
            let barrier = self
                .prog
                .instrs
                .iter()
                .enumerate()
                .filter(|(_, i)| i.mnem == Op::Barrier)
                .map(|(b, _)| b)
                .find(|&b| {
                    vals.iter()
                        .any(|&(v, d, l)| d < b && l > b && !self.spill.exempt.contains(&v))
                });
            let Some(at) = pressure.into_iter().chain(barrier).min() else {
                return Ok(());
            };
            let bar = barrier == Some(at);
            let vector: HashSet<u32> = self
                .prog
                .instrs
                .iter()
                .flat_map(|i| {
                    i.srcs
                        .iter()
                        .zip(&i.swz)
                        .filter(|(_, &c)| c != 0)
                        .map(|(&s, _)| s)
                })
                .collect();
            let scalar = |v: u32| !vector.contains(&v);
            let nu = crate::block::NextUse::new(&self.prog.instrs);
            let pick = vals
                .iter()
                // At a loop's head, its values live from the head on: they spill too.
                .filter(|&&(v, d, l)| {
                    (d < at || d == at && crate::block::starts_block(self.prog.instrs[at].mnem))
                        && l > at
                        && weight(&v) == 1
                        && (!self.spill.exempt.contains(&v) || self.spill.held.contains_key(&v))
                        && !self.prog.out_roots.contains(&v)
                        && scalar(v)
                        && !self.prog.instrs[at].srcs.contains(&v)
                })
                .map(|&(v, ..)| (v, nu.after(&self.prog.instrs, at, v)))
                // One read at `at` or right after it would be back in a register at once; past a
                // barrier it has to go anyway.
                .filter(|&(_, n)| n > 1 || bar)
                .max_by_key(|&(v, n)| {
                    (
                        self.spill.remat.contains_key(&v) || self.spill.rooted.contains_key(&v),
                        n,
                        std::cmp::Reverse(v),
                    )
                })
                .map(|(v, _)| v);
            match pick {
                Some(v) if self.spill.remat.contains_key(&v) => {
                    self.remat_later(v, nu.split(at, v))
                }
                Some(v) if self.spill.rooted.contains_key(&v) => {
                    self.reroot_later(v, nu.split(at, v))
                }
                _ if !bar && !self.spill.pinned.is_empty() => {
                    let (v, r, bits) = self.spill.pinned.pop().unwrap();
                    self.prog.loc.remove(&v);
                    self.consts.cp.unpreset(r);
                    reserved.retain(|&x| x != r);
                    self.spill.remat.insert(v, bits);
                    self.remat_later(v, 0);
                    freed += 1;
                }
                Some(v) if self.spill.held.contains_key(&v) => self.reload_later(v, at),
                Some(_) if self.spill.base.is_none() => self.late_head(),
                Some(v) if self.spill.slots < max => self.spill_late(v, nu.split(at, v)),
                _ => return Err(crate::compute::OUT_OF_REGISTERS.into()),
            }
        }
    }

    /// Compute's slots per invocation: they fill the rest of slot WINDOWS + 2 after the unused
    /// pool words.
    fn compute_slots(&self) -> u32 {
        (crate::compute::SLOT_WORDS - crate::compute::POOL_MAX as u32) / self.invocations().max(1)
    }

    /// The byte address of the lane's word of slot 0, in `spill`'s layout: compute's from
    /// LocalInvocationIndex (each quad's slots together, a slot's four lanes in 16 bytes, so the
    /// first 128 slots are in an immediate's reach), a fragment's from its place in the quad, a
    /// vertex's from the lane key.
    fn late_base(&mut self, base: u32) -> Vec<BorgInstr> {
        let fixed = |cx: &mut Self, r: u8| {
            let f = cx.prog.fresh();
            cx.prog.loc.insert(f, Loc::Fixed(r));
            f
        };
        let i = |m: Op, dst: u32, srcs: Vec<u32>, imm: u32| BorgInstr {
            mnem: m.into(),
            dst,
            swz: vec![0; srcs.len()],
            srcs,
            imm,
        };
        let mut head = Vec::new();
        let (lane, bytes) = if self.stage == Stage::Compute {
            let r30 = fixed(self, 30);
            let [q, lane, lb, qb, t] = [(); 5].map(|_| self.prog.fresh());
            let k = self.materialize(&mut head, 16 * self.compute_slots());
            head.extend([
                i(Op::Srli, q, vec![r30], 2),
                i(Op::Andi, lane, vec![r30], 3),
                i(Op::Slli, lb, vec![lane], 2),
                i(Op::Mul, qb, vec![q, k], 0),
                i(Op::Add, t, vec![qb, lb], 0),
            ]);
            (t, 4 * crate::compute::SPILL_BASE_WORDS)
        } else if self.stage == Stage::Vertex {
            // vertex_lane_key in RISC-V forms.
            let vi = fixed(self, 30);
            let [
                id,
                root,
                a0,
                t0,
                d0,
                e0,
                s0,
                a1,
                t1,
                d1,
                e1,
                n0,
                n1,
                k1,
                key,
                kb,
                t,
            ] = [(); 17].map(|_| self.prog.fresh());
            head.extend([
                i(Op::Csrrs, id, vec![], CSR_SLOT),
                i(Op::Slli, root, vec![id], CELL_SHIFT),
            ]);
            let kw = self.materialize(&mut head, BORG_SCRATCH_SPI + KEY_BYTES);
            head.extend([
                i(Op::Add, a0, vec![root, kw], 0),
                i(Op::Sw, NO_DST, vec![a0, vi], 0),
                i(Op::Lw, t0, vec![a0], 0),
                i(Op::Sub, d0, vec![vi, t0], 0),
                i(Op::Sltiu, e0, vec![d0], 1),
                i(Op::Slli, s0, vec![e0], 2),
                i(Op::Add, a1, vec![a0, s0], 0),
                i(Op::Sw, NO_DST, vec![a1, vi], 8),
                i(Op::Lw, t1, vec![a0], 8),
                i(Op::Sub, d1, vec![vi, t1], 0),
                i(Op::Sltiu, e1, vec![d1], 1),
                i(Op::Xori, n0, vec![e0], 1),
                i(Op::Xori, n1, vec![e1], 1),
                i(Op::And, k1, vec![n0, n1], 0),
                i(Op::Add, key, vec![n0, k1], 0),
                i(Op::Slli, kb, vec![key], 2),
                i(Op::Add, t, vec![kb, root], 0),
            ]);
            (t, BORG_SCRATCH_SPI)
        } else {
            let (r30, r31) = (fixed(self, 30), fixed(self, 31));
            self.frag.per_pixel_fixed.extend([r30, r31]);
            let [xi, yi, xb, yb, y2, key, kb, id, root, t] = [(); 10].map(|_| self.prog.fresh());
            head.extend([
                i(Op::FcvtWS, xi, vec![r30], 0),
                i(Op::FcvtWS, yi, vec![r31], 0),
                i(Op::Andi, xb, vec![xi], 1),
                i(Op::Andi, yb, vec![yi], 1),
                i(Op::Slli, y2, vec![yb], 1),
                i(Op::Or, key, vec![xb, y2], 0),
                i(Op::Slli, kb, vec![key], 2),
                i(Op::Csrrs, id, vec![], CSR_SLOT),
                i(Op::Slli, root, vec![id], CELL_SHIFT),
                i(Op::Add, t, vec![kb, root], 0),
            ]);
            (t, BORG_SCRATCH_SPI)
        };
        let k = self.materialize(&mut head, bytes);
        head.push(i(Op::Add, base, vec![lane, k], 0));
        self.spill.exempt.extend(head.iter().map(|i| i.dst));
        head
    }

    /// The slots' base at the start, and in compute again after each BARRIER, which leaves no
    /// register to the next quad.
    pub(crate) fn late_head(&mut self) {
        let base = self.spill.base.unwrap_or_else(|| self.prog.fresh());
        self.spill.base = Some(base);
        let head = self.late_base(base);
        let mut prog = Vec::with_capacity(self.prog.instrs.len() + 8);
        prog.extend(head.iter().cloned());
        for i in std::mem::take(&mut self.prog.instrs) {
            let bar = i.mnem == Op::Barrier;
            prog.push(i);
            if bar {
                prog.extend(head.iter().cloned());
            }
        }
        self.prog.instrs = prog;
    }

    /// A slot's address: the base and an immediate, or past the immediate's reach the base plus
    /// the upper bits (LUI) and the low 12 bits as the immediate.
    fn slot_addr(&mut self, out: &mut Vec<BorgInstr>, slot: u32) -> (u32, u32) {
        let base = self.spill.base.unwrap();
        if slot < 2048 {
            return (base, slot);
        }
        let hi = slot.wrapping_add(0x800) & !0xFFF;
        let k = self.materialize(out, hi);
        let a = self.op(out, Op::Add, &[base, k]);
        self.spill.exempt.insert(k);
        (a, slot.wrapping_sub(hi) & 0xFFF)
    }

    fn reload(&mut self, out: &mut Vec<BorgInstr>, slot: u32) -> u32 {
        let (a, o) = self.slot_addr(out, slot);
        let t = self.prog.fresh();
        self.spill.exempt.insert(t);
        self.spill.held.insert(t, slot);
        out.push(BorgInstr {
            mnem: Op::Lw.into(),
            dst: t,
            srcs: vec![a],
            swz: vec![0],
            imm: o,
        });
        t
    }

    /// `v`, a constant, leaves its register from `from` on: a block that reads it builds it again.
    fn remat_later(&mut self, v: u32, from: usize) {
        let bits = self.spill.remat[&v];
        let mut out = Vec::with_capacity(self.prog.instrs.len() + 8);
        let mut built = None;
        for (k, mut i) in std::mem::take(&mut self.prog.instrs)
            .into_iter()
            .enumerate()
        {
            if crate::block::starts_block(i.mnem) {
                built = None;
            }
            if k >= from && i.srcs.contains(&v) {
                let r = match built {
                    Some(r) => r,
                    None => {
                        let r = self.materialize(&mut out, bits);
                        self.spill.remat.insert(r, bits);
                        r
                    }
                };
                built = Some(r);
                i.srcs.iter_mut().filter(|s| **s == v).for_each(|s| *s = r);
            }
            let ends = crate::block::ends_block(i.mnem);
            out.push(i);
            if ends {
                built = None;
            }
        }
        self.prog.instrs = out;
    }

    /// The values defined once, by a load from the dispatch block at CSR root.
    fn find_rooted(&mut self) {
        let mut defs: HashMap<u32, usize> = HashMap::default();
        for i in &self.prog.instrs {
            *defs.entry(i.dst).or_default() += 1;
        }
        let roots: HashSet<u32> = self
            .prog
            .instrs
            .iter()
            .filter(|i| i.mnem == Op::Csrrs && i.imm == crate::opcodes::CSR_ROOT)
            .filter(|i| defs[&i.dst] == 1)
            .map(|i| i.dst)
            .collect();
        for i in &self.prog.instrs {
            if i.mnem == Op::Lw && roots.contains(&i.srcs[0]) && defs[&i.dst] == 1 && i.imm < 2048 {
                self.spill.rooted.insert(i.dst, i.imm);
            }
        }
    }

    /// `v`, a word of the dispatch block, leaves its register from `from` on: a block that reads
    /// it loads it again.
    fn reroot_later(&mut self, v: u32, from: usize) {
        let off = self.spill.rooted[&v];
        let mut out = Vec::with_capacity(self.prog.instrs.len() + 8);
        let mut built = None;
        for (k, mut i) in std::mem::take(&mut self.prog.instrs)
            .into_iter()
            .enumerate()
        {
            if crate::block::starts_block(i.mnem) {
                built = None;
            }
            if k >= from && i.srcs.contains(&v) {
                let r = match built {
                    Some(r) => r,
                    None => {
                        let (t, r) = (self.prog.fresh(), self.prog.fresh());
                        out.push(BorgInstr {
                            mnem: Op::Csrrs.into(),
                            dst: t,
                            srcs: vec![],
                            swz: vec![],
                            imm: crate::opcodes::CSR_ROOT,
                        });
                        out.push(BorgInstr {
                            mnem: Op::Lw.into(),
                            dst: r,
                            srcs: vec![t],
                            swz: vec![0],
                            imm: off,
                        });
                        self.spill.exempt.insert(t);
                        self.spill.rooted.insert(r, off);
                        r
                    }
                };
                built = Some(r);
                i.srcs.iter_mut().filter(|s| **s == v).for_each(|s| *s = r);
            }
            let ends = crate::block::ends_block(i.mnem);
            out.push(i);
            if ends {
                built = None;
            }
        }
        self.prog.instrs = out;
    }

    /// `t`, which its slot holds too, leaves its register after `at`: its next read loads it again.
    fn reload_later(&mut self, t: u32, at: usize) {
        let slot = self.spill.held[&t];
        let mut out = Vec::with_capacity(self.prog.instrs.len() + 2);
        let mut again = None;
        for (k, mut i) in std::mem::take(&mut self.prog.instrs)
            .into_iter()
            .enumerate()
        {
            if k > at && i.srcs.contains(&t) {
                let r = match again {
                    Some(r) => r,
                    None => self.reload(&mut out, slot),
                };
                again = Some(r);
                i.srcs.iter_mut().filter(|s| **s == t).for_each(|s| *s = r);
            }
            out.push(i);
        }
        self.prog.instrs = out;
    }

    /// `v` in a slot as `spill` lays it out, stored after each definition. From `from` on, a block
    /// that reads it loads it once; a definition there gets a register of its own.
    fn spill_late(&mut self, v: u32, from: usize) {
        let slot = 16 * self.spill.slots;
        let store = if self.stage == Stage::Compute {
            Op::Sw
        } else {
            Op::Sws
        };
        self.spill.slots += 1;
        let mut out = Vec::with_capacity(self.prog.instrs.len() + 8);
        let addr = |cx: &mut Self, out: &mut Vec<BorgInstr>| cx.slot_addr(out, slot);
        let mut held = None;
        for (k, mut i) in std::mem::take(&mut self.prog.instrs)
            .into_iter()
            .enumerate()
        {
            if crate::block::starts_block(i.mnem) {
                held = None;
            }
            let after = k >= from;
            if after && i.srcs.contains(&v) {
                let t = match held {
                    Some(t) => t,
                    None => self.reload(&mut out, slot),
                };
                held = Some(t);
                i.srcs.iter_mut().filter(|s| **s == v).for_each(|s| *s = t);
            }
            let defined = (i.dst == v).then(|| {
                if after {
                    i.dst = self.prog.fresh();
                    self.spill.exempt.insert(i.dst);
                    self.spill.held.insert(i.dst, slot);
                }
                i.dst
            });
            let ends = crate::block::ends_block(i.mnem);
            out.push(i);
            if let Some(d) = defined {
                let (a, o) = addr(self, &mut out);
                out.push(BorgInstr {
                    mnem: store.into(),
                    dst: NO_DST,
                    srcs: vec![a, d],
                    swz: vec![0, 0],
                    imm: o,
                });
                held = after.then_some(d);
            }
            if ends {
                held = None;
            }
        }
        self.prog.instrs = out;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Flags;

    #[test]
    fn spill_to_fit_leaves_no_more_live_values_than_registers() {
        let mut c = ShaderState::new(&[17, 18, 19], Stage::Compute, Flags(0));
        let (f, vals): (u32, Vec<u32>) = (c.prog.fresh(), (0..6).map(|_| c.prog.fresh()).collect());
        c.prog.loc.insert(f, Loc::Fixed(30));
        let mut prog: Vec<BorgInstr> = vals
            .iter()
            .map(|&v| BorgInstr {
                mnem: Op::Addi.into(),
                dst: v,
                srcs: vec![f],
                swz: vec![0],
                imm: v,
            })
            .collect();
        let sum = c.prog.fresh();
        prog.extend(vals.iter().map(|&v| BorgInstr {
            mnem: Op::Add.into(),
            dst: sum,
            srcs: vec![sum, v],
            swz: vec![0, 0],
            imm: 0,
        }));
        c.prog.instrs = prog;
        // 4 free registers: r1..r4.
        let reserved: Vec<u8> = (5..30).collect();
        let mut reserved = reserved;
        c.spill_to_fit(&HashMap::default(), &mut reserved, &[], 0)
            .unwrap();
        let ranges = crate::block::live_ranges(&c.prog.instrs);
        let peak = (0..c.prog.instrs.len())
            .map(|p| {
                ranges
                    .iter()
                    .filter(|(v, &(d, l))| !c.prog.loc.contains_key(v) && d <= p && p <= l)
                    .count()
            })
            .max();
        assert!(peak <= Some(4), "{peak:?}");
        let (lw, sw) = (
            c.prog.instrs.iter().filter(|i| i.mnem == Op::Lw).count(),
            c.prog.instrs.iter().filter(|i| i.mnem == Op::Sw).count(),
        );
        assert_eq!((lw, sw), (c.spill.slots as usize, c.spill.slots as usize));
        assert!(c.spill.slots > 0);
    }
}
