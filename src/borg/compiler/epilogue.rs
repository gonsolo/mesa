// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! Fragment epilogues: colour packed for the attachment format, several targets, point quads.
use crate::Comp;
use crate::Mnem;
use crate::config::Flags;
use crate::opcodes::CSR_ATTACHMENT;
use crate::opcodes::Op;
use crate::state::ShaderState;
use crate::{BorgInstr, NO_DST};
use borgc_flags::*;
use compiler::bindings::VARYING_SLOT_PNTC;

pub(crate) fn packed_layout(flags: Flags) -> (u32, Vec<(usize, u32, u32)>) {
    let vfetch = flags.0;
    let kind = (vfetch >> BORGC_FS_PACKED_KIND_SHIFT) & 7;
    if (vfetch >> BORGC_FS_PACKED_SIZE_SHIFT) & 3 == 3 {
        let id = kind | ((vfetch >> BORGC_FS_PACKED_N_SHIFT) & 7) << 3;
        let l: &[(usize, u32, u32)] = match id {
            0 => &[(0, 10, 5), (1, 5, 5), (2, 0, 5), (3, 15, 1)], // A1R5G5B5
            1 => &[(0, 11, 5), (1, 6, 5), (2, 1, 5), (3, 0, 1)],  // R5G5B5A1
            2 => &[(2, 11, 5), (1, 6, 5), (0, 1, 5), (3, 0, 1)],  // B5G5R5A1
            3 => &[(0, 12, 4), (1, 8, 4), (2, 4, 4), (3, 0, 4)],  // R4G4B4A4
            4 => &[(2, 12, 4), (1, 8, 4), (0, 4, 4), (3, 0, 4)],  // B4G4R4A4
            5 => &[(3, 12, 4), (0, 8, 4), (1, 4, 4), (2, 0, 4)],  // A4R4G4B4
            6 => &[(3, 12, 4), (2, 8, 4), (1, 4, 4), (0, 0, 4)],  // A4B4G4R4
            7 | 12 => &[(0, 0, 10), (1, 10, 10), (2, 20, 10), (3, 30, 2)], // A2B10G10R10
            8 | 13 => &[(2, 0, 10), (1, 10, 10), (0, 20, 10), (3, 30, 2)], // A2R10G10B10
            9 => &[(0, 0, 5), (1, 5, 6), (2, 11, 5)],             // B5G6R5
            11 => &[(0, 11, 5), (1, 5, 6), (2, 0, 5)],            // R5G6B5
            _ => &[(0, 4, 4), (1, 0, 4)],                         // R4G4
        };
        return (if id >= 12 { 4 } else { 0 }, l.to_vec());
    }
    let bits: u32 = match (vfetch >> BORGC_FS_PACKED_SIZE_SHIFT) & 3 {
        0 => 8,
        1 => 16,
        _ => 32,
    };
    let n = ((vfetch >> BORGC_FS_PACKED_N_SHIFT) & 3) as usize + 1;
    let swap = (vfetch >> BORGC_FS_PACKED_SWAP_SHIFT) & 1 != 0;
    (
        kind,
        (0..n)
            .map(|k| (if swap && k < 3 { 2 - k } else { k }, k as u32 * bits, bits))
            .collect(),
    )
}

impl ShaderState {
    /// The colour attachment this tile pass renders, plus 4 * slice.
    fn attachment(&mut self) -> u32 {
        let d = self.prog.fresh();
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Csrrs.into(),
            dst: d,
            srcs: vec![],
            swz: vec![],
            imm: CSR_ATTACHMENT,
        });
        d
    }

    /// Fragment epilogue for points: the triangle around the point's square leaves the
    /// fragments with gl_PointCoord outside [0, 1)^2 discarded.
    pub unsafe fn epilogue_point_discard(&mut self) {
        let base = self.flags.pntc_base();
        let one = self.konst(1.0f32.to_bits());
        // 2^-10 of slack: a pixel centre on the square's edge interpolates to about 0 or 1.
        let (lo_edge, hi_edge) = (
            self.konst((1.0f32 / 1024.0).to_bits()),
            self.konst((1.0f32 - 1.0 / 1024.0).to_bits()),
        );
        let mut inside = None;
        for k in 0..2 {
            let x = self.interpolated(base + k);
            let (xl, xh) = (
                self.prog.op0(Op::FaddS, vec![x, lo_edge]),
                self.prog.fsub((x, 0), (hi_edge, 0)),
            );
            let (lo, hi) = (self.fstep((xl, 0)), self.fstep((xh, 0)));
            let i = self.prog.fsub((lo, 0), (hi, 0));
            inside = Some(match inside {
                None => i,
                Some(p) => self.prog.op0(Op::FmulS, vec![p, i]),
            });
        }
        let out = self.prog.fsub((one, 0), (inside.unwrap(), 0));
        let out = self.prog.op0(Op::FcvtWS, vec![out]);
        self.prog.instrs.push(BorgInstr {
            mnem: Op::Csrrw.into(),
            dst: NO_DST,
            srcs: vec![out],
            swz: vec![0],
            imm: crate::opcodes::CSR_DISCARD,
        });
    }

    /// Vertex epilogue for points, each drawn as one triangle around its square. Takes the
    /// corner's clip-space offset and point coordinate (borg_prim_vertices, stored as
    /// VARYING_SLOT_PNTC), scales the offset by gl_PointSize (clamped to 1..64) and w, and adds it
    /// to the position. The point coordinate also goes out as two varyings when the fragment
    /// shader reads gl_PointCoord.
    pub unsafe fn epilogue_point_quads(&mut self) {
        let Some(corner) = self.outs.stores.get(&VARYING_SLOT_PNTC).cloned() else {
            return self.refuse("a point without its corner");
        };
        let mut d = [0u32; 4];
        for (k, &(r, c)) in corner.iter().enumerate().take(4) {
            d[k] = if c == 0 {
                r
            } else {
                let m = self.prog.fresh();
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Or.into(),
                    dst: m,
                    srcs: vec![r, r],
                    swz: vec![c, c],
                    imm: 0,
                });
                m
            };
        }
        // gl_PointCoord rides as two more varyings, after the shader's own.
        if self.flags.pntc_varyings() {
            let base = self
                .prog
                .instrs
                .iter()
                .filter(|i| i.mnem == Op::Sout)
                .map(|i| (i.imm & 0xFF) + 1)
                .max()
                .unwrap_or(0);
            if base + 2 > 255 {
                self.refuse("no varying slot left for the point coordinate");
            }
            for k in 0..2u32 {
                self.sout_varying(d[2 + k as usize], base + k);
            }
        }
        if let (Some(px), Some(py), Some(pw)) =
            (self.outs.pos[0], self.outs.pos[1], self.outs.pos[3])
        {
            let w = pw;
            let size = match self.outs.psize.map(|ps| (ps, self.bits_of(ps.0))) {
                Some((_, Some(b))) => {
                    let c = f32::from_bits(b).clamp(1.0, 64.0);
                    (c != 1.0).then(|| (self.konst(c.to_bits()), 0u8))
                }
                Some((ps, None)) => Some({
                    // Clamp to the advertised range [1, 64]: x - c*(x - 64), c = step(x - 64).
                    let x = ps.0;
                    // upper: x -= step(x - 64) * (x - 64)
                    let neg_hi = self.konst((-64.0f32).to_bits());
                    let t = self.prog.op0(Op::FaddS, vec![x, neg_hi]);
                    let c = self.fstep((t, 0));
                    let ct = self.prog.op0(Op::FmulS, vec![c, t]);
                    let nct = self.prog.op0(Op::Fneg, vec![ct]);
                    let x = self.prog.op0(Op::FaddS, vec![x, nct]);
                    // lower: x += step(1 - x) * (1 - x);
                    // 1.0 = step(dx * dx), as the window has no word left
                    let dd = self.prog.op0(Op::FmulS, vec![d[0], d[0]]);
                    let one = self.fstep((dd, 0));
                    let nx = self.prog.op0(Op::Fneg, vec![x]);
                    let t2 = self.prog.op0(Op::FaddS, vec![nx, one]);
                    let c2 = self.fstep((t2, 0));
                    let m2 = self.prog.op0(Op::FmulS, vec![c2, t2]);
                    let x = self.prog.op0(Op::FaddS, vec![x, m2]);
                    (x, 0u8)
                }),
                None => None,
            };
            for (k, pc) in [px, py].into_iter().enumerate() {
                let base = pc;
                let mut off = d[k];
                if let Some(sz) = size {
                    let o = self.prog.next_vreg;
                    self.prog.next_vreg += 1;
                    self.prog.instrs.push(BorgInstr {
                        mnem: Op::FmulS.into(),
                        dst: o,
                        srcs: vec![off, sz.0],
                        swz: vec![0, sz.1],
                        imm: 0,
                    });
                    off = o;
                }
                let o = self.prog.next_vreg;
                self.prog.next_vreg += 1;
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::FmaddS.into(),
                    dst: o,
                    srcs: vec![off, w.0, base.0],
                    swz: vec![0, w.1, base.1],
                    imm: 0,
                });
                self.outs.pos[k] = Some((o, 0));
                self.outs.roots.push(o);
            }
        }
    }
    /// Multiple render targets, rendered one tile pass each: every target's value packed as its
    /// own format (its option word, as a single target), then the one for the attachment this
    /// pass renders (CSR attachment; the locations with an attachment, in order) picked into the
    /// outputs. A target the shader does not write keeps its destination value (TLD).
    pub unsafe fn epilogue_multi_target(&mut self) {
        let n = self.flags.target_count();
        let (flags, alpha) = (self.flags, self.frag.alpha);
        let mut res: Vec<[Option<Comp>; 4]> = Vec::new();
        for k in 0..n {
            let f = self.frag.targets.get(k).copied().unwrap_or(Flags(0));
            if f.target_unused() {
                continue;
            }
            (self.flags, self.frag.alpha) = (f, f.alpha_output());
            let keep = if f.alpha_output() || f.bytes_packed() {
                4
            } else {
                3
            };
            let mut o = self.outs.mrt[k];
            o[keep..].fill(None);
            self.outs.frag = o;
            if o.iter().all(Option::is_none) {
                let w = [
                    self.prog.op0(Op::Tld, vec![]),
                    self.prog.op0(Mnem::Tld1, vec![]),
                ];
                self.outs.frag = [Some((w[0], 0)), Some((w[1], 0)), None, None];
            } else {
                self.target_epilogue();
            }
            res.push(self.outs.frag);
        }
        (self.flags, self.frag.alpha) = (flags, alpha);
        let idx = self.attachment();
        let three = self.konst(3);
        let att = self.prog.op0(Op::And, vec![idx, three]);
        let zero = self.prog.op0(Op::Sub, vec![idx, idx]);
        let one = self.konst(1);
        let mut out: [Option<Comp>; 4] = [None; 4];
        for c in 0..4 {
            if res.iter().all(|r| r[c].is_none()) {
                continue;
            }
            // acc + (att == k) * (v - acc): integer arithmetic keeps any word's bits.
            let mut acc = res[0][c].unwrap_or((zero, 0));
            let mut kreg = zero;
            for r in res.iter().skip(1) {
                kreg = self.prog.op0(Op::Add, vec![kreg, one]);
                let v = r[c].unwrap_or((zero, 0));
                let hit = self.iseq((att, 0), (kreg, 0)).0;
                let d = self.prog.op(Op::Sub, vec![v.0, acc.0], vec![v.1, acc.1]);
                let t = self.prog.op0(Op::Mul, vec![hit, d]);
                acc = (self.prog.op(Op::Add, vec![acc.0, t], vec![acc.1, 0]), 0);
            }
            self.prog.out_roots.push(acc.0);
            out[c] = Some(acc);
        }
        // Alpha to coverage takes location 0's alpha, the register a fixed-path target's too.
        if let (true, Some(a)) = (flags.alpha_output(), self.outs.mrt[0][3]) {
            self.prog.out_roots.push(a.0);
            out[3] = Some(a);
        }
        self.outs.frag = out;
    }

    /// The single-target epilogues the option word asks for, on `outs.frag`.
    unsafe fn target_epilogue(&mut self) {
        let f = self.flags;
        if f.r8_unorm() && self.outs.frag[0].is_some() {
            self.epilogue_r8_unorm();
        }
        if f.packed() && self.outs.frag[0].is_some() {
            self.epilogue_packed();
        }
        if f.half() && self.outs.frag[0].is_some() {
            self.epilogue_half();
        }
        if f.bytes_packed() && self.outs.frag[3].is_some() {
            self.epilogue_bytes_packed();
        }
    }
    /// R8_UNORM output (RAW8): the red value as round(r * 255) & 0xFF.
    pub unsafe fn epilogue_r8_unorm(&mut self) {
        // R8_UNORM (RAW8): r26 = round(r * 255) & 0xFF.
        let c255 = self.konst(255.0f32.to_bits());
        let c05 = self.konst(0.5f32.to_bits());
        let cff = self.konst(0xFF);
        let (x, xc) = self.outs.frag[0].unwrap();
        let m = self.prog.op(Op::FmulS, vec![x, c255], vec![xc, 0]);
        let h = self.prog.op(Op::FaddS, vec![m, c05], vec![0, 0]);
        let i = self.prog.op(Op::FcvtWS, vec![h], vec![0]);
        let w = self.prog.op(Op::And, vec![i, cff], vec![0, 0]);
        self.outs.frag = [Some((w, 0)), None, None, None];
        self.prog.out_roots.push(w);
    }
    /// Packed output formats (565, 4444, 5551, 10:10:10:2, 8/16/32-bit channels; unorm, snorm,
    /// sRGB or raw): quantizes each channel, shifts it to its bit position and ORs the channels
    /// into up to four words. RAW128 renders two words per pass, picked by the slice index.
    pub unsafe fn epilogue_packed(&mut self) {
        let (kind, layout) = packed_layout(self.flags);
        let total_bits = layout.iter().map(|&(_, sh, b)| sh + b).max().unwrap_or(0);
        let mut words: [Option<u32>; 4] = [None; 4];
        for &(comp, bitpos, bits) in layout.iter() {
            let Some((x, xc)) = self.outs.frag[comp] else {
                continue;
            };
            let mask = if bits < 32 && (kind == 1 || kind == 3) {
                Some(self.konst((1u32 << bits) - 1))
            } else {
                None
            };
            let q = match kind {
                0 => {
                    let cmax = self.konst(((1u32 << bits) as f32 - 1.0).to_bits());
                    let c05 = self.konst(0.5f32.to_bits());
                    let m = self.prog.op(Op::FmulS, vec![x, cmax], vec![xc, 0]);
                    let h = self.prog.op(Op::FaddS, vec![m, c05], vec![0, 0]);
                    self.prog.op(Op::FcvtWS, vec![h], vec![0])
                }
                1 => {
                    let cmax = self.konst((((1u32 << (bits - 1)) - 1) as f32).to_bits());
                    let c05 = self.konst(0.5f32.to_bits());
                    let t = self.prog.op(Op::FmulS, vec![x, cmax], vec![xc, 0]);
                    let st = self.fstep((t, 0));
                    let nh = self.prog.op(Op::Fneg, vec![c05], vec![0]);
                    let hh = self.prog.op(Op::FaddS, vec![st, nh], vec![0, 0]);
                    let u = self.prog.op(Op::FaddS, vec![t, hh], vec![0, 0]);
                    let i = self.prog.op(Op::FcvtWS, vec![u], vec![0]);
                    self.prog.op(Op::And, vec![i, mask.unwrap()], vec![0, 0])
                }
                4 => {
                    let cmax = self.konst((1u32 << bits) - 1);
                    let lt = self.prog.op(Op::Sltu, vec![x, cmax], vec![xc, 0]);
                    let d = self.prog.op(Op::Sub, vec![x, cmax], vec![xc, 0]);
                    let m = self.prog.op(Op::Mul, vec![lt, d], vec![0, 0]);
                    self.prog.op(Op::Add, vec![cmax, m], vec![0, 0])
                }
                _ => match mask {
                    Some(m) => self.prog.op(Op::And, vec![x, m], vec![xc, 0]),
                    None => self.prog.op(Op::Or, vec![x, x], vec![xc, xc]),
                },
            };
            let (wi, sh) = ((bitpos / 32) as usize, bitpos % 32);
            let q = if sh == 0 {
                q
            } else {
                let shv = self.konst(sh);
                self.prog.op(Op::Sll, vec![q, shv], vec![0, 0])
            };
            words[wi] = Some(match words[wi] {
                None => q,
                Some(a) => self.prog.op(Op::Or, vec![a, q], vec![0, 0]),
            });
        }
        let nwords = (total_bits + 31) / 32;
        let mut out: [Option<Comp>; 4] = [None; 4];
        if nwords <= 2 {
            for w in 0..nwords as usize {
                out[w] = words[w].map(|v| (v, 0u8));
            }
        } else {
            // RAW128: the slice this pass renders (attachment / 4) picks words 0-1 or 2-3.
            let idx = self.attachment();
            let zero = self.prog.op0(Op::Sub, vec![idx, idx]);
            let two = self.konst(2);
            let hit = self.prog.op0(Op::Srl, vec![idx, two]);
            for w in 0..2 {
                let lo = words[w].unwrap_or(zero);
                let hi = words[w + 2].unwrap_or(zero);
                let d = self.prog.op0(Op::Sub, vec![hi, lo]);
                let m = self.prog.op0(Op::Mul, vec![hit, d]);
                out[w] = Some((self.prog.op0(Op::Add, vec![lo, m]), 0u8));
            }
        }
        for o in out.iter().flatten() {
            self.prog.out_roots.push(o.0);
        }
        self.outs.frag = out;
    }
    /// Half-float output: converts each f32 channel to f16 (round to nearest even, denormals,
    /// overflow to infinity, NaN) and packs two channels per word.
    pub unsafe fn epilogue_half(&mut self) {
        let nch = self.flags.half_channels();
        let (x0, x0c) = self.outs.frag[0].unwrap();
        let mut pw: [Option<u32>; 2] = [None; 2];
        for n in 0..nch {
            let src = if n == 0 {
                Some((x0, x0c))
            } else {
                self.outs.frag[n]
            };
            let Some(x) = src else { continue };
            let h = self.prog.opc(Op::FcvtHS, &[x]);
            let h = if n & 1 == 0 {
                h
            } else {
                let c = self.konst(16);
                self.prog.opc(Op::Sll, &[(h, 0), (c, 0)])
            };
            pw[n / 2] = Some(match pw[n / 2] {
                None => h,
                Some(a) => self.prog.opc(Op::Or, &[(a, 0), (h, 0)]),
            });
        }
        self.outs.frag = [pw[0].map(|p| (p, 0)), pw[1].map(|p| (p, 0)), None, None];
        for p in pw.iter().flatten() {
            self.prog.out_roots.push(*p);
        }
    }
    /// Packs four 8-bit channel values into one word, channel 3 in the top byte.
    pub unsafe fn epilogue_bytes_packed(&mut self) {
        let (mut p, mut pc) = self.outs.frag[3].unwrap();
        let sh = self.konst(8);
        for c in (0..3).rev() {
            {
                let d = self.prog.next_vreg;
                self.prog.next_vreg += 1;
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Sll.into(),
                    dst: d,
                    srcs: vec![p, sh],
                    swz: vec![pc, 0],
                    imm: 0,
                });
                p = d;
                pc = 0;
            }
            if let Some((v, comp)) = self.outs.frag[c] {
                let d = self.prog.next_vreg;
                self.prog.next_vreg += 1;
                self.prog.instrs.push(BorgInstr {
                    mnem: Op::Or.into(),
                    dst: d,
                    srcs: vec![p, v],
                    swz: vec![pc, comp],
                    imm: 0,
                });
                p = d;
                pc = 0;
            }
        }
        self.outs.frag = [Some((p, pc)), None, None, None];
        self.prog.out_roots.push(p);
    }
}
