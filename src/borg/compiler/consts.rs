// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! Where constants live: preset registers and the uniform window.

use crate::state::{ShaderState, Stage};
use crate::Program;
use crate::{BorgInstr, Loc};
use crate::{HashMap, HashSet};
use crate::opcodes::Op;
use crate::Mnem;

/// Constants a window takes past its own words; beyond them konst hands out placeholders.
const OVERFLOW: usize = 64;

/// Where the shader's constants live.
pub struct Consts {
    /// The stage's preset registers and the constants they hold.
    pub cp: ConstPool,
    /// The uniform window: constants and push words read through funct3.
    pub win: Window,
    /// Compute: each constant's placeholder vreg by its bits, and back; place_compute_consts places them.
    pub kreg: HashMap<u32, u32>,
    pub kval: HashMap<u32, u32>,
    /// 1.0, once built.
    pub one: Option<u32>,
}

impl Consts {
    pub fn new(regs: &'static [u8], stage: Stage) -> Self {
        let win = if stage == Stage::Vertex { Window::vertex() } else { Window::fragment() };
        Consts { cp: ConstPool::new(regs), win, kreg: HashMap::default(), kval: HashMap::default(), one: None }
    }
}

/// A draw shader's uniform window: words u{base}.. in creation order. const_immediates builds
/// them in code and prune_window drops the words no instruction reads any more.
pub struct Window {
    base: u8,
    size: usize,
    words: Vec<(u8, u32)>,
    vregs: HashMap<u32, u32>,
}

impl Window {
    pub fn fragment() -> Self {
        Window { base: 20, size: 11, words: Vec::new(), vregs: HashMap::default() }
    }

    pub fn vertex() -> Self {
        Window { base: 25, size: 6, words: Vec::new(), vregs: HashMap::default() }
    }

    /// The words a shader may have before konst hands out placeholders.
    pub fn max(&self) -> usize {
        self.size - 2 + OVERFLOW
    }

    /// The window word holding `bits`; None when the shader has more constants than fit.
    pub fn word(&mut self, prog: &mut Program, bits: u32) -> Option<u32> {
        if let Some(&v) = self.vregs.get(&bits) {
            return Some(v);
        }
        if self.words.len() >= self.max() {
            return None;
        }
        let u = self.base + self.words.len() as u8;
        self.words.push((u, bits));
        let v = prog.fresh();
        prog.loc.insert(v, Loc::Uniform(u));
        self.vregs.insert(bits, v);
        Some(v)
    }
}

pub struct ConstPool {
    regs: &'static [u8],
    count: usize,
    uniforms: Vec<(u8, u32)>,
    pub(crate) zero: Option<u32>,
}

impl ConstPool {
    pub fn new(regs: &'static [u8]) -> Self {
        ConstPool {
            regs,
            count: 0,
            uniforms: Vec::new(),
            zero: None,
        }
    }

    /// 0, built once as r30 - r30.
    pub fn zero(&mut self, prog: &mut Program) -> u32 {
        if let Some(z) = self.zero {
            return z;
        }
        let f = prog.fresh();
        prog.loc.insert(f, crate::Loc::Fixed(30));
        let z = prog.fresh();
        prog.instrs.push(crate::BorgInstr { mnem: Op::Isub.into(), dst: z, srcs: vec![f, f], swz: vec![0, 0], imm: 0 });
        self.zero = Some(z);
        z
    }

    /// A preset register the driver fills with `bits`.
    pub fn preset(&mut self, bits: u32) -> Option<u8> {
        let r = self.alloc_reg()?;
        self.uniforms.push((r, bits));
        Some(r)
    }

    /// `r` holds no constant after all.
    pub fn unpreset(&mut self, r: u8) {
        self.uniforms.retain(|&(x, _)| x != r);
    }

    /// The registers handed out as presets so far.
    pub fn preset_regs(&self) -> &[u8] {
        &self.regs[..self.count]
    }

    pub fn free_regs(&self) -> usize {
        self.regs.len() - self.count
    }

    pub fn presets(&self) -> &[(u8, u32)] {
        &self.uniforms
    }

    /// The next preset register; None when they are all taken.
    pub fn alloc_reg(&mut self) -> Option<u8> {
        let reg = *self.regs.get(self.count)?;
        self.count += 1;
        Some(reg)
    }
}

impl ShaderState {
    fn window_word(&mut self, bits: u32) -> u32 {
        // Beyond the window: a placeholder const_immediates builds in code.
        match self.consts.win.word(&mut self.prog, bits) {
            Some(v) => v,
            None => self.cs_const(bits),
        }
    }

    /// A preset register the driver fills with `bits`.
    pub(crate) fn preset(&mut self, bits: u32) -> u8 {
        self.consts.cp.preset(bits).unwrap_or_else(|| {
            self.refuse("more constants than preset registers");
            0
        })
    }

    /// A preset register the driver or the grid split fills.
    pub(crate) fn spare_reg(&mut self) -> u8 {
        self.consts.cp.alloc_reg().unwrap_or_else(|| {
            self.refuse("more constants than preset registers");
            0
        })
    }

    /// A register holding `bits`: a window word in a fragment or vertex shader, which
    /// const_immediates builds in code; a placeholder in a compute shader.
    pub fn konst(&mut self, bits: u32) -> u32 {
        match self.stage {
            Stage::Compute => self.cs_const(bits),
            Stage::Vertex if bits == 0 => self.consts.cp.zero(&mut self.prog),
            _ => self.window_word(bits),
        }
    }

    /// The window words the driver stages for the draw, (u, bits).
    pub fn window(&self) -> Vec<(u8, u32)> {
        self.consts.win.words.clone()
    }

    /// The bits a constant's register holds: a placeholder, a window word or a preset register.
    pub fn bits_of(&self, v: u32) -> Option<u32> {
        if let Some(&b) = self.consts.kval.get(&v) {
            return Some(b);
        }
        match self.prog.loc.get(&v) {
            Some(&Loc::Uniform(u)) => self.consts.win.words.iter().find(|&&(w, _)| w == u).map(|&(_, b)| b),
            Some(&Loc::Fixed(r)) => self.consts.cp.uniforms.iter().find(|&&(x, _)| x == r).map(|&(_, b)| b),
            _ => None,
        }
    }

    /// 1.0, built once.
    pub fn one(&mut self) -> u32 {
        if let Some(v) = self.consts.one {
            return v;
        }
        let v = match self.stage {
            Stage::Compute => self.cs_const(1.0f32.to_bits()),
            // A pinned register is not staged for a draw's vertex shader.
            Stage::Vertex | Stage::Fragment => self.window_word(1.0f32.to_bits()),
            Stage::Other => {
                let (v, reg) = (self.prog.fresh(), self.preset(1.0f32.to_bits()));
                self.prog.loc.insert(v, crate::Loc::Fixed(reg));
                v
            }
        };
        self.consts.one = Some(v);
        v
    }

    /// A constant's placeholder register; place_compute_consts makes it a preset or builds it near its uses.
    pub(crate) fn cs_const(&mut self, bits: u32) -> u32 {
        if let Some(&v) = self.consts.kreg.get(&bits) {
            return v;
        }
        let v = self.prog.fresh();
        self.consts.kreg.insert(bits, v);
        self.consts.kval.insert(v, bits);
        v
    }

    /// The most used constants become preset registers, as many as are free; the rest are built near
    /// each use and reused for 16 instructions. One inside an `if` moves before its outermost
    /// EXPUSH, so the later uses find it in every lane; with `hoist` off it stays in place and a
    /// mask change forgets it.
    pub(crate) fn place_compute_consts(&mut self, hoist: bool) -> Result<(), String> {
        let mut uses: HashMap<u32, usize> = HashMap::default();
        for i in &self.prog.instrs {
            for s in &i.srcs {
                if self.consts.kval.contains_key(s) {
                    *uses.entry(*s).or_insert(0) += 1;
                }
            }
        }
        let mut ks: Vec<(u32, u32)> = uses.keys().map(|&v| (v, self.consts.kval[&v])).collect();
        ks.sort_by_key(|&(v, b)| (std::cmp::Reverse(uses[&v]), b));
        let (keep, built) = ks.split_at(ks.len().min(self.consts.cp.free_regs()));
        for &(v, bits) in keep {
            let r = self.preset(bits);
            self.prog.loc.insert(v, Loc::Fixed(r));
            self.spill.pinned.push((v, r, bits));
        }
        if built.is_empty() {
            return Ok(());
        }
        let built: HashMap<u32, u32> = built.iter().copied().collect();
        const GAP: usize = 16;
        let mut near: HashMap<u32, (u32, usize)> = HashMap::default();
        let mut frames: Vec<HashMap<u32, (u32, usize)>> = vec![];
        let (mut depth, mut anchor) = (0usize, 0usize);
        let mut out: Vec<BorgInstr> = Vec::with_capacity(self.prog.instrs.len());
        for (n, mut ins) in std::mem::take(&mut self.prog.instrs).into_iter().enumerate() {
            for s in ins.srcs.iter_mut() {
                let Some(&bits) = built.get(s) else { continue };
                if near.get(s).map_or(true, |&(_, last)| n - last > GAP) {
                    let mut code = Vec::new();
                    let v = self.materialize(&mut code, bits);
                    self.spill.remat.insert(v, bits);
                    let hoisted = hoist && depth > 0;
                    let (at, k) = (if hoisted { anchor } else { out.len() }, code.len());
                    out.splice(at..at, code);
                    anchor += if hoisted { k } else { 0 };
                    near.insert(*s, (v, n));
                }
                let e = near.get_mut(s).unwrap();
                e.1 = n;
                *s = e.0;
            }
            match ins.mnem {
                Mnem::Op(Op::Expush) => {
                    if depth == 0 {
                        anchor = out.len();
                    }
                    depth += 1;
                    if !hoist {
                        frames.push(near.clone());
                    }
                }
                // Registers do not survive the other quads' turns, nor a loop's back edge.
                Mnem::Op(Op::Barrier | Op::Brz | Op::Brnz | Op::Bne | Op::Beq | Op::Jmp) | Mnem::Label => near.clear(),
                Mnem::Op(Op::Exelse) if !hoist => near = frames.last().cloned().unwrap_or(near),
                Mnem::Op(Op::Expop) => {
                    depth = depth.saturating_sub(1);
                    if let Some(f) = frames.pop() {
                        near = f;
                    }
                }
                _ => {}
            }
            out.push(ins);
        }
        self.prog.instrs = out;
        Ok(())
    }

    /// Drops the window words no instruction reads and renumbers the rest.
    pub fn prune_window(&mut self) {
        let used: HashSet<u32> = self.prog.instrs.iter().flat_map(|i| i.srcs.iter().copied()).collect();
        let base = self.consts.win.base;
        let mut renum: HashMap<u8, u8> = HashMap::default();
        for (u, b) in std::mem::take(&mut self.consts.win.words) {
            if self.consts.win.vregs.get(&b).is_some_and(|v| used.contains(v)) {
                renum.insert(u, base + self.consts.win.words.len() as u8);
                self.consts.win.words.push((renum[&u], b));
            } else {
                self.consts.win.vregs.remove(&b);
            }
        }
        for m in self.prog.loc.values_mut() {
            if let Loc::Uniform(u) = m {
                *u = renum.get(u).copied().unwrap_or(*u);
            }
        }
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Flags;

    fn cx(vertex: bool) -> ShaderState {
        ShaderState::new(&[17, 18, 19], if vertex { Stage::Vertex } else { Stage::Fragment }, Flags(0))
    }

    #[test]
    fn const_regs_run_out() {
        let mut c = cx(false);
        assert_eq!((c.consts.cp.alloc_reg(), c.consts.cp.alloc_reg(), c.consts.cp.alloc_reg()), (Some(17), Some(18), Some(19)));
        assert_eq!(c.consts.cp.alloc_reg(), None);
    }

    #[test]
    fn vertex_window_words_start_at_u25_and_dedupe() {
        let mut c = cx(true);
        let a = c.konst(0x3f80_0000);
        assert_eq!(c.konst(0x3f80_0000), a);
        c.konst(0x4000_0000);
        assert_eq!(c.window(), [(25, 0x3f80_0000), (26, 0x4000_0000)]);
        assert!(matches!(c.prog.loc[&a], crate::Loc::Uniform(25)));
    }

    #[test]
    fn vertex_zero_is_r30_minus_r30_and_words_go_past_the_window() {
        let mut c = cx(true);
        let z = c.konst(0);
        assert_eq!((c.prog.instrs[0].mnem, c.konst(0)), (Mnem::Op(Op::Isub), z));
        for b in 1..=7 {
            c.konst(b);
        }
        assert_eq!(c.window().len(), 7);
    }

    #[test]
    fn fragment_window_numbers_from_u20_and_dedupes() {
        let mut c = cx(false);
        let (a, b) = (c.konst(5), c.konst(6));
        assert_eq!((c.konst(5), c.window()), (a, vec![(20, 5), (21, 6)]));
        assert!(matches!((c.prog.loc[&a], c.prog.loc[&b]), (crate::Loc::Uniform(20), crate::Loc::Uniform(21))));
    }

    #[test]
    fn fragment_window_overflow_is_built_in_code() {
        let mut c = cx(false);
        let n = Window::fragment().max() as u32;
        let vs: Vec<u32> = (0..=n).map(|b| c.konst(b)).collect();
        assert!(c.refusal().is_ok());
        assert_eq!(c.bits_of(vs[n as usize]), Some(n));
        assert!(c.consts.kval.contains_key(&vs[n as usize]));
    }
}
