// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! Where constants live: preset registers, or code that builds them.

use crate::state::{ShaderState, Stage};
use crate::Program;
use crate::{BorgInstr, Loc};
use crate::HashMap;
use crate::opcodes::Op;
use crate::Mnem;


/// Where the shader's constants live.
pub struct Consts {
    /// The stage's preset registers and the constants they hold.
    pub cp: ConstPool,
    /// Each constant's placeholder vreg by its bits, and back: const_immediates (draw shaders) or
    /// place_compute_consts makes it code or a preset.
    pub kreg: HashMap<u32, u32>,
    pub kval: HashMap<u32, u32>,
    /// 1.0, once built.
    pub one: Option<u32>,
}

impl Consts {
    pub fn new(regs: &'static [u8]) -> Self {
        Consts { cp: ConstPool::new(regs), kreg: HashMap::default(), kval: HashMap::default(), one: None }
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
    pub fn zero(&mut self, prog: &mut Program, r30: Loc) -> u32 {
        if let Some(z) = self.zero {
            return z;
        }
        let f = prog.fresh();
        prog.loc.insert(f, r30);
        let z = prog.fresh();
        prog.instrs.push(crate::BorgInstr { mnem: Op::Sub.into(), dst: z, srcs: vec![f, f], swz: vec![0, 0], imm: 0 });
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

    /// A register holding `bits`: a placeholder that later passes build in code or preset.
    pub fn konst(&mut self, bits: u32) -> u32 {
        match self.stage {
            Stage::Compute => self.cs_const(bits),
            Stage::Vertex if bits == 0 => {
                let r30 = self.sys_loc(30);
                self.consts.cp.zero(&mut self.prog, r30)
            }
            _ => self.cs_const(bits),
        }
    }

    /// The bits a constant's register holds: a placeholder or a preset register.
    pub fn bits_of(&self, v: u32) -> Option<u32> {
        if let Some(&b) = self.consts.kval.get(&v) {
            return Some(b);
        }
        match self.prog.loc.get(&v) {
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
            Stage::Vertex | Stage::Fragment => self.cs_const(1.0f32.to_bits()),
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
    fn vertex_zero_is_r30_minus_r30() {
        let mut c = cx(true);
        let z = c.konst(0);
        assert_eq!((c.prog.instrs[0].mnem, c.konst(0)), (Mnem::Op(Op::Sub), z));
    }

    #[test]
    fn draw_constants_are_deduplicated_placeholders() {
        let mut c = cx(false);
        let (a, b) = (c.konst(5), c.konst(6));
        assert_eq!(c.konst(5), a);
        assert_eq!((c.bits_of(a), c.bits_of(b)), (Some(5), Some(6)));
        assert!(c.prog.instrs.is_empty() && !c.prog.loc.contains_key(&a));
    }
}
