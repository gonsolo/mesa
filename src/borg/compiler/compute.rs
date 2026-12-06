// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! Compute shaders: their entry point, memory windows and value tracking.

use crate::Comp;
use crate::{BorgInstr, NO_DST};
use crate::isel::resolve_vm;
use crate::state::{Selection, ShaderState, Stage};
use crate::Loc;
use compiler::bindings::*;
use compiler::nir::AsDef;
use crate::HashMap;
use crate::opcodes::{Op, CSR_GROUP_ID_X, CSR_ROOT};
use crate::Mnem;

pub(crate) const SLOT_BASE_WORDS: u32 = 0x40000;
pub(crate) const SLOT_WORDS: u32 = 0x80000;
/// The same windows as byte addresses, for LW and SW.
const SLOT_BASE: u32 = 4 * SLOT_BASE_WORDS;
const SLOT_BYTES: u32 = 4 * SLOT_WORDS;
const LANES: u32 = 4; // BorgConfig.Simt: fragLanes
const MAX_WORDS: usize = 16379; // the code at 0xF0000 up to the root
                                // table at 0xFFFF0, with its HALT
pub(crate) const WG_BASE_REG: u32 = 12;
/// Binding slots, enough for Vulkan 1.0's per-stage limits (12 uniform, 4 storage buffers, 16
/// sampled and 4 storage images); shared memory and the spill slots follow the windows they had.
pub(crate) const WINDOWS: u32 = 40;
/// The dispatch's block in device memory at CSR root (borgvk dispatch.rs): the root table, the
/// 32 push constant words, each slot's buffer size in bytes, then each slot's base address and
/// offset limit (range - 4).
const PUSH_OFF: u32 = 16;
const SIZES_OFF: u32 = PUSH_OFF + 128;
const TABLE_OFF: u32 = SIZES_OFF + 4 * WINDOWS;

pub(crate) struct Out {
    pub words: Vec<u32>,
    pub regs: Vec<(u8, u32)>,
    pub local: [u32; 3],
    /// bit 0: uses atomics, so the grid must not be split across runs.
    /// bit 1: reads NumWorkGroups; bits 8-12 name the preset register of x (y, z below it).
    /// bit 2: packed: four one-invocation workgroups along x share a quad, `local` is (4, 1, 1).
    /// bit 3: no shared memory, BARRIER or spill slots, so workgroups may overlap.
    pub flags: u32,
}

// ---------------------------------------------------------------------------------------------
// Compute as a stage of the graphics selector: the ALU ops are select.rs's,
// what follows is only what a compute shader has and a draw has not.

/// Compute-only selection state.
#[derive(Default)]
pub struct ComputeState {
    desc: HashMap<u32, (u32, u32)>, // descriptor marker vreg -> (set, binding)
    base_used: bool,
    atomics: bool,
    shared: bool, // shared memory or a BARRIER: one workgroup at a time
    packed: bool,
    nwg: Option<u8>,
    presets: Vec<(u8, u32)>, // registers the driver or the grid split fills
    ws: [u32; 3],
    pub(crate) slots: HashMap<u32, (u32, u32)>, // binding slot -> base and limit
                                                // vregs, loaded in the prologue
    root: Option<u32>, // the dispatch block's address, read in the prologue
    pub(crate) prologue: Vec<BorgInstr>,
}

/// A value while selecting: a known constant or a register component.
#[derive(Clone, Copy)]
pub(crate) enum Val {
    K(u32),
    R(u32, u8),
}

/// Word index of the compute job's slot WINDOWS + 2. Its first POOL_MAX words held the constant
/// pool and are unused now.
pub(crate) const POOL_BASE_WORDS: u32 = SLOT_BASE_WORDS + (WINDOWS + 2) * SLOT_WORDS;
pub(crate) const POOL_MAX: usize = 4096;
/// Spill slots follow in slot WINDOWS + 2, one word per invocation of the workgroup.
pub(crate) const SPILL_BASE_WORDS: u32 = POOL_BASE_WORDS + POOL_MAX as u32;

impl ShaderState {
    pub(crate) fn invocations(&self) -> u32 {
        self.cs.ws.iter().product()
    }

    /// ISA v2 (B8 step 10): a LOAD or STORE of a word index becomes LW or SW of its byte address
    /// (LS_BASE is 0 for compute).
    fn byte_accesses(&mut self) {
        let prog = std::mem::take(&mut self.prog.instrs);
        let mut out = Vec::with_capacity(prog.len());
        for mut i in prog {
            if let Mnem::Op(op @ (Op::Load | Op::Store)) = i.mnem {
                let (a, c) = (i.srcs[0], i.swz[0]);
                i.srcs[0] = match self.consts.kval.get(&a) {
                    Some(&w) => self.konst(w.wrapping_mul(4)),
                    None => {
                        let (t, two) = (self.prog.fresh(), self.konst(2));
                        out.push(BorgInstr { mnem: Op::Sll.into(), dst: t, srcs: vec![a, two],
                            swz: vec![c, 0], imm: 0 });
                        t
                    }
                };
                i.swz[0] = 0;
                i.mnem = if op == Op::Load { Op::Lw.into() } else { Op::Sw.into() };
            }
            out.push(i);
        }
        self.prog.instrs = out;
    }

    /// Moves each load of a constant address down to its first use, past stores to other constant
    /// addresses: a whole-struct copy loads every word before it stores any.
    fn sink_loads(&mut self) {
        let (prog, kval) = (&mut self.prog.instrs, &self.consts.kval);
        for i in (0..prog.len()).rev() {
            if !matches!(prog[i].mnem, Mnem::Op(Op::Load | Op::Lw)) {
                continue;
            }
            let Some(&a) = kval.get(&prog[i].srcs[0]) else { continue };
            let d = prog[i].dst;
            let mut j = i + 1;
            while j < prog.len() {
                let n = &prog[j];
                let stop = n.dst == d || n.srcs.contains(&d) || match n.mnem {
                    Mnem::Op(Op::Store | Op::Sw) => kval.get(&n.srcs[0]).map_or(true, |&b| b == a),
                    _ if crate::has_effect(n) => true,
                    m => crate::block::starts_block(m) || crate::block::ends_block(m),
                };
                if stop {
                    break;
                }
                j += 1;
            }
            let ins = prog.remove(i);
            prog.insert(j - 1, ins);
        }
    }

}

impl Selection<'_> {
    /// A source component as a register operand; a scalar constant gets its register here.
    pub(crate) fn operand(&mut self, d: u32, c: u8) -> Comp {
        if !self.sel.vec_map.contains_key(&d) {
            if let Some(&bits) = self.sel.nir.consts.get(&d) {
                return (self.konst(bits), 0);
            }
        }
        let (v, c) = resolve_vm(&self.sel.vec_map, d, c);
        if !self.sel.vec_map.contains_key(&v) && !self.prog.loc.contains_key(&v) {
            if let Some(&bits) = self.sel.nir.consts.get(&v) {
                return (self.konst(bits), 0);
            }
        }
        (v, c)
    }

    fn known(&self, d: u32, c: u8) -> Option<u32> {
        let (v, _) = resolve_vm(&self.sel.vec_map, d, c);
        if let Some(&b) = self.consts.kval.get(&v) {
            return Some(b);
        }
        if !self.sel.vec_map.contains_key(&v) {
            if let Some(&b) = self.sel.nir.consts.get(&v) {
                return Some(b);
            }
        }
        match self.prog.loc.get(&v) {
            Some(Loc::Fixed(_)) => self.bits_of(v),
            _ => None,
        }
    }

    pub(crate) fn val(&mut self, s: &nir_src, c: u8) -> Val {
        let d = s.as_def().index;
        match self.known(d, c) {
            Some(b) => Val::K(b),
            None => {
                let (v, k) = self.operand(d, c);
                Val::R(v, k)
            }
        }
    }

    pub(crate) fn vreg(&mut self, v: Val) -> Comp {
        match v {
            Val::K(b) => (self.konst(b), 0),
            Val::R(r, c) => (r, c),
        }
    }

    pub(crate) fn fixed(&mut self, r: u8) -> u32 {
        let v = self.prog.fresh();
        let l = self.sys_loc(r);
        self.prog.loc.insert(v, l);
        v
    }

    pub(crate) fn bin(&mut self, mnem: Op, a: Val, b: Val) -> Val {
        let (a, b) = (self.vreg(a), self.vreg(b));
        Val::R(self.prog.opc(mnem, &[a, b]), 0)
    }

    pub(crate) fn add(&mut self, a: Val, b: Val) -> Val {
        match (a, b) {
            (Val::K(x), Val::K(y)) => Val::K(x.wrapping_add(y)),
            (Val::K(0), o) | (o, Val::K(0)) => o,
            _ => self.bin(Op::Add, a, b),
        }
    }

    fn mul(&mut self, a: Val, b: Val) -> Val {
        match (a, b) {
            (Val::K(x), Val::K(y)) => Val::K(x.wrapping_mul(y)),
            _ => self.bin(Op::Mul, a, b),
        }
    }

    fn shr(&mut self, a: Val, n: u32) -> Val {
        match a {
            Val::K(x) => Val::K(x >> n),
            _ => self.bin(Op::Srl, a, Val::K(n)),
        }
    }

    fn mask(&mut self, a: Val) -> Val {
        match a {
            Val::K(x) => Val::K(x & (SLOT_BYTES - 1)),
            _ => self.bin(Op::And, a, Val::K(SLOT_BYTES - 1)),
        }
    }

    fn set(&mut self, d: u32, vals: &[Val]) {
        if let [Val::K(b)] = vals {
            self.sel.nir.consts.insert(d, *b);
            return;
        }
        let comps: Vec<Comp> = vals.iter().map(|&v| self.vreg(v)).collect();
        self.sel.vec_map.insert(d, comps);
    }

    fn fail(&mut self, m: String) {
        self.refuse(m);
    }

    /// An integer op on constants: folded, so an address stays a constant.
    pub(crate) fn fold_const(&mut self, alu: &nir_alu_instr) -> bool {
        let s = alu.srcs_as_slice();
        if alu.def.num_components != 1 || s.len() != 2 {
            return false;
        }
        let (Some(a), Some(b)) = (self.known(s[0].src.as_def().index, s[0].swizzle[0]),
            self.known(s[1].src.as_def().index, s[1].swizzle[0])) else {
            return false;
        };
        let r = match alu.op {
            nir_op_iadd => a.wrapping_add(b),
            nir_op_isub => a.wrapping_sub(b),
            nir_op_imul => a.wrapping_mul(b),
            nir_op_ishl => a << (b & 31),
            nir_op_ushr => a >> (b & 31),
            nir_op_iand => a & b,
            nir_op_ior => a | b,
            nir_op_ixor => a ^ b,
            _ => return false,
        };
        self.sel.nir.consts.insert(alu.def.index, r);
        true
    }

    /// `t` where the condition `c` (1.0 or 0.0) holds, else `e`, bit for bit: an arithmetic blend
    /// turns an infinity into NaN and changes integer bits.
    /// c ? t : e bit for bit: Zicond.
    fn select(&mut self, c: Comp, t: Comp, e: Comp) -> u32 {
        let ci = match (self.sel.int_bool.get(&c.0), self.sel.cond_int.get(&c)) {
            (Some(&b), _) if c.1 == 0 => b,
            (_, Some(&i)) => i,
            _ => {
                let i = (self.prog.opc(Op::FcvtWS, &[c]), 0);
                self.sel.cond_int.insert(c, i);
                i
            }
        };
        let tk = self.prog.opc(Op::CzeroEqz, &[t, ci]);
        let ek = self.prog.opc(Op::CzeroNez, &[e, ci]);
        self.prog.opc(Op::Or, &[(tk, 0), (ek, 0)])
    }

    pub(crate) unsafe fn exact_minmax(&mut self, alu: &nir_alu_instr) {
        let s = alu.srcs_as_slice();
        let a = resolve_vm(&self.sel.vec_map, s[0].src.as_def().index, s[0].swizzle[0]);
        let b = resolve_vm(&self.sel.vec_map, s[1].src.as_def().index, s[1].swizzle[0]);
        let d = self.prog.fsub(b, a);
        let lt = self.fstep((d, 0));
        let v = if alu.op == nir_op_fmin { self.select((lt, 0), a, b) }
            else { self.select((lt, 0), b, a) };
        self.sel.vec_map.insert(alu.def.index, vec![(v, 0)]);
    }

    pub(crate) unsafe fn exact_bcsel(&mut self, alu: &nir_alu_instr) {
        let s = alu.srcs_as_slice();
        let comps = (0..alu.def.num_components as usize)
            .map(|k| {
                let c = resolve_vm(&self.sel.vec_map, s[0].src.as_def().index, s[0].swizzle[k]);
                let t = resolve_vm(&self.sel.vec_map, s[1].src.as_def().index, s[1].swizzle[k]);
                let e = resolve_vm(&self.sel.vec_map, s[2].src.as_def().index, s[2].swizzle[k]);
                (self.select(c, t, e), 0u8)
            })
            .collect();
        self.sel.vec_map.insert(alu.def.index, comps);
    }

    fn int_eq(&mut self, a: Val, b: Val) -> Val {
        if let (Val::K(x), Val::K(y)) = (a, b) {
            return Val::K((x == y) as u32);
        }
        let (a, b) = (self.vreg(a), self.vreg(b));
        let r = self.iseq(a, b);
        Val::R(r.0, r.1)
    }

    fn int(&mut self, mnem: Op, a: Val, b: Val) -> Val {
        match (mnem, a, b) {
            (_, Val::K(x), Val::K(y)) => Val::K(match mnem {
                Op::Slt => ((x as i32) < (y as i32)) as u32,
                Op::And => x & y,
                Op::Or => x | y,
                _ => x ^ y,
            }),
            (Op::And, Val::K(1), o) | (Op::And, o, Val::K(1)) | (Op::Or, Val::K(0), o)
            | (Op::Or, o, Val::K(0)) => o,
            (Op::And, Val::K(0), _) | (Op::And, _, Val::K(0)) => Val::K(0),
            (Op::Or, Val::K(1), _) | (Op::Or, _, Val::K(1)) => Val::K(1),
            _ => self.bin(mnem, a, b),
        }
    }

    /// An integer that orders like the float, with -0 equal to +0, whether it is NaN, and
    /// whether a NaN key can lie below or above every number's key.
    unsafe fn float_key(&mut self, s: &nir_alu_src) -> (Val, Val, bool, bool) {
        let d = s.src.as_def();
        if let Some(&b) = self.sel.nir.consts.get(&d.index).filter(|_| d.num_components == 1) {
            let m = b & 0x7fff_ffff;
            let nan = m > 0x7f80_0000;
            return (Val::K(if b >> 31 != 0 { m.wrapping_neg() } else { m }), Val::K(nan as u32),
                nan, nan);
        }
        let x = resolve_vm(&self.sel.vec_map, d.index, s.swizzle[0]);
        let (x, inf) = (Val::R(x.0, x.1), Val::K(0x7f80_0000));
        // Vulkan lets a vertex or fragment shader assume no NaN; compute keeps them exact.
        let nan = |s: &mut Self, m: Val| if s.stage == Stage::Compute { s.int(Op::Slt, inf, m) }
            else { Val::K(0) };
        let nan_free = self.stage != Stage::Compute;
        if d.parent_instr().as_alu().is_some_and(|p| p.op == nir_op_fabs) {
            return (x, nan(self, x), false, !nan_free);
        }
        let m = self.bin(Op::And, x, Val::K(0x7fff_ffff));
        let sign = self.bin(Op::Sra, x, Val::K(31));
        let f = self.bin(Op::Xor, m, sign);
        (self.bin(Op::Sub, f, sign), nan(self, m), !nan_free, !nan_free)
    }

    fn positive_const(&self, s: &nir_alu_src) -> Option<u32> {
        let d = s.src.as_def();
        self.sel.nir.consts.get(&d.index).filter(|_| d.num_components == 1).copied()
            .filter(|&b| b > 0 && b < 0x7f80_0000)
    }

    /// A float's raw bits as its key, for a compare against a positive constant.
    fn raw_key(&mut self, s: &nir_alu_src) -> (Val, Val, bool, bool) {
        let k = match self.positive_const(s) {
            Some(b) => Val::K(b),
            None => {
                let x = resolve_vm(&self.sel.vec_map, s.src.as_def().index, s.swizzle[0]);
                Val::R(x.0, x.1)
            }
        };
        (k, Val::K(0), false, false)
    }

    /// Float compares on the bits: the FSTEP of a difference is wrong for NaN, equal infinities
    /// and differences that flush to zero.
    pub(crate) unsafe fn exact_compare(&mut self, alu: &nir_alu_instr) {
        let s = alu.srcs_as_slice();
        let same = s[0].src.as_def().index == s[1].src.as_def().index
            && s[0].swizzle[0] == s[1].swizzle[0];
        // Without NaN, a float orders against a positive constant as its raw bits do as a signed
        // word: a negative float, -0 among them, has the sign bit set.
        let raw = self.stage != Stage::Compute && !same
            && self.positive_const(&s[0]).is_some() != self.positive_const(&s[1]).is_some();
        let (ka, na, alo, ahi) = if raw { self.raw_key(&s[0]) } else { self.float_key(&s[0]) };
        let (kb, nb, blo, bhi) = if same { (ka, na, alo, ahi) } else if raw { self.raw_key(&s[1]) }
            else { self.float_key(&s[1]) };
        let unord = self.int(Op::Or, na, nb);
        let ord = self.int(Op::Xor, unord, Val::K(1));
        // NaN keys lie outside the numbers' keys: a NaN where it already makes the compare false
        // needs no mask.
        let eq_ord = if !(alo || ahi) || !(blo || bhi) { Val::K(1) } else { ord };
        let lt_ord = if !alo && !bhi { Val::K(1) } else { ord };
        let ge_ord = if !ahi && !blo { Val::K(1) } else { ord };
        let r = match alu.op {
            nir_op_flt | nir_op_slt => {
                let lt = self.int(Op::Slt, ka, kb);
                self.int(Op::And, lt, lt_ord)
            }
            nir_op_fge | nir_op_sge => {
                let lt = self.int(Op::Slt, ka, kb);
                let ge = self.int(Op::Xor, lt, Val::K(1));
                self.int(Op::And, ge, ge_ord)
            }
            nir_op_feq | nir_op_seq => {
                let eq = if same { Val::K(1) } else { self.int_eq(ka, kb) };
                self.int(Op::And, eq, eq_ord)
            }
            _ => {
                let eq = if same { Val::K(1) } else { self.int_eq(ka, kb) };
                let eq = self.int(Op::And, eq, eq_ord);
                self.int(Op::Xor, eq, Val::K(1))
            }
        };
        match r {
            Val::K(b) => self.set(alu.def.index,
                &[Val::K(if b != 0 { 1.0f32.to_bits() } else { 0 })]),
            Val::R(v, c) => {
                let f = self.prog.opc(Op::FcvtSW, &[(v, c)]);
                self.sel.int_bool.insert(f, (v, c));
                self.sel.vec_map.insert(alu.def.index, vec![(f, 0)]);
            }
        }
    }

    pub(crate) unsafe fn undef(&mut self, u: &nir_undef_instr) {
        let zeros = vec![Val::K(0); u.def.num_components as usize];
        self.set(u.def.index, &zeros);
    }

    /// The slot of the buffer named by `idx`.
    fn slot(&mut self, idx: &nir_src) -> Option<u32> {
        let m = resolve_vm(&self.sel.vec_map, idx.as_def().index, 0).0;
        let s = self.cs.desc.get(&m).map(|&(set, binding)| set * 16 + binding);
        if s.is_none() {
            self.fail("buffer index is not a known binding".into());
        }
        s
    }

    /// A binding's base address and offset limit from the table, loaded once at the start.
    fn slot_regs(&mut self, slot: u32) -> (u32, u32) {
        if let Some(&r) = self.cs.slots.get(&slot) {
            return r;
        }
        let start = self.prog.instrs.len();
        let root = Val::R(self.root(), 0);
        let base = self.load_at(root, (TABLE_OFF + 8 * slot) / 4);
        let lim = self.load_at(root, (TABLE_OFF + 8 * slot + 4) / 4);
        let moved: Vec<BorgInstr> = self.prog.instrs.drain(start..).collect();
        self.cs.prologue.extend(moved);
        let (Val::R(b, _), Val::R(l, _)) = (base, lim) else { unreachable!() };
        self.cs.slots.insert(slot, (b, l));
        (b, l)
    }

    /// The dispatch block's address, from CSR root at the start.
    fn root(&mut self) -> u32 {
        if let Some(r) = self.cs.root {
            return r;
        }
        let r = self.prog.fresh();
        self.cs.prologue.push(BorgInstr { mnem: Op::Csrrs.into(), dst: r, srcs: vec![],
            swz: vec![], imm: CSR_ROOT });
        self.cs.root = Some(r);
        r
    }

    /// Address of an access of `n` words at the byte offset `off` in the buffer named by `idx`,
    /// the offset clamped so that all n words stay in the binding's range (robustBufferAccess).
    fn access_addr(&mut self, idx: &nir_src, off: &nir_src, n: u32) -> Val {
        let Some(slot) = self.slot(idx) else { return Val::K(0) };
        let (base, lim) = self.slot_regs(slot);
        let o = self.val(off, 0);
        if matches!(o, Val::K(0)) {
            return Val::R(base, 0);
        }
        let lim = if n > 1 { self.add(Val::R(lim, 0), Val::K((4 * (n - 1)).wrapping_neg())) }
            else { Val::R(lim, 0) };
        let w = self.bin(Op::Minu, o, lim);
        self.add(Val::R(base, 0), w)
    }

    /// Word `c` of an access at `a`: LW and SW take it as their immediate.
    pub(crate) fn load_at(&mut self, a: Val, c: u32) -> Val {
        let a = self.vreg(a);
        let d = self.prog.fresh();
        self.prog.instrs.push(BorgInstr { mnem: Op::Lw.into(), dst: d, srcs: vec![a.0],
            swz: vec![a.1], imm: 4 * c });
        Val::R(d, 0)
    }

    pub(crate) fn store_at(&mut self, a: Val, c: u32, v: Val) {
        let (a, v) = (self.vreg(a), self.vreg(v));
        self.prog.instrs.push(BorgInstr { mnem: Op::Sw.into(), dst: NO_DST, srcs: vec![a.0, v.0],
            swz: vec![a.1, v.1], imm: 4 * c });
    }

    fn load(&mut self, a: Val) -> Val {
        let a = self.vreg(a);
        Val::R(self.prog.opc(Op::Lw, &[a]), 0)
    }

    fn store(&mut self, a: Val, v: Val) {
        let (a, v) = (self.vreg(a), self.vreg(v));
        self.prog.instrs.push(BorgInstr { mnem: Op::Sw.into(), dst: NO_DST, srcs: vec![a.0, v.0],
            swz: vec![a.1, v.1], imm: 0 });
    }

    /// The group the hardware runs: a packed quad holds four workgroups.
    fn group_id(&mut self, c: u8) -> Val {
        self.cs.base_used = true;
        let u = self.prog.fresh();
        self.prog.loc.insert(u, Loc::Csr(CSR_GROUP_ID_X + c as u32));
        let b = self.fixed(WG_BASE_REG as u8 + c);
        Val::R(self.prog.opc(Op::Add, &[(u, 0), (b, 0)]), 0)
    }

    fn workgroup_id(&mut self, c: u8) -> Val {
        let g = self.group_id(c);
        if !self.cs.packed || c != 0 {
            return g;
        }
        let g = self.bin(Op::Sll, g, Val::K(2));
        let r30 = self.fixed(30);
        self.add(g, Val::R(r30, 0))
    }

    pub(crate) unsafe fn compute_intrinsic(&mut self, i: &nir_intrinsic_instr) {
        let d = i.def.index;
        match i.intrinsic {
            nir_intrinsic_load_base_workgroup_id | nir_intrinsic_load_base_global_invocation_id => {
                self.set(d, &[Val::K(0); 3]);
            }
            nir_intrinsic_load_workgroup_id => {
                let v: Vec<Val> = (0..3).map(|c| self.workgroup_id(c)).collect();
                self.set(d, &v);
            }
            nir_intrinsic_load_global_invocation_id => self.global_invocation_id(i),
            nir_intrinsic_load_local_invocation_id
            | nir_intrinsic_load_local_invocation_index if self.cs.packed => {
                let n = i.def.num_components as usize;
                self.set(d, &vec![Val::K(0); n]);
            }
            nir_intrinsic_load_local_invocation_id => {
                // r31 = x | y << 10 | z << 20.
                let r31 = self.fixed(31);
                let mut v = vec![];
                for c in 0..3u32 {
                    let sh = self.shr(Val::R(r31, 0), 10 * c);
                    v.push(if c == 2 { sh } else { self.bin(Op::And, sh, Val::K(1023)) });
                }
                self.set(d, &v);
            }
            nir_intrinsic_load_local_invocation_index => {
                let r30 = self.fixed(30);
                self.set(d, &[Val::R(r30, 0)]);
            }
            nir_intrinsic_load_num_workgroups => self.num_workgroups(i),
            nir_intrinsic_vulkan_resource_index => {
                let m = self.prog.fresh();
                self.cs.desc.insert(m, (i.get_const_index(NIR_INTRINSIC_DESC_SET),
                    i.get_const_index(NIR_INTRINSIC_BINDING)));
                let zero = self.vreg(Val::K(0));
                self.sel.vec_map.insert(d, vec![(m, 0), (m, 1), zero]);
            }
            nir_intrinsic_load_vulkan_descriptor => {
                let s = i.get_src(0).as_def().index;
                let comps = (0..3).map(|c| resolve_vm(&self.sel.vec_map, s, c)).collect();
                self.sel.vec_map.insert(d, comps);
            }
            nir_intrinsic_load_push_constant => self.cs_push_constant(i),
            nir_intrinsic_load_ubo | nir_intrinsic_load_ssbo => {
                let n = i.def.num_components as u32;
                let a0 = self.access_addr(i.get_src(0), i.get_src(1), n);
                let v: Vec<Val> = (0..n).map(|c| self.load_at(a0, c)).collect();
                self.set(d, &v);
            }
            nir_intrinsic_store_ssbo => {
                let n = i.get_src(0).num_components() as u32;
                let a0 = self.access_addr(i.get_src(1), i.get_src(2), n);
                for c in (0..n).filter(|c| i.write_mask() & (1 << c) != 0) {
                    let v = self.val(i.get_src(0), c as u8);
                    self.store_at(a0, c, v);
                }
            }
            nir_intrinsic_get_ssbo_size => {
                let Some(slot) = self.slot(i.get_src(0)) else { return };
                let root = Val::R(self.root(), 0);
                let v = self.load_at(root, SIZES_OFF / 4 + slot);
                self.set(d, &[v]);
            }
            nir_intrinsic_barrier => {
                let ws = self.cs.ws;
                let control = i.get_const_index(NIR_INTRINSIC_EXECUTION_SCOPE) != 0;
                // One quad runs every instruction in all its lanes in order: it needs no barrier.
                if control && ws[0] * ws[1] * ws[2] > LANES {
                    self.cs.shared = true;
                    self.prog.instrs.push(BorgInstr { mnem: Op::Barrier.into(), dst: NO_DST,
                        srcs: vec![], swz: vec![], imm: 0 });
                }
            }
            nir_intrinsic_load_shared | nir_intrinsic_store_shared => self.shared_access(i),
            nir_intrinsic_ssbo_atomic | nir_intrinsic_shared_atomic | nir_intrinsic_ssbo_atomic_swap
            | nir_intrinsic_shared_atomic_swap | nir_intrinsic_global_atomic
            | nir_intrinsic_global_atomic_swap => self.atomic(i),
            nir_intrinsic_load_global | nir_intrinsic_load_global_constant => {
                let a = self.val(i.get_src(0), 0);
                let v: Vec<Val> =
                    (0..i.def.num_components as u32).map(|c| self.load_at(a, c)).collect();
                self.set(d, &v);
            }
            nir_intrinsic_store_global => {
                let a = self.val(i.get_src(1), 0);
                for c in (0..i.get_src(0).num_components() as u32)
                    .filter(|c| i.write_mask() & (1 << c) != 0) {
                    let v = self.val(i.get_src(0), c as u8);
                    self.store_at(a, c, v);
                }
            }
            _ => self.fail(format!("unsupported intrinsic {}", i.info().name())),
        }
    }

    /// GlobalInvocationID as WorkgroupID * LocalSize + LocalInvocationID.
    unsafe fn global_invocation_id(&mut self, i: &nir_intrinsic_instr) {
        let d = i.def.index;
        // workgroup_id * local_size + local_id (r31 = x | y << 10 | z << 20).
        let ws = self.cs.ws;
        let mut v = vec![];
        for c in 0..3u8 {
            let wg = self.group_id(c);
            let size = ws[c as usize];
            let mut x = if size == 1 { wg } else { self.mul(wg, Val::K(size)) };
            if size > 1 {
                let r31 = self.fixed(31);
                let sh = self.bin(Op::Srl, Val::R(r31, 0), Val::K(10 * c as u32));
                let lid = self.bin(Op::And, sh, Val::K(1023));
                x = self.add(x, lid);
            }
            v.push(x);
        }
        self.set(d, &v);
    }

    /// NumWorkGroups, from preset registers the driver fills.
    unsafe fn num_workgroups(&mut self, i: &nir_intrinsic_instr) {
        let d = i.def.index;
        // Presets the driver fills with the dispatch's group counts.
        let x = match self.cs.nwg {
            Some(x) => x,
            None => {
                let x = self.spare_reg();
                let (y, z) = (self.spare_reg(), self.spare_reg());
                self.cs.presets.extend([(x, 0), (y, 0), (z, 0)]);
                self.cs.nwg = Some(x);
                x
            }
        };
        let v: Vec<Val> = (0..3).map(|c| Val::R(self.fixed(x - c), 0)).collect();
        self.set(d, &v);
    }

    /// Push constant words, loaded from the dispatch block.
    unsafe fn cs_push_constant(&mut self, i: &nir_intrinsic_instr) {
        let d = i.def.index;
        let o = self.val(i.get_src(0), 0);
        let base_b = i.base() as u32;
        let root = Val::R(self.root(), 0);
        let mut v = vec![];
        for c in 0..i.def.num_components as u32 {
            let x = match o {
                Val::K(x) => {
                    let r = ((x & !3) + base_b + 4 * c) & 127;
                    self.load_at(root, (PUSH_OFF + r) / 4)
                }
                _ => {
                    let w2 = self.add(o, Val::K(base_b + 4 * c));
                    let w2 = self.bin(Op::And, w2, Val::K(124));
                    let a = self.add(root, w2);
                    self.load_at(a, PUSH_OFF / 4)
                }
            };
            v.push(x);
        }
        self.set(d, &v);
    }

    /// A shared-memory load or store, in the workgroup's DRAM region.
    unsafe fn shared_access(&mut self, i: &nir_intrinsic_instr) {
        self.cs.shared = true;
        let d = i.def.index;
        let store = i.intrinsic == nir_intrinsic_store_shared;
        let o = self.val(i.get_src(if store { 1 } else { 0 }), 0);
        let base_b = i.base() as u32;
        let n = if store { i.get_src(0).num_components() as u32 }
            else { i.def.num_components as u32 };
        let mut v = vec![];
        for c in 0..n {
            if store && i.write_mask() & (1 << c) == 0 {
                continue;
            }
            let w2 = self.add(o, Val::K(base_b + 4 * c));
            let w2 = self.mask(w2);
            let a = self.add(Val::K(SLOT_BASE + (WINDOWS + 1) * SLOT_BYTES), w2);
            if store {
                let x = self.val(i.get_src(0), c as u8);
                self.store(a, x);
            } else {
                v.push(self.load(a));
            }
        }
        if !store {
            self.set(d, &v);
        }
    }

    /// An atomic, run one lane at a time under the execution mask.
    unsafe fn atomic(&mut self, i: &nir_intrinsic_instr) {
        let ssbo = matches!(i.intrinsic,
            nir_intrinsic_ssbo_atomic | nir_intrinsic_ssbo_atomic_swap);
        let global = matches!(i.intrinsic,
            nir_intrinsic_global_atomic | nir_intrinsic_global_atomic_swap);
        let a = if ssbo {
            self.cs.atomics = true;
            self.access_addr(i.get_src(0), i.get_src(1), 1)
        } else if global {
            self.cs.atomics = true;
            self.val(i.get_src(0), 0)
        } else {
            self.cs.shared = true;
            let o = self.val(i.get_src(0), 0);
            let w = self.add(o, Val::K(i.base() as u32));
            let w = self.mask(w);
            self.add(Val::K(SLOT_BASE + (WINDOWS + 1) * SLOT_BYTES), w)
        };
        self.amo(i, a, if ssbo { 2 } else { 1 });
    }

    /// The AMO of atomic `i` at address `a`, its data from source `s` on; the memory unit serves
    /// the active lanes in turn. Compute and graphics shaders share it.
    pub(crate) unsafe fn amo(&mut self, i: &nir_intrinsic_instr, a: Val, s: usize) {
        let d = i.def.index;
        let swap = i.atomic_op() == nir_atomic_op_cmpxchg;
        let a = self.vreg(a);
        // A swap's sources are the comparator, then the new value.
        let x = self.val(i.get_src(s + swap as usize), 0);
        let x = self.vreg(x);
        let cmp = if swap {
            let c = self.val(i.get_src(s), 0);
            Some(self.vreg(c))
        } else {
            None
        };
        // ISA v2 (B8 step 12): one AMO, the lanes served in turn by the memory unit.
        let amo = match i.atomic_op() {
            nir_atomic_op_iadd => Op::AmoaddW,
            nir_atomic_op_iand => Op::AmoandW,
            nir_atomic_op_ior => Op::AmoorW,
            nir_atomic_op_ixor => Op::AmoxorW,
            nir_atomic_op_imin => Op::AmominW,
            nir_atomic_op_imax => Op::AmomaxW,
            nir_atomic_op_umin => Op::AmominuW,
            nir_atomic_op_umax => Op::AmomaxuW,
            nir_atomic_op_xchg => Op::AmoswapW,
            nir_atomic_op_cmpxchg => Op::AmocasW,
            _ => {
                self.fail("unsupported atomic op".into());
                return;
            }
        };
        let old = self.prog.fresh();
        let srcs = match cmp {
            // AMOCAS compares with rd and returns the old word in it.
            Some(c) => {
                self.prog.instrs.push(BorgInstr { mnem: Op::Or.into(), dst: old,
                    srcs: vec![c.0, c.0], swz: vec![c.1, c.1], imm: 0 });
                vec![(a.0, a.1), x, (old, 0)]
            }
            None => vec![(a.0, a.1), x],
        };
        let (srcs, swz): (Vec<u32>, Vec<u8>) = srcs.into_iter().unzip();
        self.prog.instrs.push(BorgInstr { mnem: amo.into(), dst: old, srcs, swz, imm: 0 });
        self.set(d, &[Val::R(old, 0)]);
    }
}

pub(crate) const OUT_OF_REGISTERS: &str = "out of registers";

/// One compile with every constant in a register; the late spill makes it fit. Only when it runs
/// out of registers: loads sunk to their uses and constants built inside branches.
pub(crate) unsafe fn compile_unified(nir: *mut nir_shader) -> Result<Out, String> {
    // A packed program runs ceil(x / 4) quads, so an indirect count needs no split on the host.
    if (*nir).info.workgroup_size == [1, 1, 1] {
        crate::borg_guard_workgroups(nir);
    }
    let mut r = Err(String::new());
    for compact in [false, true] {
        r = compile_unified_with(nir, compact, true);
        // Packed runs merge by bytes changed: atomics would lose updates.
        if matches!(&r, Ok(o) if o.flags & 5 == 5) {
            r = compile_unified_with(nir, compact, false);
        }
        if !matches!(&r, Err(e) if e == OUT_OF_REGISTERS) {
            return r;
        }
    }
    r
}

/// One compute compile: `compact` sinks loads to their uses and builds constants in branches,
/// `pack` runs four 1x1x1 workgroups in one quad.
unsafe fn compile_unified_with(nir: *mut nir_shader, compact: bool, pack: bool)
    -> Result<Out, String> {
    let (mut cx, sel, entry, _) = ShaderState::start(nir, crate::config::Flags(0), Vec::new());
    let ws = (*nir).info.workgroup_size;
    cx.cs.ws = [ws[0] as u32, ws[1] as u32, ws[2] as u32];
    if pack && cx.cs.ws == [1, 1, 1] {
        (cx.cs.ws, cx.cs.packed) = ([LANES, 1, 1], true);
    }
    let mut s = Selection { cx: &mut cx, sel };
    s.select_entry(entry);
    let mut prog = std::mem::take(&mut s.cs.prologue);
    prog.append(&mut s.prog.instrs);
    s.prog.instrs = prog;
    s.check_selected()?;
    s.sys_reads();
    if compact {
        s.sink_loads();
    }
    s.place_const_operands();
    cx.optimise();
    cx.byte_accesses();
    cx.place_compute_consts(!compact)?;
    cx.refusal()?;
    assemble_compute(&mut cx)
}

/// Registers, encoding and the result: compute's counterpart of ShaderState::assemble.
fn assemble_compute(cx: &mut ShaderState) -> Result<Out, String> {
    let mut reserved: Vec<u8> = cx.consts.cp.preset_regs().to_vec();
    reserved.extend([30u8, 31, 12, 13, 14]);
    // TEX writes rd..rd+3: one block for every TEX.
    let mut forced = HashMap::default();
    if !cx.prog.tex_dsts.is_empty() {
        let rd = (0..=20u8).rev().find(|&r| (r..r + 4).all(|x| !reserved.contains(&x)))
            .ok_or(OUT_OF_REGISTERS)?;
        forced.extend(cx.prog.tex_dsts.iter().map(|&t| (t, rd)));
        reserved.extend(rd + 1..rd + 4);
    }
    let n = cx.prog.instrs.iter().filter(|i| crate::emit::emits(i.mnem)).count();
    if n > MAX_WORDS {
        return Err(format!("{n} instructions exceed the {MAX_WORDS}-word program limit"));
    }
    cx.spill_to_fit(&forced, &mut reserved, &[], 0)?;
    // A constant built again near its uses (remat_later) leaves its first build unread.
    crate::opt::dce(&mut cx.prog.instrs, &cx.prog.out_roots);
    if cx.spill.slots > 0 {
        debug!("borgc[compute]: spilled {} value(s)", cx.spill.slots);
    }
    let alloc = crate::fixed::allocate(cx, &forced, &mut reserved).ok_or(OUT_OF_REGISTERS)?;
    crate::legal::check(cx, &alloc)?;
    let enc = crate::emit::encode_program(cx, &alloc);
    if enc.bad > 0 {
        return Err(format!("{} instruction(s) without an encoding", enc.bad));
    }
    if enc.words.len() > MAX_WORDS {
        return Err(format!("{} instructions exceed the {MAX_WORDS}-word program limit",
            enc.words.len()));
    }
    let mut regs = cx.consts.cp.presets().to_vec();
    regs.extend(cx.cs.presets.iter().copied());
    if cx.cs.base_used {
        regs.extend((0..3).map(|c| ((WG_BASE_REG + c) as u8, 0)));
    }
    let flags = cx.cs.atomics as u32 | cx.cs.nwg.map_or(0, |r| 2 | (r as u32) << 8)
        | (cx.cs.packed as u32) << 2;
    // Spill slots and private arrays are per LocalInvocationIndex: one workgroup at a time.
    let alone = cx.cs.shared || cx.spill.slots > 0 || cx.spill.base.is_some();
    let flags = flags | (!alone as u32) << 3;
    Ok(Out { words: enc.words, regs, local: cx.cs.ws, flags })
}

#[no_mangle]
pub unsafe extern "C" fn borgc_compile_compute(
    nir: *mut nir_shader,
    words: *mut u32, word_cap: u32, nwords: *mut u32,
    regs: *mut u32, reg_cap: u32, nregs: *mut u32,
    local: *mut u32, flags: *mut u32,
) -> u32 {
    crate::borgc_capture(nir, 1, 0, -1);
    let key = if !nir.is_null() && crate::config::env().corpus_dir.is_some() {
        (*nir).to_string().ok().map(|s| crate::corpus::key(&s, 0))
    } else {
        None
    };
    let ret = compile_compute_inner(nir, words, word_cap, nwords, regs, reg_cap, nregs, local,
        flags);
    if let Some(key) = key {
        // flags, local size, program words, then the (register, value) presets.
        let mut blob: Vec<u32> = vec![];
        if ret == 0 {
            blob.push(*flags);
            blob.extend((0..3).map(|k| *local.add(k)));
            blob.extend(std::slice::from_raw_parts(words, *nwords as usize));
            blob.extend(std::slice::from_raw_parts(regs, 2 * *nregs as usize));
        }
        let bytes: Vec<u8> = blob.iter().flat_map(|w| w.to_le_bytes()).collect();
        crate::corpus::record(key, ret, &bytes);
    }
    ret
}

unsafe fn compile_compute_inner(
    nir: *mut nir_shader,
    words: *mut u32, word_cap: u32, nwords: *mut u32,
    regs: *mut u32, reg_cap: u32, nregs: *mut u32,
    local: *mut u32, flags: *mut u32,
) -> u32 {
    // A compiler bug refuses the shader instead of aborting the driver.
    let compiled = match std::panic::catch_unwind(
        std::panic::AssertUnwindSafe(|| compile_unified(nir))) {
        Ok(r) => r,
        Err(_) => return 1,
    };
    match compiled {
        Ok(o) if o.words.len() as u32 <= word_cap && o.regs.len() as u32 <= reg_cap => {
            for (i, w) in o.words.iter().enumerate() {
                *words.add(i) = *w;
            }
            for (i, (r, v)) in o.regs.iter().enumerate() {
                *regs.add(2 * i) = *r as u32;
                *regs.add(2 * i + 1) = *v;
            }
            *nwords = o.words.len() as u32;
            *nregs = o.regs.len() as u32;
            for k in 0..3 {
                *local.add(k) = o.local[k];
            }
            *flags = o.flags;
            0
        }
        Ok(o) => {
            eprintln!(
                "borgc[compute]: {} words / {} preset registers exceed \
                 the driver's {word_cap} / {reg_cap}",
                o.words.len(), o.regs.len());
            2
        }
        Err(e) => {
            eprintln!("borgc[compute]: refused: {e}");
            1
        }
    }
}
