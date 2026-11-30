// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! borgc, the Borg shader compiler: the vertex and fragment entry point, and the IR (BorgInstr, Mnem).

#![allow(non_upper_case_globals)]

/// A progress message, printed with BORGC_DEBUG set; errors and warnings use eprintln.
macro_rules! debug {
    ($($arg:tt)*) => {
        if crate::config::env().debug {
            eprintln!($($arg)*)
        }
    };
}

// Fixed keys: the same shader compiles to the same blob on every run.
type FixedHash = std::hash::BuildHasherDefault<std::hash::DefaultHasher>;
pub(crate) type HashMap<K, V> = std::collections::HashMap<K, V, FixedHash>;
pub(crate) type HashSet<K> = std::collections::HashSet<K, FixedHash>;

mod block;
mod compute;
pub use compute::borgc_compile_compute;
mod config;
mod consts;
mod corpus;
mod emit;
mod fixed;
mod encode;
mod epilogue;
mod isel;
mod legal;
mod legalize;
mod opcodes;
mod opt;
mod phis;
mod pipeline;
mod regalloc;
mod select;
mod spill;
mod state;
mod survey;

use compiler::bindings::*;
use compiler::nir::AsDef;
use borgc_flags::*;
use opcodes::Op;
use config::Flags;
use isel::resolve_vm;
use state::ShaderState;

fn packed_layout(flags: Flags) -> (u32, Vec<(usize, u32, u32)>) {
    let vfetch = flags.0;
    let kind = (vfetch >> BORGC_FS_PACKED_KIND_SHIFT) & 7;
    if (vfetch >> BORGC_FS_PACKED_SIZE_SHIFT) & 3 == 3 {
        let id = kind | ((vfetch >> BORGC_FS_PACKED_N_SHIFT) & 7) << 3;
        let l: &[(usize, u32, u32)] = match id {
            0 => &[(0, 10, 5), (1, 5, 5), (2, 0, 5), (3, 15, 1)],    // A1R5G5B5
            1 => &[(0, 11, 5), (1, 6, 5), (2, 1, 5), (3, 0, 1)],     // R5G5B5A1
            2 => &[(2, 11, 5), (1, 6, 5), (0, 1, 5), (3, 0, 1)],     // B5G5R5A1
            3 => &[(0, 12, 4), (1, 8, 4), (2, 4, 4), (3, 0, 4)],     // R4G4B4A4
            4 => &[(2, 12, 4), (1, 8, 4), (0, 4, 4), (3, 0, 4)],     // B4G4R4A4
            5 => &[(3, 12, 4), (0, 8, 4), (1, 4, 4), (2, 0, 4)],     // A4R4G4B4
            6 => &[(3, 12, 4), (2, 8, 4), (1, 4, 4), (0, 0, 4)],     // A4B4G4R4
            7 | 12 => &[(0, 0, 10), (1, 10, 10), (2, 20, 10), (3, 30, 2)],  // A2B10G10R10
            8 | 13 => &[(2, 0, 10), (1, 10, 10), (0, 20, 10), (3, 30, 2)],  // A2R10G10B10
            9 => &[(0, 0, 5), (1, 5, 6), (2, 11, 5)],                // B5G6R5
            11 => &[(0, 11, 5), (1, 5, 6), (2, 0, 5)],               // R5G6B5
            _ => &[(0, 4, 4), (1, 0, 4)],                            // R4G4
        };
        return (if id >= 12 { 4 } else { 0 }, l.to_vec());
    }
    let bits: u32 = match (vfetch >> BORGC_FS_PACKED_SIZE_SHIFT) & 3 { 0 => 8, 1 => 16, _ => 32 };
    let n = ((vfetch >> BORGC_FS_PACKED_N_SHIFT) & 3) as usize + 1;
    let swap = (vfetch >> BORGC_FS_PACKED_SWAP_SHIFT) & 1 != 0;
    (kind, (0..n).map(|k| (if swap && k < 3 { 2 - k } else { k }, k as u32 * bits, bits)).collect())
}

/// Where a window shader finds its push words: the heap region's slot 33, past the 32 binding slots.
pub(crate) const PUSH_WINDOW_WORDS: u32 = 16384 * 33;

/// The heap region's slot of a flat descriptor: the 32 before the push words and spills (33, 34), then the rest.
pub(crate) const fn window_slot(flat: u32) -> u32 {
    if flat < 32 { 1 + flat } else { 3 + flat }
}

/// What the driver stages beside a graphics blob (borgc_info in borg_nir_passes.h).
#[repr(C)]
pub struct BorgcInfo {
    pub pool: [u32; 64],
    pub npool: u32,
    pub spill_slots: u32,
    pub push_window: u32,
    pub sample_mask: u32,
}

pub(crate) const NO_DST: u32 = u32::MAX;

/// An instruction that changes memory or state: kept without a used result, never reordered.
pub(crate) fn has_effect(i: &BorgInstr) -> bool {
    i.dst == NO_DST || matches!(i.mnem, Mnem::Op(Op::AmoaddW | Op::AmoswapW | Op::AmoxorW | Op::AmoandW | Op::AmoorW
        | Op::AmominW | Op::AmomaxW | Op::AmominuW | Op::AmomaxuW | Op::AmocasW))
}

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

/// What a BorgInstr is: a Borg instruction, or a marker the emitter resolves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Mnem {
    Op(Op),
    /// A register copy, coalesced or emitted as a move.
    Mov,
    Label,
    /// The end of a block that leaves its loop, or goes round it again.
    Break,
    Continue,
    LoopHead,
    LoopEnd,
    Repush,
    /// TLD of word 1 of a RAW64 texel.
    Tld1,
}

impl From<Op> for Mnem {
    fn from(op: Op) -> Self {
        Mnem::Op(op)
    }
}

impl PartialEq<Op> for Mnem {
    fn eq(&self, op: &Op) -> bool {
        *self == Mnem::Op(*op)
    }
}

impl std::fmt::Display for Mnem {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(match self {
            Mnem::Op(op) => op.name(),
            Mnem::Mov => "mov",
            Mnem::Label => "LABEL",
            Mnem::Break => "BREAK",
            Mnem::Continue => "CONTINUE",
            Mnem::LoopHead => "LOOP_HEAD",
            Mnem::LoopEnd => "LOOP_END",
            Mnem::Repush => "REPUSH",
            Mnem::Tld1 => "TLD1",
        })
    }
}

#[derive(Clone)]
pub(crate) struct BorgInstr {
    pub(crate) mnem: Mnem,
    pub(crate) dst: u32,
    pub(crate) srcs: Vec<u32>,
    pub(crate) swz: Vec<u8>,
    /// SOUT and FATTR: the component index; LABEL, BREAK, CONTINUE and a loop's BRNZ: the label.
    pub(crate) imm: u32,
}

fn decompose_vertex_offset(
    vec_map: &crate::HashMap<u32, Vec<(u32, u8)>>,
    prod: &crate::HashMap<u32, (nir_op, Vec<(u32, u8)>)>,
    consts: &crate::HashMap<u32, u32>,
    descriptor_defs: &crate::HashSet<u32>,
    vertex_id_def: u32,
    offset_def: u32,
) -> Option<(i32, i32)> {
    fn walk(
        vec_map: &crate::HashMap<u32, Vec<(u32, u8)>>,
        prod: &crate::HashMap<u32, (nir_op, Vec<(u32, u8)>)>,
        consts: &crate::HashMap<u32, u32>,
        descriptor_defs: &crate::HashSet<u32>,
        vertex_id_def: u32,
        d: u32,
    ) -> Option<(i32, Option<i32>)> {
        if d == vertex_id_def {
            return Some((0, Some(1)));
        }
        if descriptor_defs.contains(&d) {
            return Some((0, None));
        }
        if let Some(&v) = consts.get(&d) {
            return Some((v as i32, None));
        }
        // A constant already mapped to a register by alu().
        if let Some((&k, _)) = vec_map.iter().find(|(k, c)| consts.contains_key(k) && c.first() == Some(&(d, 0))) {
            return Some((consts[&k] as i32, None));
        }
        let (op, srcs) = prod.get(&d)?;
        match *op {
            nir_op_iadd if srcs.len() == 2 => {
                let (c0, s0) = walk(vec_map, prod, consts, descriptor_defs, vertex_id_def, srcs[0].0)?;
                let (c1, s1) = walk(vec_map, prod, consts, descriptor_defs, vertex_id_def, srcs[1].0)?;
                let stride = match (s0, s1) {
                    (Some(s), None) | (None, Some(s)) => Some(s),
                    (None, None) => None,
                    (Some(_), Some(_)) => return None, // two dynamic terms: not this shape
                };
                Some((c0 + c1, stride))
            }
            nir_op_ishl if srcs.len() == 2 && srcs[0].0 == vertex_id_def => {
                Some((0, Some(1i32 << *consts.get(&srcs[1].0)?)))
            }
            _ => None,
        }
    }
    let (d, _) = resolve_vm(vec_map, offset_def, 0);
    let (base, stride) = walk(vec_map, prod, consts, descriptor_defs, vertex_id_def, d)?;
    if base % 4 != 0 {
        return None;
    }
    let stride = stride.unwrap_or(0);
    if stride % 4 != 0 {
        return None;
    }
    Some((base / 4, stride / 4))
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
            marks.entry(key(nif.first_then_block())).or_default().push(CfMark { uniform: !c.divergent, ..mark(Op::Expush.into(), Some(c.index), None) });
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
            marks.entry(key(nloop.first_block())).or_default().push(mark(Mnem::LoopHead, None, Some(id)));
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

/// Where a value lives that the register allocator does not place.
#[derive(Clone, Copy, PartialEq)]
enum Loc {
    /// A word of the uniform window, read through funct3.
    Uniform(u8),
    /// A fixed register: an invocation ID, a preset or the edge functions.
    Fixed(u8),
}

extern "C" {
    /// borgc_capture.c: the shader for borgc-replay, with BORGC_REPLAY_DIR set.
    pub(crate) fn borgc_capture(nir: *const nir_shader, kind: u32, vfetch: u32, out_select: i32);
}

/// Self-test: confirms the Rust crate is linked and callable across the FFI.
/// Little-endian words of `b`, the last one zero-padded.
pub fn words(b: &[u8]) -> Vec<u32> {
    b.chunks(4).map(|c| {
        let mut w = [0u8; 4];
        w[..c.len()].copy_from_slice(c);
        u32::from_le_bytes(w)
    }).collect()
}

#[no_mangle]
pub extern "C" fn borgc_selftest() -> u32 {
    0xB0_06
}

#[no_mangle]
pub unsafe extern "C" fn borgc_compile_nir(
    nir: *mut nir_shader,
    out_buf: *mut u8,
    buf_cap: u32,
    out_len: *mut u32,
    vfetch: u32,
    out_select: i32,
    info: *mut BorgcInfo,
) -> u32 {
    borgc_capture(nir, 0, vfetch, out_select);
    let key = if !nir.is_null() && config::env().corpus_dir.is_some() {
        (*nir).to_string().ok().map(|s| corpus::key(&s, vfetch))
    } else {
        None
    };
    let mut inf = BorgcInfo { pool: [0; 64], npool: 0, spill_slots: 0, push_window: 0, sample_mask: 0 };
    // A compiler bug refuses the shader instead of aborting the driver.
    let ret = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        compile_nir_inner(nir, out_buf, buf_cap, out_len, Flags(vfetch), out_select, &mut inf)
    }))
    .unwrap_or_else(|_| {
        if !out_len.is_null() {
            *out_len = 0;
        }
        0
    });
    if let Some(key) = key {
        let len = if out_len.is_null() { 0 } else { *out_len };
        let blob = if !out_buf.is_null() && len <= buf_cap {
            std::slice::from_raw_parts(out_buf, len as usize)
        } else {
            &[]
        };
        corpus::record(key, ret, blob);
    }
    if !info.is_null() {
        *info = inf;
    }
    ret
}

unsafe fn compile_nir_inner(
    nir: *mut nir_shader,
    out_buf: *mut u8,
    buf_cap: u32,
    out_len: *mut u32,
    flags: Flags,
    out_select: i32,
    info: &mut BorgcInfo,
) -> u32 {
    if !out_len.is_null() {
        *out_len = 0;
    }
    if nir.is_null() {
        return 0;
    }
    let (mut cx, entry, total) = ShaderState::start(nir, flags, out_select);
    (info.push_window, info.spill_slots) = (cx.frag.push_window as u32, 0);
    cx.select_entry(entry);
    let mut prog = std::mem::take(&mut cx.cs.prologue);
    prog.append(&mut cx.sel.prog);
    cx.sel.prog = prog;
    if cx.spill.base.is_some() {
        cx.late_head();
    }
    if let Err(e) = cx.check_selected() {
        eprintln!("borgc: refused: {e}");
        return 0;
    }
    cx.lower_outputs();
    cx.optimise();
    if let Err(e) = cx.refusal() {
        eprintln!("borgc: refused: {e}");
        return 0;
    }
    let Some(blob) = cx.assemble() else {
        match cx.refusal() {
            Err(e) => eprintln!("borgc: refused: {e}"),
            Ok(()) => eprintln!("borgc: ERROR out of registers, refusing the shader"),
        }
        return 0;
    };
    info.spill_slots = cx.spill.slots;
    info.sample_mask = cx.outs.mask.is_some() as u32;
    if !out_len.is_null() {
        *out_len = blob.len() as u32;
    }
    if !out_buf.is_null() && (blob.len() as u32) <= buf_cap {
        std::ptr::copy_nonoverlapping(blob.as_ptr(), out_buf, blob.len());
    }
    let n = cx.pool.len().min(info.pool.len());
    info.pool[..n].copy_from_slice(&cx.pool[..n]);
    info.npool = n as u32;
    total
}
