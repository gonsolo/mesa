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
mod cf;
mod compute;
pub use compute::borgc_compile_compute;
mod config;
mod consts;
mod corpus;
mod emit;
mod fixed;
mod encode;
mod epilogue;
mod ir;
pub(crate) use ir::{has_effect, BorgInstr, Comp, CompMap, Loc, Producers, Program, Mnem, NO_DST};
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
use config::Flags;
use state::{Selection, ShaderState};

/// What the driver stages beside a graphics blob (borgc_info in borg_nir_passes.h).
#[repr(C)]
pub struct BorgcInfo {
    pub pool: [u32; 64],
    pub npool: u32,
    pub spill_slots: u32,
    pub push_window: u32,
    pub sample_mask: u32,
}

extern "C" {
    /// borgc_capture.c: the shader for borgc-replay, with BORGC_REPLAY_DIR set.
    pub(crate) fn borgc_capture(nir: *const nir_shader, kind: u32, vfetch: u32, out_select: i32);
}

/// Little-endian words of `b`, the last one zero-padded.
pub fn words(b: &[u8]) -> Vec<u32> {
    b.chunks(4).map(|c| {
        let mut w = [0u8; 4];
        w[..c.len()].copy_from_slice(c);
        u32::from_le_bytes(w)
    }).collect()
}

/// Self-test: confirms the Rust crate is linked and callable across the FFI.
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
    let (mut cx, sel, entry, total) = ShaderState::start(nir, flags, out_select);
    (info.push_window, info.spill_slots) = (cx.frag.push_window as u32, 0);
    let mut s = Selection { cx: &mut cx, sel };
    s.select_entry(entry);
    let mut prog = std::mem::take(&mut s.cs.prologue);
    prog.append(&mut s.prog.instrs);
    s.prog.instrs = prog;
    if s.spill.base.is_some() {
        s.late_head();
    }
    if let Err(e) = s.check_selected() {
        eprintln!("borgc: refused: {e}");
        return 0;
    }
    s.lower_outputs();
    s.place_const_operands();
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
    let n = cx.consts.pool.len().min(info.pool.len());
    info.pool[..n].copy_from_slice(&cx.consts.pool[..n]);
    info.npool = n as u32;
    total
}
