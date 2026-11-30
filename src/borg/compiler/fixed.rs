// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT
//! Registers the hardware fixes (TEX results, presets), then the call into the allocator.
use crate::regalloc::regalloc;
use crate::state::{ShaderState, Stage};
use crate::opcodes::CSR_BARY0;
use crate::opcodes::Op;
use crate::{Loc, NO_DST};
use crate::HashMap;

pub fn fixed_regs(cx: &ShaderState) -> (HashMap<u32, u8>, Vec<u8>) {
    let is_vertex = cx.stage == Stage::Vertex;
    let mut forced: HashMap<u32, u8> = HashMap::default();
    let mut extra_reserved: Vec<u8> = Vec::new();
    if is_vertex {
        // A typed vertex fetch (TEX) writes rd..rd+3: one block, r20..r23, for all of them.
        for &t in &cx.prog.tex_dsts {
            forced.insert(t, 20);
        }
        if !cx.prog.tex_dsts.is_empty() {
            extra_reserved.extend_from_slice(&[21, 22, 23]);
        }
        extra_reserved.extend_from_slice(cx.consts.cp.preset_regs());
    } else {
        for &t in &cx.prog.tex_dsts {
            forced.insert(t, 20);
        }
        for &f in &cx.prog.fattr_dsts {
            forced.insert(f, 10);
        }
        extra_reserved.extend_from_slice(&[4, 21, 22, 23, 29]);
        // The barycentrics' CSRs read r5-r7 until the raster ROM keeps them elsewhere.
        let reads_bary = cx.prog.instrs.iter().flat_map(|i| i.srcs.iter()).any(|v| matches!(cx.prog.loc.get(v), Some(Loc::Fixed(5..=7))))
            || cx.prog.instrs.iter().any(|i| i.mnem == Op::Csrrs && (CSR_BARY0..CSR_BARY0 + 3).contains(&i.imm));
        if reads_bary {
            extra_reserved.extend_from_slice(&[5, 6, 7]);
        }
        if cx.prog.instrs.iter().flat_map(|i| i.srcs.iter()).any(|v| Some(*v) != cx.prog.x0 && matches!(cx.prog.loc.get(v), Some(Loc::Fixed(0..=2)))) {
            extra_reserved.extend_from_slice(&[0, 1, 2]);
        }
        if !cx.prog.fattr_dsts.is_empty() {
            extra_reserved.extend_from_slice(&[10, 11, 12]);
        }
        if cx.frag.coord_w {
            extra_reserved.push(8);
        }

        extra_reserved.extend_from_slice(cx.consts.cp.preset_regs());
    }
    (forced, extra_reserved)
}

pub fn allocate(cx: &ShaderState, forced: &HashMap<u32, u8>, extra_reserved: &mut Vec<u8>) -> Option<HashMap<u32, u8>> {
    let soft: Vec<u8> = if cx.stage != Stage::Compute { vec![20, 21, 22, 23] } else { Vec::new() };
    let mut block_len: HashMap<u32, u8> = HashMap::default();
    for &t in &cx.prog.tex_dsts {
        block_len.insert(t, 4);
    }
    extra_reserved.retain(|r| !soft.contains(r));
    let alloc = regalloc(&cx.prog.instrs, forced, extra_reserved, &soft, &block_len);
    // A value without a register would be read and written as r0.
    if let Some(i) = cx.prog.instrs.iter().find(|i| i.dst != NO_DST && !alloc.contains_key(&i.dst)) {
        let mut res: Vec<u8> = extra_reserved.clone();
        res.sort();
        res.dedup();
        debug!("borgc: out of registers ({} has none; reserved {:?})", i.mnem, res);
        return None;
    }
    if crate::config::env().dump_alloc {
        for i in &cx.prog.instrs {
            let r = |v: &u32| match (alloc.get(v), cx.prog.loc.get(v)) {
                (Some(r), _) => format!("r{r}"),
                (None, Some(Loc::Uniform(u))) => format!("u{u}"),
                (None, Some(Loc::Csr(c))) => format!("csr{c:#x}"),
                (None, Some(Loc::Fixed(f))) => format!("R{f}"),
                _ => format!("?{v}"),
            };
            let s: Vec<String> = i.srcs.iter().zip(i.swz.iter()).map(|(v, c)| format!("{}.{}", r(v), c)).collect();
            eprintln!("borgc:A {} {} <- {} #{:#x}", i.mnem, r(&i.dst), s.join(", "), i.imm);
        }
    }
    Some(alloc)
}
