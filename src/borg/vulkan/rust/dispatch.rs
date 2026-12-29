// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! vkCmdDispatch: the dispatch's block (root table, push constants, binding sizes and table),
//! its descriptors and textures written into device memory, then register writes that start it
//! on the simulator or the device. Buffers and images are read and written where they are.

use crate::cmd_buffer::CommandBuffer;
use crate::corpus::{borgvk_corpus_log, borgvk_corpus_on, hash};
use crate::descriptor_set::{DescriptorSet, MAX_SETS, NO_SET, find_flat};
use crate::entrypoint::entrypoint;
use crate::ffi::*;
use crate::fmt;
use crate::list::Gpu;
use crate::memory::Buffer;
use crate::pipeline::Pipeline;
use crate::state_upload::DEFAULT_SAMPLER;
use crate::texture_upload::{buffer_in_place, generic_texture, in_place};

macro_rules! r {
    ($f:ident) => {
        std::mem::offset_of!(borg_gpu_t, $f) as u32
    };
}

const WINDOWS: usize = 40; // borgc: compute.rs
/// The block (borgc: compute.rs PUSH_OFF, SIZES_OFF, TABLE_OFF): root table, push constants,
/// each slot's size, each slot's base address and offset limit.
const PUSH_OFF: usize = 16;
const SIZES_OFF: usize = PUSH_OFF + 128;
const TABLE_OFF: usize = SIZES_OFF + 4 * WINDOWS;
const BLOCK_BYTES: usize = TABLE_OFF + 8 * WINDOWS;
/// An unbound slot reads zeros here, after the table.
const ZEROS_OFF: usize = BLOCK_BYTES;

/// A texture of the dispatch: its descriptor where it is, or texels converted for the sampler.
enum Tex {
    None,
    Desc([u32; 16]),
    Texels([u32; 16], Vec<u8>),
}

/// What a dispatch writes into device memory, gathered from the bound sets.
struct Gathered {
    block: Vec<u32>,
    descs: Vec<(usize, [u32; 8])>, // slot, storage image or texel buffer descriptor
    texs: Vec<(Tex, [u32; 4])>,    // texture and sampler of each pair
    bufs: Vec<(*const u8, u32)>,   // the bound buffers, for the corpus
}

fn gather(c: &CommandBuffer, pl: &Pipeline) -> Option<Gathered> {
    let mut block = vec![0u32; BLOCK_BYTES / 4 + 16];
    let push = &mut block[PUSH_OFF / 4..][..32];
    push.copy_from_slice(&c.pc);
    let (mut descs, mut bufs) = (Vec::new(), Vec::new());
    for si in 0..MAX_SETS {
        let Some(set) = c.cs_set(si).filter(|_| pl.set_base[si] != NO_SET) else {
            continue;
        };
        let dyn_off = &c.cs_dyn_offs[si];
        let base = pl.set_base[si] as u32;
        for b in 0..BORGVK_MAX_BINDINGS as usize {
            let flat = base + b as u32;
            let window = if pl.cs_compact {
                pl.cs_windows[..pl.cs_nwindows as usize]
                    .iter()
                    .position(|&f| f as u32 == flat)
            } else {
                Some(flat as usize)
            };
            let Some(window) = window.filter(|&w| w < WINDOWS) else {
                continue;
            };
            let (buf, bv, img) = (set.buffer(b), set.buffer_view(b), set.image(b));
            // A storage texel buffer or image: its descriptor words; uniform texel buffers and
            // sampled images are textures.
            if buf.is_none() && (bv.is_some() || img.is_some()) {
                let words = match (bv, img) {
                    (Some(bv), _) if set.storage_mask >> b & 1 != 0 => {
                        crate::texels::texel_words(bv)
                    }
                    (None, Some(img)) if set.sampled_mask >> b & 1 == 0 => {
                        let view = set.view(b);
                        let vf = fmt::pipe(view.map_or(img.vk.format, |v| v.format));
                        unsafe { borg_lower_image_in_place(vf) }
                            .then(|| crate::texels::storage_words(img, view))
                            .flatten()
                    }
                    _ => None,
                };
                if let Some(w) = words {
                    descs.push((window, w));
                }
                continue;
            }
            let Some(b_) = buf else { continue };
            let off = set.offsets[b] + dyn_off[b];
            let avail = b_.vk.size.saturating_sub(off);
            let r = set.ranges[b];
            let whole = if r == VK_WHOLE_SIZE as u64 || r > avail {
                avail
            } else {
                r
            };
            let gpu = b_.memory().map(|m| m.gpu).filter(|&g| g != 0)?;
            let (addr, size) = (
                gpu + (b_.offset + off) as u32,
                whole.min(u32::MAX as u64 - 3) as u32,
            );
            block[SIZES_OFF / 4 + window] = size;
            block[TABLE_OFF / 4 + 2 * window..][..2]
                .copy_from_slice(&[addr, (size.max(1) - 1) & !3]);
            if let Some(m) = b_.memory().filter(|m| !m.map.is_null()) {
                let host = m.map.cast::<u8>().wrapping_add((b_.offset + off) as usize);
                bufs.push((host.cast_const(), size));
            }
        }
    }
    Some(Gathered {
        block,
        descs,
        texs: textures(c, pl),
        bufs,
    })
}

/// Each texture pair's texture and sampler.
fn textures(c: &CommandBuffer, pl: &Pipeline) -> Vec<(Tex, [u32; 4])> {
    let sets: [Option<&DescriptorSet>; MAX_SETS] = std::array::from_fn(|i| c.cs_set(i));
    pl.tex_pairs[..pl.tex_npairs as usize]
        .iter()
        .map(|&[ft, fs]| {
            let sampler =
                *find_flat(&sets, &pl.set_base, fs).map_or(&DEFAULT_SAMPLER, |(s, b)| s.sampler(b));
            let at = find_flat(&sets, &pl.set_base, ft);
            let tex = at.and_then(|(s, b)| s.view(b).zip(s.image(b)));
            let texels = at
                .and_then(|(s, b)| s.buffer_view(b))
                .and_then(buffer_in_place);
            if let Some(d) = tex.and_then(|(v, i)| in_place(v, i)).or(texels) {
                return (Tex::Desc(d), sampler);
            }
            // Not where the sampler reads it: converted, as for a draw (texture_upload.rs).
            let Some(t) = tex.and_then(|(v, i)| generic_texture(v, i)) else {
                return (Tex::None, sampler);
            };
            let offs = if t.desc.levels > 1 { t.offs } else { [0; 12] };
            let d = t.desc.pack();
            let mut words = [0u32; 16];
            words[1..4].copy_from_slice(&d);
            words[4..].copy_from_slice(&offs);
            (Tex::Texels(words, t.data), sampler)
        })
        .collect()
}

fn bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

/// Writes the gathered data into the command buffer's device memory: the block's address.
fn place(c: &mut CommandBuffer, mut g: Gathered) -> Option<u32> {
    let a = c.arena();
    let at = a.alloc(g.block.len() as u32 * 4, 16)?;
    let zeros = at + ZEROS_OFF as u32;
    for w in 0..WINDOWS {
        let e = &mut g.block[TABLE_OFF / 4 + 2 * w..][..2];
        if e[0] == 0 {
            e.copy_from_slice(&[zeros, 60]);
        }
    }
    for (w, d) in &g.descs {
        let da = a.alloc(32, 16)?;
        a.write(da, &bytes(d));
        g.block[TABLE_OFF / 4 + 2 * w..][..2].copy_from_slice(&[da, 28]);
    }
    let n = g.texs.len() as u32;
    if n != 0 {
        let tt = a.alloc(80 * n, 64)?;
        let st = tt + 64 * n;
        for (k, (t, s)) in g.texs.iter().enumerate() {
            let k = k as u32;
            a.write(st + 16 * k, &bytes(s));
            let d = match t {
                Tex::None => continue,
                Tex::Desc(d) => *d,
                // Converted by the host: at submit.
                Tex::Texels(..) if crate::host::recording() && !crate::host::host() => return None,
                Tex::Texels(d, data) => {
                    let ta = a.alloc(data.len() as u32, 256)?;
                    a.write(ta, data);
                    let mut d = *d;
                    d[0] = ta;
                    d
                }
            };
            a.write(tt + 64 * k, &bytes(&d));
        }
        g.block[1..3].copy_from_slice(&[tt, st]);
    }
    g.block[3] = at + TABLE_OFF as u32;
    a.write(at, &bytes(&g.block));
    Some(at)
}

/// The register writes of one run: the program, its presets, the block, the grid of `groups`
/// groups of `local` for a dispatch of `g` workgroups.
fn regs(pl: &Pipeline, g: [u32; 3], root: u32, groups: [u32; 3], local: [u32; 3]) -> Vec<[u32; 2]> {
    let mut r = vec![
        [r!(code_base), pl.cs_code],
        [r!(root), root],
        [r!(desc_flush), 0],
    ];
    let nwg = if pl.cs_flags & 2 != 0 {
        (pl.cs_flags >> 8) & 31
    } else {
        0
    };
    for i in 0..pl.cs_nregs as usize {
        let (reg, mut v) = (pl.cs_regs[2 * i], pl.cs_regs[2 * i + 1]);
        if nwg != 0 && reg <= nwg && reg + 2 >= nwg {
            v = g[(nwg - reg) as usize];
        }
        r.push([4 * reg, v]);
    }
    let [lx, ly, lz] = local;
    // Bit 24: the workgroups may overlap (borgc: no shared memory, BARRIER or spill slots).
    let independent = (pl.cs_flags >> 3 & 1) << 24;
    r.extend([
        [r!(compute_pc), 0],
        [r!(compute_groups_xy), groups[0] | groups[1] << 16],
        [r!(compute_groups_z), groups[2]],
        [
            r!(compute_local),
            lx | ly << 8 | lx.wrapping_mul(ly).wrapping_mul(lz) << 16 | independent,
        ],
    ]);
    r
}

/// The runs of a dispatch: a packed program runs four one-invocation workgroups along x in a
/// quad, so ceil(gx / 4) groups, and its invocations past gx do nothing (borgc).
fn runs(pl: &Pipeline, g: [u32; 3], root: u32) -> Vec<Vec<[u32; 2]>> {
    let groups = if pl.cs_flags & 4 == 0 {
        g
    } else {
        [g[0].div_ceil(4), g[1], g[2]]
    };
    vec![regs(pl, g, root, groups, pl.cs_local)]
}

/// One run on `gpu`: its registers, the start, the wait; whether it finished cleanly.
pub fn run(gpu: &mut dyn Gpu, regs: &[[u32; 2]]) -> bool {
    for &[o, v] in regs {
        gpu.reg(o, v);
    }
    gpu.reg(r!(compute_ctrl), 1);
    let st = gpu.wait(r!(compute_ctrl), 1, 1);
    st & 1 != 0 && st & 8 == 0
}

entrypoint! {
    fn borgvk_CmdDispatch(c: &mut CommandBuffer, gx: u32, gy: u32, gz: u32) {
        dispatch(c, gx, gy, gz);
    }
}

entrypoint! {
    fn borgvk_CmdDispatchIndirect(c: &mut CommandBuffer, buffer: Option<&Buffer>,
        offset: VkDeviceSize) {
        // The command processor reads the counts: a packed program runs a quad per count and
        // drops the invocations past it.
        let addr = buffer.and_then(|b| Some(b.memory()?.gpu).filter(|&g| g != 0)
            .map(|g| g + (b.offset + offset) as u32));
        if let Some(addr) = addr.filter(|_| crate::host::cp_on()) {
            return run_on(c, [1; 3], Some(addr));
        }
        if !crate::host::host() {
            return;
        }
        for d in crate::draw::indirect::<VkDispatchIndirectCommand>(buffer, offset, 1, 0) {
            dispatch(c, d.x, d.y, d.z);
        }
    }
}

fn dispatch(c: &mut CommandBuffer, gx: u32, gy: u32, gz: u32) {
    if gx != 0 && gy != 0 && gz != 0 {
        run_on(c, [gx, gy, gz], None);
    }
}

/// The dispatch's runs into the command processor's ring, in order with the passes: REGS, then
/// RUN_COMPUTE; with `indirect` the CP reads the counts there, and MEM_TO_REGS puts them in
/// NumWorkGroups' presets. False without a command processor.
fn push(pl: &Pipeline, runs: &[Vec<[u32; 2]>], indirect: Option<u32>) -> bool {
    let mut w = crate::cp::Words::default();
    for r in runs {
        w.regs(r);
        if let Some(a) = indirect {
            let nwg = if pl.cs_flags & 2 != 0 {
                (pl.cs_flags >> 8) & 31
            } else {
                0
            };
            for reg in (0..pl.cs_nregs as usize)
                .map(|i| pl.cs_regs[2 * i])
                .filter(|&r| nwg != 0 && r <= nwg && r + 2 >= nwg)
            {
                w.mem_to_regs(a + 4 * (nwg - reg), 4 * reg, 1);
            }
        }
        w.run_compute(indirect);
    }
    crate::host::cp_on() && crate::host::cp_push(&w.0)
}

/// A dispatch of `g` groups, or of the counts at `indirect` in device memory.
fn run_on(c: &mut CommandBuffer, g: [u32; 3], indirect: Option<u32>) {
    let [gx, gy, gz] = g;
    let Some(pl) = c.cs_pipeline().filter(|p| p.cs_ok && p.cs_code != 0) else {
        return;
    };
    let pl: *const Pipeline = pl;
    // The pipeline stays alive while the command buffer runs.
    let pl = unsafe { &*pl };
    let Some(gathered) = gather(c, pl) else {
        return;
    };
    let bufs = gathered.bufs.clone();
    let Some(root) = place(c, gathered) else {
        if !crate::host::recording() {
            crate::host::lose("compute: device memory is out");
        }
        return;
    };
    let runs = runs(pl, g, root);
    let ran = if push(pl, &runs, indirect) {
        // What the corpus hashes is the dispatch's result.
        if borgvk_corpus_on() {
            crate::host::cp_finish();
        }
        Some(true)
    } else if indirect.is_some() || !crate::host::host() {
        None
    } else {
        crate::host::on_gpu(|gpu| runs.iter().all(|r| run(gpu, r)))
    };
    match ran {
        Some(true) => c.dispatched = true,
        Some(false) => crate::host::lose("compute dispatch failed"),
        None => return,
    }
    if borgvk_corpus_on() {
        let out = bufs.iter().fold(
            hash(BORGVK_CORPUS_SEED as u64, &[ran.is_some() as u8]),
            |h, &(p, n)| hash(h, unsafe { std::slice::from_raw_parts(p, n as usize) }),
        );
        // The program by its words, not where it is.
        let words: Vec<u8> = bytes(&pl.cs_words[..pl.cs_nwords as usize]);
        let key = hash(
            hash(BORGVK_CORPUS_SEED as u64, &words),
            &bytes(&[gx, gy, gz]),
        );
        borgvk_corpus_log(b'D' as _, hash(key, &bytes(&c.pc)), out);
    }
}
