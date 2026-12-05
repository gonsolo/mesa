// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! vkCmdDispatch: the bound buffers and images as one compute job (`hw::run_job`) on the device or
//! on raw simulators, split along one axis; what the shader wrote goes back.

use crate::cmd_buffer::CommandBuffer;
use crate::corpus::{borgvk_corpus_log, borgvk_corpus_on, hash};
use crate::entrypoint::entrypoint;
use crate::ffi::*;
use crate::fmt;
use crate::memory::{Buffer, DeviceMemory};
use crate::pipeline::Pipeline;
use crate::descriptor_set::{find_flat, DescriptorSet, NO_SET};
use crate::state_upload::DEFAULT_SAMPLER;
use crate::texture_upload::{buffer_in_place, generic_texture, in_place};

const SLOT_BYTES: u32 = 0x80000 * 4;
const BASE_BYTES: u32 = 0x40000 * 4;
// The filtered texture: its descriptor, the sampler's at +64, the texels at +256.
const WINDOWS: u32 = 40; // borgc's compute.rs
const TEX_BYTES: u32 = BASE_BYTES + (WINDOWS + 4) * SLOT_BYTES;
const TEX_DESC_BASE: u32 = 0x378 / 4;
const SAMPLER_DESC_BASE: u32 = 0x37C / 4;
/// ISA v2 root table (docs/B8_isa_v2.md): LW/SW base (0: compute addresses are absolute), the
/// texture and the sampler descriptor tables; below the windows, after the program.
const ROOT: u32 = 0x3F8 / 4;
const ROOT_BYTES: u32 = 0xFFFF0;
const SAMPLERS: u32 = 64 * BORGVK_TEX_PAIRS as u32;
const TEXELS: u32 = SAMPLERS + 16 * BORGVK_TEX_PAIRS as u32;
const HDR: usize = 12;

/// One window of the job: a buffer, descriptor words, or the push constants.
struct CsBuf {
    host: *mut u8,
    decoded: Option<Vec<u8>>,
    size: u32,
    addr: u32,
    /// A buffer the shader reads and writes in device memory: not in the job.
    in_place: bool,
}

impl CsBuf {
    fn data(&self) -> &[u8] {
        match &self.decoded {
            Some(d) => &d[..self.size as usize],
            None => unsafe { std::slice::from_raw_parts(self.host, self.size as usize) },
        }
    }

    fn padded(&self) -> u32 {
        self.size.next_multiple_of(4)
    }
}

fn decoded(addr: u32, data: Vec<u8>, size: u32) -> CsBuf {
    CsBuf { host: std::ptr::null_mut(), decoded: Some(data), size, addr, in_place: false }
}

fn mapped(mem: Option<&DeviceMemory>) -> Option<*mut u8> {
    mem.filter(|m| !m.map.is_null()).map(|m| {
        crate::memory::driver_access(m);
        m.map.cast()
    })
}

/// The windows of the bound sets, and the push constants and buffer sizes (slot WINDOWS).
fn gather(c: &CommandBuffer, pl: &Pipeline) -> Option<Vec<CsBuf>> {
    let mut bufs = Vec::new();
    let mut sizes = [0u32; WINDOWS as usize];
    // Each binding's base and offset limit (borgc's TABLE_BASE): its buffer, else its window.
    let mut table: Vec<u32> =
        (0..WINDOWS).flat_map(|w| [BASE_BYTES + w * SLOT_BYTES, SLOT_BYTES - 4]).collect();
    for si in 0..4 {
        let Some(set) = c.cs_set(si).filter(|_| pl.set_base[si] != NO_SET) else { continue };
        let dyn_off = &c.cs_dyn_offs[si];
        let base = pl.set_base[si] as u32;
        for b in 0..BORGVK_MAX_BINDINGS as usize {
            let flat = base + b as u32;
            let window = if pl.cs_compact {
                pl.cs_windows[..pl.cs_nwindows as usize].iter().position(|&f| f as u32 == flat)
                    .map(|p| p as u32)
            } else {
                Some(flat)
            };
            let Some(window) = window.filter(|&w| w < WINDOWS) else { continue };
            if bufs.len() >= BORGVK_CS_MAX_BUFS as usize - 3 {
                break;
            }
            let addr = BASE_BYTES + window * SLOT_BYTES;
            let (buf, bv, img) = (set.buffer(b), set.buffer_view(b), set.image(b));
            // A storage texel buffer or image: its descriptor words, read and written where it
            // is; uniform texel buffers and sampled images are textures (textures).
            if buf.is_none() && (bv.is_some() || img.is_some()) {
                let words = match (bv, img) {
                    (Some(bv), _) if set.storage_mask >> b & 1 != 0 =>
                        crate::texels::texel_words(bv),
                    (None, Some(img)) if set.sampled_mask >> b & 1 == 0 => {
                        let view = set.view(b);
                        let vf = fmt::pipe(view.map_or(img.vk.format, |v| v.format));
                        unsafe { borg_lower_image_in_place(vf) }
                            .then(|| crate::texels::storage_words(img, view)).flatten()
                    }
                    _ => None,
                };
                if let Some(w) = words {
                    let mut data: Vec<u8> = w.iter().flat_map(|v| v.to_ne_bytes()).collect();
                    data.resize(64, 0);
                    bufs.push(decoded(addr, data, 64));
                }
                continue;
            }
            let Some(b_) = buf else { continue };
            let Some(map) = mapped(b_.memory()) else { continue };
            let off = set.offsets[b] + dyn_off[b];
            let avail = b_.vk.size.saturating_sub(off);
            let r = set.ranges[b];
            let whole = if r == VK_WHOLE_SIZE as u64 || r > avail { avail } else { r };
            let host = unsafe { map.add((b_.offset + off) as usize) };
            // The shader reads and writes the buffer where it is.
            let gpu = b_.memory().map(|m| m.gpu).filter(|&g| g != 0)?;
            let (addr, size) = (gpu + (b_.offset + off) as u32,
                whole.min(u32::MAX as u64 - 3) as u32);
            sizes[window as usize] = size;
            table[2 * window as usize..][..2].copy_from_slice(&[addr, (size.max(1) - 1) & !3]);
            bufs.push(CsBuf { host, decoded: None, size, addr, in_place: true });
        }
    }

    let pc: Vec<u8> = c.pc.iter().chain(&sizes).chain(&table)
        .flat_map(|w| w.to_ne_bytes()).collect();
    let n = pc.len() as u32;
    bufs.push(decoded(BASE_BYTES + WINDOWS * SLOT_BYTES, pc, n));
    let root: Vec<u8> = [0, TEX_BYTES, TEX_BYTES + SAMPLERS, 0].iter()
        .flat_map(|w: &u32| w.to_ne_bytes()).collect();
    bufs.push(decoded(ROOT_BYTES, root, 16));
    if pl.tex_npairs != 0 && bufs.len() < BORGVK_CS_MAX_BUFS as usize {
        let n = textures(c, pl);
        let len = n.len() as u32;
        bufs.push(decoded(TEX_BYTES, n, len));
    }
    Some(bufs)
}

/// The texture window: descriptor k at 64 k, sampler k at SAMPLERS + 16 k, then each texture's
/// texels.
fn textures(c: &CommandBuffer, pl: &Pipeline) -> Vec<u8> {
    let sets: [Option<&DescriptorSet>; 4] = std::array::from_fn(|i| c.cs_set(i));
    let mut data = vec![0u8; TEXELS as usize];
    for (k, &[ft, fs]) in pl.tex_pairs[..pl.tex_npairs as usize].iter().enumerate() {
        let sampler = find_flat(&sets, &pl.set_base, fs).map_or(&DEFAULT_SAMPLER,
            |(s, b)| s.sampler(b));
        let at = find_flat(&sets, &pl.set_base, ft);
        let tex = at.and_then(|(s, b)| s.view(b).zip(s.image(b)));
        for (w, v) in sampler.iter().enumerate() {
            data[(SAMPLERS + 16 * k as u32) as usize + 4 * w..][..4]
                .copy_from_slice(&v.to_ne_bytes());
        }
        let put = |data: &mut Vec<u8>, words: &mut dyn Iterator<Item = u32>| {
            for (w, v) in words.enumerate() {
                data[64 * k + 4 * w..][..4].copy_from_slice(&v.to_ne_bytes());
            }
        };
        let texels = at.and_then(|(s, b)| s.buffer_view(b)).and_then(buffer_in_place);
        if let Some(d) = tex.and_then(|(v, i)| in_place(v, i)).or(texels) {
            put(&mut data, &mut d.into_iter());
            continue;
        }
        let Some(t) = tex.and_then(|(v, i)| generic_texture(v, i)) else { continue };
        let offs = if t.desc.levels > 1 { t.offs } else { [0; 12] };
        let d = t.desc.pack();
        let at = TEX_BYTES + data.len() as u32;
        put(&mut data, &mut [at, d[0], d[1], d[2]].into_iter().chain(offs));
        data.extend_from_slice(&t.data);
        data.resize(data.len().next_multiple_of(256), 0);
    }
    data
}

/// Header (the program's address, groups, local size, presets, windows, group base), register
/// presets with the group count where the program reads it, windows.
fn build_job(pl: &Pipeline, g: [u32; 3], bufs: &[CsBuf]) -> Vec<u8> {
    fn put(job: &mut Vec<u8>, v: u32) {
        job.extend_from_slice(&v.to_ne_bytes());
    }
    let mut job = Vec::new();
    let tex = bufs.iter().any(|b| b.addr == TEX_BYTES);
    let nregs = pl.cs_nregs + if tex { 2 } else { 0 } + 1;
    let staged = bufs.iter().filter(|b| !b.in_place).count() as u32;
    for v in [pl.cs_code, g[0], g[1], g[2], pl.cs_local[0], pl.cs_local[1],
        pl.cs_local[2], nregs, staged, 0, 0, 0] {
        put(&mut job, v);
    }
    let nwg = if pl.cs_flags & 2 != 0 { (pl.cs_flags >> 8) & 31 } else { 0 };
    for i in 0..pl.cs_nregs as usize {
        let (r, mut v) = (pl.cs_regs[2 * i], pl.cs_regs[2 * i + 1]);
        if nwg != 0 && r <= nwg && r + 2 >= nwg {
            v = g[(nwg - r) as usize];
        }
        put(&mut job, r);
        put(&mut job, v);
    }
    put(&mut job, ROOT);
    put(&mut job, ROOT_BYTES);
    if tex {
        for (r, v) in [(TEX_DESC_BASE, TEX_BYTES), (SAMPLER_DESC_BASE, TEX_BYTES + SAMPLERS)] {
            put(&mut job, r);
            put(&mut job, v);
        }
    }
    for b in bufs.iter().filter(|b| !b.in_place) {
        put(&mut job, b.addr);
        put(&mut job, b.size);
        job.extend_from_slice(b.data());
        job.resize(job.len() + (b.padded() - b.size) as usize, 0);
    }
    job
}

/// The headers of the parts: a packed program runs four one-invocation workgroups along x in a
/// quad, so gx / 4 groups of four, then the gx % 4 left over in one group of that size.
fn part_headers(pl: &Pipeline, g: [u32; 3], job: &[u8]) -> Vec<[u32; HDR]> {
    let gx = g[0];
    let (px, rem) = if pl.cs_flags & 4 != 0 { (gx / 4, gx % 4) } else { (gx, 0) };
    let head: [u32; HDR] =
        std::array::from_fn(|i| u32::from_ne_bytes(job[i * 4..i * 4 + 4].try_into().unwrap()));
    let mut hdrs = Vec::new();
    if px != 0 {
        let mut h = head;
        h[1] = px;
        hdrs.push(h);
    }
    if rem != 0 {
        let mut h = head;
        (h[1], h[4], h[9]) = (1, rem, px);
        hdrs.push(h);
    }
    hdrs
}

/// Runs the parts one after the other, on a simulator or the device. Each answer is the buffers'
/// bytes after the part, in job order.
fn run_parts(direct: Option<&std::ffi::OsStr>, hdrs: &[[u32; HDR]],
    job: &[u8], indirect: Option<&crate::hw::Indirect>) -> Vec<Option<Vec<u8>>> {
    let part = |hdr: &[u32; HDR]| {
        let mut p = job.to_vec();
        for (i, w) in hdr.iter().enumerate() {
            p[i * 4..i * 4 + 4].copy_from_slice(&w.to_ne_bytes());
        }
        p
    };
    hdrs.iter()
        .map(|h| match direct {
            // A simulator of its own, with a ring of its own.
            Some(d) => crate::dev::spawn(d).and_then(|mut dv| {
                let mut r = crate::cp::Ring::new(-1, &mut dv);
                let r = Some(&mut r).filter(|r| r.on);
                crate::hw::run_job(&mut dv, r, &part(h), indirect)
            }),
            None => crate::hw::compute(&part(h), indirect),
        })
        .collect()
}

/// Every window as the job had it, with each byte a part changed.
fn merge(bufs: &[CsBuf], outs: &[Option<Vec<u8>>], ran: &mut bool) -> Vec<Vec<u8>> {
    let mut merged: Vec<Vec<u8>> = bufs.iter().map(|b| b.data().to_vec()).collect();
    for out in outs {
        let Some(out) = out else {
            crate::sim::lose("compute sim failed");
            *ran = false;
            continue;
        };
        let mut at = 0;
        for (b, m) in bufs.iter().zip(merged.iter_mut()).filter(|(b, _)| !b.in_place) {
            if let Some(new) = out.get(at..at + b.size as usize) {
                for ((t, o), m) in new.iter().zip(b.data()).zip(m.iter_mut()) {
                    if t != o {
                        *m = *t;
                    }
                }
            }
            at += b.size as usize;
        }
    }
    for (b, m) in bufs.iter().zip(merged.iter_mut()).filter(|(b, _)| b.in_place) {
        *m = b.data().to_vec();
    }
    merged
}

entrypoint! {
    fn borgvk_CmdDispatch(c: &mut CommandBuffer, gx: u32, gy: u32, gz: u32) {
        dispatch(c, gx, gy, gz);
    }
}

entrypoint! {
    fn borgvk_CmdDispatchIndirect(c: &mut CommandBuffer, buffer: Option<&Buffer>,
        offset: VkDeviceSize) {
        // The command processor reads the counts; a packed program splits them on the host.
        let packed = c.cs_pipeline().is_some_and(|p| p.cs_flags & 4 != 0);
        let addr = buffer.and_then(|b| Some(b.memory()?.gpu).filter(|&g| g != 0)
            .map(|g| g + (b.offset + offset) as u32));
        if let Some(addr) = addr.filter(|_| !packed && crate::sim::cp_on()) {
            return run(c, [1; 3], Some(addr));
        }
        for d in crate::draw::indirect::<VkDispatchIndirectCommand>(buffer, offset, 1, 0) {
            dispatch(c, d.x, d.y, d.z);
        }
    }
}

fn dispatch(c: &mut CommandBuffer, gx: u32, gy: u32, gz: u32) {
    if gx != 0 && gy != 0 && gz != 0 {
        run(c, [gx, gy, gz], None);
    }
}

/// A dispatch of `g` groups, or of the counts at `indirect` in device memory.
fn run(c: &mut CommandBuffer, g: [u32; 3], indirect: Option<u32>) {
    let direct = std::env::var_os("BORGVK_SIM_DIRECT").filter(|d| !d.is_empty());
    let Some(pl) = c.cs_pipeline().filter(|p| p.cs_ok && p.cs_code != 0) else { return };
    if direct.is_none() && !crate::hw::enabled() {
        return;
    }
    let Some(bufs) = gather(c, pl) else { return };
    let job = build_job(pl, g, &bufs);
    // NumWorkGroups' presets (build_job) take the counts too.
    let nwg = if pl.cs_flags & 2 != 0 { (pl.cs_flags >> 8) & 31 } else { 0 };
    let indirect = indirect.map(|addr| crate::hw::Indirect { addr, regs: (0..pl.cs_nregs as usize)
        .map(|i| pl.cs_regs[2 * i]).filter(|&r| nwg != 0 && r <= nwg && r + 2 >= nwg)
        .map(|r| (r, nwg - r)).collect() });
    let mut ran = true;
    let outs = run_parts(direct.as_deref(), &part_headers(pl, g, &job), &job, indirect.as_ref());
    let merged = merge(&bufs, &outs, &mut ran);
    if borgvk_corpus_on() {
        let out = merged.iter().zip(&bufs).fold(hash(BORGVK_CORPUS_SEED as u64, &[ran as u8]),
            |h, (m, b)| hash(h, &m[..b.size as usize]));
        // The program by its words, not where it is.
        let words: Vec<u8> =
            pl.cs_words[..pl.cs_nwords as usize].iter().flat_map(|w| w.to_ne_bytes()).collect();
        borgvk_corpus_log(b'D' as _, hash(hash(BORGVK_CORPUS_SEED as u64, &words), &job[4..]), out);
    }
    if ran {
        c.dispatched = true;
    }
}
