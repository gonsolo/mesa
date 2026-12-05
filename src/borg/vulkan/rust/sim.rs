// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! Renders a pass's recorded lists on a `direct_sim` process (`BORGVK_SIM_DIRECT`) or on the
//! Borg device (`dev`).

use crate::dev::Dev;
use crate::ffi::*;
use crate::memory::Host;
use crate::texel::Texel;
use crate::texels::{Planes, Texels};
use crate::fmt;
use crate::image::Image;
use crate::format::{depth_is_d32, flush_format};
use crate::list::Prog;
use crate::util::{ftruncate, log, mmap, MESA_LOG_INFO, MESA_LOG_WARN};
use std::ffi::OsStr;
use std::io::{Read, Write};
use std::ops::Range;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;

const MEM_BYTES: usize = 0x800_0000;

/// One simulator: a server process sharing `mem` through a memfd, or the device itself.
struct Server {
    child: Option<Child>,
    to: Option<ChildStdin>,
    from: Option<ChildStdout>,
    hw: bool,
    mem: *mut u8,
    memfd: i32,
    w: u32,
    h: u32,
    fb: u32,
    zb: u32,
    sb: u32,
    att: [u32; 4],
    ring: Option<crate::cp::Ring>, // the command processor's, once a pass asked for it
    ring_mem: Option<crate::arena::Arena>, // what the ring's commands read, until it finishes
}

// The memory is only touched under SERVER's lock.
unsafe impl Send for Server {}

impl Server {
    const fn new() -> Self {
        Server {
            child: None,
            to: None,
            from: None,
            hw: false,
            mem: std::ptr::null_mut(),
            memfd: -1,
            w: 0,
            h: 0,
            fb: 0,
            zb: 0,
            sb: 0,
            att: [0; 4],
            ring: None,
            ring_mem: None,
        }
    }

    fn mem(&self, addr: u32) -> *mut u8 {
        unsafe { self.mem.add(addr as usize) }
    }

    /// The memory shared with the simulator, mapped from start to stop.
    fn host(&self) -> Host<'_> {
        unsafe { Host::new(self.mem, MEM_BYTES) }
    }

    fn start(&mut self, bin: Option<&OsStr>) -> bool {
        if self.child.is_some() || self.hw {
            return true;
        }
        let prot = (PROT_READ | PROT_WRITE) as i32;
        let Some(bin) = bin else {
            if !crate::hw::enabled() || crate::dev::with(|_| ()).is_none() {
                return false;
            }
            let flags = (MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE) as i32;
            let m = unsafe { mmap(std::ptr::null_mut(), MEM_BYTES as _, prot, flags, -1, 0) };
            if m as usize == usize::MAX {
                return false;
            }
            (self.mem, self.hw) = (m.cast(), true);
            return true;
        };
        if self.mem.is_null() {
            let fd = unsafe { memfd_create(c"borg-dram".as_ptr(), 0) };
            if fd < 0 || unsafe { ftruncate(fd, MEM_BYTES as _) } < 0 {
                return false;
            }
            let m = unsafe { mmap(std::ptr::null_mut(), MEM_BYTES as _,
                prot, MAP_SHARED as i32, fd, 0) };
            if m as usize == usize::MAX {
                unsafe { close(fd) };
                return false;
            }
            (self.mem, self.memfd) = (m.cast(), fd);
        }
        // SIG_IGN
        unsafe { signal(SIGPIPE as i32, std::mem::transmute::<usize, __sighandler_t>(1)) };
        let mut cmd = Command::new(bin);
        cmd.arg(self.memfd.to_string());
        if let Some(h) = crate::heap::get() {
            cmd.arg(h.fd().to_string());
        }
        let child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn();
        let Ok(mut child) = child else {
            return false;
        };
        (self.to, self.from) = (child.stdin.take(), child.stdout.take());
        self.child = Some(child);
        (self.w, self.h) = (0, 0);
        true
    }

    fn set_size(&mut self, w: u32, h: u32) -> bool {
        if (self.w, self.h) == (w, h) {
            return true;
        }
        (self.fb, self.zb, self.sb) = (DRAM_OUT_BASE_SPI, BORG_ZB_SPI, BORG_SB_SPI);
        for a in 1..4u32 {
            self.att[a as usize] = BORG_ATT_SPI + (a - 1) * BORG_ATT_STRIDE;
        }
        (self.w, self.h) = (w, h);
        true
    }

    fn stop(&mut self) {
        self.ring = None;
        (self.to, self.from) = (None, None);
        if let Some(mut child) = self.child.take() {
            let _ = child.wait();
        }
        (self.w, self.h) = (0, 0);
    }
}

static SERVER: Mutex<Server> = Mutex::new(Server::new());

static LOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A simulator that failed loses the device: its work did not happen.
pub fn lose(why: &str) {
    log(MESA_LOG_WARN, format!("borgvk: {why}"));
    LOST.store(true, std::sync::atomic::Ordering::Relaxed);
}

pub fn lost() -> bool {
    LOST.load(std::sync::atomic::Ordering::Relaxed)
}

/// `f` on the simulator that renders the passes (BORGVK_SIM_DIRECT) or on the device, with the
/// heap mirrored around it; None without either.
pub fn on_gpu<R>(f: impl FnOnce(&mut dyn crate::list::Gpu) -> R) -> Option<R> {
    let Some(direct) = std::env::var_os("BORGVK_SIM_DIRECT").filter(|d| !d.is_empty()) else {
        use crate::stats::{Kind, Span};
        if !crate::hw::enabled() {
            return None;
        }
        return crate::dev::with(|d| {
            let heap = crate::heap::get();
            crate::stats::JOBS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let s = Span::new(Kind::Up);
            heap.inspect(|h| h.to_board(d));
            drop(s);
            let s = Span::new(Kind::Run);
            let r = f(d);
            drop(s);
            let _s = Span::new(Kind::Fetch);
            heap.inspect(|h| h.from_board(d));
            r
        });
    };
    let mut s = SERVER.lock().unwrap_or_else(|e| e.into_inner());
    if !s.start(Some(&direct)) {
        lose("cannot start the simulator");
        s.stop();
        return None;
    }
    let mut g = Raw { s: &mut s, regs: Vec::new(), n: 0, ok: true };
    let r = f(&mut g);
    g.send();
    if !g.ok {
        lose("the simulator stopped answering");
        s.stop();
        return None;
    }
    Some(r)
}



fn hw_upload(d: &mut Dev, s: &Server, ranges: &[(u32, u32)]) {
    for &(addr, size) in ranges {
        d.mem_write(addr, unsafe { std::slice::from_raw_parts(s.mem(addr), size as usize) });
    }
}

fn hw_download(d: &mut Dev, s: &Server, ranges: &[(u32, u32)]) {
    for &(addr, size) in ranges {
        d.mem_read(addr, unsafe { std::slice::from_raw_parts_mut(s.mem(addr), size as usize) });
    }
}

/// Byte address of pixel (x, y) in a 4x4-tiled surface `w` pixels wide.
fn tiled(base: u32, w: u32, x: u32, y: u32, tile_bytes: u32, px_bytes: u32) -> u32 {
    base + borg_layout::tile::offset(w, x, y, tile_bytes, px_bytes)
}

/// A RAW128 pixel is two 8-byte halves, 128 bytes apart in its tile (two slices).
fn px_get(h: &Host, g: usize, cpx: u32) -> [u8; 16] {
    let mut px = [0u8; 16];
    if cpx == 16 {
        h.read(g, &mut px[..8]);
        h.read(g + 128, &mut px[8..]);
    } else {
        h.read(g, &mut px[..cpx as usize]);
    }
    px
}

fn px_put(h: &Host, g: usize, cpx: u32, px: &[u8; 16]) {
    if cpx == 16 {
        h.write(g, &px[..8]);
        h.write(g + 128, &px[8..]);
    } else {
        h.write(g, &px[..cpx as usize]);
    }
}

fn blocksize(f: VkFormat) -> u32 {
    fmt::blocksize(fmt::pipe(f))
}

fn image_backed(img: &Image, w: u32, h: u32) -> bool {
    let e = img.vk.extent;
    img.backed() && e.width >= w && e.height >= h
}

fn to565(c: &[f32; 4]) -> u16 {
    let q = |v: f32, m: f32| (v.clamp(0.0, 1.0) * m + 0.5) as u32;
    (q(c[0], 31.0) << 11 | q(c[1], 63.0) << 5 | q(c[2], 31.0)) as u16
}

fn z16(z: f32) -> u16 {
    (z.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}

fn unpack_z(pf: pipe_format, t: &Texel) -> f32 {
    if pf == PIPE_FORMAT_Z16_UNORM_S8_UINT {
        return u16::from_ne_bytes([t[0], t[1]]) as f32 / 65535.0;
    }
    fmt::unpack_z(pf, t)
}

fn pack_z(pf: pipe_format, t: &mut Texel, z: f32) {
    if pf == PIPE_FORMAT_Z16_UNORM_S8_UINT {
        t[..2].copy_from_slice(&z16(z).to_ne_bytes());
        return;
    }
    fmt::pack_z(pf, t, z);
}

fn unpack_s(pf: pipe_format, t: &Texel) -> u8 {
    if pf == PIPE_FORMAT_Z16_UNORM_S8_UINT {
        return t[2];
    }
    fmt::unpack_s(pf, t)
}

fn pack_s(pf: pipe_format, t: &mut Texel, s: u8) {
    if pf == PIPE_FORMAT_Z16_UNORM_S8_UINT {
        t[2] = s;
        return;
    }
    fmt::pack_s(pf, t, s);
}

/// One attachment of the pass on the host side.
struct Surface<'a> {
    pf: pipe_format,
    bs: u32,
    texels: Texels<'a>,
    planes: u32,
}

impl<'a> Surface<'a> {
    fn new(img: &'a Image) -> Self {
        Surface {
            pf: fmt::pipe(img.vk.format),
            bs: blocksize(img.vk.format),
            texels: Texels::of(img).unwrap(),
            planes: img.vk.samples.max(1),
        }
    }

    fn read(&self, p: u32, x: u32, y: u32) -> Texel {
        let mut t: Texel = [0; 32];
        self.texels.read(0, 0, [x, y, 0], p, &mut t);
        t
    }

    /// Changes texel (x, y) of sample `p` in place: `f` sees its current bytes.
    fn update(&self, p: u32, x: u32, y: u32, f: impl FnOnce(&mut Texel)) {
        let mut t = self.read(p, x, y);
        f(&mut t);
        self.texels.write(0, 0, [x, y, 0], p, &t);
    }

    /// The first `src.len()` bytes of texel (x, y) of sample `p`.
    fn put(&self, p: u32, x: u32, y: u32, src: &[u8]) {
        self.update(p, x, y, |t| t[..src.len()].copy_from_slice(src));
    }
}

/// The pass's attachments on the host.
struct Targets<'a> {
    color: Option<Surface<'a>>,
    extra: Vec<Surface<'a>>,
    z: Option<Surface<'a>>,
    s: Option<Surface<'a>>,
}

/// What the GPU holds of the pass and where.
struct Layout {
    w: u32,
    h: u32,
    wp: u32,
    fmt: u8,
    cpx: u32,
    d32: bool,
    zpx: u32,
    ms: u32, // tiles per attachment tile: 4 when stored per sample (ATTACH_MS), else 1
}

impl Layout {
    fn color(&self, s: &Server, x: u32, y: u32, smp: u32) -> usize {
        self.at(s.fb, x, y, 16 * self.cpx, if self.cpx == 16 { 8 } else { self.cpx }, smp)
    }

    fn depth(&self, s: &Server, x: u32, y: u32, smp: u32) -> usize {
        self.at(s.zb, x, y, 16 * self.zpx, self.zpx, smp)
    }

    fn stencil(&self, s: &Server, x: u32, y: u32, smp: u32) -> usize {
        self.at(s.sb, x, y, 16, 1, smp)
    }

    /// Sample `smp`'s tile follows the tile's earlier samples.
    fn at(&self, base: u32, x: u32, y: u32, tile_bytes: u32, px_bytes: u32, smp: u32) -> usize {
        let o = borg_layout::tile::offset(self.wp, x, y, tile_bytes, px_bytes);
        (base + (o / tile_bytes * self.ms + smp) * tile_bytes + o % tile_bytes) as usize
    }
}

/// Bytes per pixel of a flush format in the GPU's tile.
fn flush_bytes(fmt: u8) -> u32 {
    match fmt {
        5 => 1,
        4 | 0 => 2,
        6 => 8,
        7 => 16,
        _ => 4,
    }
}

/// Where a pass renders when its attachments are tiled images in device memory that hold what
/// the GPU stores: the addresses of colour, depth, stencil and attachments 1-3, and the pitch in
/// tiles they share. None: the pass copies them in and out of the fixed planes.
pub fn placement(color: Option<&Image>, extra: &[&Image], zimg: Option<&Image>,
    simg: Option<&Image>, area: [u32; 2]) -> Option<([u32; 6], u32)> {
    placement_of(color, extra, zimg, simg, area, false)
}

/// As `placement`; with `raw128` a RAW128 colour attachment renders in place too, as the
/// driver's kernels have it.
pub fn placement_of(color: Option<&Image>, extra: &[&Image], zimg: Option<&Image>,
    simg: Option<&Image>, area: [u32; 2], raw128: bool) -> Option<([u32; 6], u32)> {
    let (w, h) = match color.or(zimg).or(simg) {
        _ if area[0] != 0 => (area[0], area[1]),
        Some(i) => (i.vk.extent.width, i.vk.extent.height),
        None => return None,
    };
    let fmt = if !extra.is_empty() { 5 } else { color.map_or(0, |c| flush_format(c.vk.format)) };
    let samples = color.or(zimg).or(simg).map_or(1, |i| i.vk.samples);
    let ms = if per_sample(samples, (w + 3) & !3, (h + 3) & !3, !extra.is_empty()) { 4 } else { 1 };
    let mut pitch = None;
    let mut base = |img: &Image, p: usize| -> Option<u32> {
        let gpu = img.memory()?.gpu;
        let (t, _) = crate::texels::tiled_of(img)?;
        let tiles = img.vk.extent.width.div_ceil(4);
        if gpu == 0 || img.vk.samples.max(1) != ms || !image_backed(img, w, h)
            || *pitch.get_or_insert(tiles) != tiles {
            return None;
        }
        Some(gpu + (img.offset + t.texel(p, 0, 0, [0, 0, 0], 0)) as u32)
    };
    let mut at = [0u32; 6];
    if let Some(c) = color {
        let same = if fmt == 0 { c.vk.format == VK_FORMAT_R5G6B5_UNORM_PACK16 }
            else { (fmt != 7 || raw128) && blocksize(c.vk.format) == flush_bytes(fmt) };
        at[0] = base(c, 0).filter(|_| same)?;
    }
    for (k, e) in extra.iter().enumerate() {
        at[3 + k] = base(e, 0).filter(|_| blocksize(e.vk.format) == 1)?;
    }
    if let Some(z) = zimg {
        at[1] = base(z, 0)?;
    }
    if let Some(s) = simg {
        let p = match crate::texels::tiled_of(s)?.1 {
            Planes::Depth { stencil: true, .. } => 1,
            Planes::Stencil => 0,
            _ => return None,
        };
        at[2] = base(s, p)?;
    }
    Some((at, pitch?))
}

/// A 4x pass small enough to keep every sample in each attachment region is stored per sample.
pub fn per_sample(samples: u32, wp: u32, hp: u32, extra: bool) -> bool {
    samples == 4 && !extra && wp * hp <= 1 << 16
}

/// Before the pass: the GPU's copy of each pixel, to find what the pass changed.
struct Before {
    c: Vec<u8>,
    z: Vec<u8>,
    s: Vec<u8>,
    e: Vec<u8>,
}

/// In: the application's images into the GPU's attachments, each sample in its own tile when
/// the pass stores per sample.
fn copy_in(s: &Server, l: &Layout, rows: Range<u32>, t: &Targets, b: &mut Before) {
    let npx = (l.w * l.h) as usize;
    let m = s.host();
    for y in rows {
        for x in 0..l.w {
            for p in 0..l.ms {
                let px_i = (y * l.w + x) as usize;
                let i = p as usize * npx + px_i;
                let g = l.color(s, x, y, p);
                if let Some(c) = &t.color {
                    let src = c.read(p, x, y);
                    if l.fmt != 0 {
                        let mut px = [0u8; 16];
                        let n = c.bs.min(l.cpx) as usize;
                        px[..n].copy_from_slice(&src[..n]);
                        px_put(&m, g, l.cpx, &px);
                    } else {
                        let mut f = [0f32; 4];
                        fmt::unpack_rgba(c.pf, &src, &mut f);
                        m.write(g, &to565(&f).to_ne_bytes());
                    }
                }
                b.c[i * 16..i * 16 + 16].copy_from_slice(&px_get(&m, g, l.cpx));
                for (a, e) in t.extra.iter().enumerate().filter(|_| p == 0) {
                    let ge = tiled(s.att[a + 1], l.wp, x, y, 16, 1) as usize;
                    let mut v = [e.read(0, x, y)[0]];
                    m.write(ge, &v);
                    m.read(ge, &mut v);
                    b.e[a * npx + px_i] = v[0];
                }
                if let Some(zs) = &t.z {
                    let gz = l.depth(s, x, y, p);
                    let v = unpack_z(zs.pf, &zs.read(p, x, y));
                    let bytes = if l.d32 {
                        v.to_ne_bytes()
                    } else {
                        let h = z16(v).to_ne_bytes();
                        [h[0], h[1], 0, 0]
                    };
                    m.write(gz, &bytes[..l.zpx as usize]);
                    b.z[i * 4..i * 4 + l.zpx as usize].copy_from_slice(&bytes[..l.zpx as usize]);
                }
                if let Some(ss) = &t.s {
                    let gs = l.stencil(s, x, y, p);
                    let mut v = [unpack_s(ss.pf, &ss.read(p, x, y))];
                    m.write(gs, &v);
                    m.read(gs, &mut v);
                    b.s[i] = v[0];
                }
            }
        }
    }
}

/// Out: the pixels the pass changed, into their sample plane, or every plane of a resolved
/// pass; returns how many.
fn copy_out(s: &Server, l: &Layout, rows: Range<u32>, t: &Targets, b: &Before) -> u32 {
    let npx = (l.w * l.h) as usize;
    let cpx = l.cpx as usize;
    let m = s.host();
    let mut changed = 0;
    for y in rows {
        for x in 0..l.w {
            for p in 0..l.ms {
                let px_i = (y * l.w + x) as usize;
                let i = p as usize * npx + px_i;
                let planes = |n: u32| if l.ms > 1 { p..p + 1 } else { 0..n };
                let cur = px_get(&m, l.color(s, x, y, p), l.cpx);
                if let Some(c) =
                    t.color.as_ref().filter(|_| cur[..cpx] != b.c[i * 16..i * 16 + cpx]) {
                    changed += 1;
                    for q in planes(c.planes) {
                        if l.fmt != 0 {
                            c.put(q, x, y, &cur[..c.bs.min(l.cpx) as usize]);
                        } else {
                            let v = u16::from_ne_bytes([cur[0], cur[1]]) as u32;
                            let f = [((v >> 11) & 31) as f32 / 31.0,
                                ((v >> 5) & 63) as f32 / 63.0, (v & 31) as f32 / 31.0, 1.0];
                            c.update(q, x, y, |d| fmt::pack_rgba(c.pf, d, &f));
                        }
                    }
                }
                for (a, e) in t.extra.iter().enumerate().filter(|_| p == 0) {
                    let mut ge = [0u8];
                    m.read(tiled(s.att[a + 1], l.wp, x, y, 16, 1) as usize, &mut ge);
                    if ge[0] != b.e[a * npx + px_i] {
                        changed += 1;
                        e.put(0, x, y, &ge);
                    }
                }
                if let Some(zs) = &t.z {
                    let mut cur = [0u8; 4];
                    let cur = &mut cur[..l.zpx as usize];
                    m.read(l.depth(s, x, y, p), cur);
                    if *cur != b.z[i * 4..i * 4 + l.zpx as usize] {
                        let v = if l.d32 {
                            f32::from_ne_bytes((&*cur).try_into().unwrap())
                        } else {
                            u16::from_ne_bytes((&*cur).try_into().unwrap()) as f32 / 65535.0
                        };
                        for q in planes(zs.planes) {
                            zs.update(q, x, y, |d| pack_z(zs.pf, d, v));
                        }
                    }
                }
                if let Some(ss) = &t.s {
                    let mut gs = [0u8];
                    m.read(l.stencil(s, x, y, p), &mut gs);
                    if gs[0] != b.s[i] {
                        for q in planes(ss.planes) {
                            ss.update(q, x, y, |d| pack_s(ss.pf, d, gs[0]));
                        }
                    }
                }
            }
        }
    }
    changed
}

/// The raw device of one server: register writes in batches, memory through the shared mappings.
struct Raw<'a> {
    s: &'a mut Server,
    regs: Vec<u8>,
    n: u32,
    ok: bool,
}

impl Raw<'_> {
    fn send(&mut self) {
        if self.n == 0 {
            return;
        }
        let mut b = vec![b'W'];
        b.extend_from_slice(&self.n.to_le_bytes());
        b.append(&mut self.regs);
        self.n = 0;
        self.ok &= self.s.to.as_mut().is_some_and(|to| to.write_all(&b).is_ok());
    }

    fn ask(&mut self, q: &[u8]) -> u32 {
        self.send();
        let mut r = [0u8; 4];
        self.ok &= self.s.to.as_mut().is_some_and(|to| to.write_all(q).is_ok())
            && self.s.from.as_mut().is_some_and(|f| f.read_exact(&mut r).is_ok());
        u32::from_le_bytes(r)
    }
}

impl crate::list::Gpu for Raw<'_> {
    fn reg(&mut self, off: u32, v: u32) {
        self.regs.extend_from_slice(&off.to_le_bytes());
        self.regs.extend_from_slice(&v.to_le_bytes());
        self.n += 1;
        if self.n == 4096 {
            self.send();
        }
    }

    fn read(&mut self, off: u32) -> u32 {
        let mut q = vec![b'R'];
        q.extend_from_slice(&off.to_le_bytes());
        self.ask(&q)
    }

    // A poll answers after 200M cycles even when the condition does not hold yet.
    fn wait(&mut self, off: u32, mask: u32, val: u32) -> u32 {
        let mut q = vec![b'P'];
        for w in [off, mask, val] {
            q.extend_from_slice(&w.to_le_bytes());
        }
        loop {
            let v = self.ask(&q);
            if v & mask == val || !self.ok {
                return v;
            }
        }
    }

    fn fence(&mut self, addr: u32, seq: u32) -> bool {
        let mut q = vec![b'V'];
        q.extend_from_slice(&addr.to_le_bytes());
        q.extend_from_slice(&seq.to_le_bytes());
        let v = self.ask(&q);
        !self.ok || v.wrapping_sub(seq) as i32 >= 0
    }

    fn mem(&mut self, addr: u32, v: u32) {
        let p = match crate::heap::get().and_then(|h| h.host(addr)) {
            Some(p) => p,
            None if (addr as usize) + 4 <= MEM_BYTES => self.s.mem(addr),
            None => return,
        };
        unsafe { p.cast::<u32>().write_unaligned(v) };
    }
}

/// The command processor's ring, made on first use; None without a CP.
fn ring(s: &mut Server) -> Option<&mut crate::cp::Ring> {
    if s.ring.is_none() {
        let r = if s.hw {
            crate::dev::with(|d| crate::cp::Ring::new(d.drm_fd(), d))
        } else {
            let mut g = Raw { s: &mut *s, regs: Vec::new(), n: 0, ok: true };
            let r = crate::cp::Ring::new(-1, &mut g);
            g.send();
            Some(r).filter(|_| g.ok)
        };
        s.ring = r;
    }
    s.ring.as_mut().filter(|r| r.on)
}

/// Runs what the ring holds and waits for it: false when the GPU failed.
fn finish(s: &mut Server) -> bool {
    let Some(mut r) = s.ring.take() else { return true };
    let ok = if r.idle() {
        true
    } else if s.hw {
        use crate::stats::{Kind, Span};
        let heap = crate::heap::get();
        crate::stats::JOBS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let sp = Span::new(Kind::Up);
        crate::dev::with(|d| {
            heap.inspect(|h| h.to_board(d));
            r.kick(d);
        });
        drop(sp);
        // The device is free between polls: a host event the ring waits for gets through.
        let sp = Span::new(Kind::Run);
        let ok = loop {
            match crate::dev::with(|d| r.poll(d).or(Some(false).filter(|_| !d.ok))) {
                Some(None) => continue,
                Some(Some(ok)) => break ok,
                None => break false,
            }
        };
        drop(sp);
        let _s = Span::new(Kind::Fetch);
        crate::dev::with(|d| {
            heap.inspect(|h| h.from_board(d));
            ok && d.ok
        }).unwrap_or(false)
    } else {
        let mut g = Raw { s: &mut *s, regs: Vec::new(), n: 0, ok: true };
        let ok = r.finish(&mut g);
        g.send();
        ok && g.ok
    };
    s.ring = Some(r);
    if let Some(a) = s.ring_mem.as_mut() {
        a.reset();
    }
    ok
}

/// A command's ring words built while recording (record.rs), and the device memory they read.
struct Rec {
    words: Vec<u32>,
    arena: *mut crate::arena::Arena,
    failed: bool,
}

thread_local! {
    static REC: std::cell::RefCell<Option<Rec>> = const { std::cell::RefCell::new(None) };
}

/// `f` with what it puts into the ring collected instead, its memory from `arena`: the words,
/// None when it needs the host at submit.
pub fn record(arena: &mut crate::arena::Arena, f: impl FnOnce()) -> Option<Vec<u32>> {
    let arena: *mut _ = arena;
    REC.with(|r| *r.borrow_mut() = Some(Rec { words: Vec::new(), arena, failed: false }));
    f();
    let r = REC.with(|r| r.borrow_mut().take())?;
    (!r.failed).then_some(r.words)
}

pub fn recording() -> bool {
    REC.with(|r| r.borrow().is_some())
}

/// While recording, the command runs at submit instead: true.
pub fn at_submit() -> bool {
    !host_now()
}

/// The host may work on memory now: the ring's commands run first. False while recording: the
/// command then runs at submit.
pub fn host() -> bool {
    host_now() && {
        cp_finish();
        true
    }
}

/// `f` with device memory for commands about to go into the ring, kept until it finishes.
pub fn ring_arena<R>(f: impl FnOnce(&mut crate::arena::Arena) -> R) -> R {
    if let Some(a) = REC.with(|r| r.borrow().as_ref().map(|r| r.arena)) {
        // The command buffer's: it outlives the recording.
        return f(unsafe { &mut *a });
    }
    let a = SERVER.lock().unwrap_or_else(|e| e.into_inner()).ring_mem.take();
    let mut a = a.unwrap_or_else(|| crate::arena::Arena::new(ring_fd()));
    let r = f(&mut a);
    SERVER.lock().unwrap_or_else(|e| e.into_inner()).ring_mem = Some(a);
    r
}

/// The DRM device the ring is on, or -1 for the device heap.
pub fn ring_fd() -> i32 {
    SERVER.lock().unwrap_or_else(|e| e.into_inner()).ring.as_ref().map_or(-1, |r| r.fd())
}

/// The end of a submit, or a host step that reads or writes what the GPU may still be
/// rendering: the commands the ring holds run first.
pub fn cp_finish() {
    if !host_now() {
        return;
    }
    let mut s = SERVER.lock().unwrap_or_else(|e| e.into_inner());
    if !finish(&mut s) {
        lose("the command processor failed");
        s.stop();
    }
}

/// While recording, marks the command for submit: false.
fn host_now() -> bool {
    !REC.with(|r| r.borrow_mut().as_mut().map(|r| r.failed = true).is_some())
}

/// Appends commands to the ring, to run in order with the passes; false without a command
/// processor. While recording they are collected.
pub fn cp_push(w: &[u32]) -> bool {
    if recording() {
        let on = cp_on();
        REC.with(|r| r.borrow_mut().as_mut().map(|r| match on {
            true => r.words.extend_from_slice(w),
            false => r.failed = true,
        }));
        return on;
    }
    let direct = std::env::var_os("BORGVK_SIM_DIRECT");
    let mut s = SERVER.lock().unwrap_or_else(|e| e.into_inner());
    if !s.start(direct.as_deref()) || ring(&mut s).is_none() {
        return false;
    }
    if !s.ring.as_ref().is_some_and(|r| r.fits(w.len())) && !finish(&mut s) {
        lose("the command processor failed");
        s.stop();
        return false;
    }
    s.ring.as_mut().is_some_and(|r| r.push(w))
}

/// Whether the simulator or the device has a command processor.
pub fn cp_on() -> bool {
    let direct = std::env::var_os("BORGVK_SIM_DIRECT");
    let mut s = SERVER.lock().unwrap_or_else(|e| e.into_inner());
    s.start(direct.as_deref()) && ring(&mut s).is_some()
}

/// The simulator renders the lists: the occlusion counts, None when it stopped answering.
fn run_sim(s: &mut Server, prog: &Prog) -> Option<Vec<(u32, u32)>> {
    let mut g = Raw { s, regs: Vec::new(), n: 0, ok: true };
    let counts = prog.run(&mut g);
    g.send();
    let mut sync = [0u8];
    (g.ok && g.s.to.as_mut().is_some_and(|to| to.write_all(b"S").is_ok())
        && g.s.from.as_mut().is_some_and(|f| f.read_exact(&mut sync).is_ok())).then_some(counts)
}

/// What goes to the board and comes back of a pass not in place: its attachments.
fn ranges(s: &Server, l: &Layout, t: &Targets, placed: bool) -> Vec<(u32, u32)> {
    let tiles16 = (l.wp >> 2) * (l.h.next_multiple_of(4) >> 2) * 16 * l.ms;
    let mut ranges = Vec::new();
    if !placed {
        if t.color.is_some() {
            ranges.push((s.fb, tiles16 * l.cpx));
        }
        ranges.extend((0..t.extra.len()).map(|a| (s.att[a + 1], tiles16)));
        if t.z.is_some() {
            ranges.push((s.zb, tiles16 * l.zpx));
        }
        if t.s.is_some() {
            ranges.push((s.sb, tiles16));
        }
    }
    ranges
}

/// The device: upload the attachments (unless the pass renders in place), run the lists,
/// download them; the occlusion counts.
fn run_on_device(d: &mut Dev, s: &Server, l: &Layout, t: &Targets,
    prog: &Prog, placed: bool) -> Vec<(u32, u32)> {
    let ranges = ranges(s, l, t, placed);
    use crate::stats::{Kind, Span};
    let heap = crate::heap::get();
    crate::stats::JOBS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    {
        let _s = Span::new(Kind::Up);
        heap.inspect(|h| h.to_board(d));
        hw_upload(d, s, &ranges);
    }
    let counts = {
        let _s = Span::new(Kind::Run);
        prog.run(d)
    };
    let _s = Span::new(Kind::Fetch);
    hw_download(d, s, &ranges);
    heap.inspect(|h| h.from_board(d));
    counts
}

/// The pass on the command processor: its stream called, or the program's words in the ring.
/// Deferred, it runs with the submit's end; else the ring is idle and the pass runs now, with the
/// attachments up and down and its memory words written first. False when the GPU failed.
fn cp_pass(s: &mut Server, l: &Layout, t: &Targets, prog: &Prog, cp: Option<(u32, u32)>,
    placed: bool, defer: bool) -> bool {
    let words = match cp {
        Some((a, n)) => {
            let mut w = crate::cp::Words::default();
            w.call(a, n);
            w.0
        }
        None => prog.stream(),
    };
    let Some(mut r) = s.ring.take() else { return false };
    if !r.fits(words.len()) && !r.idle() {
        s.ring = Some(r);
        if !finish(s) {
            return false;
        }
        r = s.ring.take().unwrap();
    }
    if !r.push(&words) {
        s.ring = Some(r);
        return false;
    }
    if defer {
        s.ring = Some(r);
        return true;
    }
    let ok = if s.hw {
        use crate::stats::{Kind, Span};
        let ranges = ranges(s, l, t, placed);
        let server = &*s;
        crate::dev::with(|d| {
            let heap = crate::heap::get();
            crate::stats::JOBS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let sp = Span::new(Kind::Up);
            heap.inspect(|h| h.to_board(d));
            hw_upload(d, server, &ranges);
            prog.write_mem(Some(d));
            drop(sp);
            let sp = Span::new(Kind::Run);
            let ok = r.finish(d);
            drop(sp);
            let _s = Span::new(Kind::Fetch);
            hw_download(d, server, &ranges);
            heap.inspect(|h| h.from_board(d));
            ok && d.ok
        }).unwrap_or(false)
    } else {
        let mut g = Raw { s: &mut *s, regs: Vec::new(), n: 0, ok: true };
        prog.write_mem(Some(&mut g));
        let ok = r.finish(&mut g);
        g.send();
        ok && g.ok
    };
    s.ring = Some(r);
    ok
}

/// A pass's size; depth only: no colour attachment, nothing of it goes in or comes back.
pub fn extent(color: Option<&Image>, zimg: Option<&Image>, simg: Option<&Image>,
    area: [u32; 2]) -> Option<(u32, u32)> {
    match color.or(zimg).or(simg) {
        _ if area[0] != 0 => Some((area[0], area[1])),
        Some(size) => Some((size.vk.extent.width, size.vk.extent.height)),
        None => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_pass(prog: &Prog, color: Option<&Image>, extra: &[&Image], zimg: Option<&Image>,
    simg: Option<&Image>, area: [u32; 2], occ: &[u32], placed: bool) {
    render(prog, None, color, extra, zimg, simg, area, occ, placed);
}

/// Renders a pass: on the command processor its stream (`cp`) or its program's words, else by
/// replaying the program. The occlusion counts, unless the command processor added them.
#[allow(clippy::too_many_arguments)]
pub fn render(
    prog: &Prog,
    cp: Option<(u32, u32)>,
    color: Option<&Image>,
    extra: &[&Image],
    zimg: Option<&Image>,
    simg: Option<&Image>,
    area: [u32; 2],
    occ: &[u32],
    placed: bool,
) -> Option<Vec<u64>> {
    let none = Some(vec![0; occ.len()]);
    let Some((w, h)) = extent(color, zimg, simg, area) else { return none };
    let (wp, hp) = ((w + 3) & !3, (h + 3) & !3);
    if color.is_some_and(|c| !image_backed(c, w, h))
        || extra.iter().any(|e| !image_backed(e, w, h)) {
        return none;
    }
    let zimg = zimg.filter(|z| image_backed(z, w, h));
    let simg = simg.filter(|s| image_backed(s, w, h));
    // Several colour attachments are all one byte per pixel (RAW8).
    let fmt = if !extra.is_empty() { 5 } else { color.map_or(0, |c| flush_format(c.vk.format)) };
    let cpx = flush_bytes(fmt);
    let d32 = zimg.is_some_and(|z| depth_is_d32(z.vk.format));
    let samples = color.or(zimg).or(simg).map_or(1, |i| i.vk.samples);
    let ms = if per_sample(samples, wp, hp, !extra.is_empty()) { 4 } else { 1 };
    let l = Layout { w, h, wp, fmt, cpx, d32, zpx: if d32 { 4 } else { 2 }, ms };
    // In place nothing is copied: the attachments are not read, which would fetch them.
    let t = Targets {
        color: color.filter(|_| !placed).map(Surface::new),
        extra: extra.iter().filter(|_| !placed).map(|e| Surface::new(e)).collect(),
        z: zimg.filter(|_| !placed).map(Surface::new),
        s: simg.filter(|_| !placed).map(Surface::new),
    };
    let npx = (w * h) as usize;
    let n = npx * ms as usize;
    // In place, the GPU renders at the attachments: nothing goes in or comes back.
    let n = if placed { 0 } else { n };
    let mut b = Before { c: vec![0; n * 16], z: vec![0; n * 4], s: vec![0; n],
        e: vec![0; if placed { 0 } else { npx * 3 }] };

    let direct = std::env::var_os("BORGVK_SIM_DIRECT");
    let hw = direct.is_none();
    let mut s = SERVER.lock().unwrap_or_else(|e| e.into_inner());
    if !(s.start(direct.as_deref()) && s.set_size(wp, hp)) {
        lose("cannot start the simulator");
        s.stop();
        return none;
    }
    // Nothing waits for a pass in place: it runs with the submit's end.
    let on_cp = ring(&mut s).is_some();
    let defer = on_cp && placed && cp.is_some() && !prog.write_mem(None);
    if on_cp && !defer && !finish(&mut s) {
        lose("the command processor failed");
        s.stop();
        return none;
    }
    if !placed {
        copy_in(&s, &l, 0..h, &t, &mut b);
    }
    let counts = if on_cp {
        if !cp_pass(&mut s, &l, &t, prog, cp, placed, defer) {
            lose("the command processor failed");
            s.stop();
            return none;
        }
        if defer {
            return None;
        }
        None
    } else if hw {
        if let Some(i) = shadow_due() {
            shadow(i, &l, &t, prog, wp, hp, placed);
        }
        crate::dev::with(|d| run_on_device(d, &s, &l, &t, prog, placed))
            .or(Some(Vec::new()))
    } else if let Some(c) = run_sim(&mut s, prog) {
        Some(c)
    } else {
        lose("the simulator stopped answering");
        s.stop();
        return none;
    };
    let changed = if placed { 0 } else { copy_out(&s, &l, 0..h, &t, &b) };
    if std::env::var_os("BORGVK_DEBUG").is_some() {
        log(MESA_LOG_INFO,
            format!("borgvk: pass changed {changed} of {npx} pixels (format {fmt})"));
    }
    counts.map(|counts| occ.iter()
        .map(|&o| counts.iter().rev().find(|c| c.0 == o).map_or(0, |c| c.1 as u64)).collect())
}

/// BORGVK_SHADOW=<seconds>[:<passes>]: after that long on the board, the next passes (default 3)
/// also run on a direct_sim (BORGVK_SHADOW_SIM) recording DIRECT_TIMELINE to
/// BORGVK_SHADOW_OUT-<n>.bin. It starts from a copy of the board's memory and the heap, so it
/// renders the board's frame without touching the board's state.
fn shadow_due() -> Option<u32> {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static DONE: AtomicU32 = AtomicU32::new(0);
    let spec = std::env::var("BORGVK_SHADOW").ok()?;
    let (secs, n) = spec.split_once(':').unwrap_or((&spec, "3"));
    let (secs, n) = (secs.parse::<u64>().ok()?, n.parse::<u32>().ok()?);
    if T0.get_or_init(std::time::Instant::now).elapsed().as_secs() < secs {
        return None;
    }
    let i = DONE.fetch_add(1, Relaxed);
    (i < n).then_some(i)
}

fn shadow(i: u32, l: &Layout, t: &Targets, prog: &Prog, wp: u32, hp: u32, placed: bool) {
    let Some(bin) = std::env::var_os("BORGVK_SHADOW_SIM") else { return };
    let out = std::env::var("BORGVK_SHADOW_OUT").unwrap_or_else(|_| "/tmp/borg-shadow".into());
    let heap = crate::heap::get().and_then(|h| Some((h.fd(), h.host(BORG_DEVICE_BASE)?)));
    let Some((_, heap_base)) = heap else { return };
    let t0 = std::time::Instant::now();
    let prot = (PROT_READ | PROT_WRITE) as i32;
    let share = |name: &std::ffi::CStr, bytes: usize| -> Option<(i32, *mut u8)> {
        let fd = unsafe { memfd_create(name.as_ptr(), 0) };
        if fd < 0 || unsafe { ftruncate(fd, bytes as _) } < 0 {
            return None;
        }
        let m = unsafe { mmap(std::ptr::null_mut(), bytes as _, prot, MAP_SHARED as i32, fd, 0) };
        (m as usize != usize::MAX).then_some((fd, m.cast()))
    };
    let heap_bytes = BORG_DEVICE_BYTES as usize;
    let (Some((lfd, low)), Some((hfd, hmem))) =
        (share(c"borg-shadow", MEM_BYTES), share(c"borg-shadow-heap", heap_bytes)) else {
        return;
    };
    let lowm = unsafe { std::slice::from_raw_parts_mut(low, MEM_BYTES) };
    crate::dev::with(|d| lowm.chunks_mut(1 << 20).enumerate()
        .for_each(|(k, c)| d.mem_read((k << 20) as u32, c)));
    unsafe { std::ptr::copy_nonoverlapping(heap_base, hmem, heap_bytes) };
    let read_s = t0.elapsed().as_secs_f32();
    let child = Command::new(&bin)
        .args([lfd.to_string(), hfd.to_string()])
        .env("DIRECT_TIMELINE", format!("{out}-{i}.bin:64"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn();
    let mut ok = false;
    if let Ok(mut child) = child {
        let mut sh = Server { to: child.stdin.take(), from: child.stdout.take(),
            mem: low, memfd: lfd, ..Server::new() };
        sh.child = Some(child);
        if sh.set_size(wp, hp) {
            if !placed {
                let n = (l.w * l.h * l.ms) as usize;
                let mut b = Before { c: vec![0; n * 16], z: vec![0; n * 4],
                    s: vec![0; n], e: vec![0; (l.w * l.h) as usize * 3] };
                copy_in(&sh, l, 0..l.h, t, &mut b);
            }
            ok = run_sim(&mut sh, prog).is_some();
        }
        sh.stop();
    }
    unsafe {
        munmap(low.cast(), MEM_BYTES);
        munmap(hmem.cast(), heap_bytes);
        close(lfd);
        close(hfd);
    }
    log(MESA_LOG_INFO, format!(
        "borgvk: shadow pass {i} on {}: {} (board memory read in {read_s:.1} s, {:.1} s total)",
        bin.to_string_lossy(), if ok { "done" } else { "failed" }, t0.elapsed().as_secs_f32()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_addresses() {
        assert_eq!(tiled(0, 8, 0, 0, 64, 4), 0);
        assert_eq!(tiled(0, 8, 1, 0, 64, 4), 4);
        assert_eq!(tiled(0, 8, 0, 1, 64, 4), 16);
        assert_eq!(tiled(0, 8, 4, 0, 64, 4), 64);
        assert_eq!(tiled(100, 8, 5, 6, 64, 4), 100 + 3 * 64 + (1 | 2 << 2) * 4);
    }

    #[test]
    fn rgb565() {
        assert_eq!(to565(&[1.0, 1.0, 1.0, 1.0]), 0xFFFF);
        assert_eq!(to565(&[1.0, 0.0, 0.0, 1.0]), 0xF800);
    }
}

