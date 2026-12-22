// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! The Borg device the recorded lists run on (`BORGVK_HW`): the DRM render node (`BORG_HW_NODE`,
//! default /dev/dri/renderD128), or on a host the board's USB link or a `direct_sim` process
//! (`BORG_HW_RAW`). Register writes and memory words are batched; a read or another kind of
//! access sends the batch first.

use crate::drm;
use crate::ffi::*;
use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::os::fd::IntoRawFd;
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;

const MAX_REGS: usize = 1024;
const LINK_READS: usize = 56;
const MAX_MEM: usize = 4096;

enum Link {
    Drm(i32),
    /// The process behind the USB link or the simulator, and its pipes.
    Pipe(Box<dyn Write + Send>, Box<dyn Read + Send>, Child),
}

pub struct Dev {
    link: Link,
    regs: Vec<[u32; 2]>,
    mem: Vec<u32>,
    mem_off: u32,
    shadow: Option<Shadow>,
    /// A command went out since the last answer: the next answer ends a round trip.
    asked: bool,
    /// The dirty pages read along with idle polls, and whether no other poll came since: Borg
    /// writes only in work the driver polls for.
    seen: Option<Vec<u8>>,
    fresh: bool,
    pub ok: bool,
}

/// The regions only the host writes: descriptor tables, push constants, uniforms and shader
/// slots, render lists.
const SHADOWED: [(u32, u32); 3] = [
    (TEX_DESC_TABLE_ADDR, BORG_SCRATCH_SPI),
    (BORG_PUSH_CONST_SPI, BORG_HEAP_SPI),
    (BORG_LIST_SPI, BORG_LIST_SPI + BORG_LIST_BYTES),
];
const CHUNK: usize = 64;

/// What the board holds in the SHADOWED regions, by 64-byte chunk: a list word the board already
/// has is not sent again over the link.
struct Shadow {
    bytes: Vec<u8>,
    valid: Vec<u64>,
}

impl Shadow {
    fn new() -> Self {
        let end = SHADOWED.iter().map(|r| r.1).max().unwrap() as usize;
        Shadow {
            bytes: vec![0; end],
            valid: vec![0; end / CHUNK / 64 + 1],
        }
    }

    fn covers(off: u32, len: usize) -> bool {
        SHADOWED
            .iter()
            .any(|&(a, b)| off >= a && off as u64 + len as u64 <= b as u64)
    }

    fn set(&mut self, c: usize, on: bool) {
        let (w, m) = (c / 64, 1u64 << (c % 64));
        self.valid[w] = if on {
            self.valid[w] | m
        } else {
            self.valid[w] & !m
        };
    }

    /// The ranges of `data`, to be written at `off`, the board does not hold yet.
    fn changed(&mut self, off: u32, data: &[u8]) -> Vec<(usize, usize)> {
        let (o, n) = (off as usize, data.len());
        let mut out: Vec<(usize, usize)> = Vec::new();
        let mut i = 0;
        while i < n {
            let a = o + i;
            let len = ((a / CHUNK + 1) * CHUNK).min(o + n) - a;
            let (c, full) = (a / CHUNK, len == CHUNK);
            if !(full
                && self.valid[c / 64] >> (c % 64) & 1 != 0
                && self.bytes[a..a + len] == data[i..i + len])
            {
                self.bytes[a..a + len].copy_from_slice(&data[i..i + len]);
                self.set(c, full);
                match out.last_mut() {
                    Some(r) if r.1 == i => r.1 = i + len,
                    _ => out.push((i, i + len)),
                }
            }
            i += len;
        }
        out
    }

    fn forget(&mut self, off: u32, len: usize) {
        let end = (off as usize + len).min(self.bytes.len());
        (off as usize / CHUNK..end.div_ceil(CHUNK)).for_each(|c| self.set(c, false));
    }
}

static DEV: Mutex<Option<Dev>> = Mutex::new(None);

/// `f` on the device, opened on first use; None without one.
pub fn with<R>(f: impl FnOnce(&mut Dev) -> R) -> Option<R> {
    let mut d = DEV.lock().unwrap_or_else(|e| e.into_inner());
    if d.is_none() {
        *d = open();
    }
    d.as_mut().map(f)
}

fn open() -> Option<Dev> {
    let link = if let Some(raw) = std::env::var_os("BORG_HW_RAW") {
        // In a group of its own: a Ctrl-C to the application leaves the link to its last
        // answer, and the link ends when the application closes it.
        let mut c = Command::new(raw)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .process_group(0)
            .spawn()
            .ok()?;
        let (to, from) = (c.stdin.take()?, c.stdout.take()?);
        let mut d = Dev::new(Link::Pipe(Box::new(to), Box::new(from), c));
        d.dirty(); // what an earlier session left
        crate::litedram::calibrate(&mut d);
        d.shadow = Some(Shadow::new());
        return Some(d);
    } else {
        let node = std::env::var("BORG_HW_NODE").unwrap_or_else(|_| "/dev/dri/renderD128".into());
        let f = (0..100).find_map(|_| {
            OpenOptions::new()
                .read(true)
                .write(true)
                .open(&node)
                .ok()
                .or_else(|| {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                    None
                })
        })?;
        Link::Drm(f.into_raw_fd())
    };
    Some(Dev::new(link))
}

impl Dev {
    fn new(link: Link) -> Self {
        Dev {
            link,
            regs: Vec::with_capacity(MAX_REGS),
            mem: Vec::with_capacity(MAX_MEM),
            mem_off: 0,
            shadow: None,
            asked: false,
            seen: None,
            fresh: false,
            ok: true,
        }
    }

    fn put(&mut self, b: &[u8]) {
        crate::stats::sent(b);
        self.asked = true;
        if let Link::Pipe(to, ..) = &mut self.link {
            self.ok &= to.write_all(b).is_ok();
        }
    }

    fn get(&mut self, b: &mut [u8]) {
        crate::stats::received(b.len(), std::mem::take(&mut self.asked));
        if let Link::Pipe(_, from, _) = &mut self.link {
            self.ok &= from.read_exact(b).is_ok();
        }
    }

    fn ioctl<T>(&mut self, request: u64, arg: &mut T) {
        if let Link::Drm(fd) = self.link {
            if !drm::ioctl(fd, request, arg) && self.ok {
                eprintln!(
                    "borgvk: DRM ioctl {request:#x}: {}",
                    std::io::Error::last_os_error()
                );
                self.ok = false;
            }
        }
    }

    fn flush_regs(&mut self) {
        if self.regs.is_empty() {
            return;
        }
        let regs = std::mem::take(&mut self.regs);
        if matches!(self.link, Link::Drm(_)) {
            let mut rw = drm_borg_reg_writes {
                writes: regs.as_ptr() as u64,
                count: regs.len() as u32,
                pad: 0,
            };
            self.ioctl(drm::REG_WRITES, &mut rw);
        } else {
            let mut b = Vec::with_capacity(5 + regs.len() * 8);
            b.push(b'W');
            b.extend_from_slice(&(regs.len() as u32).to_le_bytes());
            regs.iter()
                .flatten()
                .for_each(|w| b.extend_from_slice(&w.to_le_bytes()));
            self.put(&b);
        }
        self.regs = regs;
        self.regs.clear();
    }

    fn flush_mem(&mut self) {
        if self.mem.is_empty() {
            return;
        }
        let mem = std::mem::take(&mut self.mem);
        let bytes = unsafe { std::slice::from_raw_parts(mem.as_ptr().cast::<u8>(), mem.len() * 4) };
        let off = self.mem_off;
        match self
            .shadow
            .as_mut()
            .filter(|_| Shadow::covers(off, bytes.len()))
            .map(|s| s.changed(off, bytes))
        {
            Some(runs) => runs
                .into_iter()
                .for_each(|(a, b)| self.write(off + a as u32, &bytes[a..b])),
            None => self.write(off, bytes),
        }
        self.mem = mem;
        self.mem.clear();
    }

    fn write(&mut self, off: u32, p: &[u8]) {
        if matches!(self.link, Link::Drm(_)) {
            let mut m = drm_borg_mem {
                data: p.as_ptr() as u64,
                offset: off,
                length: p.len() as u32,
            };
            self.ioctl(drm::MEM_WRITE, &mut m);
        } else {
            let mut b = Vec::with_capacity(9 + p.len());
            b.push(b'M');
            b.extend_from_slice(&off.to_le_bytes());
            b.extend_from_slice(&(p.len() as u32).to_le_bytes());
            b.extend_from_slice(p);
            self.put(&b);
        }
    }

    /// `p` to GPU memory at `off`.
    pub fn mem_write(&mut self, off: u32, p: &[u8]) {
        self.flush_regs();
        self.flush_mem();
        if let Some(s) = self.shadow.as_mut() {
            s.forget(off, p.len());
        }
        self.write(off, p);
    }

    /// `len` bytes at `off` to the word `v` ('F'); on the DRM node a write.
    pub fn mem_fill(&mut self, off: u32, len: u32, v: u32) {
        self.flush_regs();
        self.flush_mem();
        if let Some(s) = self.shadow.as_mut() {
            s.forget(off, len as usize);
        }
        if matches!(self.link, Link::Drm(_)) {
            let words = vec![v; len as usize / 4];
            self.write(off, unsafe {
                std::slice::from_raw_parts(words.as_ptr().cast(), len as usize)
            });
            return;
        }
        let mut b = vec![b'F'];
        for w in [off, len, v] {
            b.extend_from_slice(&w.to_le_bytes());
        }
        self.put(&b);
    }

    /// The 4 KB pages of the 256 MB window Borg wrote since the last call, a bit each ('D').
    pub fn dirty(&mut self) -> Vec<u8> {
        self.flush_regs();
        self.flush_mem();
        if !self.fresh {
            self.put(b"D");
            self.get_dirty();
        }
        self.fresh = false;
        self.seen.take().unwrap_or_else(|| vec![0; 8192])
    }

    /// A 'D' answer, added to the pages seen so far.
    fn get_dirty(&mut self) {
        let mut b = vec![0u8; 8192];
        self.get(&mut b);
        match &mut self.seen {
            Some(s) => s.iter_mut().zip(b).for_each(|(s, b)| *s |= b),
            None => self.seen = Some(b),
        }
    }

    /// One 'P' over the link: the register once `(v & mask) == val`, or after 200M cycles. A poll
    /// for idle brings the board's dirty pages along: no round trip of their own. Not a fence's:
    /// a 'D' while the GPU still runs, after a poll that timed out, never answers.
    fn poll(&mut self, off: u32, mask: u32, val: u32) -> u32 {
        self.flush_mem();
        self.flush_regs();
        let mut q = vec![b'P'];
        for w in [off, mask, val] {
            q.extend_from_slice(&w.to_le_bytes());
        }
        let idle = self.shadow.is_some() && off == std::mem::offset_of!(borg_gpu_t, status) as u32;
        self.fresh = false;
        self.put(&q);
        if idle {
            self.put(b"D");
        }
        let mut r = [0u8; 4];
        self.get(&mut r);
        if idle {
            self.get_dirty();
            self.fresh = true;
        }
        u32::from_le_bytes(r)
    }

    /// The DRM device's file, or -1 over a link.
    pub fn drm_fd(&self) -> i32 {
        if let Link::Drm(fd) = self.link {
            fd
        } else {
            -1
        }
    }

    /// GPU memory at `off` into `p`.
    pub fn mem_read(&mut self, off: u32, p: &mut [u8]) {
        self.mem_reads(&mut [(off, p)]);
    }

    /// Several reads of GPU memory: over a link all requests go first, so they cost one round trip.
    pub fn mem_reads(&mut self, reads: &mut [(u32, &mut [u8])]) {
        self.flush_regs();
        self.flush_mem();
        if matches!(self.link, Link::Drm(_)) {
            for (off, p) in reads.iter_mut() {
                let mut m = drm_borg_mem {
                    data: p.as_mut_ptr() as u64,
                    offset: *off,
                    length: p.len() as u32,
                };
                self.ioctl(drm::MEM_READ, &mut m);
            }
            return;
        }
        // The link holds 1 KB of commands while the board answers a read: more deadlock.
        for batch in reads.chunks_mut(LINK_READS) {
            let mut q = Vec::with_capacity(9 * batch.len());
            for (off, p) in batch.iter() {
                q.push(b'm');
                q.extend_from_slice(&off.to_le_bytes());
                q.extend_from_slice(&(p.len() as u32).to_le_bytes());
            }
            self.put(&q);
            for (_, p) in batch.iter_mut() {
                self.get(p);
            }
        }
    }
}

impl crate::list::Gpu for Dev {
    fn reg(&mut self, off: u32, v: u32) {
        self.flush_mem();
        if self.regs.len() == MAX_REGS {
            self.flush_regs();
        }
        self.regs.push([off, v]);
    }

    fn read(&mut self, off: u32) -> u32 {
        self.flush_mem();
        self.flush_regs();
        if matches!(self.link, Link::Drm(_)) {
            let mut rr = drm_borg_reg_read {
                offset: off,
                value: 0,
            };
            self.ioctl(drm::REG_READ, &mut rr);
            return rr.value;
        }
        let mut q = vec![b'R'];
        q.extend_from_slice(&off.to_le_bytes());
        self.put(&q);
        let mut r = [0u8; 4];
        self.get(&mut r);
        u32::from_le_bytes(r)
    }

    /// Over a link all requests go first: one round trip per batch.
    fn reads(&mut self, ops: &[(Option<[u32; 2]>, u32)]) -> Vec<u32> {
        if matches!(self.link, Link::Drm(_)) {
            return ops
                .iter()
                .map(|&(w, off)| {
                    w.inspect(|&[o, v]| self.reg(o, v));
                    self.read(off)
                })
                .collect();
        }
        self.flush_mem();
        self.flush_regs();
        let mut out = Vec::with_capacity(ops.len());
        let mut q = Vec::new();
        for (i, &(w, off)) in ops.iter().enumerate() {
            if let Some([o, v]) = w {
                q.push(b'W');
                [1, o, v]
                    .iter()
                    .for_each(|x| q.extend_from_slice(&x.to_le_bytes()));
            }
            q.push(b'R');
            q.extend_from_slice(&off.to_le_bytes());
            // As much in flight as LINK_READS memory reads.
            let next = ops
                .get(i + 1)
                .map_or(usize::MAX, |n| 5 + 13 * n.0.is_some() as usize);
            if q.len().saturating_add(next) > 9 * LINK_READS {
                self.put(&std::mem::take(&mut q));
                let n = out.len();
                out.extend((n..=i).map(|_| {
                    let mut r = [0u8; 4];
                    self.get(&mut r);
                    u32::from_le_bytes(r)
                }));
            }
        }
        out
    }

    /// On a simulator the poll runs there, which answers after a bounded time even if the value
    /// never comes.
    fn wait(&mut self, off: u32, mask: u32, val: u32) -> u32 {
        let _s = crate::stats::Span::new(crate::stats::Kind::Wait);
        if matches!(self.link, Link::Drm(_)) {
            // A failed ioctl ends the wait, as a lost simulator does.
            loop {
                let v = self.read(off);
                if v & mask == val || !self.ok {
                    return v;
                }
            }
        }
        loop {
            let v = self.poll(off, mask, val);
            if v & mask == val || !self.ok {
                return v;
            }
            if crate::hw::env_set("BORGVK_PERF") {
                let _s = crate::stats::Span::new(crate::stats::Kind::Perf);
                // A long run, every 200M cycles: total, frag, flush, stall, dma so far.
                let p: Vec<u32> = (0..5)
                    .map(|j| self.read(std::mem::offset_of!(borg_gpu_t, perf_total) as u32 + 4 * j))
                    .collect();
                let issue = std::mem::offset_of!(borg_gpu_t, perf_issue) as u32;
                self.reg(issue, 15);
                // core, flusher, DMA busy; binner clearing, state; tile sequencer, walker bin,
                // walker, list states
                eprintln!("[perf] waiting {p:?} fsm {:#x}", self.read(issue));
            }
        }
    }

    fn submit(&mut self, tail: u32) {
        self.flush_mem();
        self.flush_regs();
        self.ioctl(drm::SUBMIT, &mut drm_borg_submit { tail, pad: 0 });
    }

    fn cp_wait(&mut self, seqno: u32) -> Option<Result<(), u32>> {
        let Link::Drm(fd) = self.link else {
            return Some(Err(0));
        };
        let _s = crate::stats::Span::new(crate::stats::Kind::Wait);
        // Short sleeps: between them another thread may use the device.
        let mut w = drm_borg_wait {
            seqno,
            timeout_ms: 20,
            status: 0,
            pad: 0,
        };
        if !drm::ioctl(fd, drm::WAIT, &mut w) {
            let e = std::io::Error::last_os_error();
            return match e.raw_os_error() {
                Some(62) | Some(4) => None, // ETIME, EINTR
                _ => {
                    eprintln!("borgvk: DRM wait: {e}");
                    self.ok = false;
                    Some(Err(0))
                }
            };
        }
        Some(if w.status == 0 { Ok(()) } else { Err(w.status) })
    }

    /// Over a link one poll of IRQ_STATUS's fence bit.
    fn fence(&mut self, _addr: u32, _seq: u32) -> bool {
        let st = std::mem::offset_of!(borg_gpu_t, irq_status) as u32;
        let _s = crate::stats::Span::new(crate::stats::Kind::Wait);
        self.poll(st, 1, 1) & 1 != 0 || !self.ok
    }

    fn mem(&mut self, addr: u32, v: u32) {
        self.flush_regs();
        if !self.mem.is_empty()
            && (addr != self.mem_off + self.mem.len() as u32 * 4 || self.mem.len() == MAX_MEM)
        {
            self.flush_mem();
        }
        if self.mem.is_empty() {
            self.mem_off = addr;
        }
        self.mem.push(v);
    }
}

impl Drop for Dev {
    fn drop(&mut self) {
        if let Link::Pipe(to, _, c) = &mut self.link {
            *to = Box::new(std::io::sink());
            let _ = c.wait();
        }
    }
}
