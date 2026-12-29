// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! Borg's command processor (Borg docs/B17_command_processor.md): its command words, and the ring
//! in device memory a queue submits through.

use crate::ffi::*;
use crate::list::Gpu;

macro_rules! r {
    ($f:ident) => {
        std::mem::offset_of!(borg_gpu_t, $f) as u32
    };
}

pub const REGS: u32 = 1;
pub const CALL: u32 = 2;
pub const RUN_PASS: u32 = 5;
pub const RUN_COMPUTE: u32 = 6;
pub const COPY_LIST: u32 = 7;
pub const MEM_TO_REGS: u32 = 8;
pub const WRITE_MEM: u32 = 9;
pub const WAIT_MEM: u32 = 10;
pub const FENCE: u32 = 12;

/// WRITE_MEM sources and its ADD flag.
pub const SRC_TIMESTAMP: u32 = 1;
pub const SRC_REG: u32 = 2;
pub const ADD: u32 = 4;

/// The GPU's clock on the board: the timestamp's period.
pub const CLOCK_HZ: u32 = 25_000_000;

/// Command words, appended in order.
#[derive(Default)]
pub struct Words(pub Vec<u32>);

impl Words {
    fn cmd(&mut self, op: u32, flags: u32, payload: &[u32]) {
        self.0.push(op | flags << 8 | (payload.len() as u32) << 16);
        self.0.extend_from_slice(payload);
    }

    /// Register writes, as (offset, value) pairs.
    pub fn regs(&mut self, pairs: &[[u32; 2]]) {
        for c in pairs.chunks(0x7FFF) {
            self.0.push(REGS | (2 * c.len() as u32 + 1) << 16);
            self.0.push(c.len() as u32);
            self.0.extend(c.iter().flatten());
        }
    }

    pub fn call(&mut self, addr: u32, words: u32) {
        self.cmd(CALL, 0, &[addr, words]);
    }

    /// A pass of `list` over tiles `[x0, x1) x [y0, y1)` in windows of `tw` x `th` tiles.
    pub fn run_pass(&mut self, list: u32, tw: u32, th: u32, t: [u32; 4]) {
        self.cmd(
            RUN_PASS,
            0,
            &[list, tw | th << 16, t[0] | t[1] << 16, t[2] | t[3] << 16],
        );
    }

    /// A dispatch from the COMPUTE_* registers; with `groups` its counts from memory.
    pub fn run_compute(&mut self, groups: Option<u32>) {
        match groups {
            Some(a) => self.cmd(RUN_COMPUTE, 1, &[a]),
            None => self.cmd(RUN_COMPUTE, 0, &[]),
        }
    }

    /// The copy list at `addr` on the copy engine.
    pub fn copy_list(&mut self, addr: u32) {
        self.cmd(COPY_LIST, 0, &[addr]);
    }

    pub fn mem_to_regs(&mut self, addr: u32, reg: u32, n: u32) {
        self.cmd(MEM_TO_REGS, 0, &[addr, reg, n]);
    }

    pub fn write(&mut self, addr: u32, v: u32) {
        self.cmd(WRITE_MEM, 0, &[addr, v]);
    }

    /// Register `reg` to memory, added to the word there with `add`.
    pub fn write_reg(&mut self, addr: u32, reg: u32, add: bool) {
        self.cmd(WRITE_MEM, SRC_REG | if add { ADD } else { 0 }, &[addr, reg]);
    }

    /// The 64-bit timestamp, low word first.
    pub fn timestamp(&mut self, addr: u32) {
        self.cmd(WRITE_MEM, SRC_TIMESTAMP, &[addr, 0]);
    }

    /// Waits until the word at `addr` equals `v`.
    pub fn wait_eq(&mut self, addr: u32, v: u32) {
        self.cmd(WAIT_MEM, 0, &[addr, v, u32::MAX]);
    }

    pub fn fence(&mut self, seq: u32) {
        self.cmd(FENCE, 0, &[seq]);
    }
}

const RING_WORDS: u32 = 16384;
const BYTES: usize = RING_WORDS as usize * 4 + 4096;

/// The ring of the queue: commands since the last kick are pending; a finish fences, kicks and
/// waits for them. Its fence word follows it.
pub struct Ring {
    fd: i32,
    gem: u32,
    gpu: u32,
    map: *mut u32,
    tail: u32,
    pending: u32,
    seq: u32,
    pub on: bool, // the bitstream has a CP
}

// The mapping belongs to the ring; it is used under its owner's lock.
unsafe impl Send for Ring {}

impl Ring {
    /// The DRM device it was made on, or -1.
    pub fn fd(&self) -> i32 {
        self.fd
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        if !self.map.is_null() {
            crate::memory::unback(self.fd, self.map.cast(), BYTES, self.gem, self.gpu);
        }
    }
}

impl Ring {
    /// A ring in device memory, started on `g`; off without device memory or a CP.
    pub fn new(fd: i32, g: &mut dyn Gpu) -> Ring {
        // The fence word on a page of its own: the host never writes it.
        let (map, gem, gpu) =
            crate::memory::back(fd, BYTES, false).unwrap_or((std::ptr::null_mut(), 0, 0));
        let mut r = Ring {
            fd,
            gem,
            gpu,
            map: map.cast(),
            tail: 0,
            pending: 0,
            seq: 0,
            on: false,
        };
        if gpu == 0 {
            return r;
        }
        if gem != 0 {
            // The DRM device sets the ring up itself, and fails without a CP.
            let mut c = drm_borg_cp_ring {
                handle: gem,
                size: 4 * RING_WORDS,
                fence: 4 * RING_WORDS,
                pad: 0,
            };
            r.on = crate::drm::ioctl(fd, crate::drm::CP_RING, &mut c);
            return r;
        }
        // Older bitstreams have no CP: the fence register reads back as zero.
        g.reg(r!(cp_fence_addr), r.fence());
        r.on = g.read(r!(cp_fence_addr)) == r.fence();
        if r.on {
            g.reg(r!(cp_end), gpu + 4 * RING_WORDS);
            g.reg(r!(cp_base), gpu);
            g.reg(r!(irq_status), 3);
        }
        r
    }

    fn fence(&self) -> u32 {
        self.gpu + 4 * RING_WORDS
    }

    /// Room for `n` more words before a finish, keeping the fence's and the one free word.
    pub fn fits(&self, n: usize) -> bool {
        self.pending as usize + n + 3 < RING_WORDS as usize
    }

    pub fn idle(&self) -> bool {
        self.pending == 0
    }

    /// Appends commands; false when they do not fit.
    pub fn push(&mut self, w: &[u32]) -> bool {
        if !self.fits(w.len()) {
            return false;
        }
        self.put(w);
        true
    }

    fn put(&mut self, w: &[u32]) {
        let mut rest = w;
        while !rest.is_empty() {
            let n = rest.len().min((RING_WORDS - self.tail) as usize);
            let at = unsafe { self.map.add(self.tail as usize) };
            unsafe { std::ptr::copy_nonoverlapping(rest.as_ptr(), at, n) };
            // Kick sends them: the board's copy has them already.
            crate::heap::get().inspect(|h| h.sent(self.gpu + 4 * self.tail, n * 4));
            self.tail = (self.tail + n as u32) % RING_WORDS;
            rest = &rest[n..];
        }
        self.pending += w.len() as u32;
    }

    /// Fences the pending commands and starts them; false when there are none.
    pub fn kick(&mut self, g: &mut dyn Gpu) -> bool {
        if self.pending == 0 {
            return false;
        }
        self.seq = self.seq.wrapping_add(1).max(1);
        let mut w = Words::default();
        w.fence(self.seq);
        // `fits` kept the room for it.
        self.put(&w.0);
        if self.gem != 0 {
            // A buffer object: the words are in the GPU's memory already.
            self.pending = 0;
            g.submit(4 * self.tail);
            return true;
        }
        // The words go to the GPU as they are: over a link no page of the ring goes up again.
        let start = (self.tail + RING_WORDS - self.pending) % RING_WORDS;
        let mut i = start;
        while i != self.tail {
            let n = if i < self.tail {
                self.tail - i
            } else {
                RING_WORDS - i
            };
            (i..i + n).for_each(|k| g.mem(self.gpu + 4 * k, unsafe { *self.map.add(k as usize) }));
            i = (i + n) % RING_WORDS;
        }
        self.pending = 0;
        g.reg(r!(cp_tail), self.gpu + 4 * self.tail);
        true
    }

    /// One bounded wait for the kicked commands: whether they finished, and false in it when the
    /// CP stopped on an error.
    pub fn poll(&mut self, g: &mut dyn Gpu) -> Option<bool> {
        if self.gem != 0 {
            // The DRM device sleeps until the fence's interrupt.
            let st = match g.cp_wait(self.seq)? {
                Ok(()) => return Some(true),
                Err(st) => st,
            };
            crate::host::lose(&format!("the command processor stopped: {st:#x}"));
            let mut c = drm_borg_cp_ring {
                handle: self.gem,
                size: 4 * RING_WORDS,
                fence: 4 * RING_WORDS,
                pad: 0,
            };
            crate::drm::ioctl(self.fd, crate::drm::CP_RING, &mut c);
            self.tail = 0;
            return Some(false);
        }
        if g.fence(self.fence(), self.seq) {
            g.reg(r!(irq_status), 1);
            return Some(true);
        }
        let st = g.read(r!(irq_status));
        if st & 2 == 0 {
            return None;
        }
        crate::host::lose(&format!("the command processor stopped: {st:#x}"));
        self.abandon(g);
        Some(false)
    }

    /// Drops the kicked commands: the CP restarts on an empty ring.
    pub fn abandon(&mut self, g: &mut dyn Gpu) {
        g.reg(r!(cp_base), self.gpu);
        self.tail = 0;
    }

    /// For a stall's log: the CP's and the units' registers and counters, the ring around
    /// CP_HEAD and the stream its command calls, as the board holds them, and their words the
    /// board holds differently from the host.
    pub fn snapshot(&self, d: &mut crate::dev::Dev) -> String {
        let names = [
            "status",
            "irq_status",
            "cp_head",
            "cp_tail",
            "cp_base",
            "cp_end",
            "cp_fence_addr",
            "seq_trigger",
            "compute_ctrl",
            "copy_list",
            "render_list",
            "fb_origin",
            "seq_tiles_per_row",
            "seq_tile_rows",
            "occ_ctrl",
            "perf_total",
            "perf_frag",
            "perf_flush",
            "perf_stall",
            "perf_dma",
            "timestamp_lo",
            "frag_pc",
        ];
        let offs = [
            r!(status),
            r!(irq_status),
            r!(cp_head),
            r!(cp_tail),
            r!(cp_base),
            r!(cp_end),
            r!(cp_fence_addr),
            r!(seq_trigger),
            r!(compute_ctrl),
            r!(copy_list),
            r!(render_list),
            r!(fb_origin),
            r!(seq_tiles_per_row),
            r!(seq_tile_rows),
            r!(occ_ctrl),
            r!(perf_total),
            r!(perf_frag),
            r!(perf_flush),
            r!(perf_stall),
            r!(perf_dma),
            r!(timestamp_lo),
            r!(frag_pc),
        ];
        let v = d.reads(&offs.map(|o| (None, o)));
        let mut s = format!(
            "seq {} pending {} tail {:#x};",
            self.seq,
            self.pending,
            self.gpu + 4 * self.tail
        );
        names
            .iter()
            .zip(&v)
            .for_each(|(n, v)| s += &format!(" {n} {v:#x}"));
        let issue: Vec<_> = (0..25)
            .map(|i| (Some([r!(perf_issue), i]), r!(perf_issue)))
            .collect();
        s += &format!("; perf_issue {:x?}", d.reads(&issue));
        let mut fence = [0u8; 4];
        d.mem_read(self.fence(), &mut fence);
        s += &format!("; fence word {}", u32::from_le_bytes(fence));
        // The ring from 16 words before CP_HEAD to 16 after it.
        let head = (v[2].wrapping_sub(self.gpu) / 4).min(RING_WORDS - 1);
        let ring: Vec<u32> = (0..32)
            .map(|i| (head + RING_WORDS - 16 + i) % RING_WORDS)
            .collect();
        let mut board = vec![[0u8; 4]; 32];
        let mut reads: Vec<_> = ring
            .iter()
            .zip(board.iter_mut())
            .map(|(&k, b)| (self.gpu + 4 * k, &mut b[..]))
            .collect();
        d.mem_reads(&mut reads);
        let board: Vec<u32> = board.iter().map(|b| u32::from_le_bytes(*b)).collect();
        let host: Vec<u32> = ring
            .iter()
            .map(|&k| unsafe { *self.map.add(k as usize) })
            .collect();
        s += &format!("; ring at head-16 {board:x?}");
        let diff: Vec<_> = (0..32)
            .filter(|&i| board[i] != host[i])
            .map(|i| (i, host[i]))
            .collect();
        s += &format!("; host differs {diff:x?}");
        // A CALL at CP_HEAD: its stream's commands, and its words the board holds otherwise.
        let (h, a, n) = (board[16], board[17], board[18].min(1 << 14));
        let host = crate::heap::get()
            .and_then(|hp| hp.host(a))
            .filter(|_| h & 0xFF == CALL);
        if let Some(p) = host {
            let mut b = vec![0u8; 4 * n as usize];
            d.mem_read(a, &mut b);
            let w: Vec<u32> = b
                .chunks(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let mut cmds = Vec::new();
            let mut i = 0;
            while i < w.len() && cmds.len() < 96 {
                cmds.push((i, w[i] & 0xFF, w[i] >> 16));
                i += 1 + (w[i] >> 16) as usize;
            }
            let bad: Vec<_> = (0..w.len())
                .filter(|&i| unsafe { p.cast::<u32>().add(i).read_unaligned() } != w[i])
                .take(16)
                .collect();
            s += &format!(
                "; stream {a:#x} {n} words: (at, op, len) {cmds:?}; host differs at \
                {bad:?}"
            );
        }
        s
    }

    /// Kicks the pending commands and waits for them: false when the CP stopped on an error.
    pub fn finish(&mut self, g: &mut dyn Gpu) -> bool {
        if !self.kick(g) {
            return true;
        }
        loop {
            if let Some(ok) = self.poll(g) {
                return ok;
            }
        }
    }
}
