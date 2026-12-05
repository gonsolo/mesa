// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! The Borg device (`BORGVK_HW`, `dev`): whether passes render on it, and compute jobs.

use crate::ffi::*;
use crate::list::Gpu;

pub(crate) fn env_set(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty())
}

/// Whether passes render on the device.
pub fn enabled() -> bool {
    env_set("BORGVK_HW")
}

/// Whether the simulator or the device can render a pass of this size.
pub fn serves_extent(w: u32, h: u32, has_depth_stencil: bool) -> bool {
    if !env_set("BORGVK_SIM_DIRECT") && !enabled() {
        return false;
    }
    // Depth and stencil take memory by area: a wide, low pass fits.
    (1..=4096).contains(&w) && (1..=4096).contains(&h) && (!has_depth_stencil || w * h <= 1 << 20)
}

/// A compute job as borgvk builds it (dispatch.rs): 12 header words, register presets and
/// buffers.
struct Job<'a> {
    b: &'a [u8],
    p: usize,
}

impl Job<'_> {
    fn word(&self, at: usize) -> u32 {
        u32::from_ne_bytes(self.b[at..at + 4].try_into().unwrap())
    }

    fn take(&mut self) -> u32 {
        self.p += 4;
        self.word(self.p - 4)
    }
}

/// A compute job on the device: the buffers' bytes after it, in job order.
pub fn compute(job: &[u8], indirect: Option<&Indirect>) -> Option<Vec<u8>> {
    crate::sim::on_device(|d, ring| {
        use crate::stats::{Kind, Span};
        let heap = crate::heap::get();
        crate::stats::JOBS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let s = Span::new(Kind::Up);
        heap.inspect(|h| h.to_board(d));
        drop(s);
        let s = Span::new(Kind::Run);
        let out = run_job(d, ring, job, indirect);
        drop(s);
        let _s = Span::new(Kind::Fetch);
        heap.inspect(|h| h.from_board(d));
        out
    })
    .flatten()
}

/// An indirect dispatch's group counts in device memory, and the presets that take them: each a
/// register and the count's index.
pub struct Indirect {
    pub addr: u32,
    pub regs: Vec<(u32, u32)>,
}

/// The job as memory accesses and commands: the buffers in, the program's address, presets and
/// one dispatch through the command processor's ring (else by register writes), the buffers out.
pub fn run_job(d: &mut crate::dev::Dev, ring: Option<&mut crate::cp::Ring>, job: &[u8],
    indirect: Option<&Indirect>) -> Option<Vec<u8>> {
    if job.len() < 48 {
        return None;
    }
    const GPR: u32 = 0;
    const CONTROL: u32 = 424;
    const C_CTRL: u32 = 752;
    const C_PC: u32 = 756;
    const C_XY: u32 = 760;
    const C_Z: u32 = 764;
    const C_LOCAL: u32 = 768;
    const CODE_BASE: u32 = 0x318;
    let mut j = Job { b: job, p: 0 };
    let h: [u32; 12] = std::array::from_fn(|_| j.take());
    let [code, gx, gy, gz, lx, ly, lz, nregs, nbufs, bx, by, bz] = h;
    // The program runs from device memory, where its pipeline put it.
    let mut regs = vec![[CONTROL, 2], [CODE_BASE, code]];
    for _ in 0..nregs {
        let (r, v) = (j.take(), j.take());
        regs.push([GPR + 4 * r, v]);
    }
    if bx | by | bz != 0 {
        regs.extend([[GPR + 4 * 12, bx], [GPR + 4 * 13, by], [GPR + 4 * 14, bz]]);
    }
    if nbufs > BORGVK_CS_MAX_BUFS {
        return None;
    }
    let mut bufs = Vec::new();
    for _ in 0..nbufs {
        let (addr, size) = (j.take(), j.take());
        let padded = (size + 3) & !3;
        d.mem_write(addr, &job[j.p..j.p + padded as usize]);
        j.p += padded as usize;
        bufs.push((addr, size));
    }
    regs.push([C_PC, 0]);
    regs.extend([[C_XY, gx | gy << 16], [C_Z, gz]]);
    regs.push([C_LOCAL, lx | ly << 8 | lx.wrapping_mul(ly).wrapping_mul(lz) << 16]);
    let st = match ring {
        Some(r) => {
            let mut w = crate::cp::Words::default();
            w.regs(&regs);
            for &(r, k) in indirect.iter().flat_map(|i| &i.regs) {
                w.mem_to_regs(indirect.unwrap().addr + 4 * k, GPR + 4 * r, 1);
            }
            w.run_compute(indirect.map(|i| i.addr));
            if !r.push(&w.0) || !r.finish(d) {
                return None;
            }
            d.read(C_CTRL)
        }
        None if indirect.is_none() => {
            regs.iter().for_each(|&[o, v]| d.reg(o, v));
            d.reg(C_CTRL, 1);
            d.wait(C_CTRL, 1, 1)
        }
        None => return None,
    };
    // An indirect dispatch of zero groups never starts.
    if st & 1 == 0 && indirect.is_none() || st & 8 != 0 || !d.ok {
        return None;
    }
    let mut out = Vec::new();
    for (addr, size) in bufs {
        let mut tmp = vec![0u8; ((size + 3) & !3) as usize];
        d.mem_read(addr, &mut tmp);
        out.extend_from_slice(&tmp[..size as usize]);
    }
    d.ok.then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serves_needs_a_backend() {
        std::env::remove_var("BORGVK_SIM_DIRECT");
        std::env::remove_var("BORGVK_HW");
        assert!(!serves_extent(64, 64, false));
    }
}
