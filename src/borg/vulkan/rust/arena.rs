// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! Device memory the driver writes for the GPU to read: a command buffer's lists and their data
//! (`Arena`, written while recording and kept until a reset), and the pipelines' code (`Pool`).

use crate::memory::{back, unback};

/// One allocation of device memory: its mapping and GPU address.
struct Block {
    fd: i32,
    map: *mut u8,
    gpu: u32,
    size: u32,
    gem: u32,
}

impl Block {
    fn new(fd: i32, size: u32) -> Option<Self> {
        #[cfg(test)]
        if crate::heap::get().is_none() {
            use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
            static NEXT: AtomicU32 = AtomicU32::new(0x1000_0000);
            let map = unsafe { crate::ffi::malloc(size as _) }.cast::<u8>();
            return Some(Block { fd, map, gpu: NEXT.fetch_add(size, Relaxed), size, gem: 0 });
        }
        let (map, gem, gpu) = back(fd, size as usize, false).ok()?;
        if gpu == 0 {
            unback(fd, map, size as usize, gem, gpu);
            return None;
        }
        Some(Block { fd, map: map.cast(), gpu, size, gem })
    }

    fn host(&self, gpu: u32) -> Option<*mut u8> {
        let off = gpu.checked_sub(self.gpu).filter(|&o| o < self.size)?;
        Some(self.map.wrapping_add(off as usize))
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        unback(self.fd, self.map.cast(), self.size as usize, self.gem, self.gpu);
    }
}

/// The host writes `n` bytes at `p` in device memory: on the board they go up with the next job.
fn wrote(p: *mut u8, n: usize) {
    if let Some(h) = crate::heap::get() {
        h.wrote(p, n);
    }
}

const FIRST: u32 = 32 << 10;
const MOST: u32 = 1 << 20;

/// Memory handed out in order and given back all at once; a reset keeps the blocks, so a command
/// buffer recorded again writes the same addresses.
pub struct Arena {
    fd: i32,
    blocks: Vec<Block>,
    cur: usize,
    top: u32,
}

// The blocks belong to the arena; it is used by one thread at a time.
unsafe impl Send for Arena {}

impl Arena {
    /// `fd`: the DRM device to allocate from without the device heap, or -1.
    pub fn new(fd: i32) -> Self {
        Arena { fd, blocks: Vec::new(), cur: 0, top: 0 }
    }

    pub fn reset(&mut self) {
        (self.cur, self.top) = (0, 0);
    }

    /// `bytes` at an `align`ed GPU address; None when device memory is out.
    pub fn alloc(&mut self, bytes: u32, align: u32) -> Option<u32> {
        while let Some(b) = self.blocks.get(self.cur) {
            let at = self.top.next_multiple_of(align);
            if at as u64 + bytes as u64 <= b.size as u64 {
                self.top = at + bytes;
                wrote(b.map.wrapping_add(at as usize), bytes as usize);
                return Some(b.gpu + at);
            }
            (self.cur, self.top) = (self.cur + 1, 0);
        }
        let grow = FIRST.checked_shl(self.blocks.len() as u32).unwrap_or(MOST).min(MOST);
        let size = grow.max(bytes.checked_add(align)?).next_multiple_of(4096);
        self.blocks.push(Block::new(self.fd, size)?);
        self.alloc(bytes, align)
    }

    /// The mapping of GPU address `gpu`, if the arena holds it.
    pub fn host(&self, gpu: u32) -> Option<*mut u8> {
        let cur = self.blocks.get(self.cur).and_then(|b| b.host(gpu));
        cur.or_else(|| self.blocks.iter().find_map(|b| b.host(gpu)))
    }

    /// `data` at `gpu`, which the arena holds.
    pub fn write(&self, gpu: u32, data: &[u8]) {
        if let Some(p) = self.host(gpu) {
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len()) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reset_arena_hands_out_the_same_addresses() {
        let mut a = Arena::new(-1);
        let sizes = [8, 100, 64 << 10, 4];
        let first: Vec<u32> = sizes.iter().map(|&n| a.alloc(n, 64).unwrap()).collect();
        assert_eq!(first[0] % 64, 0);
        assert_eq!(first[1], first[0] + 64);
        unsafe { a.host(first[3]).unwrap().cast::<u32>().write_unaligned(7) };
        a.reset();
        let again: Vec<u32> = sizes.iter().map(|&n| a.alloc(n, 64).unwrap()).collect();
        assert_eq!(first, again);
        assert_eq!(unsafe { a.host(again[3]).unwrap().cast::<u32>().read_unaligned() }, 7);
    }
}
