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
            return Some(Block {
                fd,
                map,
                gpu: NEXT.fetch_add(size, Relaxed),
                size,
                gem: 0,
            });
        }
        let (map, gem, gpu) = back(fd, size as usize, false).ok()?;
        if gpu == 0 {
            unback(fd, map, size as usize, gem, gpu);
            return None;
        }
        Some(Block {
            fd,
            map: map.cast(),
            gpu,
            size,
            gem,
        })
    }

    fn host(&self, gpu: u32) -> Option<*mut u8> {
        let off = gpu.checked_sub(self.gpu).filter(|&o| o < self.size)?;
        Some(self.map.wrapping_add(off as usize))
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        unback(
            self.fd,
            self.map.cast(),
            self.size as usize,
            self.gem,
            self.gpu,
        );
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
    /// The last two remembered pieces of data with their addresses, newest at the end.
    last: Vec<(Vec<u8>, u32)>,
}

// The blocks belong to the arena; it is used by one thread at a time.
unsafe impl Send for Arena {}

impl Arena {
    /// `fd`: the DRM device to allocate from without the device heap, or -1.
    pub fn new(fd: i32) -> Self {
        Arena {
            fd,
            blocks: Vec::new(),
            cur: 0,
            top: 0,
            last: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        (self.cur, self.top) = (0, 0);
        self.last.clear()
    }

    /// Whether anything was handed out since the last reset.
    pub fn used(&self) -> bool {
        self.cur > 0 || self.top > 0
    }

    /// Past its first four blocks (480 KiB).
    pub fn large(&self) -> bool {
        self.cur >= 4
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
        let grow = FIRST
            .checked_shl(self.blocks.len() as u32)
            .unwrap_or(MOST)
            .min(MOST);
        let size = grow.max(bytes.checked_add(align)?).next_multiple_of(4096);
        self.blocks.push(Block::new(self.fd, size)?);
        self.alloc(bytes, align)
    }

    /// The mapping of GPU address `gpu`, if the arena holds it.
    pub fn host(&self, gpu: u32) -> Option<*mut u8> {
        let cur = self.blocks.get(self.cur).and_then(|b| b.host(gpu));
        cur.or_else(|| self.blocks.iter().find_map(|b| b.host(gpu)))
    }

    /// The address when `data` equals one of the two last entries.
    pub fn same(&self, data: &[u8]) -> Option<u32> {
        self.last
            .iter()
            .rev()
            .find(|(d, _)| d[..] == *data)
            .map(|&(_, at)| at)
    }

    pub fn remember(&mut self, data: &[u8], at: u32) {
        if self.last.len() == 2 {
            self.last.remove(0);
        }
        self.last.push((data.to_vec(), at))
    }

    /// `data` at `gpu`, which the arena holds.
    pub fn write(&self, gpu: u32, data: &[u8]) {
        if let Some(p) = self.host(gpu) {
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len()) };
        }
    }
}

/// What a fragment shader's code base reaches: FRAG_PC is 14 bits of words.
pub const CODE_BLOCK: u32 = 64 << 10;

/// Memory handed out and given back piece by piece, in blocks of CODE_BLOCK: the pipelines' code,
/// so the fragment shaders of a block share one code base.
pub struct Pool {
    blocks: Vec<(Block, Vec<(u32, u32)>)>, // each block's free (offset, length), sorted
}

unsafe impl Send for Pool {}

impl Pool {
    pub const fn new() -> Self {
        Pool { blocks: Vec::new() }
    }

    /// `bytes`, 16-byte aligned: the GPU address, its mapping and its block's address.
    pub fn alloc(&mut self, fd: i32, bytes: u32) -> Option<(u32, *mut u8, u32)> {
        let n = bytes.max(1).next_multiple_of(16);
        let fits = self
            .blocks
            .iter()
            .position(|(_, f)| f.iter().any(|&(_, len)| len >= n));
        let i = match fits {
            Some(i) => i,
            None => {
                let b = Block::new(fd, n.max(CODE_BLOCK).next_multiple_of(4096))?;
                let size = b.size;
                self.blocks.push((b, vec![(0, size)]));
                self.blocks.len() - 1
            }
        };
        let (b, free) = &mut self.blocks[i];
        let k = free.iter().position(|&(_, len)| len >= n).unwrap();
        let off = free[k].0;
        if free[k].1 == n {
            free.remove(k);
        } else {
            free[k] = (off + n, free[k].1 - n);
        }
        let p = b.map.wrapping_add(off as usize);
        wrote(p, n as usize);
        Some((b.gpu + off, p, b.gpu))
    }

    pub fn free(&mut self, gpu: u32, bytes: u32) {
        let n = bytes.max(1).next_multiple_of(16);
        let Some((b, free)) = self.blocks.iter_mut().find(|(b, _)| b.host(gpu).is_some()) else {
            return;
        };
        let off = gpu - b.gpu;
        let i = free.partition_point(|&(o, _)| o < off);
        free.insert(i, (off, n));
        if i + 1 < free.len() && free[i].0 + free[i].1 == free[i + 1].0 {
            free[i].1 += free[i + 1].1;
            free.remove(i + 1);
        }
        if i > 0 && free[i - 1].0 + free[i - 1].1 == free[i].0 {
            free[i - 1].1 += free[i].1;
            free.remove(i);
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
        assert_eq!(
            unsafe { a.host(again[3]).unwrap().cast::<u32>().read_unaligned() },
            7
        );
    }

    #[test]
    fn pool_pieces_are_reused_and_coalesce() {
        let mut p = Pool::new();
        let (a, _, base) = p.alloc(-1, 100).unwrap();
        let (b, _, _) = p.alloc(-1, 16).unwrap();
        assert_eq!((a, b), (base, base + 112));
        p.free(a, 100);
        assert_eq!(p.alloc(-1, 50).unwrap().0, base);
        p.free(base, 50);
        p.free(b, 16);
        assert_eq!(p.blocks[0].1, vec![(0, CODE_BLOCK)]);
        let (c, _, cb) = p.alloc(-1, CODE_BLOCK + 4).unwrap();
        assert_ne!(cb, base);
        assert_eq!(c, cb);
    }
}
