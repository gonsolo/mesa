// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! The device heap at BORG_DEVICE_BASE on the GPU: one memfd the driver and every simulator
//! process map, or, over the board's USB link (BORG_HW_RAW), the host's side of the board's DDR,
//! synced at each job: what Borg writes comes back only for memory the host has read, mapped or
//! touched (`touch`). Device memory is carved from it in pages, first fit.

use crate::ffi::*;
use crate::util::{ftruncate, mmap};
use std::sync::{Mutex, OnceLock};

const PAGE: usize = 4096;
const BYTES: usize = BORG_DEVICE_BYTES as usize;

pub struct Heap {
    fd: i32,
    base: *mut u8,
    free: Mutex<Vec<(usize, usize)>>, // (offset, length), sorted, never adjacent
    board: Option<Mutex<Board>>,
    /// The kernel's record of the pages written since the last upload, where it keeps one.
    writes: Option<writes::Writes>,
}

/// Writes to the heap as the kernel tracks them: userfaultfd write protection resolved by the
/// kernel itself (UFFD_FEATURE_WP_ASYNC), read and protected again by PAGEMAP_SCAN, so an upload
/// compares only written pages instead of every page the host can reach.
#[cfg(target_arch = "x86_64")]
mod writes {
    use std::os::raw::{c_char, c_int, c_long, c_ulong};

    unsafe extern "C" {
        fn syscall(n: c_long, ...) -> c_long;
        fn ioctl(fd: c_int, req: c_ulong, ...) -> c_int;
        fn open(path: *const c_char, flags: c_int, ...) -> c_int;
    }

    #[repr(C)]
    struct Api {
        api: u64,
        features: u64,
        ioctls: u64,
    }
    #[repr(C)]
    struct Register {
        start: u64,
        len: u64,
        mode: u64,
        ioctls: u64,
    }
    #[repr(C)]
    struct Scan {
        size: u64,
        flags: u64,
        start: u64,
        end: u64,
        walk_end: u64,
        vec: u64,
        vec_len: u64,
        max_pages: u64,
        inverted: u64,
        mask: u64,
        anyof: u64,
        ret: u64,
    }
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Region {
        start: u64,
        end: u64,
        categories: u64,
    }

    const SYS_USERFAULTFD: c_long = 323;
    const UFFD_FLAGS: c_long = 0x80000 | 0x800 | 1; // O_CLOEXEC | O_NONBLOCK | UFFD_USER_MODE_ONLY
    const UFFDIO_API: c_ulong = 0xc018aa3f;
    const UFFDIO_REGISTER: c_ulong = 0xc020aa00;
    // WP_ASYNC | WP_HUGETLBFS_SHMEM | WP_UNPOPULATED
    const FEATURES: u64 = 0x8000 | 0x1000 | 0x2000;
    const PAGEMAP_SCAN: c_ulong = 0xc0606610;
    const WP_MATCHING_CHECK_WPASYNC: u64 = 1 | 2;
    const PAGE_IS_WRITTEN: u64 = 2;

    pub struct Writes {
        _uffd: c_int,
        pagemap: c_int,
        start: u64,
        end: u64,
    }

    impl Writes {
        pub fn track(base: *mut u8, len: usize) -> Option<Self> {
            let uffd = unsafe { syscall(SYS_USERFAULTFD, UFFD_FLAGS) } as c_int;
            let pagemap = unsafe { open(c"/proc/self/pagemap".as_ptr(), 0x80000) };
            let mut api = Api {
                api: 0xaa,
                features: FEATURES,
                ioctls: 0,
            };
            let mut reg = Register {
                start: base as u64,
                len: len as u64,
                mode: 2,
                ioctls: 0,
            };
            if uffd < 0
                || pagemap < 0
                || unsafe { ioctl(uffd, UFFDIO_API, &mut api) } != 0
                || unsafe { ioctl(uffd, UFFDIO_REGISTER, &mut reg) } != 0
            {
                return None;
            }
            let w = Writes {
                _uffd: uffd,
                pagemap,
                start: base as u64,
                end: base as u64 + len as u64,
            };
            w.scan(|_, _| ())?;
            Some(w)
        }

        /// Each run of pages written since the last scan, as offsets from the base; they are
        /// write-protected again. None when the kernel refuses.
        pub fn scan(&self, mut f: impl FnMut(usize, usize)) -> Option<()> {
            let mut vec = [Region::default(); 256];
            let mut at = self.start;
            while at < self.end {
                let mut a = Scan {
                    size: size_of::<Scan>() as u64,
                    flags: WP_MATCHING_CHECK_WPASYNC,
                    start: at,
                    end: self.end,
                    walk_end: 0,
                    vec: vec.as_mut_ptr() as u64,
                    vec_len: vec.len() as u64,
                    max_pages: 0,
                    inverted: 0,
                    mask: PAGE_IS_WRITTEN,
                    anyof: 0,
                    ret: PAGE_IS_WRITTEN,
                };
                let n = unsafe { ioctl(self.pagemap, PAGEMAP_SCAN, &mut a) };
                if n < 0 {
                    return None;
                }
                vec[..n as usize]
                    .iter()
                    .for_each(|r| f((r.start - self.start) as usize, (r.end - r.start) as usize));
                at = a.walk_end.max(at + 1);
            }
            Some(())
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod writes {
    pub struct Writes;

    impl Writes {
        pub fn track(_: *mut u8, _: usize) -> Option<Self> {
            None
        }

        pub fn scan(&self, _: impl FnMut(usize, usize)) -> Option<()> {
            None
        }
    }
}

/// What the board holds of the heap: a copy of every page it got, which pages those are, the
/// pages the host reads (mirrored after each job) and the ones Borg wrote that are not yet back.
struct Board {
    copy: *mut u8,
    sent: Vec<u64>,
    mirror: Vec<u64>,
    stale: Vec<u64>,
    /// Pages the driver wrote with raw copies since the last upload.
    wrote: Vec<u64>,
}

/// The word a page repeats, if it is one word over and over (a clear, fresh memory).
fn uniform(page: &[u8]) -> Option<u32> {
    let w: &[u32] = unsafe { std::slice::from_raw_parts(page.as_ptr().cast(), page.len() / 4) };
    w.iter().all(|&x| x == w[0]).then_some(w[0])
}

/// `run` to the board at `gpu`: stretches of pages that repeat one word as a fill, the rest as
/// data.
fn upload(d: &mut crate::dev::Dev, gpu: u32, run: &[u8]) {
    let mut at = 0;
    while at < run.len() {
        let v = uniform(&run[at..at + PAGE]);
        let mut end = at + PAGE;
        while end < run.len() && uniform(&run[end..end + PAGE]) == v {
            end += PAGE;
        }
        match v {
            Some(v) => d.mem_fill(gpu + at as u32, (end - at) as u32, v),
            None => d.mem_write(gpu + at as u32, &run[at..end]),
        }
        at = end;
    }
}

/// The board's bytes `got` into the host's, but for those the host changed since the board had
/// them (`copy`): Borg and the host write different bytes between two waits.
fn merge(host: &mut [u8], copy: &mut [u8], got: &[u8]) {
    for ((h, c), g) in host.iter_mut().zip(copy.iter_mut()).zip(got) {
        if *h == *c {
            *h = *g;
        }
        *c = *g;
    }
}

fn bit(v: &[u64], p: usize) -> bool {
    v[p / PAGE / 64] >> (p / PAGE % 64) & 1 != 0
}

fn set(v: &mut [u64], p: usize, on: bool) {
    let (w, b) = (p / PAGE / 64, 1u64 << (p / PAGE % 64));
    v[w] = if on { v[w] | b } else { v[w] & !b };
}

// The mapping lives as long as the process; the free list is behind its lock.
unsafe impl Send for Heap {}
unsafe impl Sync for Heap {}

static HEAP: OnceLock<Option<Heap>> = OnceLock::new();

/// The heap, when the driver renders on the direct simulator or over the board's USB link.
pub fn get() -> Option<&'static Heap> {
    HEAP.get_or_init(|| {
        let set = |v| std::env::var_os(v).is_some_and(|v| !v.is_empty());
        let link = !set("BORGVK_SIM_DIRECT") && set("BORG_HW_RAW");
        if !link && !set("BORGVK_SIM_DIRECT") {
            return None;
        }
        let fd = unsafe { memfd_create(c"borg-device".as_ptr(), 0) };
        if fd < 0 || unsafe { ftruncate(fd, BYTES as _) } < 0 {
            return None;
        }
        let prot = (PROT_READ | PROT_WRITE) as i32;
        let m = unsafe { mmap(std::ptr::null_mut(), BYTES, prot, MAP_SHARED as i32, fd, 0) };
        if m as usize == usize::MAX {
            return None;
        }
        let board = if link {
            let flags = (MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE) as i32;
            let c = unsafe { mmap(std::ptr::null_mut(), BYTES, prot, flags, -1, 0) };
            if c as usize == usize::MAX {
                return None;
            }
            let pages = vec![0; BYTES / PAGE / 64];
            Some(Mutex::new(Board {
                copy: c.cast(),
                sent: pages.clone(),
                mirror: pages.clone(),
                stale: pages.clone(),
                wrote: pages,
            }))
        } else {
            None
        };
        let writes = board
            .as_ref()
            .and_then(|_| writes::Writes::track(m.cast(), BYTES));
        Some(Heap {
            fd,
            base: m.cast(),
            free: Mutex::new(vec![(0, BYTES)]),
            board,
            writes,
        })
    })
    .as_ref()
}

impl Heap {
    pub fn fd(&self) -> i32 {
        self.fd
    }

    /// The mapping of GPU address `gpu`, inside the heap.
    pub fn host(&self, gpu: u32) -> Option<*mut u8> {
        let off = gpu.checked_sub(BORG_DEVICE_BASE)? as usize;
        (off < BYTES).then(|| self.base.wrapping_add(off))
    }

    /// `size` bytes of zeros, page aligned: the mapping and the GPU address.
    pub fn alloc(&self, size: usize) -> Option<(*mut u8, u32)> {
        let n = size.max(1).next_multiple_of(PAGE);
        let mut f = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let i = f.iter().position(|&(_, len)| len >= n)?;
        let off = f[i].0;
        if f[i].1 == n {
            f.remove(i);
        } else {
            f[i] = (off + n, f[i].1 - n);
        }
        Some((self.base.wrapping_add(off), BORG_DEVICE_BASE + off as u32))
    }

    /// The allocated (offset, length) ranges.
    fn used(&self) -> Vec<(usize, usize)> {
        let f = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let mut at = 0;
        let mut out = Vec::new();
        for &(o, n) in f.iter().chain(std::iter::once(&(BYTES, 0))) {
            if o > at {
                out.push((at, o - at));
            }
            at = o + n;
        }
        out
    }

    /// Before a job on the board: every allocated page the host changed since the board got it.
    pub fn to_board(&self, d: &mut crate::dev::Dev) {
        let Some(b) = &self.board else { return };
        let mut b = b.lock().unwrap_or_else(|e| e.into_inner());
        // Only pages the host can reach change on the host: mapped memory and what the driver
        // touches through a Host, both in the mirror. BORGVK_HEAP_CHECK compares the others too.
        let check = std::env::var_os("BORGVK_HEAP_CHECK").is_some();
        // With the kernel's record, a page changed only if it was written: mapped or not.
        let tracked = self
            .writes
            .as_ref()
            .and_then(|w| {
                w.scan(|o, n| {
                    (o..o + n)
                        .step_by(PAGE)
                        .for_each(|p| set(&mut b.wrote, p, true))
                })
            })
            .is_some();
        let differs = |b: &Board, p: usize| unsafe {
            std::slice::from_raw_parts(self.base.add(p), PAGE)
                != std::slice::from_raw_parts(b.copy.add(p), PAGE)
        };
        let changed = |b: &Board, p: usize| {
            if b.sent[p / PAGE / 64] >> (p / PAGE % 64) & 1 == 0 {
                return true;
            }
            if bit(&b.wrote, p) || !tracked && bit(&b.mirror, p) {
                return differs(b, p);
            }
            let missed = check && differs(b, p);
            if missed {
                eprintln!(
                    "borgvk: heap page {:#x} changed outside the mirror",
                    BORG_DEVICE_BASE as usize + p
                );
            }
            missed
        };
        // A stale page the host changed: Borg's writes come first, the host's stay on top.
        for (off, len) in self.used() {
            if (off..off + len).step_by(PAGE).any(|p| bit(&b.stale, p)) {
                let merge: Vec<bool> = (off..off + len)
                    .step_by(PAGE)
                    .map(|p| bit(&b.stale, p) && changed(&b, p))
                    .collect();
                self.fetch(d, &mut b, off, len, |_, p| merge[(p - off) / PAGE]);
            }
        }
        for (off, len) in self.used() {
            let mut p = off;
            while p < off + len {
                let start = p;
                while p < off + len && changed(&b, p) {
                    p += PAGE;
                }
                if p == start {
                    p += PAGE;
                    continue;
                }
                let run = unsafe { std::slice::from_raw_parts(self.base.add(start), p - start) };
                upload(d, BORG_DEVICE_BASE + start as u32, run);
                unsafe {
                    std::ptr::copy_nonoverlapping(run.as_ptr(), b.copy.add(start), run.len())
                };
                (start..p)
                    .step_by(PAGE)
                    .for_each(|q| b.sent[q / PAGE / 64] |= 1 << (q / PAGE % 64));
            }
        }
        b.wrote.iter_mut().for_each(|w| *w = 0);
    }

    /// After a job on the board: the allocated pages Borg wrote are stale, fetched only when the
    /// host reads them (`host_sync`, `touch`, `access`), as a PCIe BAR is.
    pub fn from_board(&self, d: &mut crate::dev::Dev) {
        let Some(b) = &self.board else { return };
        let mut b = b.lock().unwrap_or_else(|e| e.into_inner());
        let bits = d.dirty();
        let dirty = |p: usize| {
            let page = (BORG_DEVICE_BASE as usize + p) / PAGE % (bits.len() * 8);
            bits[page / 8] >> (page % 8) & 1 != 0
        };
        for (off, len) in self.used() {
            (off..off + len)
                .step_by(PAGE)
                .filter(|&p| dirty(p))
                .for_each(|p| set(&mut b.stale, p, true));
        }
    }

    /// The host may read what Borg wrote (a wait for the GPU returned): the stale pages it maps
    /// come from the board.
    pub fn host_sync(&self) {
        let Some(board) = &self.board else { return };
        let any = {
            let b = board.lock().unwrap_or_else(|e| e.into_inner());
            b.stale.iter().zip(&b.mirror).any(|(s, m)| s & m != 0)
        };
        if !any {
            return;
        }
        let _s = crate::stats::Span::new(crate::stats::Kind::Fetch);
        crate::dev::with(|d| {
            let mut b = board.lock().unwrap_or_else(|e| e.into_inner());
            for (off, len) in self.used() {
                self.fetch(d, &mut b, off, len, |b, p| {
                    bit(&b.stale, p) && bit(&b.mirror, p)
                });
            }
        });
    }

    /// The pages of `off..off + len` that `want`, from the board into the heap and the copy, in
    /// one batch of reads.
    fn fetch(
        &self,
        d: &mut crate::dev::Dev,
        b: &mut Board,
        off: usize,
        len: usize,
        want: impl Fn(&Board, usize) -> bool,
    ) {
        let mut runs = Vec::new();
        let mut p = off;
        while p < off + len {
            let start = p;
            while p < off + len && want(b, p) {
                p += PAGE;
            }
            if p == start {
                p += PAGE;
            } else {
                runs.push((start, p - start));
            }
        }
        let mut got: Vec<Vec<u8>> = runs.iter().map(|&(_, n)| vec![0u8; n]).collect();
        let mut reads: Vec<(u32, &mut [u8])> = runs
            .iter()
            .zip(got.iter_mut())
            .map(|(&(s, _), g)| (BORG_DEVICE_BASE + s as u32, &mut g[..]))
            .collect();
        d.mem_reads(&mut reads);
        for (&(s, n), g) in runs.iter().zip(&got) {
            merge(
                unsafe { std::slice::from_raw_parts_mut(self.base.add(s), n) },
                unsafe { std::slice::from_raw_parts_mut(b.copy.add(s), n) },
                g,
            );
            (s..s + n).step_by(PAGE).for_each(|q| {
                set(&mut b.sent, q, true);
                set(&mut b.stale, q, false);
            });
        }
    }

    /// The host reads `size` bytes at `gpu` from now on: what Borg wrote there comes back, now
    /// and after every job.
    /// The driver wrote `n` bytes at `p` past a Host: upload them with the next pass.
    pub fn wrote(&self, p: *const u8, n: usize) {
        let Some(board) = &self.board else { return };
        let Some(off) = (p as usize)
            .checked_sub(self.base as usize)
            .filter(|&o| o < BYTES)
        else {
            return;
        };
        let mut b = board.lock().unwrap_or_else(|e| e.into_inner());
        let end = (off + n.max(1)).min(BYTES);
        (off / PAGE * PAGE..end)
            .step_by(PAGE)
            .for_each(|q| set(&mut b.wrote, q, true));
    }

    /// The driver wrote `n` bytes at `gpu` to the board itself: unless their pages were never
    /// sent, the board's copy has them, so they go up again only for other changes.
    pub fn sent(&self, gpu: u32, n: usize) {
        let Some(board) = &self.board else { return };
        let Some(off) = gpu
            .checked_sub(BORG_DEVICE_BASE)
            .map(|o| o as usize)
            .filter(|&o| o + n <= BYTES)
        else {
            return;
        };
        let b = board.lock().unwrap_or_else(|e| e.into_inner());
        if (off / PAGE * PAGE..off + n)
            .step_by(PAGE)
            .all(|p| bit(&b.sent, p))
        {
            unsafe { std::ptr::copy_nonoverlapping(self.base.add(off), b.copy.add(off), n) };
        }
    }

    /// The driver reads or writes `size` bytes at `gpu` now: their pages come from the board if
    /// Borg wrote them, and are compared before the next pass. Unlike `touch`, later passes do not
    /// download them.
    pub fn access(&self, gpu: u32, size: usize) {
        let Some(at) = gpu.checked_sub(BORG_DEVICE_BASE).map(|o| o as usize) else {
            return;
        };
        let Some(board) = &self.board else { return };
        let off = at / PAGE * PAGE;
        let n = (at + size.max(1))
            .next_multiple_of(PAGE)
            .min(BYTES)
            .saturating_sub(off);
        let stale = {
            let mut b = board.lock().unwrap_or_else(|e| e.into_inner());
            // The kernel's record has the driver's writes.
            if self.writes.is_none() {
                (off..off + n)
                    .step_by(PAGE)
                    .for_each(|p| set(&mut b.wrote, p, true));
            }
            (off..off + n).step_by(PAGE).any(|p| bit(&b.stale, p))
        };
        if stale {
            let _s = crate::stats::Span::new(crate::stats::Kind::Fetch);
            crate::dev::with(|d| {
                let mut b = board.lock().unwrap_or_else(|e| e.into_inner());
                self.fetch(d, &mut b, off, n, |b, p| bit(&b.stale, p));
            });
        }
    }

    /// The host overwrites the whole pages of `len` bytes at `gpu`: what Borg wrote there is not
    /// fetched first, and they go to the board again.
    pub fn discard(&self, gpu: u32, len: usize) {
        let Some(off) = gpu.checked_sub(BORG_DEVICE_BASE).map(|o| o as usize) else {
            return;
        };
        let Some(board) = &self.board else { return };
        let mut b = board.lock().unwrap_or_else(|e| e.into_inner());
        for p in (off.next_multiple_of(PAGE)..((off + len) / PAGE * PAGE).min(BYTES)).step_by(PAGE)
        {
            set(&mut b.stale, p, false);
            set(&mut b.sent, p, false);
        }
    }

    pub fn touch(&self, gpu: u32, size: usize) {
        let Some(off) = gpu.checked_sub(BORG_DEVICE_BASE).map(|o| o as usize) else {
            return;
        };
        let Some(board) = &self.board else { return };
        let n = size
            .max(1)
            .next_multiple_of(PAGE)
            .min(BYTES.saturating_sub(off));
        {
            let b = board.lock().unwrap_or_else(|e| e.into_inner());
            if (off..off + n).step_by(PAGE).all(|p| bit(&b.mirror, p)) {
                return;
            }
        }
        let _s = crate::stats::Span::new(crate::stats::Kind::Fetch);
        crate::dev::with(|d| {
            let mut b = board.lock().unwrap_or_else(|e| e.into_inner());
            self.fetch(d, &mut b, off, n, |b, p| bit(&b.stale, p));
            (off..off + n)
                .step_by(PAGE)
                .for_each(|p| set(&mut b.mirror, p, true));
        });
    }

    /// Gives back what `alloc` returned; the pages go back to the system, so they read as zeros.
    pub fn free(&self, gpu: u32, size: usize) {
        let (off, n) = (
            (gpu - BORG_DEVICE_BASE) as usize,
            size.max(1).next_multiple_of(PAGE),
        );
        unsafe { madvise(self.base.add(off).cast(), n, MADV_REMOVE as i32) };
        if let Some(b) = &self.board {
            let mut b = b.lock().unwrap_or_else(|e| e.into_inner());
            // MADV_REMOVE zeroes the pages: the next allocation sends them again.
            (off..off + n).step_by(PAGE).for_each(|p| {
                set(&mut b.mirror, p, false);
                set(&mut b.stale, p, false);
                set(&mut b.sent, p, false);
            });
        }
        let mut f = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let i = f.partition_point(|&(o, _)| o < off);
        f.insert(i, (off, n));
        if i + 1 < f.len() && f[i].0 + f[i].1 == f[i + 1].0 {
            f[i].1 += f[i + 1].1;
            f.remove(i + 1);
        }
        if i > 0 && f[i - 1].0 + f[i - 1].1 == f[i].0 {
            f[i - 1].1 += f[i].1;
            f.remove(i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hosts_writes_stay_on_borgs() {
        let (mut host, mut copy) = ([1u8, 9, 3, 4], [1u8, 2, 3, 4]);
        merge(&mut host, &mut copy, &[5, 6, 3, 8]);
        assert_eq!((host, copy), ([5, 9, 3, 8], [5, 6, 3, 8]));
    }

    #[test]
    fn pages_are_reused_and_coalesce() {
        let flags = (MAP_SHARED | MAP_ANONYMOUS | MAP_NORESERVE) as i32;
        let m = unsafe {
            mmap(
                std::ptr::null_mut(),
                BYTES,
                (PROT_READ | PROT_WRITE) as i32,
                flags,
                -1,
                0,
            )
        };
        let h = Heap {
            fd: -1,
            base: m.cast(),
            free: Mutex::new(vec![(0, BYTES)]),
            board: None,
            writes: None,
        };
        let (_, a) = h.alloc(1).unwrap();
        let (_, b) = h.alloc(PAGE + 1).unwrap();
        let (_, c) = h.alloc(PAGE).unwrap();
        assert_eq!(
            (a, b, c),
            (
                BORG_DEVICE_BASE,
                BORG_DEVICE_BASE + 4096,
                BORG_DEVICE_BASE + 3 * 4096
            )
        );
        assert!(h.alloc(BYTES).is_none());
        h.free(a, 1);
        h.free(c, PAGE);
        h.free(b, PAGE + 1);
        assert_eq!(*h.free.lock().unwrap(), vec![(0, BYTES)]);
        assert!(h.used().is_empty());
        let (_, d) = h.alloc(2 * PAGE).unwrap();
        let (_, e) = h.alloc(PAGE).unwrap();
        h.free(d, 2 * PAGE);
        assert_eq!(h.used(), vec![(2 * PAGE, PAGE)]);
        h.free(e, PAGE);
        let (p, _) = h.alloc(BYTES).unwrap();
        assert_eq!(unsafe { *p }, 0);
    }
}
