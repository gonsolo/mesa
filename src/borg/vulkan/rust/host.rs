// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! Renders a pass's recorded lists on a `direct_sim` process (`BORGVK_SIM_DIRECT`) or on the
//! Borg device (`dev`).

use crate::dev::Dev;
use crate::ffi::*;
use crate::fmt;
use crate::image::Image;
use crate::list::Prog;
use crate::texels::Planes;
use crate::util::{MESA_LOG_INFO, MESA_LOG_WARN, ftruncate, log, mmap};
use std::ffi::OsStr;
use std::io::{Read, Write};
use std::os::unix::process::CommandExt;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

const MEM_BYTES: usize = 0x800_0000;

/// One simulator: a server process sharing `mem` through a memfd, or the device itself.
struct Server {
    child: Option<Child>,
    to: Option<ChildStdin>,
    from: Option<ChildStdout>,
    hw: bool,
    mem: *mut u8,
    memfd: i32,
    width: u32,
    height: u32,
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
            width: 0,
            height: 0,
            ring: None,
            ring_mem: None,
        }
    }

    fn mem(&self, addr: u32) -> *mut u8 {
        unsafe { self.mem.add(addr as usize) }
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
            let mapping = unsafe { mmap(std::ptr::null_mut(), MEM_BYTES as _, prot, flags, -1, 0) };
            if mapping as usize == usize::MAX {
                return false;
            }
            (self.mem, self.hw) = (mapping.cast(), true);
            return true;
        };
        if self.mem.is_null() {
            let fd = unsafe { memfd_create(c"borg-dram".as_ptr(), 0) };
            if fd < 0 || unsafe { ftruncate(fd, MEM_BYTES as _) } < 0 {
                return false;
            }
            let mapping = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    MEM_BYTES as _,
                    prot,
                    MAP_SHARED as i32,
                    fd,
                    0,
                )
            };
            if mapping as usize == usize::MAX {
                unsafe { close(fd) };
                return false;
            }
            (self.mem, self.memfd) = (mapping.cast(), fd);
        }
        // SIG_IGN
        unsafe {
            signal(
                SIGPIPE as i32,
                std::mem::transmute::<usize, __sighandler_t>(1),
            )
        };
        let mut cmd = Command::new(bin);
        cmd.arg(self.memfd.to_string());
        if let Some(heap) = crate::heap::get() {
            cmd.arg(heap.fd().to_string());
        }
        // As the device's link (dev.rs): a Ctrl-C to the application does not stop it.
        let child = cmd
            .process_group(0)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn();
        let Ok(mut child) = child else {
            return false;
        };
        (self.to, self.from) = (child.stdin.take(), child.stdout.take());
        self.child = Some(child);
        (self.width, self.height) = (0, 0);
        true
    }

    fn set_size(&mut self, width: u32, height: u32) -> bool {
        if (self.width, self.height) == (width, height) {
            return true;
        }
        (self.width, self.height) = (width, height);
        true
    }

    fn stop(&mut self) {
        self.ring = None;
        (self.to, self.from) = (None, None);
        if let Some(mut child) = self.child.take() {
            let _ = child.wait();
        }
        (self.width, self.height) = (0, 0);
    }
}

static SERVER: Mutex<Server> = Mutex::new(Server::new());

static LOST: AtomicBool = AtomicBool::new(false);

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
pub fn on_gpu<R>(func: impl FnOnce(&mut dyn crate::list::Gpu) -> R) -> Option<R> {
    let Some(direct) = std::env::var_os("BORGVK_SIM_DIRECT").filter(|path| !path.is_empty()) else {
        use crate::stats::{Kind, Span};
        if !crate::hw::enabled() {
            return None;
        }
        return crate::dev::with(|dev| {
            let heap = crate::heap::get();
            crate::stats::JOBS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let span = Span::new(Kind::Up);
            heap.inspect(|heap| heap.to_board(dev));
            drop(span);
            let span = Span::new(Kind::Run);
            let result = func(dev);
            drop(span);
            let _s = Span::new(Kind::Fetch);
            heap.inspect(|heap| heap.from_board(dev));
            result
        });
    };
    let mut server = SERVER.lock().unwrap_or_else(|error| error.into_inner());
    if !server.start(Some(&direct)) {
        lose("cannot start the simulator");
        server.stop();
        return None;
    }
    let mut gpu = Raw {
        server: &mut server,
        regs: Vec::new(),
        count: 0,
        ok: true,
    };
    let result = func(&mut gpu);
    gpu.send();
    if !gpu.ok {
        lose("the simulator stopped answering");
        server.stop();
        return None;
    }
    Some(result)
}

fn blocksize(format: VkFormat) -> u32 {
    fmt::blocksize(fmt::pipe(format))
}

fn image_backed(img: &Image, width: u32, height: u32) -> bool {
    let extent = img.vk.extent;
    img.backed() && extent.width >= width && extent.height >= height
}

/// A colour attachment's flush code.
fn att_format(img: &Image) -> u8 {
    crate::pipeline::target_format(img.vk.format).map_or(0, |target| target.0)
}

/// Bytes per pixel of a flush format in the GPU's tile.
pub fn flush_bytes(fmt: u8) -> u32 {
    match fmt & 7 {
        5 => 1,
        4 | 0 => 2,
        6 => 8,
        7 => 16,
        _ => 4,
    }
}

/// A pass's size; depth only: no colour attachment, nothing of it goes in or comes back.
pub fn extent(
    color: Option<&Image>,
    zimg: Option<&Image>,
    simg: Option<&Image>,
    area: [u32; 2],
) -> Option<(u32, u32)> {
    match color.or(zimg).or(simg) {
        _ if area[0] != 0 => Some((area[0], area[1])),
        Some(size) => Some((size.vk.extent.width, size.vk.extent.height)),
        None => None,
    }
}

/// An attachment plane in device memory: its tile 0, tiles per row and bytes per tile; a linear
/// one (a 16-byte storage image) as the copy engine addresses it, and its texel size.
struct Plane {
    at: u32,
    tiles: u32,
    tile: u32,
    linear: Option<(crate::engine::Side, u32)>,
}

/// The pass's planes, colour, depth, stencil and attachments 1-3, when they are tiled images in
/// device memory that hold what the GPU stores; every 4x attachment keeps its samples.
fn planes(
    color: Option<&Image>,
    extra: &[&Image],
    zimg: Option<&Image>,
    simg: Option<&Image>,
    area: [u32; 2],
) -> Option<[Option<Plane>; 6]> {
    let (width, height) = extent(color, zimg, simg, area)?;
    let fmt = color.map_or(0, |color| att_format(color));
    let samples = color.or(zimg).or(simg).map_or(1, |img| img.vk.samples);
    let ms = if samples == 4 { 4 } else { 1 };
    let plane = |img: &Image, plane_index: usize| -> Option<Plane> {
        let gpu = img.memory()?.gpu;
        if gpu == 0 || img.vk.samples.max(1) != ms || !image_backed(img, width, height) {
            return None;
        }
        let Some((layout, _)) = crate::texels::tiled_of(img) else {
            let (side, bs) =
                crate::engine::image_side(img, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, [0, 0])
                    .filter(|(_, bs)| bs.is_power_of_two() && *bs <= 16)?;
            return Some(Plane {
                at: 0,
                tiles: 0,
                tile: 16 * bs,
                linear: Some((side, bs)),
            });
        };
        Some(Plane {
            at: gpu + (img.offset + layout.texel(plane_index, 0, 0, [0, 0, 0], 0)) as u32,
            tiles: img.vk.extent.width.div_ceil(4),
            tile: layout.tile_bytes(plane_index) as u32,
            linear: None,
        })
    };
    let mut at: [Option<Plane>; 6] = Default::default();
    if let Some(color) = color {
        let same = if fmt == 0 {
            color.vk.format == VK_FORMAT_R5G6B5_UNORM_PACK16
        } else {
            blocksize(color.vk.format) == flush_bytes(fmt)
        };
        at[0] = Some(plane(color, 0).filter(|_| same)?);
    }
    for (index, img) in extra.iter().enumerate() {
        let format = att_format(img);
        at[3 + index] = Some(
            plane(img, 0)
                .filter(|_| format != 0 && blocksize(img.vk.format) == flush_bytes(format))?,
        );
    }
    if let Some(depth) = zimg {
        at[1] = Some(plane(depth, 0)?);
    }
    if let Some(stencil) = simg {
        let plane_index = match crate::texels::tiled_of(stencil)?.1 {
            Planes::Depth { stencil: true, .. } => 1,
            Planes::Stencil => 0,
            _ => return None,
        };
        at[2] = Some(plane(stencil, plane_index)?);
    }
    Some(at)
}

/// Whether a pass renders at its attachments, in place or staged.
pub fn placeable(
    color: Option<&Image>,
    extra: &[&Image],
    zimg: Option<&Image>,
    simg: Option<&Image>,
    area: [u32; 2],
) -> bool {
    planes(color, extra, zimg, simg, area).is_some()
}

/// Where a pass renders in place, when its attachments' planes share one pitch: the addresses of
/// colour, depth, stencil and attachments 1-3, and the pitch in tiles.
pub fn placement(
    color: Option<&Image>,
    extra: &[&Image],
    zimg: Option<&Image>,
    simg: Option<&Image>,
    area: [u32; 2],
) -> Option<([u32; 6], u32)> {
    let planes = planes(color, extra, zimg, simg, area)?;
    let pitch = planes.iter().flatten().next()?.tiles;
    planes
        .iter()
        .flatten()
        .all(|plane| plane.tiles == pitch && plane.linear.is_none())
        .then(|| {
            (
                planes
                    .each_ref()
                    .map(|plane| plane.as_ref().map_or(0, |plane| plane.at)),
                pitch,
            )
        })
}

/// A plane of another pitch than the pass's, or a linear one, in a tiled copy at the pass's
/// pitch for the pass: the copy engine moves it in before and back after.
pub struct Stage(crate::engine::Copy);

impl Stage {
    /// The copies before (or after) the pass, on the copy engine.
    pub fn run(stages: &[Stage], out: bool) -> bool {
        let copy_of = |stage: &Stage| {
            if out {
                crate::engine::Copy {
                    src: stage.0.dst,
                    dst: stage.0.src,
                    ..stage.0
                }
            } else {
                stage.0
            }
        };
        stages.is_empty()
            || crate::engine::run(&stages.iter().map(copy_of).collect::<Vec<_>>(), &[])
    }
}

pub static STAGE_ALL: AtomicBool = AtomicBool::new(false);

/// Where a pass renders: in place, its planes of another pitch than the pass's staged in `a`,
/// which the pass's lists live in too.
pub fn staged(
    arena: &mut crate::arena::Arena,
    color: Option<&Image>,
    extra: &[&Image],
    zimg: Option<&Image>,
    simg: Option<&Image>,
    area: [u32; 2],
) -> Option<([u32; 6], u32, Vec<Stage>)> {
    let planes = planes(color, extra, zimg, simg, area)?;
    let (width, height) = extent(color, zimg, simg, area)?;
    // The pass's pitch: the first tiled plane's, each plane of another one staged.
    let pitch = planes
        .iter()
        .flatten()
        .find(|plane| plane.linear.is_none())
        .map_or(width.div_ceil(4), |plane| plane.tiles);
    let (cols, rows) = (width.div_ceil(4), height.div_ceil(4));
    let mut stages = Vec::new();
    let mut at = [0; 6];
    for (index, plane) in planes.iter().enumerate() {
        let Some(plane) = plane else { continue };
        at[index] = plane.at;
        if plane.tiles == pitch && plane.linear.is_none() && !STAGE_ALL.load(Ordering::Relaxed) {
            continue;
        }
        use crate::engine::{Copy, Side};
        let temp = arena.alloc(pitch * rows * plane.tile, 256)?;
        let tiled = Side {
            base: temp as u64,
            pitch: (pitch * plane.tile) as u64,
            slice: 0,
            tiled: true,
            x0: 0,
            y0: 0,
        };
        // Rows of whole tiles, every sample, or a linear image's texels.
        let copy = match plane.linear {
            Some((side, bs)) => Copy {
                lbs: bs.trailing_zeros(),
                src: side,
                dst: tiled,
                extent: [width, height, 1],
                fill: None,
            },
            None => Copy {
                lbs: 4,
                src: Side::linear(plane.at as u64, (plane.tiles * plane.tile) as u64, 0),
                dst: Side::linear(temp as u64, (pitch * plane.tile) as u64, 0),
                extent: [cols * plane.tile / 16, rows, 1],
                fill: None,
            },
        };
        stages.push(Stage(copy));
        at[index] = temp;
    }
    Some((at, pitch, stages))
}

/// The raw device of one server: register writes in batches, memory through the shared mappings.
struct Raw<'a> {
    server: &'a mut Server,
    regs: Vec<u8>,
    count: u32,
    ok: bool,
}

impl Raw<'_> {
    fn send(&mut self) {
        if self.count == 0 {
            return;
        }
        let mut batch = vec![b'W'];
        batch.extend_from_slice(&self.count.to_le_bytes());
        batch.append(&mut self.regs);
        self.count = 0;
        self.ok &= self
            .server
            .to
            .as_mut()
            .is_some_and(|to| to.write_all(&batch).is_ok());
    }

    fn ask(&mut self, request: &[u8]) -> u32 {
        self.send();
        let mut reply = [0u8; 4];
        self.ok &= self
            .server
            .to
            .as_mut()
            .is_some_and(|to| to.write_all(request).is_ok())
            && self
                .server
                .from
                .as_mut()
                .is_some_and(|from| from.read_exact(&mut reply).is_ok());
        u32::from_le_bytes(reply)
    }
}

impl crate::list::Gpu for Raw<'_> {
    fn reg(&mut self, off: u32, value: u32) {
        self.regs.extend_from_slice(&off.to_le_bytes());
        self.regs.extend_from_slice(&value.to_le_bytes());
        self.count += 1;
        if self.count == 4096 {
            self.send();
        }
    }

    fn read(&mut self, off: u32) -> u32 {
        let mut request = vec![b'R'];
        request.extend_from_slice(&off.to_le_bytes());
        self.ask(&request)
    }

    // A poll answers after 200M cycles even when the condition does not hold yet.
    fn wait(&mut self, off: u32, mask: u32, val: u32) -> u32 {
        let mut request = vec![b'P'];
        for word in [off, mask, val] {
            request.extend_from_slice(&word.to_le_bytes());
        }
        loop {
            let value = self.ask(&request);
            if value & mask == val || !self.ok {
                return value;
            }
        }
    }

    fn fence(&mut self, addr: u32, seq: u32) -> bool {
        let mut request = vec![b'V'];
        request.extend_from_slice(&addr.to_le_bytes());
        request.extend_from_slice(&seq.to_le_bytes());
        let value = self.ask(&request);
        !self.ok || value.wrapping_sub(seq) as i32 >= 0
    }

    fn mem(&mut self, addr: u32, value: u32) {
        let ptr = match crate::heap::get().and_then(|heap| heap.host(addr)) {
            Some(ptr) => ptr,
            None if (addr as usize) + 4 <= MEM_BYTES => self.server.mem(addr),
            None => return,
        };
        unsafe { ptr.cast::<u32>().write_unaligned(value) };
    }
}

/// The command processor's ring, made on first use; None without a CP.
fn ring(server: &mut Server) -> Option<&mut crate::cp::Ring> {
    if server.ring.is_none() {
        let ring = if server.hw {
            crate::dev::with(|dev| crate::cp::Ring::new(dev.drm_fd(), dev))
        } else {
            let mut gpu = Raw {
                server: &mut *server,
                regs: Vec::new(),
                count: 0,
                ok: true,
            };
            let ring = crate::cp::Ring::new(-1, &mut gpu);
            gpu.send();
            Some(ring).filter(|_| gpu.ok)
        };
        server.ring = ring;
    }
    server.ring.as_mut().filter(|ring| ring.on)
}

/// Runs what the ring holds and waits for it: false when the GPU failed.
fn finish(server: &mut Server) -> bool {
    let Some(mut ring) = server.ring.take() else {
        return true;
    };
    let ok = if ring.idle() {
        true
    } else if server.hw {
        use crate::stats::{Kind, Span};
        let heap = crate::heap::get();
        crate::stats::JOBS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let sp = Span::new(Kind::Up);
        crate::dev::with(|dev| {
            heap.inspect(|heap| heap.to_board(dev));
            ring.kick(dev);
        });
        drop(sp);
        let sp = Span::new(Kind::Run);
        let ok = hw_wait(&mut ring);
        drop(sp);
        let _s = Span::new(Kind::Fetch);
        crate::dev::with(|dev| {
            heap.inspect(|heap| heap.from_board(dev));
            ok && dev.ok
        })
        .unwrap_or(false)
    } else {
        let mut gpu = Raw {
            server: &mut *server,
            regs: Vec::new(),
            count: 0,
            ok: true,
        };
        let ok = ring.finish(&mut gpu);
        gpu.send();
        ok && gpu.ok
    };
    server.ring = Some(ring);
    if let Some(arena) = server.ring_mem.as_mut() {
        arena.reset();
    }
    ok
}

/// Waits for the kicked ring on the device: false when the GPU failed. The device is free
/// between polls, so a host event the ring waits for gets through. A wait of 2^28 GPU cycles
/// logs what the GPU does; every 2^32 it logs it again and the device is lost when cp_head,
/// perf_total and perf_frag equal the previous sample.
fn hw_wait(ring: &mut crate::cp::Ring) -> bool {
    use std::time::{Duration, Instant};
    let (mut t0, mut checked, mut next, mut last) = (None, Instant::now(), 1u64 << 28, None);
    loop {
        match crate::dev::with(|dev| ring.poll(dev).or(Some(false).filter(|_| !dev.ok))) {
            Some(None) => {}
            Some(Some(ok)) => return ok,
            None => return false,
        }
        if checked.elapsed() < Duration::from_secs(2) {
            continue;
        }
        checked = Instant::now();
        let Some(now) = crate::dev::with(|dev| {
            let lo = std::mem::offset_of!(borg_gpu_t, timestamp_lo) as u32;
            let words = crate::list::Gpu::reads(dev, &[(None, lo), (None, lo + 4)]);
            (words[1] as u64) << 32 | words[0] as u64
        }) else {
            continue;
        };
        let cycles = now - *t0.get_or_insert(now);
        if cycles < next {
            continue;
        }
        let Some(progress) = crate::dev::with(|dev| {
            let head = std::mem::offset_of!(borg_gpu_t, cp_head) as u32;
            let total = std::mem::offset_of!(borg_gpu_t, perf_total) as u32;
            let frag = std::mem::offset_of!(borg_gpu_t, perf_frag) as u32;
            crate::list::Gpu::reads(dev, &[(None, head), (None, total), (None, frag)])
        }) else {
            continue;
        };
        let stuck = last.as_ref() == Some(&progress);
        last = Some(progress);
        next = cycles + (1 << 32);
        crate::dev::with(|dev| {
            log(
                MESA_LOG_WARN,
                format!(
                    "borgvk: the ring waits for {}M cycles: {}",
                    cycles >> 20,
                    ring.snapshot(dev)
                ),
            );
            if stuck {
                ring.abandon(dev);
            }
        });
        if stuck {
            lose("the command processor stalled");
            return false;
        }
    }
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
pub fn record(arena: &mut crate::arena::Arena, func: impl FnOnce()) -> Option<Vec<u32>> {
    let arena: *mut _ = arena;
    REC.with(|cell| {
        *cell.borrow_mut() = Some(Rec {
            words: Vec::new(),
            arena,
            failed: false,
        })
    });
    func();
    let rec = REC.with(|cell| cell.borrow_mut().take())?;
    (!rec.failed).then_some(rec.words)
}

pub fn recording() -> bool {
    REC.with(|cell| cell.borrow().is_some())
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
pub fn ring_arena<R>(func: impl FnOnce(&mut crate::arena::Arena) -> R) -> R {
    thread_local! {
        static OUTER: std::cell::Cell<*mut crate::arena::Arena> =
            const { std::cell::Cell::new(std::ptr::null_mut()) };
    }
    if let Some(arena) = REC.with(|cell| cell.borrow().as_ref().map(|rec| rec.arena)) {
        // The command buffer's: it outlives the recording.
        return func(unsafe { &mut *arena });
    }
    // Inside another's `f` (a resolve's temp and its pass): that arena.
    if let Some(arena) = unsafe { OUTER.get().as_mut() } {
        return func(arena);
    }
    let arena = SERVER
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .ring_mem
        .take();
    let mut arena = arena.unwrap_or_else(|| crate::arena::Arena::new(ring_fd()));
    OUTER.set(&mut arena);
    let result = func(&mut arena);
    OUTER.set(std::ptr::null_mut());
    SERVER
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .ring_mem = Some(arena);
    result
}

/// The DRM device the ring is on, or -1 for the device heap.
pub fn ring_fd() -> i32 {
    SERVER
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .ring
        .as_ref()
        .map_or(-1, |ring| ring.fd())
}

/// The end of a submit, or a host step that reads or writes what the GPU may still be
/// rendering: the commands the ring holds run first.
pub fn cp_finish() {
    if !host_now() {
        return;
    }
    let mut server = SERVER.lock().unwrap_or_else(|error| error.into_inner());
    if !finish(&mut server) {
        lose("the command processor failed");
        server.stop();
    }
}

/// While recording, marks the command for submit: false.
fn host_now() -> bool {
    !REC.with(|cell| {
        cell.borrow_mut()
            .as_mut()
            .map(|rec| rec.failed = true)
            .is_some()
    })
}

/// Appends commands to the ring, to run in order with the passes; false without a command
/// processor. While recording they are collected.
pub fn cp_push(words: &[u32]) -> bool {
    if recording() {
        let on = cp_on();
        REC.with(|cell| {
            cell.borrow_mut().as_mut().map(|rec| match on {
                true => rec.words.extend_from_slice(words),
                false => rec.failed = true,
            })
        });
        return on;
    }
    let direct = std::env::var_os("BORGVK_SIM_DIRECT");
    let mut server = SERVER.lock().unwrap_or_else(|error| error.into_inner());
    if !server.start(direct.as_deref()) || ring(&mut server).is_none() {
        return false;
    }
    if !server
        .ring
        .as_ref()
        .is_some_and(|ring| ring.fits(words.len()))
        && !finish(&mut server)
    {
        lose("the command processor failed");
        server.stop();
        return false;
    }
    server.ring.as_mut().is_some_and(|ring| ring.push(words))
}

/// Asks the device for its bin table's size.
pub fn read_bin_tiles() {
    let off = std::mem::offset_of!(borg_gpu_t, bin_tiles) as u32;
    if let Some(tiles) = on_gpu(|gpu| gpu.read(off)).filter(|&tiles| tiles != 0) {
        crate::list::BIN_TILES.store(tiles, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Whether the simulator or the device has a command processor.
pub fn cp_on() -> bool {
    let direct = std::env::var_os("BORGVK_SIM_DIRECT");
    let mut server = SERVER.lock().unwrap_or_else(|error| error.into_inner());
    server.start(direct.as_deref()) && ring(&mut server).is_some()
}

/// The simulator renders the lists: the occlusion counts, None when it stopped answering.
fn run_sim(server: &mut Server, prog: &Prog) -> Option<Vec<(u32, u32)>> {
    let mut gpu = Raw {
        server,
        regs: Vec::new(),
        count: 0,
        ok: true,
    };
    let counts = prog.run(&mut gpu);
    gpu.send();
    let mut sync = [0u8];
    (gpu.ok
        && gpu
            .server
            .to
            .as_mut()
            .is_some_and(|to| to.write_all(b"S").is_ok())
        && gpu
            .server
            .from
            .as_mut()
            .is_some_and(|from| from.read_exact(&mut sync).is_ok()))
    .then_some(counts)
}

/// The device: the heap's changes up, the lists run, what Borg wrote back; the occlusion counts.
fn run_on_device(dev: &mut Dev, prog: &Prog) -> Vec<(u32, u32)> {
    use crate::stats::{Kind, Span};
    let heap = crate::heap::get();
    crate::stats::JOBS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    {
        let _s = Span::new(Kind::Up);
        heap.inspect(|heap| heap.to_board(dev));
    }
    let counts = {
        let _s = Span::new(Kind::Run);
        prog.run(dev)
    };
    let _s = Span::new(Kind::Fetch);
    heap.inspect(|heap| heap.from_board(dev));
    counts
}

/// The pass on the command processor: its stream called, or the program's words in the ring.
/// Deferred, it runs with the submit's end; else the ring is idle and the pass runs now, its
/// memory words written first. False when the GPU failed.
fn cp_pass(server: &mut Server, prog: &Prog, cp: Option<(u32, u32)>, defer: bool) -> bool {
    let words = match cp {
        Some((addr, count)) => {
            let mut words = crate::cp::Words::default();
            words.call(addr, count);
            words.0
        }
        None => prog.stream(),
    };
    let Some(mut ring) = server.ring.take() else {
        return false;
    };
    if !ring.fits(words.len()) && !ring.idle() {
        server.ring = Some(ring);
        if !finish(server) {
            return false;
        }
        ring = server.ring.take().unwrap();
    }
    if !ring.push(&words) {
        server.ring = Some(ring);
        return false;
    }
    if defer {
        server.ring = Some(ring);
        return true;
    }
    let ok = if server.hw {
        use crate::stats::{Kind, Span};
        crate::dev::with(|dev| {
            let heap = crate::heap::get();
            crate::stats::JOBS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let _s = Span::new(Kind::Up);
            heap.inspect(|heap| heap.to_board(dev));
            prog.write_mem(Some(dev));
            ring.kick(dev)
        })
        .is_some_and(|kicked| {
            let sp = Span::new(Kind::Run);
            let ok = !kicked || hw_wait(&mut ring);
            drop(sp);
            let _s = Span::new(Kind::Fetch);
            crate::dev::with(|dev| {
                crate::heap::get().inspect(|heap| heap.from_board(dev));
                ok && dev.ok
            })
            .unwrap_or(false)
        })
    } else {
        let mut gpu = Raw {
            server: &mut *server,
            regs: Vec::new(),
            count: 0,
            ok: true,
        };
        prog.write_mem(Some(&mut gpu));
        let ok = ring.finish(&mut gpu);
        gpu.send();
        ok && gpu.ok
    };
    server.ring = Some(ring);
    ok
}

/// Renders a pass at its attachments in device memory (`placed`; a pass that is not is not
/// rendered): on the command processor its stream (`cp`) or its program's words, else by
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
    let Some((width, height)) = extent(color, zimg, simg, area) else {
        return none;
    };
    let (wp, hp) = ((width + 3) & !3, (height + 3) & !3);
    if !placed
        || color.is_some_and(|color| !image_backed(color, width, height))
        || extra.iter().any(|img| !image_backed(img, width, height))
    {
        return none;
    }
    let direct = std::env::var_os("BORGVK_SIM_DIRECT");
    let hw = direct.is_none();
    let mut server = SERVER.lock().unwrap_or_else(|error| error.into_inner());
    if !(server.start(direct.as_deref()) && server.set_size(wp, hp)) {
        lose("cannot start the simulator");
        server.stop();
        return none;
    }
    // Nothing waits for a pass: it runs with the submit's end.
    let on_cp = ring(&mut server).is_some();
    let defer = on_cp && cp.is_some() && !prog.write_mem(None);
    if on_cp && !defer && !finish(&mut server) {
        lose("the command processor failed");
        server.stop();
        return none;
    }
    let counts = if on_cp {
        if !cp_pass(&mut server, prog, cp, defer) {
            lose("the command processor failed");
            server.stop();
            return none;
        }
        None
    } else if hw {
        if let Some(index) = shadow_due() {
            shadow(index, prog, wp, hp);
        }
        crate::dev::with(|dev| run_on_device(dev, prog)).or(Some(Vec::new()))
    } else if let Some(counts) = run_sim(&mut server, prog) {
        Some(counts)
    } else {
        lose("the simulator stopped answering");
        server.stop();
        return none;
    };
    counts.map(|counts| {
        occ.iter()
            .map(|&slot| {
                counts
                    .iter()
                    .rev()
                    .find(|count| count.0 == slot)
                    .map_or(0, |count| count.1 as u64)
            })
            .collect()
    })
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
    let (secs, count) = spec.split_once(':').unwrap_or((&spec, "3"));
    let (secs, count) = (secs.parse::<u64>().ok()?, count.parse::<u32>().ok()?);
    if T0.get_or_init(std::time::Instant::now).elapsed().as_secs() < secs {
        return None;
    }
    let index = DONE.fetch_add(1, Relaxed);
    (index < count).then_some(index)
}

fn shadow(index: u32, prog: &Prog, wp: u32, hp: u32) {
    let Some(bin) = std::env::var_os("BORGVK_SHADOW_SIM") else {
        return;
    };
    let out = std::env::var("BORGVK_SHADOW_OUT").unwrap_or_else(|_| "/tmp/borg-shadow".into());
    let heap = crate::heap::get().and_then(|heap| Some((heap.fd(), heap.host(BORG_DEVICE_BASE)?)));
    let Some((_, heap_base)) = heap else { return };
    let t0 = std::time::Instant::now();
    let prot = (PROT_READ | PROT_WRITE) as i32;
    let share = |name: &std::ffi::CStr, bytes: usize| -> Option<(i32, *mut u8)> {
        let fd = unsafe { memfd_create(name.as_ptr(), 0) };
        if fd < 0 || unsafe { ftruncate(fd, bytes as _) } < 0 {
            return None;
        }
        let mapping = unsafe {
            mmap(
                std::ptr::null_mut(),
                bytes as _,
                prot,
                MAP_SHARED as i32,
                fd,
                0,
            )
        };
        (mapping as usize != usize::MAX).then_some((fd, mapping.cast()))
    };
    let heap_bytes = BORG_DEVICE_BYTES as usize;
    let (Some((lfd, low)), Some((hfd, hmem))) = (
        share(c"borg-shadow", MEM_BYTES),
        share(c"borg-shadow-heap", heap_bytes),
    ) else {
        return;
    };
    let lowm = unsafe { std::slice::from_raw_parts_mut(low, MEM_BYTES) };
    crate::dev::with(|dev| {
        lowm.chunks_mut(1 << 20)
            .enumerate()
            .for_each(|(index, chunk)| dev.mem_read((index << 20) as u32, chunk))
    });
    unsafe { std::ptr::copy_nonoverlapping(heap_base, hmem, heap_bytes) };
    let read_s = t0.elapsed().as_secs_f32();
    let child = Command::new(&bin)
        .args([lfd.to_string(), hfd.to_string()])
        .env("DIRECT_TIMELINE", format!("{out}-{index}.bin:64"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn();
    let mut ok = false;
    if let Ok(mut child) = child {
        let mut sh = Server {
            to: child.stdin.take(),
            from: child.stdout.take(),
            mem: low,
            memfd: lfd,
            ..Server::new()
        };
        sh.child = Some(child);
        if sh.set_size(wp, hp) {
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
    log(
        MESA_LOG_INFO,
        format!(
            "borgvk: shadow pass {index} on {}: {} (board memory read in {read_s:.1} s, {:.1} s total)",
            bin.to_string_lossy(),
            if ok { "done" } else { "failed" },
            t0.elapsed().as_secs_f32()
        ),
    );
}
