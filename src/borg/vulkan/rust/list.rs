// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! Render lists built in the driver (docs/B1_geometry_front_end.md, "Render lists";
//! docs/B13_device_memory.md, step 2), as `software/borg/borg_core.c` built them, with the state
//! in a struct. They are built while a batch records, into device memory the command buffer
//! keeps, and a `Prog` of the renders' registers and tile windows, which a device replays at
//! submit.

use crate::arena::{Arena, Pool};
use crate::ffi::*;
use crate::object::VkBuf;
use crate::types::BORGVK_CDATA_SLOT;
use crate::wire::Draw;
use std::sync::atomic::{AtomicU32, Ordering};

pub trait Gpu {
    fn reg(&mut self, off: u32, v: u32);
    fn read(&mut self, off: u32) -> u32;
    fn mem(&mut self, addr: u32, v: u32);
    /// The register once `(v & mask) == val`.
    fn wait(&mut self, off: u32, mask: u32, val: u32) -> u32 {
        loop {
            let v = self.read(off);
            if v & mask == val {
                return v;
            }
        }
    }
    /// A bounded wait for the CP's fence `seq` at `addr`: whether it came.
    fn fence(&mut self, _addr: u32, _seq: u32) -> bool {
        let st = std::mem::offset_of!(borg_gpu_t, irq_status) as u32;
        loop {
            let v = self.read(st);
            if v & 3 != 0 {
                return v & 1 != 0;
            }
        }
    }
    /// Starts the CP's ring up to byte `tail` of it, a buffer object of the DRM device.
    fn submit(&mut self, _tail: u32) {}
    /// A bounded wait, asleep, for the CP's fence `seq` on the DRM device: None while it has not
    /// come, else Ok, or the CP's error status.
    fn cp_wait(&mut self, _seq: u32) -> Option<Result<(), u32>> {
        Some(Err(0))
    }
    /// Register reads, each after an optional register write.
    fn reads(&mut self, ops: &[(Option<[u32; 2]>, u32)]) -> Vec<u32> {
        ops.iter()
            .map(|&(w, off)| {
                if let Some([o, v]) = w {
                    self.reg(o, v);
                }
                self.read(off)
            })
            .collect()
    }
}

macro_rules! r {
    ($f:ident) => {
        std::mem::offset_of!(borg_gpu_t, $f) as u32
    };
}

const TEXEL_BASE: u32 = 0x7A0_0000;
pub const TEXEL_BYTES: u32 = 0x60_0000;
const SHIFT_MIN: u32 = 8;
const SHIFT_MAX: u32 = 10;
const LIST_MAX_REGS: usize = 40;
const TEX_SLOTS: u32 = 32;
pub const PUSH_MAX_WORDS: u32 = 32;

/// What the driver records for the list builder.
#[derive(Clone, PartialEq, Debug)]
pub enum Cmd {
    Shader(u8, Code),
    Push(u32, Vec<u32>),
    Blend(u32, u32),
    State([u32; 5]),
    Viewport([f32; 6], [u32; 4]),
    Target(u8, [f32; 4]),
    Vattr([u32; 6]),
    Draw(Draw),
    Att(u8, [u8; 3]),
    Pass(u8, u8),
    Place([u32; 6], u32),
    Bias(u32, u32),
    Occ(bool, u32),
    TexChunk(u32, Vec<u8>, [u32; 3], [u32; 4]),
    TexSlot(u8, u8, u32),
    TexDesc([u32; 16], [u32; 4]),
    TexLevels([u32; 12]),
    /// A pass without draws: every tile to the clear values (PLANE_CLEAR, CLEAR_DEPTH) and flushed.
    ClearPass(u32, u32),
    /// The next render's tiles start from these clears instead of loading the aspects.
    Clear(TileClear),
    /// The batch's last render also stores colour attachment k resolved at ATT_RESOLVEk (bit 0:
    /// sample 0, bit 1: 10:10:10:2 fields, else bytes averaged), and with the flag only that.
    Resolve([u32; 4], bool),
    /// A render without draws: every tile loads these TILE_LOAD aspects and is stored again.
    LoadPass(u32),
}

/// Load op clears in the tiles: the TILE_LOAD aspects they replace, SEQ_CLEAR_HI, SEQ_CLEAR_LO's
/// B, PLANE_CLEAR, CLEAR_DEPTH, ATT_CLEAR_EXT0, _W2_0, _W3_0 and the tiles [x0, y0) to [x1, y1);
/// the colour attachments 1-3 it clears (bits) and their ATT_CLEAR_RG, _BA, _EXT, _W2 and _W3.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct TileClear {
    pub aspects: u32,
    pub rg: u32,
    pub b: u16,
    pub plane: u32,
    pub depth: u32,
    pub words: [u32; 3],
    pub tiles: [u32; 4],
    pub extras: u32,
    pub extra: [[u32; 5]; 3],
}

/// The FP16 the flusher stores as byte `v` (k/255 is exact, docs/B3_colour_formats.md).
pub fn fp16_of_byte(v: u8) -> u16 {
    f32_to_fp16((v as f32 / 255.0).to_bits())
}

/// The FP16 an sRGB attachment stores as code `v`: SrgbCodec's decode table.
pub fn fp16_of_srgb(v: u8) -> u16 {
    let c = v as f64 / 255.0;
    let l = if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    };
    f32_to_fp16((l as f32).to_bits())
}

/// Word `i` of `b`, bytes past its end as zeros.
fn word(b: &[u8], i: usize) -> u32 {
    let mut w = [0u8; 4];
    let n = b.len().saturating_sub(i).min(4);
    w[..n].copy_from_slice(&b[i..i + n]);
    u32::from_le_bytes(w)
}

fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn float_from_uint(v: u32) -> u32 {
    (v as f32).to_bits()
}

pub fn f32_to_fp16(f: u32) -> u16 {
    let (sign, exp, man) = ((f >> 16) & 0x8000, (f >> 23) & 0xFF, f & 0x7F_FFFF);
    if exp == 0xFF {
        return (sign | 0x7C00 | if man != 0 { 0x200 } else { 0 }) as u16;
    }
    let e = exp as i32 - 127 + 15;
    if e >= 31 {
        return (sign | 0x7BFF) as u16;
    }
    if e <= 0 {
        if e < -10 {
            return sign as u16;
        }
        let man = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let (mut half, rem, mid) = (man >> shift, man & ((1 << shift) - 1), 1 << (shift - 1));
        if rem > mid || (rem == mid && half & 1 != 0) {
            half += 1;
        }
        return (sign | half) as u16;
    }
    let (mut half, rem) = ((e as u32) << 10 | man >> 13, man & 0x1FFF);
    if rem > 0x1000 || (rem == 0x1000 && half & 1 != 0) {
        half += 1;
    }
    (sign | half) as u16
}

/// A wire flush code: the format, and bit 3 for an sRGB RGBA8 or BGRA8 attachment.
fn wire_format(code: u8) -> Option<(u32, u32)> {
    let srgb = (code >> 3 & 1) as u32;
    let c = (code & !8) as u32;
    (c <= 7 && (srgb == 0 || c == 1 || c == 2)).then_some((c, srgb))
}

fn flush_bytes(f: u32) -> u32 {
    match f {
        5 => 1,
        4 => 2,
        6 => 8,
        7 => 16,
        0 => 2,
        _ => 4,
    }
}

fn record_shift(num_varyings: u32) -> Option<u32> {
    let bytes = (48 + 3 * num_varyings) * 4;
    (SHIFT_MIN..=SHIFT_MAX).find(|&s| bytes <= 1 << s)
}

/// A SPIR-B blob (docs/spirb.md): a 4-byte header, then the words.
const BLOB_HEADER: usize = 4;

/// The varying components a vertex shader writes; None for a malformed blob.
fn blob_varyings(b: &[u8]) -> Option<u32> {
    let n = blob_instrs(b.get(..BLOB_HEADER)?) as usize;
    (n <= DRAW_FRAG_SHADER_MAX_WORDS as usize && b.len() >= BLOB_HEADER + 4 * n)
        .then_some(b[2] as u32)
}

fn blob_instrs(b: &[u8]) -> u32 {
    u16::from_le_bytes([b[0], b[1]]) as u32
}

/// A shader stage in device memory, uploaded with its pipeline: its code, the constant window,
/// the code base a fragment shader shares with the others of its block, the instruction count,
/// the varying components a vertex shader writes, and the constant data's rows.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Code {
    pub addr: u32,
    pub consts: u32,
    pub base: u32,
    pub n: u32,
    pub varyings: u32,
    pub cdata: u32,
    pub rows: u32,
}

/// The stages of `blobs` into the code pool, the fragment shader first so that its block's code
/// base reaches it: the stages and the allocation. A malformed stage is left out.
pub fn upload_code(
    pool: &mut Pool,
    fd: i32,
    blobs: &[ShaderBlob; BORGVK_SHADER_STAGE_COUNT as usize],
) -> Option<([Code; 2], (u32, u32))> {
    let ok = |s: usize| {
        let b = &blobs[s].data[..(blobs[s].len as usize).min(blobs[s].data.len())];
        let max = if s == 0 {
            DRAW_VERT_SHADER_MAX_WORDS
        } else {
            DRAW_FRAG_SHADER_MAX_WORDS
        };
        let v = blob_varyings(b).filter(|_| b.len() >= 6 && blob_instrs(b) <= max)?;
        Some((b, blob_instrs(b), v))
    };
    let stages = [ok(0), ok(1)];
    let mut code = [Code::default(); 2];
    let mut at = 0;
    for s in [1, 0] {
        let Some((_, n, varyings)) = stages[s] else {
            continue;
        };
        let words = if s == 0 {
            DRAW_VS_CONST_MAX_WORDS
        } else {
            DRAW_FS_CONST_WORDS
        };
        code[s] = Code {
            addr: at,
            consts: at + (n + 1) * 4,
            n,
            varyings,
            ..Default::default()
        };
        at = (at + (n + 1 + words) * 4).next_multiple_of(16);
    }
    for s in [1, 0] {
        let rows = blobs[s].ncdata.min(BORGVK_CDATA_MAX).div_ceil(4);
        if stages[s].is_some() && rows != 0 {
            (code[s].cdata, code[s].rows) = (at, rows);
            at += rows * 16;
        }
    }
    let (gpu, p, block) = pool.alloc(fd, at.max(16))?;
    let put = |off: u32, v: &[u32]| unsafe {
        std::ptr::copy_nonoverlapping(v.as_ptr().cast::<u8>(), p.add(off as usize), v.len() * 4)
    };
    for s in 0..2 {
        let Some((b, n, _)) = stages[s] else { continue };
        let mut w: Vec<u32> = (0..n as usize)
            .map(|i| le32(&b[BLOB_HEADER + 4 * i..]))
            .collect();
        w.push(0);
        w.resize(
            (code[s].consts - code[s].addr) as usize / 4
                + if s == 0 {
                    DRAW_VS_CONST_MAX_WORDS
                } else {
                    DRAW_FS_CONST_WORDS
                } as usize,
            0,
        );
        put(code[s].addr, &w);
        let nc = blobs[s].ncdata.min(BORGVK_CDATA_MAX) as usize;
        let mut cd = blobs[s].cdata[..nc].to_vec();
        cd.resize(code[s].rows as usize * 4, 0);
        put(code[s].cdata, &cd);
        let c = &mut code[s];
        (c.addr, c.consts, c.base) = (gpu + c.addr, gpu + c.consts, block - 4);
        if c.rows != 0 {
            c.cdata += gpu;
        }
    }
    Some((code, (gpu, at.max(16))))
}

#[derive(Default)]
struct Stage {
    code: Code,
    /// The fragment shader's FRAG_PC and code base in this list, once placed.
    pc: Option<[u32; 2]>,
}

#[derive(Default, Clone, Copy)]
struct DrawParams {
    topology: u32,
    index_type: u32,
    restart: u32,
    load: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
    index_base: u32,
    ubo_base: u32,
    /// The draw's buffer binding table: base address and offset limit per binding (borgc).
    table: u32,
    push_stage: u32,
    /// Points: the setup ROM's point path (DRAW_CFG bit 10).
    points: u32,
    vertex_offset: i32,
    /// An indirect draw's kernel words: its parameters come from its command on the GPU.
    indirect: Option<[u32; 7]>,
}

#[derive(Default)]
struct List {
    n: u32,
    state: Vec<[u32; 2]>,
    state_addr: u32,
    /// The state blocks, written at the end with the registers they all share left out.
    blocks: Vec<Vec<[u32; 2]>>,
    block_of: Vec<u32>,
    /// Each draw's parameter block.
    params: Vec<u32>,
    shared: Vec<[u32; 2]>,
    table: u32,
    state_ftab: u32,
    vtab_addr: u32,
    /// The fragment stage's texture and sampler descriptors as this list holds them.
    ftab_addr: u32,
    ftab_samp: u32,
    load: u32,
    shift: u32,
    tris: u32,
    /// The pixels its draws can change: the union of their scissors, unless one has none.
    area: Option<[u32; 4]>,
    full: bool,
    /// The fragment shaders' code base: one I-cache image while their FRAG_PC fits.
    frag_base: u32,
}

pub struct Builder {
    fb_w: u32,
    fb_h: u32,
    place: [u32; 6],
    pitch: u32,
    cull_cfg: u32,
    bin_base: u32,
    setup_base: u32,
    half_w: u32,
    half_h: u32,
    /// The staged blobs: the vertex shader's varying components, and the fragment shader's.
    vert: Option<u32>,
    frag: Option<u32>,
    vertex_count: u32,
    dp: DrawParams,
    /// The indirect draws' kernel words, for the pass that fills their parameters first.
    prepare: Vec<[u32; 7]>,
    clear: [u16; 3],
    st: [u32; 6],
    raster_valid: bool,
    bias: [u32; 2],
    vp: Option<[u32; 8]>,
    sh: [Stage; 2],
    vtab: [[u32; 4]; BORG_MAX_VATTRS as usize],
    vtab_dirty: bool,
    natt: u32,
    att_fmt: u32,
    nocolor: u32,
    ms: u32,
    srgb: u32,
    flush_format: u32,
    tex_desc: Vec<[u32; 16]>,
    samp: Vec<[u32; 4]>,
    samp_n: u32,
    ftab_dirty: bool,
    tex_slot: u32,
    samp_slot: u32,
    tex_base: u32,
    tex_n: u32,
    tex_lvl: [u32; 12],
    push_used: bool,
    /// The push words, and their copy in this list (0: none yet): each draw reads its own.
    push: [u32; PUSH_MAX_WORDS as usize],
    push_at: u32,
    list: List,
    occ: (bool, u32),
    tile_clear: Option<TileClear>,
    resolve: ([u32; 4], bool),
}

impl Builder {
    pub fn new() -> Self {
        Builder {
            fb_w: 0,
            fb_h: 0,
            place: [0; 6],
            pitch: 0,
            cull_cfg: 2 << CULL_CFG_REG_T__CULL_MODE_bp,
            bin_base: 0,
            setup_base: 0,
            half_w: 0,
            half_h: 0,
            vert: None,
            frag: None,
            vertex_count: 0,
            dp: DrawParams {
                instance_count: 1,
                ..Default::default()
            },
            prepare: Vec::new(),
            clear: [0; 3],
            st: [0; 6],
            raster_valid: false,
            bias: [0; 2],
            vp: None,
            sh: Default::default(),
            vtab: [[0; 4]; BORG_MAX_VATTRS as usize],
            vtab_dirty: true,
            natt: 1,
            att_fmt: 0,
            nocolor: 0,
            ms: 0,
            srgb: 0,
            flush_format: 0,
            tex_desc: vec![[0; 16]; TEX_SLOTS as usize],
            samp: vec![[0; 4]; TEX_SLOTS as usize],
            samp_n: 1,
            ftab_dirty: true,
            tex_slot: 0,
            samp_slot: 0,
            tex_base: 0,
            tex_n: 1,
            tex_lvl: [0; 12],
            push_used: false,
            push: [0; PUSH_MAX_WORDS as usize],
            push_at: 0,
            list: List::default(),
            occ: (false, 0),
            tile_clear: None,
            resolve: ([0; 4], false),
        }
    }

    fn sample_cfg(&self) -> u32 {
        let c = self.cull_cfg;
        (if c >> 31 != 0 {
            (c >> 8) & 0x1F
        } else {
            0xF | 1 << 6
        }) | ((c >> 13) & 1) << 5
    }

    fn frame_stride_words(&self) -> u32 {
        self.fb_w * self.fb_h * flush_bytes(self.flush_format) / 4
            * if self.ms != 0 { 4 } else { 1 }
            + 1
    }

    fn apply_layout(&mut self, g: &mut Out) {
        let stride = self.frame_stride_words();
        g.reg(
            r!(flush_fb_base),
            if self.place[0] != 0 {
                self.place[0]
            } else {
                DRAM_SPI_BASE + DRAM_OUT_OFFSET
            },
        );
        g.reg(
            r!(flush_format),
            self.flush_format | self.nocolor << 3 | self.srgb << 4,
        );
        g.reg(r!(flush_width), 31 - self.fb_w.max(1).leading_zeros());
        let frames = if self.place[0] != 0 || self.pitch != 0 {
            0
        } else if stride > 0x10_0000 {
            1
        } else {
            2
        };
        self.bin_base = DRAM_SPI_BASE + DRAM_OUT_OFFSET + frames * stride * 4;
        let (tw, th) = self.window();
        // A word per triangle below the records: the box cache (SEQ_TILE_ROWS[13:12]).
        self.setup_base = self.bin_base + tw * th * TBR_BIN_ROW_BYTES + 4 * LIST_MAX_TRIS;
    }

    /// The render window in tiles: the target's width up to the bin table's square side, then
    /// as many rows as the table holds, at most 128 (the 9-bit window coordinates).
    fn window(&self) -> (u32, u32) {
        let bins = BIN_TILES.load(Ordering::Relaxed);
        let tw = (self.fb_w >> 2).min(bins.isqrt()).max(1);
        let th = (self.fb_h >> 2).min(bins / tw).min(128).max(1);
        (tw, th)
    }

    /// The target size.
    pub fn init(&mut self, g: &mut Out, w: u32, h: u32) {
        self.flush_format = 0;
        (self.fb_w, self.fb_h, self.place, self.pitch) = (w, h, [0; 6], 0);
        (self.half_w, self.half_h) = (float_from_uint(w / 2), float_from_uint(h / 2));
        self.apply_layout(g);
    }

    fn stage_shader(&mut self, stage: usize, code: Code) {
        if self.sh[stage].code != code {
            self.sh[stage] = Stage { code, pc: None };
        }
        if stage == 0 {
            self.vert = Some(code.varyings);
        } else {
            self.frag = Some(code.varyings);
        }
    }

    /// The lists copy the descriptors into their own tables (`draw_part`).
    fn tex_desc_store(&mut self, d: &[u32; 16]) {
        let s = self.tex_slot;
        if self.tex_desc[s as usize] != *d || s >= self.tex_n {
            self.tex_desc[s as usize] = *d;
            self.tex_n = self.tex_n.max(s + 1);
            (self.vtab_dirty, self.ftab_dirty) = (true, true);
        }
    }

    fn sampler_store(&mut self, samp: &[u32; 4]) {
        let s = self.samp_slot;
        if self.samp[s as usize] != *samp || s >= self.samp_n {
            self.samp[s as usize] = *samp;
            self.samp_n = self.samp_n.max(s + 1);
            self.ftab_dirty = true;
        }
    }

    fn root_table(g: &mut Out, at: u32, ls: u32, tex: u32, samp: u32, table: u32) -> u32 {
        for (i, v) in [ls, tex, samp, table].into_iter().enumerate() {
            g.mem(at + 4 * i as u32, v);
        }
        at
    }

    fn ls_base(&self, stage: u32) -> u32 {
        if self.dp.push_stage >> stage & 1 != 0 {
            self.push_at
        } else if self.dp.ubo_base != 0 {
            self.dp.ubo_base
        } else if self.push_used {
            self.push_at
        } else {
            DRAW_UBO_SPI
        }
    }

    fn block(&mut self, g: &mut Out, regs: &[[u32; 2]]) -> u32 {
        let a = g.alloc(4 + regs.len() as u32 * 8, 4);
        g.mem(a, regs.len() as u32);
        for (i, [o, v]) in regs.iter().enumerate() {
            g.mem(a + 4 + i as u32 * 8, *o);
            g.mem(a + 8 + i as u32 * 8, *v);
        }
        a
    }

    /// The fragment shader's FRAG_PC from the list's code base, a new base when it is out of
    /// reach.
    fn list_frag(&mut self) -> [u32; 2] {
        let Code {
            addr: a, n, base, ..
        } = self.sh[1].code;
        let fits = |b: u32| a > b && (a - b) / 4 + n + 2 <= 1 << 14;
        if self.sh[1].pc.is_none() && (self.list.frag_base == 0 || !fits(self.list.frag_base)) {
            self.list.frag_base = base;
        }
        let b = self.list.frag_base;
        *self.sh[1].pc.get_or_insert([(a - b) / 4, b])
    }

    fn setup_room_tris(&self, shift: u32) -> u32 {
        (BORG_PUSH_CONST_SPI.saturating_sub(self.setup_base) >> shift).min(LIST_MAX_TRIS)
    }

    fn list_reset(&mut self) {
        self.list = List::default();
        self.sh[1].pc = None;
        self.vtab_dirty = true;
        self.ftab_dirty = true;
        self.push_at = 0;
    }

    /// Queues the draw the last `Cmd::Draw` described; a list draw larger than the setup records'
    /// room goes in parts.
    pub fn draw(&mut self, g: &mut Out) {
        let (n, dp, bias) = (self.vertex_count, self.dp, self.bias);
        let room = self
            .vert
            .and_then(record_shift)
            .map_or(0, |s| self.setup_room_tris(s) / 3 * 3);
        // A triangle list's indices split like its vertices: the triangle index is 16 bits.
        let isz = [0, 2, 4][dp.index_type.min(2) as usize];
        if dp.topology != 0
            || isz != 0 && dp.restart != 0
            || dp.instance_count > 1
            || room == 0
            || n <= room
            || dp.indirect.is_some()
        {
            return self.draw_part(g);
        }
        for first in (0..n).step_by(room as usize) {
            self.vertex_count = room.min(n - first);
            (self.dp.first_vertex, self.dp.index_base) = if isz != 0 {
                (dp.first_vertex, dp.index_base + first * isz)
            } else {
                (dp.first_vertex + first, dp.index_base)
            };
            self.bias = bias;
            self.draw_part(g);
        }
        (self.vertex_count, self.dp) = (n, dp);
    }

    fn draw_part(&mut self, g: &mut Out) {
        let (bias_c, bias_s) = (self.bias[0], self.bias[1]);
        self.bias = [0; 2];
        let Some(shift) = self.vert.and_then(record_shift) else {
            return;
        };
        if self.vertex_count == 0
            || self.sh[0].code.addr == 0
            || self.sh[1].code.addr == 0
            || self.frag.is_none()
        {
            return;
        }
        // An indirect draw may take the list's whole room: its kernel keeps it within.
        let tris = if self.dp.indirect.is_some() {
            self.setup_room_tris(shift)
        } else {
            self.vertex_count * self.dp.instance_count.max(1)
        };
        let l = &self.list;
        if l.n != 0
            && (shift != l.shift
                || l.tris + tris > self.setup_room_tris(shift)
                || l.n >= BORG_LIST_ENTRY_BYTES / 8 - 1)
        {
            self.flush(g);
        }
        if self.push_used && self.push_at == 0 {
            let a = g.alloc(PUSH_MAX_WORDS * 4, 4);
            for (i, &w) in self.push.iter().enumerate() {
                g.mem(a + 4 * i as u32, w);
            }
            self.push_at = a;
        }
        if self.list.n == 0 {
            (self.list.load, self.list.shift) = (self.dp.load, shift);
        }
        self.list.tris += tris;
        let [pc, fbase] = self.list_frag();
        if self.vtab_dirty || self.list.vtab_addr == 0 {
            let a = g.alloc((BORG_MAX_VATTRS + self.tex_n) * 64, 64);
            for s in 0..BORG_MAX_VATTRS {
                for w in 0..16 {
                    g.mem(
                        a + s * 64 + w * 4,
                        if w < 4 {
                            self.vtab[s as usize][w as usize]
                        } else {
                            0
                        },
                    );
                }
            }
            for k in 0..self.tex_n {
                for w in 0..16 {
                    g.mem(
                        a + (BORG_MAX_VATTRS + k) * 64 + w * 4,
                        self.tex_desc[k as usize][w as usize],
                    );
                }
            }
            (self.list.vtab_addr, self.vtab_dirty) = (a, false);
        }
        // Each draw reads the descriptors bound when it was recorded, so a new binding needs no new
        // list.
        if self.ftab_dirty || self.list.ftab_addr == 0 {
            // A fragment shader's constant data is a TEX at index BORG_VATTR_SLOT0 + CDATA_SLOT, as
            // in the global table: the copy reaches it then, the slots between stay unwritten.
            let cdata = self.vtab[BORGVK_CDATA_SLOT as usize];
            let ci = BORG_VATTR_SLOT0 + BORGVK_CDATA_SLOT;
            let nt = if cdata[0] != 0 {
                self.tex_n.max(ci + 1)
            } else {
                self.tex_n
            };
            let a = g.alloc(nt * 64 + self.samp_n * 16, 64);
            for k in 0..self.tex_n {
                for w in 0..16 {
                    g.mem(a + k * 64 + w * 4, self.tex_desc[k as usize][w as usize]);
                }
            }
            if cdata[0] != 0 {
                for w in 0..16 {
                    g.mem(
                        a + ci * 64 + w * 4,
                        if w < 4 { cdata[w as usize] } else { 0 },
                    );
                }
            }
            for k in 0..self.samp_n {
                for w in 0..4 {
                    g.mem(
                        a + nt * 64 + k * 16 + w * 4,
                        self.samp[k as usize][w as usize],
                    );
                }
            }
            (self.list.ftab_addr, self.list.ftab_samp, self.ftab_dirty) = (a, a + nt * 64, false);
        }
        let (ftex, fsamp) = (self.list.ftab_addr, self.list.ftab_samp);
        let (vs, fs) = (self.sh[0].code, self.sh[1].code);
        let mut st: Vec<[u32; 2]> = Vec::with_capacity(LIST_MAX_REGS);
        st.push([r!(seq_vert_addr), vs.addr]);
        st.push([r!(seq_vert_len), vs.n]);
        st.push([r!(seq_frag_addr), fbase + 4]);
        st.push([r!(frag_pc), pc]);
        st.push([r!(seq_frag_len), fs.n.min(63)]);
        st.push([r!(draw_vs_const), vs.consts]);
        st.push([r!(draw_fs_const), fs.consts]);
        st.push([r!(desc_flush), 0]);
        let root_i = st.len();
        st.push([r!(root), self.ls_base(1)]);
        st.push([r!(blend_cfg), self.st[0]]);
        st.push([r!(blend_const), self.st[1]]);
        if self.raster_valid {
            st.push([r!(stencil_cfg), self.st[2]]);
            st.push([r!(stencil_front), self.st[3]]);
            st.push([r!(stencil_back), self.st[4]]);
            st.push([r!(depth_cfg), self.st[5]]);
        }
        st.push([r!(cull_cfg), self.cull_cfg & 7]);
        st.push([r!(sample_mask_cfg), self.sample_cfg()]);
        st.push([r!(depth_bias_const), bias_c]);
        st.push([r!(depth_bias_slope), bias_s]);
        match self.vp {
            Some(v) => {
                for (f, val) in [
                    r!(viewport_sx),
                    r!(viewport_sy),
                    r!(viewport_ox),
                    r!(viewport_oy),
                    r!(depth_scale),
                    r!(depth_offset),
                    r!(scissor_x),
                    r!(scissor_y),
                ]
                .into_iter()
                .zip(v)
                {
                    st.push([f, val]);
                }
            }
            None => {
                st.push([r!(viewport_sx), self.half_w]);
                st.push([r!(viewport_sy), self.half_h]);
                st.push([r!(viewport_ox), self.half_w]);
                st.push([r!(viewport_oy), self.half_h]);
                st.push([r!(depth_scale), 1.0f32.to_bits()]);
                st.push([r!(depth_offset), 0]);
                st.push([r!(scissor_y), 0]);
            }
        }
        match self.vp.filter(|v| v[7] >> 26 & 1 != 0) {
            Some(v) => {
                let r = [
                    v[6] & 0x1FFF,
                    v[7] & 0x1FFF,
                    v[6] >> 13 & 0x1FFF,
                    v[7] >> 13 & 0x1FFF,
                ];
                let a = self.list.area.unwrap_or(r);
                self.list.area = Some([
                    a[0].min(r[0]),
                    a[1].min(r[1]),
                    a[2].max(r[2]),
                    a[3].max(r[3]),
                ]);
            }
            None => self.list.full = true,
        }
        let dp = self.dp;
        st.push([
            r!(draw_cfg),
            1 | dp.topology << 1
                | dp.index_type << 3
                | dp.restart << 5
                | shift << 6
                | dp.points << 10,
        ]);
        if self.list.state_addr == 0
            || self.list.state != st
            || self.list.table != dp.table
            || self.list.state_ftab != ftex
        {
            (self.list.state, self.list.table, self.list.state_ftab) = (st.clone(), dp.table, ftex);
            let at = g.alloc(16, 4);
            st[root_i][1] = Self::root_table(g, at, self.ls_base(1), ftex, fsamp, dp.table);
            self.list.blocks.push(st);
            self.list.state_addr = self.list.blocks.len() as u32;
        }
        let at = g.alloc(16, 4);
        let root = Self::root_table(
            g,
            at,
            self.ls_base(0),
            self.list.vtab_addr - BORG_VATTR_SLOT0 * 64,
            fsamp,
            dp.table,
        );
        let pr = [
            [r!(draw_vertex_count), self.vertex_count],
            [r!(draw_instance_count), dp.instance_count],
            [r!(draw_first_vertex), dp.first_vertex],
            [r!(draw_first_instance), dp.first_instance],
            [r!(draw_vertex_offset), dp.vertex_offset as u32],
            [r!(draw_index_base), dp.index_base],
            [r!(desc_flush), 0],
            [r!(root), root],
        ];
        let params = self.block(g, &pr);
        if let Some(mut k) = self.dp.indirect {
            (k[1], k[6]) = (params, self.setup_room_tris(shift));
            self.prepare.push(k);
        }
        self.list.block_of.push(self.list.state_addr - 1);
        self.list.params.push(params);
        self.list.n += 1;
    }

    fn trigger(&mut self, g: &mut Out, list: u32, load: u32) {
        let tc = self.tile_clear.take();
        // Cleared aspects do not load, and every tile of the area starts from the clear.
        let load = tc.map_or(load, |t| load & !(t.aspects | 8));
        // A resolve covers every tile.
        let (res, only) = self.resolve;
        let load = if res != [0; 4] { load & !8 } else { load };
        if res != [0; 4] {
            let regs = [
                r!(att_resolve0),
                r!(att_resolve1),
                r!(att_resolve2),
                r!(att_resolve3),
            ];
            for (o, v) in regs.into_iter().zip(res) {
                g.reg(o, v);
            }
            g.reg(r!(attach_ms), self.ms | (only as u32) << 1);
        }
        let cc_lo = (self.clear[2] as u32) << 16 | FP16_MAX_DEPTH;
        let cc_hi = (self.clear[0] as u32) << 16 | self.clear[1] as u32;
        g.reg(
            r!(seq_fb_base),
            if self.place[0] != 0 {
                self.place[0]
            } else {
                DRAM_SPI_BASE + DRAM_OUT_OFFSET
            },
        );
        let fb_tiles = self.fb_w >> 2;
        let (tw, th) = self.window();
        g.reg(r!(seq_tiles_per_row), tw);
        g.reg(r!(seq_tile_rows), th);
        g.reg(
            r!(fb_pitch),
            if self.pitch != 0 {
                self.pitch
            } else {
                fb_tiles
            },
        );
        g.reg(r!(seq_clear_lo), cc_lo);
        g.reg(r!(seq_clear_hi), cc_hi);
        g.reg(r!(seq_bin_base), self.bin_base);
        g.reg(r!(seq_bin_row_bytes), TBR_BIN_ROW_BYTES);
        g.reg(r!(seq_setup_base), self.setup_base);
        g.reg(r!(tile_bz), cc_lo);
        g.reg(r!(frag_pc), BORG_IMEM_FRAG_OFFSET);
        g.reg(r!(sample_mask_cfg), self.sample_cfg());
        g.reg(r!(tile_load), load);
        if let Some(t) = tc {
            g.reg(r!(seq_clear_hi), t.rg);
            g.reg(r!(seq_clear_lo), (t.b as u32) << 16 | FP16_MAX_DEPTH);
            self.clear_regs(g, t.plane, t.depth, t.words);
        }
        g.reg(r!(draw_cfg), 1 | self.list.shift << 6);
        for &[o, v] in &self.list.shared {
            g.reg(o, v);
        }
        g.reg(r!(render_list), list);
        // Attachments 1-3 load unless cleared.
        let cleared = tc.map_or(0, |t| t.extras);
        g.reg(
            r!(att_cfg),
            if self.natt > 1 {
                (self.natt - 1) | (7 & !cleared) << 2
            } else {
                0
            },
        );
        if let Some(t) = tc {
            let regs = [
                [
                    r!(att_clear_rg1),
                    r!(att_clear_ba1),
                    r!(att_clear_ext1),
                    r!(att_clear_w2_1),
                    r!(att_clear_w3_1),
                ],
                [
                    r!(att_clear_rg2),
                    r!(att_clear_ba2),
                    r!(att_clear_ext2),
                    r!(att_clear_w2_2),
                    r!(att_clear_w3_2),
                ],
                [
                    r!(att_clear_rg3),
                    r!(att_clear_ba3),
                    r!(att_clear_ext3),
                    r!(att_clear_w2_3),
                    r!(att_clear_w3_3),
                ],
            ];
            for k in (0..3).filter(|k| t.extras >> k & 1 != 0) {
                for (o, v) in regs[k].into_iter().zip(t.extra[k]) {
                    g.reg(o, v);
                }
            }
        }
        if self.natt > 1 {
            g.reg(r!(att_format), self.att_fmt);
            for (k, reg) in [r!(att_base1), r!(att_base2), r!(att_base3)]
                .into_iter()
                .enumerate()
            {
                let a = if self.place[3 + k] != 0 {
                    self.place[3 + k]
                } else {
                    BORG_ATT_SPI + k as u32 * BORG_ATT_STRIDE
                };
                g.reg(reg, a);
            }
        }
        // With KEEP (bit 3) a tile no draw can change is left alone: only the scissors' tiles
        // render.
        let rows = self.fb_h >> 2;
        let b = match (
            tc,
            self.list.area.filter(|_| load & 8 != 0 && !self.list.full),
        ) {
            (Some(t), _) => [
                t.tiles[0],
                t.tiles[1],
                t.tiles[2].min(fb_tiles),
                t.tiles[3].min(rows),
            ],
            (_, Some(a)) => [
                a[0] >> 2,
                a[1] >> 2,
                ((a[2] + 3) >> 2).min(fb_tiles),
                ((a[3] + 3) >> 2).min(rows),
            ],
            _ => [0, 0, fb_tiles, rows],
        };
        g.op(&[TILES, fb_tiles, rows, tw, th, b[0], b[1], b[2], b[3]]);
        g.reg(r!(render_list), 0);
        if res != [0; 4] {
            for o in [
                r!(att_resolve0),
                r!(att_resolve1),
                r!(att_resolve2),
                r!(att_resolve3),
            ] {
                g.reg(o, 0);
            }
            g.reg(r!(attach_ms), self.ms);
        }
        if tc.is_some() {
            self.clear_regs(g, 0xff00, 65504f32.to_bits(), [0; 3]);
        }
    }

    /// PLANE_CLEAR, CLEAR_DEPTH and attachment 0's RAW64 and RAW128 clear words.
    fn clear_regs(&self, g: &mut Out, plane: u32, depth: u32, words: [u32; 3]) {
        g.reg(r!(plane_clear), plane);
        g.reg(r!(clear_depth), depth);
        let regs = [r!(att_clear_ext0), r!(att_clear_w2_0), r!(att_clear_w3_0)];
        for (o, w) in regs.into_iter().zip(words) {
            g.reg(o, w);
        }
    }

    /// A clear no draw took: an empty list renders it.
    fn clear_only(&mut self, g: &mut Out) {
        if self.tile_clear.is_some() {
            let list = g.empty_list();
            self.trigger(g, list, self.dp.load);
        }
    }

    /// The list: each draw's state and parameter block, then the end.
    /// A register every block sets to the same value is written once before the trigger: a draw
    /// switch plays fewer. DESC_FLUSH is a strobe, ROOT differs from the params block's.
    fn write_blocks(&mut self, g: &mut Out) -> u32 {
        let blocks = std::mem::take(&mut self.list.blocks);
        let keep = |&[o, _]: &[u32; 2]| o == r!(desc_flush) || o == r!(root);
        let shared: Vec<[u32; 2]> = blocks[0]
            .iter()
            .copied()
            .filter(|p| !keep(p) && blocks.iter().all(|b| b.contains(p)))
            .collect();
        let addrs: Vec<u32> = blocks
            .iter()
            .map(|b| {
                let own: Vec<[u32; 2]> =
                    b.iter().copied().filter(|p| !shared.contains(p)).collect();
                self.block(g, &own)
            })
            .collect();
        let list = g.alloc(self.list.n * 8 + 8, 4);
        for (k, (&b, &p)) in self.list.block_of.iter().zip(&self.list.params).enumerate() {
            g.mem(list + k as u32 * 8, addrs[b as usize]);
            g.mem(list + k as u32 * 8 + 4, p);
        }
        g.mem(list + self.list.n * 8, 0);
        g.mem(list + self.list.n * 8 + 4, 0);
        self.list.shared = shared;
        list
    }

    pub fn flush(&mut self, g: &mut Out) {
        if self.list.n == 0 {
            return;
        }
        let list = self.write_blocks(g);
        self.trigger(g, list, self.list.load);
        self.list_reset();
        if self.occ.0 {
            g.op(&[OCC, self.occ.1]);
        }
    }

    /// One command; false when it is malformed.
    pub fn apply(&mut self, g: &mut Out, c: &Cmd) -> bool {
        if matches!(
            c,
            Cmd::TexChunk(..)
                | Cmd::Target(..)
                | Cmd::Pass(..)
                | Cmd::Att(..)
                | Cmd::Occ(..)
                | Cmd::Place(..)
                | Cmd::Clear(..)
        ) {
            self.flush(g);
        }
        match c {
            &Cmd::Shader(stage, code) => {
                if stage > 1 || code.addr == 0 {
                    return false;
                }
                self.stage_shader(stage as usize, code);
            }
            Cmd::Push(off, words) => {
                let (off, nw) = (*off, words.len() as u32);
                if nw < 1
                    || nw > PUSH_MAX_WORDS
                    || off >= PUSH_MAX_WORDS
                    || nw > PUSH_MAX_WORDS - off
                {
                    return false;
                }
                let nw = nw.min(BORG_PUSH_CONST_MAX_WORDS - off);
                self.push[off as usize..(off + nw) as usize].copy_from_slice(&words[..nw as usize]);
                (self.push_used, self.push_at) = (true, 0);
            }
            // Blend, stencil and depth state go into the lists' state blocks.
            &Cmd::Blend(cfg, k) => (self.st[0], self.st[1]) = (cfg, k),
            Cmd::State(s) => {
                self.cull_cfg = s[4];
                self.st[2..6].copy_from_slice(&s[..4]);
                self.raster_valid = true;
            }
            Cmd::Viewport(f, sc) => {
                let v = [
                    f[2] / 2.0,
                    f[3] / 2.0,
                    f[0] + f[2] / 2.0,
                    f[1] + f[3] / 2.0,
                    f[5] - f[4],
                    f[4],
                ];
                let [x0, y0, x1, y1] = *sc;
                if x0 > x1 || y0 > y1 || x1 > 4096 || y1 > 4096 {
                    return false;
                }
                let b = v.map(f32::to_bits);
                self.vp = Some([
                    b[0],
                    b[1],
                    b[2],
                    b[3],
                    b[4],
                    b[5],
                    x0 | x1 << 13,
                    y0 | y1 << 13 | 1 << 26,
                ]);
            }
            &Cmd::Occ(on, off) => {
                self.occ = (on, off);
                if on {
                    g.op(&[OCC_BEGIN, off]);
                }
                g.reg(r!(occ_ctrl), if on { 3 } else { 0 });
            }
            &Cmd::Bias(k, s) => self.bias = [k, s],
            Cmd::Target(f, clear) => {
                let Some((fmt, srgb)) = wire_format(*f) else {
                    return false;
                };
                if fmt != self.flush_format || srgb != self.srgb {
                    (self.flush_format, self.srgb) = (fmt, srgb);
                    self.apply_layout(g);
                }
                self.clear = [0, 1, 2].map(|k| f32_to_fp16(clear[k].to_bits()));
            }
            Cmd::Att(n, f) => {
                if *n < 1 || *n > 4 {
                    return false;
                }
                let mut att = 0;
                for k in 0..3 {
                    let Some((fmt, srgb)) = wire_format(f[k]) else {
                        return false;
                    };
                    att |= fmt << (3 * k) | srgb << (9 + k);
                }
                (self.natt, self.att_fmt) = (*n as u32, att);
            }
            Cmd::Place(at, pitch) => {
                self.place = *at;
                self.pitch = *pitch;
                if self.pitch > 4095 {
                    return false;
                }
                self.apply_layout(g);
                if self.place[1] != 0 {
                    g.reg(r!(flush_zb_base), self.place[1]);
                }
                if self.place[2] != 0 {
                    g.reg(r!(flush_sb_base), self.place[2]);
                }
            }
            &Cmd::Pass(f, flags) => {
                let Some((fmt, srgb)) = wire_format(f) else {
                    return false;
                };
                if flags > 63 {
                    return false;
                }
                let (nocolor, ms) = ((flags >> 3 & 1) as u32, (flags >> 4 & 1) as u32);
                if fmt != self.flush_format
                    || srgb != self.srgb
                    || nocolor != self.nocolor
                    || ms != self.ms
                {
                    (self.flush_format, self.srgb, self.nocolor, self.ms) =
                        (fmt, srgb, nocolor, ms);
                    self.apply_layout(g);
                }
                let pl = |k: usize, fixed: u32, b: &Self| {
                    if b.place[k] != 0 { b.place[k] } else { fixed }
                };
                g.reg(
                    r!(flush_zb_base),
                    if flags & 1 != 0 {
                        pl(1, BORG_ZB_SPI, self)
                    } else {
                        0
                    },
                );
                g.reg(
                    r!(flush_sb_base),
                    if flags & 2 != 0 {
                        pl(2, BORG_SB_SPI, self)
                    } else {
                        0
                    },
                );
                g.reg(
                    r!(depth_format),
                    (flags >> 2 & 1) as u32 | ((flags >> 5 & 1) as u32) << 1,
                );
                g.reg(r!(attach_ms), self.ms);
            }
            &Cmd::Vattr([slot, fmt, base, count, stride, swz]) => {
                if slot >= BORG_MAX_VATTRS
                    || fmt == 0
                    || fmt > 51
                    || count < 1
                    || count > 4096 * 4096
                    || stride == 0
                    || stride > 16
                {
                    return false;
                }
                let rows = count.div_ceil(4096);
                let w1 = 4095 | (rows - 1) << 16 | 1 << 28 | 1 << 30;
                let words = [base, w1, fmt << 14 | (swz & 0xFFF0_0000), stride << 12];
                if self.vtab[slot as usize] != words {
                    self.vtab[slot as usize] = words;
                    self.vtab_dirty = true;
                    self.ftab_dirty |= slot == BORGVK_CDATA_SLOT;
                }
            }
            Cmd::Draw(d) => {
                if d.topology > 2 || d.index_type > 2 || d.restart > 255 {
                    return false;
                }
                let (p3, w) = (d.restart, d.words);
                let load = p3 >> 1 & 15;
                self.dp = DrawParams {
                    topology: d.topology,
                    index_type: d.index_type,
                    restart: p3 & 1,
                    load: if load == 1 { 9 } else { load },
                    push_stage: p3 >> 5 & 3,
                    points: p3 >> 7 & 1,
                    instance_count: w[1],
                    first_vertex: w[2],
                    first_instance: w[3],
                    vertex_offset: w[4] as i32,
                    index_base: if d.index_type != 0 { w[5] } else { 0 },
                    ubo_base: w[6].saturating_sub(1),
                    table: w[7].saturating_sub(1),
                    indirect: d.indirect,
                };
                self.vertex_count = w[0];
                (self.tex_slot, self.samp_slot, self.tex_base) = (0, 0, 0);
            }
            Cmd::TexLevels(l) => self.tex_lvl = *l,
            &Cmd::ClearPass(planes, depth) => {
                self.flush(g);
                g.reg(r!(plane_clear), planes);
                g.reg(r!(clear_depth), depth);
                let list = g.empty_list();
                self.trigger(g, list, 0);
                // The draws' passes clear to opaque and FP16_MAX_DEPTH, as before CLEAR_DEPTH was
                // written.
                g.reg(r!(plane_clear), 0xff00);
                g.reg(r!(clear_depth), 65504f32.to_bits());
            }
            &Cmd::TexSlot(t, s, base) => {
                if t as u32 >= TEX_SLOTS
                    || s as u32 >= TEX_SLOTS
                    || base & 255 != 0
                    || base >= TEXEL_BYTES
                {
                    return false;
                }
                (self.tex_slot, self.samp_slot, self.tex_base) = (t as u32, s as u32, base);
            }
            Cmd::TexChunk(off, data, d3, samp) => {
                let (off, nb) = (*off, data.len() as u32);
                if nb > BORGVK_TEXG_CHUNK || off & 3 != 0 || self.tex_base + off + nb > TEXEL_BYTES
                {
                    return false;
                }
                if (d3[1] >> 10) & 15 == 0 {
                    self.tex_lvl = [0; 12];
                }
                let mut d = [0u32; 16];
                d[0] = TEXEL_BASE + self.tex_base;
                d[1..4].copy_from_slice(d3);
                d[4..].copy_from_slice(&self.tex_lvl);
                self.tex_desc_store(&d);
                self.sampler_store(samp);
                for i in (0..nb).step_by(4) {
                    g.mem(TEXEL_BASE + self.tex_base + off + i, word(data, i as usize));
                }
            }
            Cmd::TexDesc(d, samp) => {
                self.tex_desc_store(d);
                self.sampler_store(samp);
            }
            &Cmd::Clear(t) => self.tile_clear = Some(t),
            &Cmd::Resolve(r, only) => {
                if r.iter().any(|&a| a & 0xC != 0) {
                    return false;
                }
                self.resolve = (r, only);
            }
            &Cmd::LoadPass(load) => {
                if load > 7 {
                    return false;
                }
                self.flush(g);
                let list = g.empty_list();
                self.trigger(g, list, load);
            }
        }
        true
    }
}

const MEM: u32 = 0;
const REG: u32 = 1;
const TILES: u32 = 2;
/// The device's bin table, in tiles; hardware without the register has 4096.
pub static BIN_TILES: AtomicU32 = AtomicU32::new(4096);
/// The most triangles a list holds.
const LIST_MAX_TRIS: u32 = 60000;
const OCC_BEGIN: u32 = 3;
const OCC: u32 = 4;

/// What the builder writes, kept with the command buffer: registers, the renders of the tile
/// windows, the occlusion counts and the texels of textures copied at submit.
pub struct Prog {
    buf: VkBuf,
    at: u32,
    run: Vec<u32>,
    pub ok: bool,
    /// The indirect draws' kernel words (borgvk_meta_indirect_fs).
    pub prepare: Vec<[u32; 7]>,
}

// Shared only to be read, by the threads of the strips.
unsafe impl Sync for Prog {}

/// Where the builder writes: lists, blocks and tables into device memory, registers and renders
/// into the program.
pub struct Out<'a> {
    prog: &'a mut Prog,
    arena: &'a mut Arena,
}

impl Out<'_> {
    /// Device memory for the lists; a program without it does not run.
    fn alloc(&mut self, bytes: u32, align: u32) -> u32 {
        self.arena.alloc(bytes, align).unwrap_or_else(|| {
            self.prog.ok = false;
            0
        })
    }

    fn mem(&mut self, addr: u32, v: u32) {
        match self.arena.host(addr) {
            Some(p) => unsafe { p.cast::<u32>().write_unaligned(v) },
            None => self.prog.mem(addr, v),
        }
    }

    fn reg(&mut self, off: u32, v: u32) {
        self.prog.reg(off, v);
    }

    fn op(&mut self, w: &[u32]) {
        self.prog.op(w);
    }

    fn empty_list(&mut self) -> u32 {
        let a = self.alloc(8, 4);
        self.mem(a, 0);
        self.mem(a + 4, 0);
        a
    }
}

impl Prog {
    fn put(&mut self, w: &[u32]) {
        self.ok &= self
            .buf
            .extend(unsafe { std::slice::from_raw_parts(w.as_ptr().cast(), w.len() * 4) });
    }

    fn end_mem(&mut self) {
        if !self.run.is_empty() {
            let run = std::mem::take(&mut self.run);
            self.put(&[MEM, self.at, run.len() as u32]);
            self.put(&run);
        }
    }

    fn mem(&mut self, addr: u32, v: u32) {
        if !self.run.is_empty() && addr != self.at + 4 * self.run.len() as u32 {
            self.end_mem();
        }
        if self.run.is_empty() {
            self.at = addr;
        }
        self.run.push(v);
    }

    fn reg(&mut self, off: u32, v: u32) {
        self.op(&[REG, off, v]);
    }

    fn op(&mut self, w: &[u32]) {
        self.end_mem();
        self.put(w);
    }

    /// The program as command processor words: registers as REGS, each render as RUN_PASS, each
    /// occlusion count added to its query's word. Its memory words are the host's (`write_mem`).
    pub fn stream(&self) -> Vec<u32> {
        let b = self.buf.as_slice();
        let w = |i: usize| le32(&b[4 * i..]);
        let (mut out, mut regs) = (crate::cp::Words::default(), Vec::new());
        let (mut i, mut list) = (0, 0);
        while 4 * i < b.len() {
            match w(i) {
                MEM => i += 3 + w(i + 2) as usize,
                // RUN_PASS writes RENDER_LIST, and 0 after the pass.
                REG if w(i + 1) == r!(render_list) => {
                    list = w(i + 2);
                    i += 3;
                }
                REG => {
                    regs.push([w(i + 1), w(i + 2)]);
                    i += 3;
                }
                TILES => {
                    out.regs(&std::mem::take(&mut regs));
                    out.run_pass(
                        list,
                        w(i + 3).max(1),
                        w(i + 4).max(1),
                        [w(i + 5), w(i + 6), w(i + 7), w(i + 8)],
                    );
                    i += 9;
                }
                OCC_BEGIN => i += 2,
                _ => {
                    out.regs(&std::mem::take(&mut regs));
                    out.write_reg(w(i + 1), r!(occ_count), true);
                    regs.push([r!(occ_ctrl), 3]);
                    i += 2;
                }
            }
        }
        out.regs(&regs);
        out.0
    }

    /// The memory words the program writes, on `g`; whether there are any.
    pub fn write_mem(&self, g: Option<&mut dyn Gpu>) -> bool {
        let b = self.buf.as_slice();
        let w = |i: usize| le32(&b[4 * i..]);
        let (mut i, mut any, mut g) = (0, false, g);
        while 4 * i < b.len() {
            match w(i) {
                MEM => {
                    let (a, m) = (w(i + 1), w(i + 2) as usize);
                    if let Some(g) = g.as_deref_mut() {
                        (0..m).for_each(|j| g.mem(a + 4 * j as u32, w(i + 3 + j)));
                    }
                    any = true;
                    i += 3 + m;
                }
                TILES => i += 9,
                REG => i += 3,
                _ => i += 2,
            }
        }
        any
    }

    /// Replays on `g`: each occlusion count's word and the count.
    pub fn run(&self, g: &mut dyn Gpu) -> Vec<(u32, u32)> {
        let b = self.buf.as_slice();
        let w = |i: usize| le32(&b[4 * i..]);
        let (mut i, mut occ, mut counts) = (0, 0u32, Vec::new());
        let mut win = 0u32;
        while 4 * i < b.len() {
            match w(i) {
                MEM => {
                    let (a, m) = (w(i + 1), w(i + 2) as usize);
                    for j in 0..m {
                        g.mem(a + 4 * j as u32, w(i + 3 + j));
                    }
                    i += 3 + m;
                }
                REG => {
                    g.reg(w(i + 1), w(i + 2));
                    i += 3;
                }
                TILES => {
                    let (tw, th) = (w(i + 3).max(1), w(i + 4).max(1));
                    // The tiles to render: [x0, y0) to [x1, y1), the windows that cover them.
                    let (x0, y0, x1, rows) = (w(i + 5), w(i + 6), w(i + 7), w(i + 8));
                    // More than one window: the first writes the box cache, the others skip what
                    // misses them.
                    let many = rows.saturating_sub(y0).div_ceil(th)
                        * x1.saturating_sub(x0).div_ceil(tw)
                        > 1;
                    let mut box_mode = if many { 1 } else { 0 };
                    for wy in (y0..rows).step_by(th as usize) {
                        for wx in (x0..x1).step_by(tw as usize) {
                            let mode = box_mode;
                            box_mode = if many { 2 } else { 0 };
                            win += 1;
                            g.reg(r!(seq_tiles_per_row), (x1 - wx).min(tw));
                            g.reg(r!(seq_tile_rows), (rows - wy).min(th) | mode << 12);
                            g.reg(r!(fb_origin), wx | wy << 16);
                            let t0 = std::time::Instant::now();
                            g.reg(r!(seq_trigger), 1);
                            g.wait(r!(seq_trigger), 1, 1);
                            crate::stats::WINDOWS
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if crate::hw::env_set("BORGVK_PERF") {
                                let _s = crate::stats::Span::new(crate::stats::Kind::Perf);
                                // total, frag, flush, stall, dma (32 bits: the time covers a wrap)
                                let ops: Vec<_> = (0..5)
                                    .map(|j| (None, r!(perf_total) + 4 * j))
                                    .chain(
                                        (0..25)
                                            .map(|j| (Some([r!(perf_issue), j]), r!(perf_issue))),
                                    )
                                    .collect();
                                let v = g.reads(&ops);
                                let (p, q) = v.split_at(5);
                                // issued, waits (reg, branch, drain, empty, unit), drains, then
                                // issued/active per program: fragment, vertex or compute, setup,
                                // raster; FSM states; sampler requests and cycles per phase:
                                // descriptors, LOD, lane setup, level offset, tap address, fetch,
                                // filter, answer
                                eprintln!(
                                    "[perf] win {win} at {wx},{wy} mode {mode} \
                                    {:?} ms {} issue {:?}",
                                    p,
                                    t0.elapsed().as_millis(),
                                    q
                                );
                            }
                        }
                    }
                    g.wait(r!(status), STATUS_REG_T__IDLE_bm, STATUS_REG_T__IDLE_bm);
                    i += 9;
                }
                OCC_BEGIN => {
                    occ = 0;
                    i += 2;
                }
                _ => {
                    occ = occ.wrapping_add(g.read(r!(occ_count)));
                    counts.push((w(i + 1), occ));
                    g.reg(r!(occ_ctrl), 3);
                    i += 2;
                }
            }
        }
        counts
    }
}

/// The open batch: its commands not yet built, the last draw state sent, its lists and its corpus
/// key.
pub struct Batch {
    lists: Option<(Builder, Prog)>,
    pub pending: Vec<Cmd>,
    pub sent: Vec<Cmd>,
    key: u64,
    pub stages: Vec<crate::host::Stage>, // the planes it renders staged
}

impl Batch {
    pub fn new() -> Box<Self> {
        Box::new(Batch {
            lists: None,
            pending: Vec::new(),
            sent: Vec::new(),
            key: BORGVK_CORPUS_SEED as u64,
            stages: Vec::new(),
        })
    }

    /// The pending commands into the lists of a `w` x `h` pass, in a buffer from `alloc` and
    /// device memory from `arena`; without a size the pass is not rendered.
    pub fn build(
        &mut self,
        size: Option<(u32, u32)>,
        alloc: *const VkAllocationCallbacks,
        arena: &mut Arena,
    ) {
        if crate::corpus::borgvk_corpus_on() {
            self.key = self.pending.iter().fold(self.key, |h, c| {
                crate::corpus::hash(h, format!("{c:?}").as_bytes())
            });
        }
        if let (None, Some((w, h))) = (&self.lists, size) {
            let (mut b, mut g) = (
                Builder::new(),
                Prog {
                    buf: unsafe { VkBuf::new(alloc) },
                    at: 0,
                    run: Vec::new(),
                    ok: true,
                    prepare: Vec::new(),
                },
            );
            b.init(
                &mut Out {
                    prog: &mut g,
                    arena: &mut *arena,
                },
                w,
                h,
            );
            self.lists = Some((b, g));
        }
        if let Some((b, prog)) = self.lists.as_mut() {
            let g = &mut Out { prog, arena };
            for c in &self.pending {
                if b.apply(g, c) && matches!(c, Cmd::Draw(_)) {
                    b.draw(g);
                }
            }
        }
        self.pending.clear();
    }

    pub fn end(self, arena: &mut Arena) -> (Option<Prog>, u64) {
        let prog = self.lists.map(|(mut b, mut prog)| {
            let g = &mut Out {
                prog: &mut prog,
                arena,
            };
            b.flush(g);
            b.clear_only(g);
            prog.end_mem();
            prog.prepare = std::mem::take(&mut b.prepare);
            prog
        });
        (prog, self.key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_rounds_like_the_firmware() {
        assert_eq!(f32_to_fp16(1.0f32.to_bits()), 0x3C00);
        assert_eq!(f32_to_fp16(65504.0f32.to_bits()), 0x7BFF);
        assert_eq!(f32_to_fp16(1e9f32.to_bits()), 0x7BFF);
        assert_eq!(f32_to_fp16(6e-8f32.to_bits()), 1);
    }

    #[test]
    fn bytes_survive_fp16() {
        for v in 0..=255u8 {
            assert_eq!(crate::clear::quantize8(fp16_of_byte(v)), Some(v));
        }
    }

    #[test]
    fn srgb_codes_survive_fp16() {
        // SrgbCodec.encode rounds the sRGB value of the FP16 to the nearest code.
        let f64_of = |h: u16| {
            let (e, m) = ((h >> 10 & 31) as i32, (h & 1023) as f64);
            if e == 0 {
                m * 2f64.powi(-24)
            } else {
                (1024.0 + m) * 2f64.powi(e - 25)
            }
        };
        for v in 0..=255u8 {
            let l = f64_of(fp16_of_srgb(v));
            let s = if l <= 0.0031308 {
                12.92 * l
            } else {
                1.055 * l.powf(1.0 / 2.4) - 0.055
            };
            assert_eq!((s * 255.0).round() as u8, v);
        }
    }

    #[test]
    fn blob_header() {
        // Two instructions and 3 varyings.
        let mut b = vec![2, 0, 3, 0];
        b.extend([0; 8]);
        assert_eq!((blob_instrs(&b), blob_varyings(&b)), (2, Some(3)));
        assert!(blob_varyings(&b[..b.len() - 1]).is_none());
    }

    #[test]
    fn words_pad_with_zeros() {
        assert_eq!(word(&[1, 2, 3, 4, 5], 0), 0x0403_0201);
        assert_eq!(word(&[1, 2, 3, 4, 5], 4), 5);
    }

    #[test]
    fn a_program_as_command_processor_words() {
        let mut p = Prog {
            buf: unsafe { VkBuf::new(std::ptr::null()) },
            at: 0,
            run: Vec::new(),
            ok: true,
            prepare: Vec::new(),
        };
        p.mem(0x100, 7);
        p.reg(r!(seq_fb_base), 5);
        p.reg(r!(render_list), 0x2000);
        p.op(&[OCC_BEGIN, 0x3000]);
        p.op(&[TILES, 16, 8, 4, 0, 0, 0, 16, 8]);
        p.reg(r!(render_list), 0);
        p.op(&[OCC, 0x3000]);
        p.end_mem();
        let (regs, pass, add) = (crate::cp::REGS, crate::cp::RUN_PASS, crate::cp::WRITE_MEM);
        assert_eq!(
            p.stream(),
            [
                regs | 3 << 16,
                1,
                r!(seq_fb_base),
                5,
                pass | 4 << 16,
                0x2000,
                4 | 1 << 16,
                0,
                16 | 8 << 16,
                add | 6 << 8 | 2 << 16,
                0x3000,
                r!(occ_count),
                regs | 3 << 16,
                1,
                r!(occ_ctrl),
                3
            ]
        );
        assert!(p.write_mem(None));
    }

    #[test]
    fn record_shifts() {
        assert_eq!(record_shift(0), Some(8));
        assert_eq!(record_shift(16), Some(9));
        assert_eq!(record_shift(200), None);
    }
}
