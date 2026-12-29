// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! Transfers on Borg's copy engine (docs/B16_copy_engine.md): a command's copies and fills as one
//! copy list, run by the command processor in order with the passes.

use crate::arena::Arena;
use crate::ffi::*;
use crate::image::Image;

const ENTRIES: usize = 1023;
const DATA_BYTES: usize = 0x10000;

/// One side of a copy: linear rows or Borg's 4x4 tiles, pitch per row or row of tiles.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Side {
    pub base: u64,
    pub pitch: u64,
    pub slice: u64,
    pub tiled: bool,
    pub x0: u32,
    pub y0: u32,
}

impl Side {
    pub fn linear(base: u64, pitch: u64, slice: u64) -> Self {
        Side {
            base,
            pitch,
            slice,
            ..Default::default()
        }
    }

    /// Byte `b` of texel `x, y` of slice `z`, as the engine computes it.
    #[cfg(test)]
    pub fn at(&self, lbs: u32, [x, y, z]: [u32; 3], b: u32) -> u64 {
        let bs = 1u64 << lbs;
        let s = self.base + z as u64 * self.slice;
        if self.tiled {
            let (u, v) = ((self.x0 + x) as u64, (self.y0 + y) as u64);
            s + (v >> 2) * self.pitch
                + (u >> 2) * 16 * bs
                + ((u & 3) | (v & 3) << 2) * bs.min(8)
                + (b as u64 >> 3) * 128
                + (b as u64 & 7)
        } else {
            s + y as u64 * self.pitch + x as u64 * bs + b as u64
        }
    }

    /// The bytes it spans, [first, end), with room to spare.
    fn span(&self, lbs: u32, [w, h, d]: [u32; 3]) -> (u64, u64) {
        let last = self.base + (d as u64 - 1) * self.slice;
        let end = if self.tiled {
            let tiles = ((self.x0 + w) as u64).div_ceil(4) * (16 << lbs);
            last + ((self.y0 + h) as u64).div_ceil(4) * self.pitch.max(tiles)
        } else {
            last + (h as u64 - 1) * self.pitch + ((w as u64) << lbs)
        };
        (self.base, end)
    }
}

/// A copy or fill of `extent` texels of 2^`lbs` bytes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Copy {
    pub lbs: u32,
    pub src: Side,
    pub dst: Side,
    pub extent: [u32; 3],
    pub fill: Option<[u32; 4]>,
}

impl Copy {
    /// Its list entry; None when the engine cannot take it: a dimension over 65535, an address
    /// past 32 bits, a word texel off a word or a halfword one off a halfword.
    pub fn entry(&self) -> Option<[u32; 16]> {
        let u = |v: u64| u32::try_from(v).ok();
        let a = (1u64 << self.lbs.min(2)) - 1;
        let sides: &[Side] = if self.fill.is_some() {
            &[self.dst]
        } else {
            &[self.src, self.dst]
        };
        if self.lbs > 4
            || self.extent.iter().any(|&e| e == 0 || e > 0xFFFF)
            || sides.iter().any(|s| {
                (s.base | s.pitch | s.slice) & a != 0
                    || s.span(self.lbs, self.extent).1 > u32::MAX as u64
                    || s.x0 > 3
                    || s.y0 > 3
            })
        {
            return None;
        }
        let (s, d) = (self.src, self.dst);
        let ctrl = 1 << 31
            | self.lbs
            | (s.tiled as u32) << 3
            | (d.tiled as u32) << 4
            | (self.fill.is_some() as u32) << 5
            | s.x0 << 8
            | s.y0 << 10
            | d.x0 << 12
            | d.y0 << 14;
        let f = self.fill.unwrap_or_default();
        let [w, h, n] = self.extent;
        Some([
            ctrl,
            w | h << 16,
            n,
            u(s.base)?,
            u(s.pitch)?,
            u(s.slice)?,
            u(d.base)?,
            u(d.pitch)?,
            u(d.slice)?,
            f[0],
            f[1],
            f[2],
            f[3],
            0,
            0,
            0,
        ])
    }
}

/// Whether `f`'s depth is D24, which its plane holds as FP32.
pub fn is_d24(f: VkFormat) -> bool {
    matches!(
        f,
        VK_FORMAT_X8_D24_UNORM_PACK32 | VK_FORMAT_D24_UNORM_S8_UINT
    )
}

/// The plane an aspect lives in and its blocks: colour, depth and stencil; D24 depth's bytes are
/// its plane's FP32, not the format's.
pub fn plane(
    img: &Image,
    aspect: VkImageAspectFlags,
) -> Option<(usize, borg_layout::image::Blocks)> {
    use crate::texels::Planes;
    let f = img.vk.format;
    let p = match (aspect, crate::texels::tiled_of(img).map(|t| t.1)) {
        (VK_IMAGE_ASPECT_COLOR_BIT, None | Some(Planes::Color)) => 0,
        (VK_IMAGE_ASPECT_DEPTH_BIT, Some(Planes::Depth { .. })) => 0,
        (VK_IMAGE_ASPECT_STENCIL_BIT, Some(Planes::Depth { stencil: true, .. })) => 1,
        (VK_IMAGE_ASPECT_STENCIL_BIT, Some(Planes::Stencil)) => 0,
        _ => return None,
    };
    Some((p, crate::image::aspect_blocks(f, aspect)))
}

/// Block `[x, y]` of `level` in the layer (or the 3D slice) `layer` of an image in device memory,
/// one sample, as a copy's side; the step to the next layer or slice; the block bytes.
pub fn image_side(
    img: &Image,
    aspect: VkImageAspectFlags,
    level: u32,
    layer: u32,
    [x, y]: [u32; 2],
) -> Option<(Side, u32)> {
    let (p, b) = plane(img, aspect)?;
    if b.bd > 1 || img.vk.samples > 1 || !img.backed() {
        return None;
    }
    let gpu = img.memory().map(|m| m.gpu as u64).filter(|&g| g != 0)? + img.offset;
    let is3d = img.vk.image_type == VK_IMAGE_TYPE_3D;
    let bs = b.bs as u64;
    let side = match crate::texels::tiled_of(img) {
        Some((t, _)) => {
            if b.bw > 1 || b.bh > 1 {
                return None;
            }
            let (l, z) = if is3d { (0, layer) } else { (layer, 0) };
            let at = |l: u32, z: u32| t.texel(p, level, l, [x & !3, y & !3, z], 0);
            let w = img.vk.extent.width.checked_shr(level).unwrap_or(0).max(1);
            Side {
                base: gpu + at(l, z),
                pitch: w.div_ceil(4) as u64 * 16 * bs,
                slice: if is3d {
                    at(0, z + 1) - at(0, z)
                } else {
                    t.layer_size(p)
                },
                tiled: true,
                x0: x & 3,
                y0: y & 3,
            }
        }
        None => {
            let s = crate::image::shape(img);
            let (off, stride) = s.level_offset(level, layer, b);
            let row = stride as u64 * bs;
            Side::linear(
                gpu + off + y as u64 * row + x as u64 * bs,
                row,
                s.level_offset(level, layer + 1, b).0 - off,
            )
        }
    };
    Some((side, b.bs))
}

/// Whether a simulator or the board runs the transfers.
pub fn enabled() -> bool {
    crate::hw::env_set("BORGVK_SIM_DIRECT") || crate::hw::enabled()
}

/// A command's copies as one copy list; `data` what the sources of the copies that read it point
/// into from offset 0.
pub struct List {
    entries: Vec<[u32; 16]>,
    data: Vec<u8>,
    reads: Vec<bool>, // the copy reads the data
}

impl List {
    /// None when the engine does not take one of the copies.
    pub fn new(copies: &[Copy], data: &[u8]) -> Option<Self> {
        if !enabled() || copies.is_empty() || copies.len() > ENTRIES || data.len() > DATA_BYTES {
            return None;
        }
        let entries = copies
            .iter()
            .map(|c| c.entry())
            .collect::<Option<Vec<_>>>()?;
        let reads = copies
            .iter()
            .map(|c| !data.is_empty() && c.fill.is_none())
            .collect();
        Some(List {
            entries,
            data: data.to_vec(),
            reads,
        })
    }

    /// The list into the ring, after the commands it holds; whether it went in.
    pub fn push(&self) -> bool {
        crate::host::ring_arena(|a| {
            let data = if self.data.is_empty() {
                0
            } else {
                let Some(at) = a.alloc(self.data.len() as u32, 4) else {
                    return false;
                };
                a.write(at, &self.data);
                at
            };
            let mut e = self.entries.clone();
            e.iter_mut()
                .zip(&self.reads)
                .filter(|(_, &r)| r)
                .for_each(|(e, _)| e[3] += data);
            place(a, &e).is_some_and(|at| push(a, at))
        })
    }
}

/// Entries into device memory as a list, its end after them: the list's address.
fn place(a: &mut Arena, entries: &[[u32; 16]]) -> Option<u32> {
    let at = a.alloc(64 * (entries.len() as u32 + 1), 64)?;
    let mut b: Vec<u8> = entries
        .iter()
        .flatten()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    b.extend([0; 64]);
    a.write(at, &b);
    Some(at)
}

/// COPY_LIST of the list at `list` into the ring, as a call of a stream of its own: the command
/// processor sees itself idle a cycle after it starts the engine, and a ring fetch then took the
/// engine's first burst on the board; in a stream that ends with it nothing is left to fetch.
fn push(a: &mut Arena, list: u32) -> bool {
    let mut w = crate::cp::Words::default();
    w.copy_list(list);
    let Some(at) = a.alloc(8, 4) else {
        return false;
    };
    a.write(
        at,
        &w.0.iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    let mut c = crate::cp::Words::default();
    c.call(at, 2);
    crate::host::cp_on() && crate::host::cp_push(&c.0)
}

/// Runs the copies on Borg; false (and nothing done) when the engine does not take them.
pub fn run(copies: &[Copy], data: &[u8]) -> bool {
    List::new(copies, data).is_some_and(|l| l.push())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sides_match_the_tiled_layout() {
        use borg_layout::image::{Blocks, Shape, Tiled};
        for lbs in 0..=4u32 {
            let bs = 1 << lbs;
            let b = Blocks {
                bs,
                bw: 1,
                bh: 1,
                bd: 1,
            };
            let t = Tiled {
                shape: Shape {
                    extent: [13, 9, 1],
                    levels: 2,
                    layers: 2,
                    samples: 1,
                },
                planes: [b, Blocks { bs: 0, ..b }],
                plane1: 0,
            };
            let (x, y) = (5, 6);
            let s = Side {
                base: t.texel(0, 1, 1, [x & !3, y & !3, 0], 0),
                pitch: 2 * 16 * bs as u64,
                slice: t.layer_size(0),
                tiled: true,
                x0: x & 3,
                y0: y & 3,
            };
            for (u, v) in [(0, 0), (1, 0), (2, 1)] {
                for k in 0..bs {
                    let want = t.texel(0, 1, 1, [x + u, y + v, 0], 0)
                        + if bs == 16 {
                            k as u64 / 8 * 128 + k as u64 % 8
                        } else {
                            k as u64
                        };
                    assert_eq!(s.at(lbs, [u, v, 0], k), want);
                }
            }
            assert_eq!(
                s.at(lbs, [0, 0, 1], 0) - s.at(lbs, [0, 0, 0], 0),
                t.layer_size(0)
            );
        }
    }

    #[test]
    fn entries_check_size_and_alignment() {
        let s = Side::linear(0x1000, 64, 0);
        let c = Copy {
            lbs: 2,
            src: s,
            dst: Side { base: 0x2000, ..s },
            extent: [16, 2, 1],
            fill: None,
        };
        let e = c.entry().unwrap();
        assert_eq!(
            e[..9],
            [1 << 31 | 2, 16 | 2 << 16, 1, 0x1000, 64, 0, 0x2000, 64, 0]
        );
        assert!(
            Copy {
                src: Side { base: 0x1002, ..s },
                ..c
            }
            .entry()
            .is_none()
        );
        assert!(
            Copy {
                lbs: 1,
                src: Side { base: 0x1002, ..s },
                ..c
            }
            .entry()
            .is_some()
        );
        assert!(
            Copy {
                extent: [0x10000, 1, 1],
                ..c
            }
            .entry()
            .is_none()
        );
        // A fill reads nothing: its source is not checked.
        assert!(
            Copy {
                src: Side { base: 1, ..s },
                fill: Some([0; 4]),
                ..c
            }
            .entry()
            .is_some()
        );
    }
}
