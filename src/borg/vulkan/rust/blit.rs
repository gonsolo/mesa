// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! vkCmdBlitImage on Borg: per region and destination layer (or 3D slice) a rectangle whose
//! fragments sample the source level through the texture unit, nearest or linear; the
//! attachment write converts to the destination's format.

use crate::ffi::*;
use crate::fmt;
use crate::image::Image;
use crate::meta::{self, Kind};
use borg_layout::descriptor::SamplerDesc;

/// A region's subresources and corners, as VkImageBlit has them.
pub struct Region {
    pub src: (u32, u32, u32), // level, first layer, layers
    pub src_offsets: [[i32; 3]; 2],
    pub dst: (u32, u32), // level, first layer
    pub dst_offsets: [[i32; 3]; 2],
}

/// Destination coordinate `d` (a pixel centre) to the source's, normalized by `size`: the
/// scale and offset of `d`, for corners `s0..s1` and `d0..d1`.
fn axis(s0: i32, s1: i32, d0: i32, d1: i32, size: u32) -> (f32, f32) {
    let k = (s1 - s0) as f64 / (d1 - d0) as f64;
    (
        (k / size as f64) as f32,
        ((s0 as f64 - d0 as f64 * k) / size as f64) as f32,
    )
}

/// A format's range per channel, as the host's pack clamps to: integers, and normalized ones as
/// float bits (none for other floats).
fn range(f: VkFormat) -> ([i32; 4], [i32; 4]) {
    if f == VK_FORMAT_R4G4_UNORM_PACK8 {
        let (lo, hi) = (0.0f32.to_bits() as i32, 1.0f32.to_bits() as i32);
        let (min_bits, max_bits) = (f32::MIN.to_bits() as i32, f32::MAX.to_bits() as i32);
        return ([lo, lo, min_bits, min_bits], [hi, hi, max_bits, max_bits]);
    }
    let pf = fmt::pipe(f);
    let Some(d) = fmt::description(pf) else {
        return ([0; 4], [0; 4]);
    };
    let ch = |c: usize| match d.swizzle[c] as usize {
        s if s < 4 && d.channel[s].size() != 0 => Some(d.channel[s]),
        _ => None,
    };
    if !fmt::is_pure_integer(pf) {
        let n = |c: usize| ch(c).filter(|ch| ch.normalized() != 0);
        if (0..4).all(|c| n(c).is_none()) {
            return ([0; 4], [0; 4]);
        }
        let signed = |c: usize| n(c).is_some_and(|ch| ch.type_() == UTIL_FORMAT_TYPE_SIGNED);
        let lo = std::array::from_fn(|c| {
            match n(c) {
                Some(_) => {
                    if signed(c) {
                        -1.0f32
                    } else {
                        0.0
                    }
                }
                None => f32::MIN,
            }
            .to_bits() as i32
        });
        let hi = std::array::from_fn(|c| {
            if n(c).is_some() { 1.0f32 } else { f32::MAX }.to_bits() as i32
        });
        return (lo, hi);
    }
    let signed = fmt::is_pure_sint(pf);
    let bits = |c: usize| ch(c).map_or(32, |ch| ch.size());
    let lo = std::array::from_fn(|c| {
        if signed {
            (-1i64 << (bits(c) - 1)) as i32
        } else {
            0
        }
    });
    let hi = std::array::from_fn(|c| {
        let b = bits(c);
        (if signed {
            (1i64 << (b - 1)) - 1
        } else {
            (1i64 << b) - 1
        }) as i32
    });
    (lo, hi)
}

/// One pass: the destination's level and layer, the source's view and the region's words.
struct Job {
    target: Image,
    tex: [u32; 16],
    rect: [u32; 4],
    push: Vec<u32>,
}

/// The source's level and layer as a view the texture unit reads in place.
fn source(src: &Image, level: u32, layer: u32) -> Option<[u32; 16]> {
    let mut v: vk_image_view = unsafe { std::mem::zeroed() };
    let is3d = src.vk.image_type == VK_IMAGE_TYPE_3D;
    v.image = std::ptr::from_ref(&src.vk).cast_mut();
    v.format = src.vk.format;
    v.view_type = if is3d {
        VK_IMAGE_VIEW_TYPE_3D
    } else {
        VK_IMAGE_VIEW_TYPE_2D
    };
    v.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
    (
        v.base_mip_level,
        v.level_count,
        v.base_array_layer,
        v.layer_count,
    ) = (level, 1, if is3d { 0 } else { layer }, 1);
    crate::texture_upload::in_place(&v, src)
}

fn jobs(src: &Image, dst: &Image, regions: &[Region]) -> Option<Vec<Job>> {
    let (s3d, d3d) = (
        src.vk.image_type == VK_IMAGE_TYPE_3D,
        dst.vk.image_type == VK_IMAGE_TYPE_3D,
    );
    let shr = |e: u32, l: u32| e.checked_shr(l).unwrap_or(0).max(1);
    let mut v = Vec::new();
    for r in regions {
        let ([s0, s1], [d0, d1]) = (r.src_offsets, r.dst_offsets);
        let (sl, sw, sh) = (
            r.src.0,
            shr(src.vk.extent.width, r.src.0),
            shr(src.vk.extent.height, r.src.0),
        );
        let rect = [
            d0[0].min(d1[0]),
            d0[1].min(d1[1]),
            d0[0].max(d1[0]),
            d0[1].max(d1[1]),
        ];
        if rect[0] < 0 || rect[1] < 0 || rect[0] == rect[2] || rect[1] == rect[3] {
            continue;
        }
        let ((sx, ox), (sy, oy)) = (
            axis(s0[0], s1[0], d0[0], d1[0], sw),
            axis(s0[1], s1[1], d0[1], d1[1], sh),
        );
        // Destination slices or layers, each with its source layer or normalized depth.
        let slices: Vec<(u32, u32, f32)> = if d3d || s3d {
            let (z0, z1) = (d0[2].min(d1[2]), d0[2].max(d1[2]));
            let sd = shr(src.vk.extent.depth, sl);
            let (k, o) = axis(s0[2], s1[2], d0[2], d1[2], sd);
            (z0..z1)
                .map(|z| {
                    (
                        if d3d { z as u32 } else { r.dst.1 },
                        r.src.1,
                        if d0[2] == d1[2] {
                            0.5 / sd as f32
                        } else {
                            (z as f32 + 0.5) * k + o
                        },
                    )
                })
                .collect()
        } else {
            (0..r.src.2)
                .map(|l| (r.dst.1 + l, r.src.1 + l, 0.0))
                .collect()
        };
        for (dl, sl_layer, w) in slices {
            let target = crate::render::at_level(dst, r.dst.0, dl, dst.vk.format)?;
            let tex = source(src, sl, sl_layer)?;
            let push = [sx, ox, sy, oy, w].map(f32::to_bits).to_vec();
            v.push(Job {
                target,
                tex,
                rect: rect.map(|c| c as u32),
                push,
            });
        }
    }
    Some(v)
}

/// The regions on Borg; false, with nothing done, where a kernel does not take them.
pub fn run(src: &Image, dst: &Image, regions: &[Region], nearest: bool) -> bool {
    let df = dst.vk.format;
    let flush = crate::format::flush_format(df);
    if flush == 0 || fmt::is_depth_or_stencil(fmt::pipe(df)) || dst.vk.samples > 1 {
        return false;
    }
    let out = if fmt::is_pure_uint(fmt::pipe(df)) {
        nir_type_uint32
    } else if fmt::is_pure_sint(fmt::pipe(df)) {
        nir_type_int32
    } else {
        nir_type_float32
    } as u32;
    let is3d = src.vk.image_type == VK_IMAGE_TYPE_3D;
    let opt = crate::pipeline::frag_options(&[df], false);
    let (lo, hi) = range(df);
    let pack = df == VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    let Some(k) = meta::kernel(
        Kind::Blit {
            is3d,
            out,
            lo,
            hi,
            pack,
        },
        opt,
    ) else {
        return false;
    };
    let Some(jobs) = jobs(src, dst, regions) else {
        return false;
    };
    let samp = SamplerDesc {
        mag_linear: !nearest,
        min_linear: !nearest,
        mip_linear: false,
        address: [VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; 3],
        border: 0,
        compare: false,
        compare_op: 0,
        unnormalized: false,
        lod_bias: 0.0,
        min_lod: 0.0,
        max_lod: 0.0,
    }
    .pack();
    // Every pass placed before the first runs: nothing is half done when one is not.
    if jobs.iter().any(|j| {
        crate::host::placement(
            Some(&j.target),
            &[],
            None,
            None,
            [j.target.vk.extent.width, j.target.vk.extent.height],
        )
        .is_none()
    }) {
        return false;
    }
    jobs.iter().all(|j| {
        meta::run(
            &j.target,
            flush,
            &k,
            Some((j.tex, samp)),
            &[(j.rect, j.push.clone())],
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axes_map_pixel_centres() {
        // Half size: destination pixel 0's centre (0.5) reads source texel 1.0 of 8.
        let (k, o) = axis(0, 8, 0, 4, 8);
        assert_eq!(0.5 * k + o, 1.0 / 8.0);
        // Mirrored: the first destination pixel reads the last source texel.
        let (k, o) = axis(4, 0, 0, 4, 4);
        assert_eq!(0.5 * k + o, 3.5 / 4.0);
    }
}
