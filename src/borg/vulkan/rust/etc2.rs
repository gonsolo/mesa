// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

//! ETC2 and EAC images on Borg: what a copy writes into the blocks is decoded by a kernel
//! (Mesa's vk_texcompress_etc2) into the image's decoded copy, which the texture unit samples.

use crate::image::{Image, blocks, decoded, shape};
use crate::meta::{self, Kind};

/// Decodes the texels `[x0, y0, x1, y1)` of `level` in `layers` layers (or 3D slices) from
/// `first` on; true for an image without a decoded copy. Whether it ran.
pub fn decode(img: &Image, level: u32, first: u32, layers: u32, rect: [u32; 4]) -> bool {
    let Some(d) = decoded(img) else { return true };
    let (df, b) = (d.vk.format, blocks(img.vk.format));
    let opt = crate::pipeline::frag_options(&[df], false);
    let (Some(k), Some(gpu)) = (
        meta::kernel(Kind::Etc2(img.vk.format), opt),
        img.memory().map(|m| m.gpu as u64).filter(|&g| g != 0),
    ) else {
        return false;
    };
    let flush = crate::format::flush_format(df);
    let shr = |e: u32| e.checked_shr(level).unwrap_or(0).max(1);
    let (w, h) = (shr(img.vk.extent.width), shr(img.vk.extent.height));
    // Whole blocks: a fragment decodes its own texel of one.
    let r = [
        rect[0] & !3,
        rect[1] & !3,
        rect[2].next_multiple_of(4).min(w),
        rect[3].next_multiple_of(4).min(h),
    ];
    (first..first + layers).all(|l| {
        let (off, stride) = shape(img).level_offset(level, l, b);
        let Some(t) = crate::render::at_level(&d, level, l, df) else {
            return false;
        };
        let at = gpu + img.offset + off;
        u32::try_from(at)
            .is_ok_and(|at| meta::run(&t, flush, &k, None, &[(r, vec![at, stride * b.bs])]))
    })
}
