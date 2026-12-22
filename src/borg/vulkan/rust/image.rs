// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

use crate::device::Device;
use crate::entrypoint::{Handle, chain, entrypoint, handle, pointee, slice, vk_error};
use crate::ffi::*;
use crate::fmt;
use crate::memory::requirements;
use crate::memory::{DeviceMemory, Host};
use crate::object::{Zeroed, allocate};

use borg_layout::image::{Blocks, Shape};

handle!(VkImage, Image, VK_OBJECT_TYPE_IMAGE);
handle!(VkImageView, vk_image_view, VK_OBJECT_TYPE_IMAGE_VIEW);

#[repr(C)]
pub struct Image {
    pub vk: vk_image,
    pub size: VkDeviceSize, // bytes needed to back this image
    pub mem: *mut DeviceMemory,
    pub offset: VkDeviceSize,
    // the stencil plane from `offset` in a level or layer of another image, 0 otherwise
    pub plane1: u64,
}

impl Image {
    pub fn memory(&self) -> Option<&DeviceMemory> {
        unsafe { self.mem.as_ref() }
    }

    pub fn host(&self) -> Option<Host<'_>> {
        Host::of(self.memory(), self.offset, self.size)
    }

    /// Whether the image has host memory; unlike `host` it does not fetch it from the board.
    pub fn backed(&self) -> bool {
        self.memory().is_some_and(|m| !m.map.is_null())
    }
}

/// The image a view was created on, which outlives the view.
pub trait ViewImage {
    fn image(&self) -> Option<&Image>;
}

impl ViewImage for vk_image_view {
    fn image(&self) -> Option<&Image> {
        unsafe { self.image.cast::<Image>().as_ref() }
    }
}

// Numbers, a raw pointer and the runtime's image, which it zero-allocates.
unsafe impl Zeroed for Image {}

impl Default for Image {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

pub fn shape(image: &Image) -> Shape {
    let e = image.vk.extent;
    Shape {
        extent: [e.width, e.height, e.depth],
        levels: image.vk.mip_levels,
        layers: image.vk.array_layers,
        samples: image.vk.samples,
    }
}

/// The blocks of a format.
pub fn blocks(fmt: VkFormat) -> Blocks {
    let pf = fmt::pipe(fmt);
    Blocks {
        bs: fmt::blocksize(pf),
        bw: fmt::blockwidth(pf),
        bh: fmt::blockheight(pf),
        bd: fmt::blockdepth(pf),
    }
}

/// The blocks of one aspect: a depth or stencil aspect of a combined format has its own size,
/// the block depth stays the combined format's.
pub fn aspect_blocks(fmt: VkFormat, aspect: VkImageAspectFlags) -> Blocks {
    let a = if aspect.count_ones() == 1 {
        fmt::aspect_format(fmt, aspect)
    } else {
        fmt
    };
    Blocks {
        bd: blocks(fmt).bd,
        ..blocks(a)
    }
}

fn size(i: &VkImageCreateInfo, tiling: VkImageTiling) -> u64 {
    let e = i.extent;
    let s = Shape {
        extent: [e.width, e.height, e.depth],
        levels: i.mipLevels,
        layers: i.arrayLayers,
        samples: i.samples,
    };
    match crate::texels::planes(i.format, tiling, i.usage, i.flags) {
        Some(p) => crate::texels::tiled_layout(
            Shape {
                levels: s.levels.max(1),
                ..s
            },
            i.format,
            p,
        )
        .size(),
        None => {
            let n = s.size(blocks(i.format));
            let Some(d) = decoded_format(i.format) else {
                return n;
            };
            let t = crate::texels::tiled_layout(
                Shape {
                    levels: s.levels.max(1),
                    ..s
                },
                d,
                crate::texels::Planes::Color,
            );
            n.next_multiple_of(256) + t.size()
        }
    }
}

/// The format an ETC2 or EAC image's texels are decoded to for the texture unit, tiled after its
/// blocks; sRGB views read it as R8G8B8A8_SRGB.
pub fn decoded_format(f: VkFormat) -> Option<VkFormat> {
    Some(match f {
        VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK..=VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK => {
            VK_FORMAT_R8G8B8A8_UNORM
        }
        VK_FORMAT_EAC_R11_UNORM_BLOCK => VK_FORMAT_R16_UNORM,
        VK_FORMAT_EAC_R11_SNORM_BLOCK => VK_FORMAT_R16_SNORM,
        VK_FORMAT_EAC_R11G11_UNORM_BLOCK => VK_FORMAT_R16G16_UNORM,
        VK_FORMAT_EAC_R11G11_SNORM_BLOCK => VK_FORMAT_R16G16_SNORM,
        _ => return None,
    })
}

/// An ETC2 or EAC image's decoded copy as an image of its own.
pub fn decoded(img: &Image) -> Option<Image> {
    let d = decoded_format(img.vk.format)?;
    let off = shape(img).size(blocks(img.vk.format)).next_multiple_of(256);
    let mut i = unsafe { std::ptr::read(img) };
    (i.offset, i.size) = (img.offset + off, img.size.checked_sub(off)?);
    (i.vk.format, i.vk.tiling, i.vk.create_flags) = (d, VK_IMAGE_TILING_OPTIMAL, 0);
    i.vk.usage = (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) as u64;
    Some(i)
}

/// The modifier an image of `info` with DRM format modifier tiling is laid out in: the first of
/// the app's list borgvk has, or the explicit one.
fn modifier(info: &VkImageCreateInfo) -> Option<u64> {
    let props = crate::physical_device::format_properties(info.format);
    let fits = |m: u64| {
        crate::modifier::of(info.format, &props)
            .iter()
            .any(|&(k, _)| k == m)
            && (m != crate::modifier::TILED
                || crate::modifier::tiled_ok(
                    info.usage,
                    info.mipLevels,
                    info.arrayLayers,
                    info.samples,
                ))
    };
    for s in unsafe { chain(info.pNext.cast_mut()) } {
        match unsafe { (*s).sType } {
            VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT => {
                let l = unsafe { &*s.cast::<VkImageDrmFormatModifierListCreateInfoEXT>() };
                return unsafe { slice(l.pDrmFormatModifiers, l.drmFormatModifierCount) }
                    .iter()
                    .copied()
                    .find(|&m| fits(m));
            }
            VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT => {
                let e = unsafe { &*s.cast::<VkImageDrmFormatModifierExplicitCreateInfoEXT>() };
                return Some(e.drmFormatModifier).filter(|&m| fits(m));
            }
            _ => {}
        }
    }
    None
}

fn subresource_layout(image: &Image, sub: &VkImageSubresource) -> VkSubresourceLayout {
    // A modifier's memory plane 0 is the colour.
    let aspect = if sub.aspectMask & VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT != 0 {
        VK_IMAGE_ASPECT_COLOR_BIT
    } else {
        sub.aspectMask
    };
    let b = aspect_blocks(image.vk.format, aspect);
    let level = sub.mipLevel;
    let (offset, stride) = shape(image).level_offset(level, sub.arrayLayer, b);
    let dim = |e: u32, block: u32| e.checked_shr(level).unwrap_or(0).max(1).div_ceil(block) as u64;
    let row = stride as u64 * b.bs as u64;
    let slice = row * dim(image.vk.extent.height, b.bh);
    VkSubresourceLayout {
        offset,
        size: slice * dim(image.vk.extent.depth, b.bd),
        rowPitch: row,
        arrayPitch: shape(image).layer_size(b),
        depthPitch: slice,
    }
}

pointee!(
    VkImageCreateInfo,
    VkImageMemoryRequirementsInfo2,
    VkImageSubresource2KHR,
    VkSubresourceLayout2KHR,
    VkImageViewCreateInfo
);

entrypoint! {
    fn borgvk_CreateImage(device: &Device, info: &VkImageCreateInfo,
        alloc: *const VkAllocationCallbacks, out: &mut VkImage) -> Result<(), VkError> {
        let m = if info.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT {
            Some(modifier(info).ok_or_else(|| vk_error!(device, VK_ERROR_INITIALIZATION_FAILED))?)
        } else {
            None
        };
        let image =
            unsafe { allocate::<Image>(|n| vk_image_create(device.vk_ptr(), info, alloc, n)) };
        let image = image.ok_or_else(|| vk_error!(device, VK_ERROR_OUT_OF_HOST_MEMORY))?;
        if let Some(m) = m {
            image.vk.drm_format_mod = m;
        }
        image.size = size(info, crate::modifier::effective(info.tiling, image.vk.drm_format_mod));
        *out = VkImage::from_object(image);
        Ok(())
    }
}

entrypoint! {
    fn borgvk_DestroyImage(device: &Device, image: Option<&mut Image>,
        alloc: *const VkAllocationCallbacks) {
        if let Some(i) = image {
            unsafe { vk_image_destroy(device.vk_ptr(), alloc, &mut i.vk) };
        }
    }
}

entrypoint! {
    fn borgvk_GetImageMemoryRequirements2(_device: VkDevice, info: &VkImageMemoryRequirementsInfo2,
        reqs: &mut VkMemoryRequirements2) {
        requirements(unsafe { info.image.get_ref() }.unwrap().size, reqs);
    }
}

entrypoint! {
    fn borgvk_GetImageSubresourceLayout2KHR(_device: VkDevice, image: &Image,
        sub: &VkImageSubresource2KHR, layout: &mut VkSubresourceLayout2KHR) {
        layout.subresourceLayout = subresource_layout(image, &sub.imageSubresource);
    }
}

entrypoint! {
    fn borgvk_BindImageMemory2(_device: VkDevice, _count: u32,
        infos: &[VkBindImageMemoryInfo]) -> VkResult {
        for i in infos {
            let image = unsafe { i.image.get() }.unwrap();
            (image.mem, image.offset) = (i.memory.ptr(), i.memoryOffset);
        }
        VK_SUCCESS
    }
}

entrypoint! {
    fn borgvk_CreateImageView(device: &Device, info: &VkImageViewCreateInfo,
        alloc: *const VkAllocationCallbacks, out: &mut VkImageView) -> Result<(), VkError> {
        let v = unsafe { vk_image_view_create(device.vk_ptr(), info,
            alloc, size_of::<vk_image_view>()) }.cast::<vk_image_view>();
        if v.is_null() {
            return Err(vk_error!(device, VK_ERROR_OUT_OF_HOST_MEMORY));
        }
        *out = VkImageView::from_object(v);
        Ok(())
    }
}

entrypoint! {
    fn borgvk_DestroyImageView(device: &Device, view: Option<&mut vk_image_view>,
        alloc: *const VkAllocationCallbacks) {
        if let Some(v) = view {
            unsafe { vk_image_view_destroy(device.vk_ptr(), alloc, v) };
        }
    }
}

pub fn z16_pack(z: f32) -> [u8; 2] {
    ((z.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16).to_le_bytes()
}

pub fn z16_unpack(t: [u8; 2]) -> f32 {
    u16::from_le_bytes(t) as f32 / 65535.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subresource_layout_of_a_mip_in_a_layer() {
        let mut image = Image::default();
        image.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
        image.vk.extent = VkExtent3D {
            width: 8,
            height: 8,
            depth: 1,
        };
        (image.vk.mip_levels, image.vk.array_layers, image.vk.samples) = (3, 2, 1);
        let sub = VkImageSubresource {
            aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
            mipLevel: 1,
            arrayLayer: 1,
        };
        let l = subresource_layout(&image, &sub);
        assert_eq!(
            (l.offset, l.size, l.rowPitch, l.arrayPitch, l.depthPitch),
            (336 + 256, 64, 16, 336, 64)
        );
    }

    #[test]
    fn z16_round_trips() {
        assert_eq!(z16_pack(1.0), [0xff, 0xff]);
        assert_eq!(z16_unpack(z16_pack(1.0)), 1.0);
        assert_eq!(z16_unpack(z16_pack(-3.0)), 0.0);
        assert!((z16_unpack(z16_pack(0.5)) - 0.5).abs() < 1.0 / 65535.0);
        assert_eq!(z16_pack(f32::NAN), [0, 0]);
    }
}
