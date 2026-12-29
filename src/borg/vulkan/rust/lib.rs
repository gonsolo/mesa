// Copyright © 2026 Andreas Wendleder
// SPDX-License-Identifier: MIT

mod ffi {
    pub use crate::types::*;
    pub use borgvk_bindings_rs::*;
}

mod arena;
mod blit;
#[deny(unsafe_code)]
mod clear;
mod cmd_buffer;
#[cfg(borgc)]
mod compile;
mod compiler;
mod copy;
#[deny(unsafe_code)]
mod corpus;
mod cp;
mod descriptor_set;
mod dev;
mod device;
mod dispatch;
mod draw;
mod drm;
mod engine;
mod entrypoint;
mod etc2;
mod event;
mod fmt;
#[deny(unsafe_code)]
mod format;
mod heap;
mod host;
mod hw;
mod image;
mod list;
mod litedram;
mod memory;
mod meta;
mod modifier;
#[cfg(borgc)]
mod nir_info;
#[cfg(borgc)]
mod nir_passes;
mod object;
mod physical_device;
mod pipeline;
mod query;
mod queue;
mod record;
mod render;
mod sampler;
mod scanout;
mod shader_cache;
mod stage_cache;
mod state_upload;
mod stats;
mod sync;
#[deny(unsafe_code)]
mod texel;
mod texels;
#[deny(unsafe_code)]
mod texture_upload;
mod transport;
#[deny(unsafe_code)]
mod types;
mod util;
mod vk;
mod wire;
mod wsi;
