/*
 * Copyright © 2026 Andreas Wendleder
 * SPDX-License-Identifier: MIT
 */
#include <xf86drm.h>
#include "drm-uapi/borg_drm.h"
#include "util/format/u_formats.h"
#include "util/format_srgb.h"
#include "util/list.h"
#include "util/log.h"
#include "util/os_time.h"
#include "vulkan/vk_icd.h"
#include "borgc_flags.h"
#include "borgvk_entrypoints.h"
#include "borgvk_features.h"
#include "vk_alloc.h"
#include "vk_buffer.h"
#include "vk_buffer_view.h"
#include "vk_cmd_queue.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_descriptor_set_layout.h"
#include "vk_device.h"
#include "vk_device_memory.h"
#include "vk_format.h"
#include "vk_image.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_pipeline_layout.h"
#include "vk_queue.h"
#include "vk_sampler.h"
#include "vk_shader_module.h"
#include "vk_sync.h"
#include "vk_sync_dummy.h"
#include "wsi_common.h"
#include "wsi_common_entrypoints.h"

#include "out/hardware/borg/rdl/borg_layout.h"
#include "out/hardware/borg/rdl/borg_regs.h"

#include <fcntl.h>
#include <signal.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/mman.h>

/* The firmware headers have their own FP16 constants; NIR brings Mesa's. */
#undef FP16_ONE
/* Mesa's NIR crate only knows these names; here the structs, under their own
 * names. */
#define nir_builder             borgvk_nir_builder
#define nir_lower_blend_channel borgvk_blend_channel
#define nir_lower_blend_rt      borgvk_blend_rt
#define nir_lower_blend_options borgvk_blend_options
#include "borg_nir_passes.h"
#include "vk_blend.h"
#include "vk_render_pass.h"

#ifdef BORGVK_NIR
#include "borgvk_meta.h"
#include "nir_builder.h"
#include "vk_pipeline.h"
#endif
