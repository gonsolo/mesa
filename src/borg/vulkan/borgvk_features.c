/* Copyright © 2026 Andreas Wendleder
 * SPDX-License-Identifier: MIT
 */
#include "borgvk_features.h"
#include "vk_physical_device.h"

void
borgvk_features(struct vk_features *f, struct vk_device_extension_table *e)
{
   e->KHR_16bit_storage = true;
   e->KHR_storage_buffer_storage_class = true;
   e->EXT_host_query_reset = true;

   f->robustBufferAccess = true;
   f->textureCompressionBC = true; /* the spec wants one compressed family */
   f->textureCompressionETC2 = true; /* decoded on Borg (etc2.rs) */
   f->largePoints = true;
   f->occlusionQueryPrecise = true; /* OCC_COUNT is exact */
   /* 16-bit values are loaded from and stored to 32-bit words (borg_nir_passes.c). */
   f->storageBuffer16BitAccess = true;
   f->uniformAndStorageBuffer16BitAccess = true;
   f->storagePushConstant16 = true;
   f->hostQueryReset = true;
}
