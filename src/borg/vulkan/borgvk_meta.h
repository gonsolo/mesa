/*
 * Copyright © 2026 Andreas Wendleder
 * SPDX-License-Identifier: MIT
 */
#ifndef BORGVK_META_H
#define BORGVK_META_H

#include <stdbool.h>
#include <stdint.h>

struct nir_shader;

#ifdef __cplusplus
extern "C" {
#endif

/* The driver's own shaders (meta.rs), lowered and compiled by borgc like an
 * application's. */
struct nir_shader *borgvk_meta_rect_vs(void);
struct nir_shader *borgvk_meta_blit_fs(bool is3d, uint32_t out_type,
                                       const int32_t *lo, const int32_t *hi);
struct nir_shader *borgvk_meta_fill_fs(void);
struct nir_shader *borgvk_meta_etc2_fs(uint32_t format);
struct nir_shader *borgvk_meta_d24_fs(bool to_plane);
struct nir_shader *borgvk_meta_indirect_fs(void);
struct nir_shader *borgvk_meta_query_fs(void);

#ifdef __cplusplus
}
#endif

#endif
