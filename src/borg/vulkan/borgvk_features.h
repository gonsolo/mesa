/* Copyright © 2026 Andreas Wendleder
 * SPDX-License-Identifier: MIT
 */
#ifndef BORGVK_FEATURES_H
#define BORGVK_FEATURES_H

/* Vulkan 1.0, VK_MAKE_API_VERSION(0, 1, 0, 0) as bindgen can read it. */
#define BORGVK_API_VERSION (1u << 22)

struct vk_features;
struct vk_device_extension_table;

/* The features borgvk offers and the extensions that change what a shader may
 * use; the driver adds its platform extensions. borgc-cli derives its SPIR-V
 * capabilities from the same call. */
void borgvk_features(struct vk_features *f,
                     struct vk_device_extension_table *e);

#endif
