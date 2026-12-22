/*
 * Copyright © 2026 Andreas Wendleder
 * SPDX-License-Identifier: MIT
 *
 * The SPIR-V and NIR configuration borgc expects, shared by every front end
 * that feeds it.
 *
 * There are two: the borgvk driver (compiling the application's SPIR-V at
 * vkQueueSubmit time) and the offline borgc CLI (compiling a .spv at build
 * time). They MUST agree -- a pass that runs in one and not the other changes
 * the NIR borgc sees and therefore the code it emits, so an offline-compiled
 * shader would not match what the driver produces for the same source. That
 * is exactly the kind of divergence that is invisible until an image is
 * wrong, so the configuration lives here rather than being copied.
 */
#ifndef BORG_NIR_PASSES_H
#define BORG_NIR_PASSES_H

#include "spirv/nir_spirv.h"
#include "nir.h"
#include "nir_lower_blend.h"

#ifdef __cplusplus
extern "C" {
#endif

/* SPIR-V → NIR options. Addressing formats mirror a software driver
 * (lavapipe); the Borg backend reads resources from the firmware's
 * uniform/descriptor model, so the exact formats only need to be
 * self-consistent for NIR construction. */
extern const struct spirv_to_nir_options borg_spirv_options;

/* NIR compiler options for the Borg target. */
extern const struct nir_shader_compiler_options borg_nir_options;

/* Lower and optimize NIR into the shape borgc's instruction selection
 * expects.Idempotent enough to call once per shader, immediately after
 * SPIR-V → NIR. */
void borg_lower_nir_for_borgc(struct nir_shader *nir);

/* The invocations of a packed compute program past NumWorkGroups.x do
 * nothing. */
void borg_guard_workgroups(struct nir_shader *nir);

/* Whether a fragment shader reads gl_SampleID; at sample >= 0 it becomes that
 * constant (one pipeline per sample, each drawing its own sample). */
bool borg_lower_sample_id(struct nir_shader *nir, int sample);
/* Alpha to coverage at one sample: the sample is covered at alpha 0.5 and
 * above. */
bool borg_lower_a2c_discard(struct nir_shader *nir);
/* Vertex pulling (docs/B13_device_memory.md, 1.7): each attribute with a
 * format is loaded at index * stride + offset from its vertex buffer and
 * converted in the shader. Vertex buffer b's address and size are words 2b
 * and 2b + 1 of the draw's words, binding BORG_DRAW_SLOT of the binding
 * table. Points and lines are triangles, a corner per VertexIndex of a draw
 * without indices (docs/B1_geometry_front_end.md); the shader finds the
 * vertex in the draw's words. NULL: inputs stay load_input. */
struct borg_vertex_attr {
   uint32_t format; /* enum pipe_format, 0 for none */
   uint32_t offset, stride, binding;
   bool instance;
};
#define BORG_PRIM_TRIANGLES  0
#define BORG_PRIM_POINTS     1
#define BORG_PRIM_LINES      2
#define BORG_PRIM_LINE_STRIP 3
struct borg_vertex_pull {
   struct borg_vertex_attr attr[16];
   uint32_t prim; /* BORG_PRIM_* */
};
#define BORG_DRAW_SLOT 128
/* The draw's words of a point or line draw, after the vertex buffers'. */
#define BORG_DRAW_FIRST   32 /* firstVertex, or firstIndex */
#define BORG_DRAW_VOFFSET 33 /* vertexOffset */
#define BORG_DRAW_IMASK   34 /* the index mask, 0 without indices */
#define BORG_DRAW_ISIZE   35 /* the index size, 0 without indices */
#define BORG_DRAW_INDEX                                                      \
   36 /* the index buffer's address (any word without indices) */
#define BORG_DRAW_RESTART 37 /* 1: an index of all ones ends a line strip */
#define BORG_DRAW_PIXEL   38 /* 1 / width, 1 / height, width, height (FP32) */
#define BORG_DRAW_WORDS   42
/* Lines: the copy of the shader for the line's other end (borgvk lower_lines)
 * reads its attributes at location + BORG_LINE_OTHER and its VertexIndex at
 * BORG_LINE_VID; the half-pixel step is at BORG_LINE_STEP and a term added to
 * w at BORG_LINE_KILL (NaN drops the line). */
#define BORG_LINE_STEP  16
#define BORG_LINE_KILL  17
#define BORG_LINE_VID   18
#define BORG_LINE_OTHER 24

/* What one compile asks of the lowering; all zero for none. */
struct borg_lower_opts {
   /* Vertex pulling; NULL: inputs stay load_input. */
   const struct borg_vertex_pull *vertex_pull;
   /* Lines and points are drawn as triangles but are always front-facing. */
   bool front_always;
   /* Vertex shaders: fetch each input again at every
    * use (a retry for a shader out of registers). */
   bool vertex_remat;
   /* Fragment shaders: keep every `if` as control flow (a retry for a shader
    * that does not fit). */
   bool no_flatten;
   /* Fragment shaders: the colour targets (bits) of B10G11R11, written as
    * their packed word. */
   uint8_t pack_r11g11b10;
};
/* A storage image or texel buffer of this format is read and written where it
 * is, through descriptor words the binding table points at: base, row pitch,
 * slice or layer stride, width, height, depth, layers or cubes, x stride and
 * tile shift (docs/B13_device_memory.md, step 3). Shaders leave an access to
 * any other format to the backend, which refuses it. */
bool borg_lower_image_in_place(enum pipe_format f);

/* Blending in the fragment shader (docs/B3_colour_formats.md): the
 * attachment's blend state for nir_lower_blend, and the blend constants. */
struct borg_blend {
   nir_lower_blend_options opts;
   float konst[4];
};
void borg_lower_nir_for_borgc_blend(struct nir_shader *nir,
                                    const struct borg_blend *blend);

/* Work a fragment shader does the same for every pixel of a draw, done per
 * triangle by the vertex shader instead and read as flat varyings: a fragment
 * shader fills it in, its vertex shader takes it. */
struct borg_hoist {
   struct nir_shader *pre;
   unsigned first_slot;
   uint64_t slots;
};
void borg_lower_nir_for_borgc_hoist(struct nir_shader *nir,
                                    const struct borg_blend *blend,
                                    struct borg_hoist *h,
                                    const struct borg_lower_opts *opts);

/* Implemented in Rust (src/borg/compiler/lib.rs). Writes up to buf_cap bytes
 * into out_buf and sets *out_len to the true blob size, so *out_len > buf_cap
 * signals an undersized buffer; returns the instruction count. */
/* vfetch: the vertex stage's BORGC_VS_* options (borgc_flags.h). */
/* targets: with BORGC_FS_MULTI_TARGET, each colour target's fragment options
 * (NULL: none). info, if not NULL, gets what the driver stages beside the
 * blob. */
struct borgc_info {
   uint32_t spill_slots; /* scratch slots of the draw's buffer region */
   uint32_t push_window; /* push constants read from the heap window */
   uint32_t sample_mask; /* the fragment shader writes gl_SampleMask */
};
uint32_t borgc_compile_nir(struct nir_shader *nir, uint8_t *out_buf,
                           uint32_t buf_cap, uint32_t *out_len,
                           uint32_t vfetch, const uint32_t *targets,
                           struct borgc_info *info);
uint32_t borgc_selftest(void);

/* Compute: program words, (register, value) presets and LocalSize. 0 on
 * success. */
uint32_t borgc_compile_compute(struct nir_shader *nir, uint32_t *words,
                               uint32_t word_cap, uint32_t *nwords,
                               uint32_t *regs, uint32_t reg_cap,
                               uint32_t *nregs, uint32_t *local,
                               uint32_t *flags);

#ifdef __cplusplus
}
#endif

#endif /* BORG_NIR_PASSES_H */
