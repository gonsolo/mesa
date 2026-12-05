/*
 * Copyright © 2026 Andreas Wendleder
 * SPDX-License-Identifier: MIT
 */
#include "borgvk_meta.h"
#include "borg_nir_passes.h"
#include "nir_builder.h"

static nir_builder
init(mesa_shader_stage stage, const char *name)
{
   return nir_builder_init_simple_shader(stage, &borg_nir_options, "%s", name);
}

static nir_def *
pushed(nir_builder *b, unsigned n, unsigned at)
{
   return nir_load_push_constant(b, n, 32, nir_imm_int(b, at), .range = 64);
}

static void
output(nir_builder *b, nir_def *v, unsigned location, nir_alu_type type)
{
   nir_store_output(b, v, nir_imm_int(b, 0), .write_mask = BITFIELD_MASK(v->num_components),
                    .src_type = type, .io_semantics.location = location,
                    .io_semantics.num_slots = 1);
   b->shader->info.outputs_written |= BITFIELD64_BIT(location);
}

/* Two triangles over the viewport, from the vertex index alone. */
struct nir_shader *
borgvk_meta_rect_vs(void)
{
   nir_builder b = init(MESA_SHADER_VERTEX, "borgvk_meta_rect");
   nir_def *id = nir_load_vertex_id(&b);
   nir_def *c[2];
   for (unsigned i = 0; i < 2; i++) {
      nir_def *bit = nir_iand_imm(&b, nir_ushr(&b, nir_imm_int(&b, i ? 0x34 : 0x1a), id), 1);
      c[i] = nir_fadd_imm(&b, nir_fmul_imm(&b, nir_u2f32(&b, bit), 2.0), -1.0);
   }
   output(&b, nir_vec4(&b, c[0], c[1], nir_imm_float(&b, 0.0), nir_imm_float(&b, 1.0)),
          VARYING_SLOT_POS, nir_type_float32);
   return b.shader;
}

/* Texture 0 at the fragment's position scaled and offset by the pushed words (u = x * s + o,
 * then v, and w of a 3D source): a blit region. */
struct nir_shader *
borgvk_meta_blit_fs(bool is3d, uint32_t out_type)
{
   nir_builder b = init(MESA_SHADER_FRAGMENT, "borgvk_meta_blit");
   nir_def *p = pushed(&b, 4, 0);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *u = nir_ffma(&b, nir_channel(&b, fc, 0), nir_channel(&b, p, 0), nir_channel(&b, p, 1));
   nir_def *v = nir_ffma(&b, nir_channel(&b, fc, 1), nir_channel(&b, p, 2), nir_channel(&b, p, 3));
   nir_def *coord = is3d ? nir_vec3(&b, u, v, pushed(&b, 1, 16)) : nir_vec2(&b, u, v);

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_txl;
   tex->sampler_dim = is3d ? GLSL_SAMPLER_DIM_3D : GLSL_SAMPLER_DIM_2D;
   tex->dest_type = out_type;
   tex->coord_components = coord->num_components;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   output(&b, &tex->def, FRAG_RESULT_DATA0, out_type);
   return b.shader;
}

/* The pushed words as they are: a raw attachment's texel. */
struct nir_shader *
borgvk_meta_fill_fs(void)
{
   nir_builder b = init(MESA_SHADER_FRAGMENT, "borgvk_meta_fill");
   output(&b, pushed(&b, 4, 0), FRAG_RESULT_DATA0, nir_type_uint32);
   return b.shader;
}
