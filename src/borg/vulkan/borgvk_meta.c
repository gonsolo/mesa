/*
 * Copyright © 2026 Andreas Wendleder
 * SPDX-License-Identifier: MIT
 */
#include "borgvk_meta.h"
#include "borg_nir_passes.h"
#include "nir_builder.h"
#include "vk_texcompress_etc2.h"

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
 * then v, and w of a 3D source): a blit region. Integers and normalized floats (lo and hi as
 * float bits, unless hi is 0) clamp to the destination's [lo, hi]. */
struct nir_shader *
borgvk_meta_blit_fs(bool is3d, uint32_t out_type, const int32_t *lo, const int32_t *hi)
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
   nir_def *t = &tex->def;
   if (out_type == nir_type_uint32)
      t = nir_umin(&b, t, nir_imm_ivec4(&b, hi[0], hi[1], hi[2], hi[3]));
   else if (out_type == nir_type_int32)
      t = nir_imin(&b, nir_imax(&b, t, nir_imm_ivec4(&b, lo[0], lo[1], lo[2], lo[3])),
                   nir_imm_ivec4(&b, hi[0], hi[1], hi[2], hi[3]));
   else if (hi[0] | hi[1] | hi[2] | hi[3])
      t = nir_fmin(&b, nir_fmax(&b, t, nir_imm_ivec4(&b, lo[0], lo[1], lo[2], lo[3])),
                   nir_imm_ivec4(&b, hi[0], hi[1], hi[2], hi[3]));
   output(&b, t, FRAG_RESULT_DATA0, out_type);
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

/* Bitfield extracts as shifts: borgc has none. */
static bool
lower_bfe(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_ubfe && alu->op != nir_op_ibfe)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *v = nir_ssa_for_alu_src(b, alu, 0), *off = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *bits = nir_ssa_for_alu_src(b, alu, 2);
   nir_def *up = nir_ishl(b, v, nir_isub(b, nir_isub_imm(b, 32, off), bits));
   nir_def *down = nir_isub_imm(b, 32, bits);
   nir_def *r = alu->op == nir_op_ubfe ? nir_ushr(b, up, down) : nir_ishr(b, up, down);
   nir_def_replace(&alu->def, r);
   return true;
}

/* The texel of an ETC2 or EAC level at the fragment, decoded: its block from memory (pushed:
 * the level's address and the bytes of a row of blocks). */
struct nir_shader *
borgvk_meta_etc2_fs(uint32_t format)
{
   nir_builder b = init(MESA_SHADER_FRAGMENT, "borgvk_meta_etc2");
   const bool wide = (format >= VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK &&
                      format <= VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK) ||
                     format >= VK_FORMAT_EAC_R11G11_UNORM_BLOCK;
   nir_def *p = pushed(&b, 2, 0);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *x = nir_f2u32(&b, nir_channel(&b, fc, 0)), *y = nir_f2u32(&b, nir_channel(&b, fc, 1));
   nir_def *row = nir_imul(&b, nir_ushr_imm(&b, y, 2), nir_channel(&b, p, 1));
   nir_def *col = nir_imul_imm(&b, nir_ushr_imm(&b, x, 2), wide ? 16 : 8);
   nir_def *at = nir_iadd(&b, nir_channel(&b, p, 0), nir_iadd(&b, row, col));
   nir_def *w[4];
   for (unsigned i = 0; i < 4; i++)
      w[i] = i >= (wide ? 4 : 2) ? nir_imm_int(&b, 0)
             : nir_load_global(&b, 1, 32, nir_iadd_imm(&b, at, 4 * i), .align_mul = 4);
   nir_def *pixel = nir_vec2(&b, nir_iand_imm(&b, x, 3), nir_iand_imm(&b, y, 3));
   nir_def *c = vk_texcompress_etc2_decode(&b, nir_vec(&b, w, 4), pixel, nir_imm_int(&b, format));
   output(&b, c, FRAG_RESULT_DATA0, nir_type_float32);
   nir_shader_alu_pass(b.shader, lower_bfe, nir_metadata_control_flow, NULL);
   return b.shader;
}
