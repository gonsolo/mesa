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
   return nir_builder_init_simple_shader(stage, &borg_nir_options, "%s",
                                         name);
}

static nir_def *
pushed(nir_builder *b, unsigned n, unsigned at)
{
   return nir_load_push_constant(b, n, 32, nir_imm_int(b, at), .range = 64);
}

static void
output(nir_builder *b, nir_def *v, unsigned location, nir_alu_type type)
{
   nir_store_output(b, v, nir_imm_int(b, 0),
                    .write_mask = BITFIELD_MASK(v->num_components),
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
      nir_def *bit = nir_iand_imm(
         &b, nir_ushr(&b, nir_imm_int(&b, i ? 0x34 : 0x1a), id), 1);
      c[i] =
         nir_fadd_imm(&b, nir_fmul_imm(&b, nir_u2f32(&b, bit), 2.0), -1.0);
   }
   output(&b,
          nir_vec4(&b, c[0], c[1], nir_imm_float(&b, 0.0),
                   nir_imm_float(&b, 1.0)),
          VARYING_SLOT_POS, nir_type_float32);
   return b.shader;
}

/* Texture 0 at the fragment's position scaled and offset by the pushed words
 * (u = x * s + o, then v, and w of a 3D source): a blit region. Integers and
 * normalized floats (lo and hi as float bits, unless hi is 0) clamp to the
 * destination's [lo, hi]. */
struct nir_shader *
borgvk_meta_blit_fs(bool is3d, uint32_t out_type, const int32_t *lo,
                    const int32_t *hi)
{
   nir_builder b = init(MESA_SHADER_FRAGMENT, "borgvk_meta_blit");
   nir_def *p = pushed(&b, 4, 0);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *u = nir_ffma(&b, nir_channel(&b, fc, 0), nir_channel(&b, p, 0),
                         nir_channel(&b, p, 1));
   nir_def *v = nir_ffma(&b, nir_channel(&b, fc, 1), nir_channel(&b, p, 2),
                         nir_channel(&b, p, 3));
   nir_def *coord =
      is3d ? nir_vec3(&b, u, v, pushed(&b, 1, 16)) : nir_vec2(&b, u, v);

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
      t = nir_imin(
         &b, nir_imax(&b, t, nir_imm_ivec4(&b, lo[0], lo[1], lo[2], lo[3])),
         nir_imm_ivec4(&b, hi[0], hi[1], hi[2], hi[3]));
   else if (hi[0] | hi[1] | hi[2] | hi[3])
      t = nir_fmin(
         &b, nir_fmax(&b, t, nir_imm_ivec4(&b, lo[0], lo[1], lo[2], lo[3])),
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

/* The address of texel x, y of a side pushed from byte `at` as base, pitch,
 * tiled, a spare word and x0 | y0 << 16: a tiled side's pitch counts tiles of
 * 4-byte texels, a linear one's bytes. */
static nir_def *
side_address(nir_builder *b, unsigned at, nir_def *x, nir_def *y)
{
   nir_def *p = pushed(b, 4, at), *t = nir_channel(b, p, 2);
   nir_def *o = pushed(b, 1, at + 16);
   nir_def *tx = nir_iadd(b, x, nir_iand_imm(b, o, 0xffff));
   nir_def *ty = nir_iadd(b, y, nir_ushr_imm(b, o, 16));
   nir_def *tile =
      nir_iadd(b, nir_imul(b, nir_ushr_imm(b, ty, 2), nir_channel(b, p, 1)),
               nir_ushr_imm(b, tx, 2));
   nir_def *in = nir_ior(b, nir_iand_imm(b, tx, 3),
                         nir_ishl_imm(b, nir_iand_imm(b, ty, 3), 2));
   nir_def *tiled =
      nir_iadd(b, nir_imul_imm(b, tile, 64), nir_imul_imm(b, in, 4));
   nir_def *linear = nir_iadd(b, nir_imul(b, ty, nir_channel(b, p, 1)),
                              nir_imul_imm(b, tx, 4));
   return nir_iadd(b, nir_channel(b, p, 0),
                   nir_bcsel(b, nir_ine_imm(b, t, 0), tiled, linear));
}

/* A D24 texel between a buffer's X8_D24 words and the FP32 its depth plane
 * holds, at the fragment: the source side pushed at byte 0, the destination
 * at 20. */
struct nir_shader *
borgvk_meta_d24_fs(bool to_plane)
{
   nir_builder b = init(MESA_SHADER_FRAGMENT, "borgvk_meta_d24");
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *x = nir_f2u32(&b, nir_channel(&b, fc, 0)),
           *y = nir_f2u32(&b, nir_channel(&b, fc, 1));
   nir_def *v =
      nir_load_global(&b, 1, 32, side_address(&b, 0, x, y), .align_mul = 4);
   /* d/(2^24-1) as two exact products, back as z * 2^24 - z */
   b.fp_math_ctrl = nir_fp_exact;
   nir_def *w;
   if (to_plane) {
      nir_def *d = nir_u2f32(&b, nir_iand_imm(&b, v, 0xffffff));
      w = nir_fadd(&b, nir_fmul_imm(&b, d, 0x1p-24),
                   nir_fmul_imm(&b, d, 0x1p-48));
   } else {
      nir_def *z = nir_fsat(&b, v);
      w = nir_f2u32(&b, nir_fround_even(
                           &b, nir_fsub(&b, nir_fmul_imm(&b, z, 0x1p24), z)));
   }
   nir_store_global(&b, w, side_address(&b, 20, x, y), .align_mul = 4,
                    .write_mask = 1);
   return b.shader;
}

/* Bitfield extracts as shifts: borgc has none. */
static bool
lower_bfe(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_ubfe && alu->op != nir_op_ibfe)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *v = nir_ssa_for_alu_src(b, alu, 0),
           *off = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *bits = nir_ssa_for_alu_src(b, alu, 2);
   nir_def *up = nir_ishl(b, v, nir_isub(b, nir_isub_imm(b, 32, off), bits));
   nir_def *down = nir_isub_imm(b, 32, bits);
   nir_def *r =
      alu->op == nir_op_ubfe ? nir_ushr(b, up, down) : nir_ishr(b, up, down);
   nir_def_replace(&alu->def, r);
   return true;
}

/* The texel of an ETC2 or EAC level at the fragment, decoded: its block from
 * memory (pushed: the level's address and the bytes of a row of blocks). */
struct nir_shader *
borgvk_meta_etc2_fs(uint32_t format)
{
   nir_builder b = init(MESA_SHADER_FRAGMENT, "borgvk_meta_etc2");
   const bool wide = (format >= VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK &&
                      format <= VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK) ||
                     format >= VK_FORMAT_EAC_R11G11_UNORM_BLOCK;
   nir_def *p = pushed(&b, 2, 0);
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *x = nir_f2u32(&b, nir_channel(&b, fc, 0)),
           *y = nir_f2u32(&b, nir_channel(&b, fc, 1));
   nir_def *row = nir_imul(&b, nir_ushr_imm(&b, y, 2), nir_channel(&b, p, 1));
   nir_def *col = nir_imul_imm(&b, nir_ushr_imm(&b, x, 2), wide ? 16 : 8);
   nir_def *at = nir_iadd(&b, nir_channel(&b, p, 0), nir_iadd(&b, row, col));
   nir_def *w[4];
   for (unsigned i = 0; i < 4; i++)
      w[i] = i >= (wide ? 4 : 2)
                ? nir_imm_int(&b, 0)
                : nir_load_global(&b, 1, 32, nir_iadd_imm(&b, at, 4 * i),
                                  .align_mul = 4);
   nir_def *pixel =
      nir_vec2(&b, nir_iand_imm(&b, x, 3), nir_iand_imm(&b, y, 3));
   nir_def *c = vk_texcompress_etc2_decode(&b, nir_vec(&b, w, 4), pixel,
                                           nir_imm_int(&b, format));
   output(&b, c, FRAG_RESULT_DATA0, nir_type_float32);
   nir_shader_alu_pass(b.shader, lower_bfe, nir_metadata_control_flow, NULL);
   return b.shader;
}

/* An indirect draw's counts from its command into the values of its parameter
 * block (DRAW_* at bytes 8, 16, ... 48) and a point's or line's first and
 * vertex offset draw words, at the fragment. Pushed: the command, the block,
 * the kind (0 a draw, 1 indexed, 2 points, 3 lines, 4 a line strip; bit 4
 * indexed points or lines), the index buffer and its index size's shift, the
 * draw words and the triangles the list has room for. */
struct nir_shader *
borgvk_meta_indirect_fs(void)
{
   nir_builder b = init(MESA_SHADER_FRAGMENT, "borgvk_meta_indirect");
   nir_def *p = pushed(&b, 4, 0), *q = pushed(&b, 3, 16);
   nir_def *blk = nir_channel(&b, p, 1), *kind = nir_channel(&b, p, 2);
   nir_def *room = nir_channel(&b, q, 2), *zero = nir_imm_int(&b, 0);
   nir_def *c[5];
   for (unsigned i = 0; i < 5; i++)
      c[i] = nir_load_global(&b, 1, 32,
                             nir_iadd_imm(&b, nir_channel(&b, p, 0), 4 * i),
                             .align_mul = 4);
   nir_def *k = nir_iand_imm(&b, kind, 15);
   nir_def *indexed = nir_ior(&b, nir_ieq_imm(&b, k, 1),
                              nir_ine_imm(&b, nir_iand_imm(&b, kind, 16), 0));
   nir_def *last =
      nir_iadd_imm(&b, nir_umax(&b, c[0], nir_imm_int(&b, 1)), -1);
   nir_def *pairs = nir_imul_imm(&b, nir_ushr_imm(&b, c[0], 1), 6);
   nir_def *n =
      nir_bcsel(&b, nir_ieq_imm(&b, k, 2), nir_imul_imm(&b, c[0], 3),
                nir_bcsel(&b, nir_ieq_imm(&b, k, 3), pairs,
                          nir_bcsel(&b, nir_ieq_imm(&b, k, 4),
                                    nir_imul_imm(&b, last, 6), c[0])));
   n = nir_umin(&b, n, room);
   nir_def *inst = nir_umin(
      &b, c[1], nir_udiv(&b, room, nir_umax(&b, n, nir_imm_int(&b, 1))));
   nir_def *voff = nir_bcsel(&b, indexed, c[3], zero);
   nir_def *ib = nir_iadd(&b, nir_channel(&b, p, 3),
                          nir_ishl(&b, c[2], nir_channel(&b, q, 0)));
   nir_def *v[6] = {
      n,
      inst,
      nir_bcsel(&b, nir_ieq_imm(&b, k, 0), c[2], zero),
      nir_bcsel(&b, indexed, c[4], c[3]),
      nir_bcsel(&b, nir_ieq_imm(&b, k, 1), voff, zero),
      nir_bcsel(&b, nir_ieq_imm(&b, k, 1), ib, zero),
   };
   for (unsigned i = 0; i < 6; i++)
      nir_store_global(&b, v[i], nir_iadd_imm(&b, blk, 8 + 8 * i),
                       .align_mul = 4, .write_mask = 1);
   nir_push_if(&b, nir_uge_imm(&b, k, 2));
   nir_def *dw = nir_channel(&b, q, 1);
   nir_store_global(&b, c[2], dw, .align_mul = 4, .write_mask = 1);
   nir_store_global(&b, voff, nir_iadd_imm(&b, dw, 4), .align_mul = 4,
                    .write_mask = 1);
   nir_pop_if(&b, NULL);
   return b.shader;
}

/* A query's result as vkCmdCopyQueryPoolResults writes it, at the fragment.
 * Pushed: the query's words (result low, high, availability), where it goes
 * and the flags (VkQueryResultFlags): the value only when available or
 * partial, 32 bits saturated, then the availability. */
struct nir_shader *
borgvk_meta_query_fs(void)
{
   nir_builder b = init(MESA_SHADER_FRAGMENT, "borgvk_meta_query");
   nir_def *p = pushed(&b, 3, 0), *dst = nir_channel(&b, p, 1),
           *flags = nir_channel(&b, p, 2);
   nir_def *w[3];
   for (unsigned i = 0; i < 3; i++)
      w[i] = nir_load_global(&b, 1, 32,
                             nir_iadd_imm(&b, nir_channel(&b, p, 0), 4 * i),
                             .align_mul = 4);
   nir_def *wide =
      nir_ine_imm(&b, nir_iand_imm(&b, flags, VK_QUERY_RESULT_64_BIT), 0);
   nir_def *avail = nir_ine_imm(&b, w[2], 0);
   nir_def *value = nir_ior(
      &b, avail,
      nir_ine_imm(&b, nir_iand_imm(&b, flags, VK_QUERY_RESULT_PARTIAL_BIT),
                  0));
   nir_def *lo = nir_bcsel(&b, nir_ior(&b, wide, nir_ieq_imm(&b, w[1], 0)),
                           w[0], nir_imm_int(&b, -1));
   nir_push_if(&b, value);
   nir_store_global(&b, lo, dst, .align_mul = 4, .write_mask = 1);
   nir_push_if(&b, wide);
   nir_store_global(&b, w[1], nir_iadd_imm(&b, dst, 4), .align_mul = 4,
                    .write_mask = 1);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_push_if(
      &b,
      nir_ine_imm(
         &b, nir_iand_imm(&b, flags, VK_QUERY_RESULT_WITH_AVAILABILITY_BIT),
         0));
   nir_def *at = nir_iadd(
      &b, dst, nir_bcsel(&b, wide, nir_imm_int(&b, 8), nir_imm_int(&b, 4)));
   nir_store_global(&b, nir_b2i32(&b, avail), at, .align_mul = 4,
                    .write_mask = 1);
   nir_push_if(&b, wide);
   nir_store_global(&b, nir_imm_int(&b, 0), nir_iadd_imm(&b, at, 4),
                    .align_mul = 4, .write_mask = 1);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
   return b.shader;
}
