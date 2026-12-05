/*
 * Copyright © 2026 Andreas Wendleder
 * SPDX-License-Identifier: MIT
 *
 * See borg_nir_passes.h for why this is shared rather than duplicated.
 */
#include "borg_nir_passes.h"

#include "glsl_types.h"
#include "nir_builder.h"
#include "nir_builtin_builder.h"
#include "nir_format_convert.h"
#include "util/format/u_format.h"
#include "util/ralloc.h"

#include <math.h>
#include <stdlib.h>

const struct spirv_to_nir_options borg_spirv_options = {
   .environment            = NIR_SPIRV_VULKAN,
   .ubo_addr_format        = nir_address_format_vec2_index_32bit_offset,
   .ssbo_addr_format       = nir_address_format_vec2_index_32bit_offset,
   .phys_ssbo_addr_format  = nir_address_format_64bit_global,
   .push_const_addr_format = nir_address_format_logical,
   .shared_addr_format     = nir_address_format_32bit_offset,
   .constant_addr_format   = nir_address_format_64bit_global,
};

const struct nir_shader_compiler_options borg_nir_options = {
   /* nir_opt_large_constants' small tables */
   .lower_int64_options = nir_lower_shift64 | nir_lower_bcsel64,
   .lower_fdiv = true,
   .has_isub = true,
   .lower_ineg = true,
   .lower_fceil = true,
   .lower_fsat = true,
   .lower_flrp32 = true,
   .lower_ffract = true,
   .lower_fsign = true,
   .lower_extract_byte = true,
   .lower_extract_word = true,
   .lower_insert_byte = true,
   .lower_insert_word = true,
   .lower_unpack_unorm_4x8 = true,
   .lower_pack_unorm_4x8 = true,
   .lower_pack_snorm_4x8 = true,
   .lower_unpack_snorm_4x8 = true,
   .lower_pack_unorm_2x16 = true,
   .lower_unpack_unorm_2x16 = true,
   .lower_pack_snorm_2x16 = true,
   .lower_unpack_snorm_2x16 = true,
   .lower_bitfield_extract = true,
   .lower_bitfield_insert = true,
   .lower_bitfield_reverse = true,
   .lower_isign = true,
   .lower_iabs = true,
   .lower_mul_2x32_64 = true,
   .lower_uadd_sat = true,
   .lower_usub_sat = true,
   .lower_iadd_sat = true,
   .lower_fmod = true,
   .max_unroll_iterations = 32,   /* graphics shaders have no loops: constant loops are unrolled */
};

/* Location (vec4-slot) sizing for nir_lower_io of varyings. */
static unsigned
borg_type_size(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

/* Compute: texel buffers.  A texelFetch on a textureBuffer / imageLoad on an imageBuffer
 * becomes four word loads from the binding's window, 16 bytes per texel.  The buffer view's
 * format is only known at dispatch, so the driver decodes the view into that canonical
 * four-word layout (RGBA as the shader's declared type: float, uint or int bits) before the
 * dispatch; the shader never sees the format. */
static bool
borg_image_atomic(const nir_intrinsic_instr *i)
{
   return i->intrinsic == nir_intrinsic_image_deref_atomic ||
          i->intrinsic == nir_intrinsic_image_deref_atomic_swap;
}

/* A 2D or 3D image of R32 or RGBA8 texels: one word per texel, packed in the shader. Every other
 * storage image is RGBA32 per texel, decoded and packed by the driver (dispatch.rs). */
static bool
borg_image_words(const nir_intrinsic_instr *i)
{
   const enum pipe_format f = nir_intrinsic_format(i);
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(i);
   return (dim == GLSL_SAMPLER_DIM_2D || dim == GLSL_SAMPLER_DIM_3D) &&
          !nir_intrinsic_image_array(i) &&
          (f == PIPE_FORMAT_NONE || f == PIPE_FORMAT_R32_UINT || f == PIPE_FORMAT_R32_SINT ||
           f == PIPE_FORMAT_R32_FLOAT || f == PIPE_FORMAT_R8G8B8A8_UNORM ||
           f == PIPE_FORMAT_R8G8B8A8_UINT || f == PIPE_FORMAT_R8G8B8A8_SINT);
}

bool
borg_lower_image_in_place(enum pipe_format f)
{
   const struct util_format_description *d = util_format_description(f);
   if (!d || d->layout != UTIL_FORMAT_LAYOUT_PLAIN || d->block.width != 1 || d->block.bits % 32 ||
       d->block.bits > 128 || d->nr_channels < 1 || d->nr_channels > 4)
      return false;
   for (unsigned i = 0; i < d->nr_channels; i++) {
      const struct util_format_channel_description *c = &d->channel[i];
      if (c->size == 0 || c->size > 32 || c->shift / 32 != (c->shift + c->size - 1) / 32 ||
          (c->type == UTIL_FORMAT_TYPE_FLOAT && c->size != 16 && c->size != 32) ||
          (c->type != UTIL_FORMAT_TYPE_FLOAT && c->type != UTIL_FORMAT_TYPE_UNSIGNED &&
           c->type != UTIL_FORMAT_TYPE_SIGNED))
         return false;
   }
   return true;
}

static bool
borg_texel_buffer_filter(const nir_instr *instr, const void *data)
{
   if (instr->type == nir_instr_type_tex) {
      const nir_tex_instr *tex = nir_instr_as_tex(instr);
      return tex->op == nir_texop_txf &&
             (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF || tex->sampler_dim == GLSL_SAMPLER_DIM_2D);
   }
   if (instr->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
      return i->intrinsic == nir_intrinsic_image_deref_size ||
             ((i->intrinsic == nir_intrinsic_image_deref_store ||
               i->intrinsic == nir_intrinsic_image_deref_load || borg_image_atomic(i)) &&
              (nir_intrinsic_image_dim(i) == GLSL_SAMPLER_DIM_BUF ||
               nir_intrinsic_image_dim(i) == GLSL_SAMPLER_DIM_1D ||
               nir_intrinsic_image_dim(i) == GLSL_SAMPLER_DIM_2D ||
               nir_intrinsic_image_dim(i) == GLSL_SAMPLER_DIM_3D ||
               nir_intrinsic_image_dim(i) == GLSL_SAMPLER_DIM_CUBE));
   }
   return false;
}

/* A flat float varying is the provoking vertex's bits, like an integer one: the load says so. */
static bool
borg_flat_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;
   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   const unsigned slot = sem.location - VARYING_SLOT_VAR0 +
                         (nir_src_is_const(intr->src[0]) ? nir_src_as_uint(intr->src[0]) : 0);
   if (sem.location < VARYING_SLOT_VAR0 || slot > 63 || !(*(uint64_t *)data >> slot & 1) ||
       nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr)) != nir_type_float)
      return false;
   nir_intrinsic_set_dest_type(intr, nir_type_uint | intr->def.bit_size);
   return true;
}

static bool
borg_frag_image_filter(const nir_instr *instr, const void *data)
{
   /* A storage image in place (a 2D one: draw.rs binds no other). */
   if (instr->type == nir_instr_type_intrinsic && borg_texel_buffer_filter(instr, data)) {
      const nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
      nir_variable *var = nir_deref_instr_get_variable(nir_src_as_deref(i->src[0]));
      if (var && !borg_image_atomic(i) && nir_intrinsic_image_dim(i) == GLSL_SAMPLER_DIM_2D &&
          !nir_intrinsic_image_array(i) && borg_lower_image_in_place(var->data.image.format))
         return true;
   }
   return instr->type == nir_instr_type_intrinsic && borg_texel_buffer_filter(instr, data) &&
          nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_image_deref_size &&
          ((borg_image_words(nir_instr_as_intrinsic(instr)) &&
            nir_intrinsic_image_dim(nir_instr_as_intrinsic(instr)) == GLSL_SAMPLER_DIM_2D) ||
           nir_intrinsic_image_dim(nir_instr_as_intrinsic(instr)) == GLSL_SAMPLER_DIM_BUF) &&
          !borg_image_atomic(nir_instr_as_intrinsic(instr));
}

/* The constant array element a deref names; the driver maps (binding, element) to a slot. */
static nir_def *
borg_deref_elem(nir_builder *b, nir_deref_instr *d)
{
   return d && d->deref_type == nir_deref_type_array && nir_src_is_const(d->arr.index)
             ? nir_imm_int(b, nir_src_as_uint(d->arr.index)) : nir_imm_int(b, 0);
}

static nir_def *borg_unpack(nir_builder *b, nir_def *const *words, enum pipe_format f,
                            unsigned n);

/* A compute storage image in place (borg_lower_image_in_place): its descriptor's words. */
static bool
borg_image_direct(nir_builder *b, nir_variable *var)
{
   return (b->shader->info.stage == MESA_SHADER_COMPUTE ||
           b->shader->info.stage == MESA_SHADER_FRAGMENT ||
           b->shader->info.stage == MESA_SHADER_VERTEX) &&
          borg_lower_image_in_place(var->data.image.format);
}

static nir_def *
borg_image_desc(nir_builder *b, nir_deref_instr *deref, nir_variable *var, unsigned word,
                unsigned n)
{
   const nir_address_format f = borg_spirv_options.ssbo_addr_format;
   nir_def *idx = nir_vulkan_resource_index(b, nir_address_format_num_components(f),
                                            nir_address_format_bit_size(f),
                                            borg_deref_elem(b, deref),
                                            .desc_set = var->data.descriptor_set,
                                            .binding = var->data.binding,
                                            .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *desc = nir_load_vulkan_descriptor(b, nir_address_format_num_components(f),
                                              nir_address_format_bit_size(f),
                                              idx, .desc_type = nir_descriptor_type_storage_buffer);
   return nir_load_ssbo(b, n, 32, nir_channel(b, desc, 0), nir_imm_int(b, 4 * word),
                        .align_mul = 4);
}

/* The texel's address: base + layer or slice * stride + (y >> s) * row + (x >> s) * x stride
 * + ((y & m) * 4 + (x & m)) * texel size, m = (1 << s) - 1. A linear image has s = 0 and the texel
 * size as x stride; one in 4x4 tiles has s = 2 and a tile's bytes (texels::storage_layout). */
static nir_def *
borg_image_addr(nir_builder *b, nir_intrinsic_instr *i, nir_variable *var)
{
   nir_deref_instr *deref = nir_src_as_deref(i->src[0]);
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(i);
   const bool buf = dim == GLSL_SAMPLER_DIM_BUF;
   nir_def *d = borg_image_desc(b, deref, var, 0, buf ? 4 : 3);
   const unsigned nc = nir_image_intrinsic_coord_components(i);
   nir_def *c = i->src[1].ssa;
   nir_def *x = nir_channel(b, c, 0);
   /* A texel buffer is robust: an index past its end stays in it. */
   if (buf)
      x = nir_umin(b, x, nir_iadd_imm(b, nir_channel(b, d, 3), -1));
   nir_def *y = dim == GLSL_SAMPLER_DIM_1D || buf ? nir_imm_int(b, 0) : nir_channel(b, c, 1);
   nir_def *l = nc == 2 && dim == GLSL_SAMPLER_DIM_1D ? nir_channel(b, c, 1)
                : nc >= 3                            ? nir_channel(b, c, 2) : nir_imm_int(b, 0);
   const unsigned bpp = util_format_get_blocksize(var->data.image.format);
   if (buf)
      return nir_iadd(b, nir_channel(b, d, 0), nir_imul_imm(b, x, bpp));
   nir_def *t = borg_image_desc(b, deref, var, 6, 2);
   nir_def *sh = nir_channel(b, t, 1);
   nir_def *m = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), sh), -1);
   nir_def *in = nir_iadd(b, nir_ishl_imm(b, nir_iand(b, y, m), 2), nir_iand(b, x, m));
   nir_def *at = nir_iadd(b, nir_imul(b, l, nir_channel(b, d, 2)),
                          nir_imul(b, nir_ushr(b, y, sh), nir_channel(b, d, 1)));
   at = nir_iadd(b, at, nir_imul(b, nir_ushr(b, x, sh), nir_channel(b, t, 0)));
   return nir_iadd(b, nir_channel(b, d, 0), nir_iadd(b, at, nir_imul_imm(b, in, bpp)));
}

/* A texel's words from the shader's RGBA value, in the image's format. */
static nir_def *
borg_image_pack(nir_builder *b, nir_def *v, enum pipe_format f)
{
   const struct util_format_description *d = util_format_description(f);
   nir_def *w[4] = { NULL };
   for (unsigned k = 0; k < 4; k++) {
      const unsigned i = d->swizzle[k];
      if (i > PIPE_SWIZZLE_W)
         continue;
      const struct util_format_channel_description *ch = &d->channel[i];
      const unsigned sz = ch->size, max = sz == 32 ? UINT32_MAX : (1u << sz) - 1;
      nir_def *c = nir_channel(b, v, k);
      if (ch->type == UTIL_FORMAT_TYPE_FLOAT && sz == 16)
         c = nir_iand_imm(b, nir_pack_half_2x16(b, nir_vec2(b, c, nir_imm_float(b, 0))), 0xffff);
      else if (ch->normalized && ch->type == UTIL_FORMAT_TYPE_UNSIGNED)
         c = nir_f2u32(b, nir_fround_even(b, nir_fmul_imm(b, nir_fsat(b, c), (float)max)));
      else if (ch->normalized)
         c = nir_f2i32(b, nir_fround_even(b, nir_fmul_imm(
            b, nir_fmin(b, nir_fmax(b, c, nir_imm_float(b, -1)), nir_imm_float(b, 1)),
            (float)(max >> 1))));
      if (sz < 32)
         c = nir_ishl_imm(b, nir_iand_imm(b, c, max), ch->shift % 32);
      nir_def **word = &w[ch->shift / 32];
      *word = *word ? nir_ior(b, *word, c) : c;
   }
   const unsigned nw = d->block.bits / 32;
   for (unsigned k = 0; k < nw; k++)
      if (!w[k])
         w[k] = nir_imm_int(b, 0);
   return nir_vec(b, w, nw);
}

static nir_def *
borg_image_direct_lower(nir_builder *b, nir_intrinsic_instr *st, nir_variable *var)
{
   const enum pipe_format f = var->data.image.format;
   nir_def *addr = borg_image_addr(b, st, var);
   if (st->intrinsic == nir_intrinsic_image_deref_atomic)
      return nir_global_atomic(b, 32, addr, st->src[3].ssa,
                               .atomic_op = nir_intrinsic_atomic_op(st));
   if (st->intrinsic == nir_intrinsic_image_deref_atomic_swap)
      return nir_global_atomic_swap(b, 32, addr, st->src[3].ssa, st->src[4].ssa,
                                    .atomic_op = nir_intrinsic_atomic_op(st));
   if (st->intrinsic == nir_intrinsic_image_deref_store) {
      nir_def *w = borg_image_pack(b, st->src[3].ssa, f);
      nir_store_global(b, w, addr, .write_mask = BITFIELD_MASK(w->num_components), .align_mul = 4);
      return NIR_LOWER_INSTR_PROGRESS_REPLACE;
   }
   const struct util_format_description *d = util_format_description(f);
   nir_def *ld = nir_load_global(b, d->block.bits / 32, 32, addr, .align_mul = 4);
   nir_def *words[4];
   for (unsigned k = 0; k < ld->num_components; k++)
      words[k] = nir_channel(b, ld, k);
   return borg_unpack(b, words, f, st->def.num_components);
}

/* imageSize: the driver keeps width, height and depth or layers in the last 16 bytes of the
 * binding's window, or in words 3 to 5 of an image in place. */
static nir_def *
borg_image_size(nir_builder *b, nir_intrinsic_instr *i)
{
   nir_deref_instr *deref = nir_src_as_deref(i->src[0]);
   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (!var)
      return NULL;
   if (borg_image_direct(b, var)) {
      nir_def *s = borg_image_desc(b, deref, var, 3, 3);
      nir_def *w = nir_channel(b, s, 0), *h = nir_channel(b, s, 1), *dl = nir_channel(b, s, 2);
      switch (nir_intrinsic_image_dim(i)) {
      case GLSL_SAMPLER_DIM_BUF:
      case GLSL_SAMPLER_DIM_1D:
         return nir_intrinsic_image_array(i) ? nir_vec2(b, w, dl) : w;
      case GLSL_SAMPLER_DIM_2D:
      case GLSL_SAMPLER_DIM_CUBE:
         return nir_intrinsic_image_array(i) ? nir_vec3(b, w, h, dl) : nir_vec2(b, w, h);
      default:
         return nir_vec3(b, w, h, dl);
      }
   }
   const nir_address_format f = borg_spirv_options.ssbo_addr_format;
   nir_def *idx = nir_vulkan_resource_index(b, nir_address_format_num_components(f),
                                            nir_address_format_bit_size(f),
                                            borg_deref_elem(b, deref),
                                            .desc_set = var->data.descriptor_set,
                                            .binding = var->data.binding,
                                            .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *desc = nir_load_vulkan_descriptor(b, nir_address_format_num_components(f),
                                              nir_address_format_bit_size(f),
                                              idx, .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *size = nir_load_ssbo(b, 3, 32, nir_channel(b, desc, 0),
                                 nir_imm_int(b, BORG_CS_SLOT_BYTES - 16), .align_mul = 16);
   nir_def *w = nir_channel(b, size, 0), *h = nir_channel(b, size, 1), *d = nir_channel(b, size, 2);
   switch (nir_intrinsic_image_dim(i)) {
   case GLSL_SAMPLER_DIM_1D:
      return nir_intrinsic_image_array(i) ? nir_vec2(b, w, d) : w;
   case GLSL_SAMPLER_DIM_BUF:
      return w;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_CUBE:
      return nir_intrinsic_image_array(i) ? nir_vec3(b, w, h, d) : nir_vec2(b, w, h);
   default:
      return nir_vec3(b, w, h, d);
   }
}

static nir_def *
borg_texel_buffer_lower(nir_builder *b, nir_instr *instr, void *data)
{
   nir_deref_instr *deref;
   nir_def *coord;
   if (instr->type == nir_instr_type_intrinsic &&
       nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_image_deref_size)
      return borg_image_size(b, nir_instr_as_intrinsic(instr));
   if (instr->type == nir_instr_type_intrinsic &&
       (nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_image_deref_store ||
        nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_image_deref_load ||
        borg_image_atomic(nir_instr_as_intrinsic(instr))) &&
       nir_intrinsic_image_dim(nir_instr_as_intrinsic(instr)) == GLSL_SAMPLER_DIM_BUF) {
      nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
      nir_variable *bvar = nir_deref_instr_get_variable(nir_src_as_deref(st->src[0]));
      if (bvar && borg_image_direct(b, bvar))
         return borg_image_direct_lower(b, st, bvar);
   }
   if (instr->type == nir_instr_type_intrinsic &&
       (nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_image_deref_store ||
        nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_image_deref_load ||
        borg_image_atomic(nir_instr_as_intrinsic(instr))) &&
       nir_intrinsic_image_dim(nir_instr_as_intrinsic(instr)) != GLSL_SAMPLER_DIM_BUF) {
      /* A 2D image store (single 32-bit texel formats): the binding's window holds the image's
       * width in word 0, then the texels row by row; the host copies the image in and back. */
      nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
      nir_variable *ivar = nir_deref_instr_get_variable(nir_src_as_deref(st->src[0]));
      if (!ivar)
         return NULL;
      if (borg_image_direct(b, ivar))
         return borg_image_direct_lower(b, st, ivar);
      const nir_address_format afmt = borg_spirv_options.ssbo_addr_format;
      nir_def *ridx = nir_vulkan_resource_index(b, nir_address_format_num_components(afmt),
                                                nir_address_format_bit_size(afmt),
                                                borg_deref_elem(b, nir_src_as_deref(st->src[0])),
                                                .desc_set = ivar->data.descriptor_set,
                                                .binding = ivar->data.binding,
                                                .desc_type = nir_descriptor_type_storage_buffer);
      nir_def *rdesc = nir_load_vulkan_descriptor(b, nir_address_format_num_components(afmt),
                                                  nir_address_format_bit_size(afmt), ridx,
                                                  .desc_type = nir_descriptor_type_storage_buffer);
      nir_def *buf = nir_channel(b, rdesc, 0);
      nir_def *width = nir_load_ssbo(b, 1, 32, buf, nir_imm_int(b, 0), .align_mul = 4);
      if (!borg_image_words(st)) {
         /* Width and height in the window's first 16 bytes, then the texels of every layer. */
         const unsigned nc = nir_image_intrinsic_coord_components(st);
         nir_def *c[3];
         for (unsigned k = 0; k < 3; k++)
            c[k] = k < nc ? nir_channel(b, st->src[1].ssa, k) : nir_imm_int(b, 0);
         nir_def *height = nir_load_ssbo(b, 1, 32, buf, nir_imm_int(b, 4), .align_mul = 4);
         nir_def *t = nir_iadd(b, nir_imul(b, nir_iadd(b, nir_imul(b, c[2], height), c[1]), width),
                               c[0]);
         nir_def *at = nir_iadd_imm(b, nir_ishl_imm(b, t, 4), 16);
         if (borg_image_atomic(st))
            return st->intrinsic == nir_intrinsic_image_deref_atomic
                      ? nir_ssbo_atomic(b, 32, buf, at, st->src[3].ssa,
                                        .atomic_op = nir_intrinsic_atomic_op(st))
                      : nir_ssbo_atomic_swap(b, 32, buf, at, st->src[3].ssa, st->src[4].ssa,
                                             .atomic_op = nir_intrinsic_atomic_op(st));
         if (st->intrinsic == nir_intrinsic_image_deref_load)
            return nir_load_ssbo(b, 4, 32, buf, at, .align_mul = 16);
         nir_store_ssbo(b, st->src[3].ssa, buf, at, .write_mask = 0xf, .align_mul = 16);
         return NIR_LOWER_INSTR_PROGRESS_REPLACE;
      }
      nir_def *x = nir_channel(b, st->src[1].ssa, 0);
      nir_def *y = nir_channel(b, st->src[1].ssa, 1);
      if (nir_intrinsic_image_dim(st) == GLSL_SAMPLER_DIM_3D) {
         /* Slices follow each other; the height is in the size words at the window's end. */
         nir_def *height = nir_load_ssbo(b, 1, 32, buf, nir_imm_int(b, BORG_CS_SLOT_BYTES - 12),
                                         .align_mul = 4);
         y = nir_iadd(b, nir_imul(b, nir_channel(b, st->src[1].ssa, 2), height), y);
      }
      nir_def *word = nir_iadd(b, nir_iadd(b, nir_imul(b, y, width), x), nir_imm_int(b, 1));
      const enum pipe_format fmt = nir_intrinsic_format(st);
      const bool rgba8 = fmt == PIPE_FORMAT_R8G8B8A8_UNORM;
      const bool rgba8i = fmt == PIPE_FORMAT_R8G8B8A8_UINT || fmt == PIPE_FORMAT_R8G8B8A8_SINT;
      if (st->intrinsic == nir_intrinsic_image_deref_atomic)
         return nir_ssbo_atomic(b, 32, buf, nir_ishl_imm(b, word, 2), st->src[3].ssa,
                                .atomic_op = nir_intrinsic_atomic_op(st));
      if (st->intrinsic == nir_intrinsic_image_deref_atomic_swap)
         return nir_ssbo_atomic_swap(b, 32, buf, nir_ishl_imm(b, word, 2), st->src[3].ssa,
                                     st->src[4].ssa, .atomic_op = nir_intrinsic_atomic_op(st));
      if (st->intrinsic == nir_intrinsic_image_deref_load) {
         nir_def *v = nir_load_ssbo(b, 1, 32, buf, nir_ishl_imm(b, word, 2), .align_mul = 4);
         if (rgba8i) {
            nir_def *c[4];
            for (unsigned i = 0; i < 4; i++) {
               nir_def *s = nir_ushr_imm(b, v, 8 * i);
               c[i] = fmt == PIPE_FORMAT_R8G8B8A8_SINT ? nir_ishr_imm(b, nir_ishl_imm(b, s, 24), 24)
                                                       : nir_iand_imm(b, s, 255);
            }
            return nir_vec(b, c, 4);
         }
         return rgba8 ? nir_unpack_unorm_4x8(b, v)
                : nir_vec4(b, v, nir_imm_int(b, 0), nir_imm_int(b, 0), nir_imm_int(b, 0));
      }
      nir_def *val;
      if (rgba8i) {
         val = nir_iand_imm(b, nir_channel(b, st->src[3].ssa, 3), 255);
         for (int i = 2; i >= 0; i--)
            val = nir_iadd(b, nir_ishl_imm(b, val, 8),
                           nir_iand_imm(b, nir_channel(b, st->src[3].ssa, i), 255));
      } else {
         val = rgba8 ? nir_pack_unorm_4x8(b, st->src[3].ssa) : nir_channel(b, st->src[3].ssa, 0);
      }
      nir_store_ssbo(b, val, buf, nir_ishl_imm(b, word, 2), .write_mask = 1, .align_mul = 4);
      return NIR_LOWER_INSTR_PROGRESS_REPLACE;
   }
   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      int di = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
      int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      if (di < 0 || ci < 0)
         return NULL;
      deref = nir_src_as_deref(tex->src[di].src);
      coord = nir_channel(b, tex->src[ci].src.ssa, 0);
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_2D) {
         /* A sampled 2D image or array (the view's base level): the window is 16 bytes of header
          * (word 0 = width, word 1 = height), then the canonical texels row by row,
          * layer by layer. */
         nir_variable *tvar = deref ? nir_deref_instr_get_variable(deref) : NULL;
         if (!tvar)
            return NULL;
         const nir_address_format tf = borg_spirv_options.ssbo_addr_format;
         nir_def *ti = nir_vulkan_resource_index(b, nir_address_format_num_components(tf),
                                                 nir_address_format_bit_size(tf),
                                                 borg_deref_elem(b, deref),
                                                 .desc_set = tvar->data.descriptor_set,
                                                 .binding = tvar->data.binding,
                                                 .desc_type = nir_descriptor_type_storage_buffer);
         nir_def *td = nir_load_vulkan_descriptor(b, nir_address_format_num_components(tf),
                                                  nir_address_format_bit_size(tf), ti,
                                                  .desc_type = nir_descriptor_type_storage_buffer);
         nir_def *tb = nir_channel(b, td, 0);
         nir_def *w = nir_load_ssbo(b, 1, 32, tb, nir_imm_int(b, 0), .align_mul = 16);
         nir_def *y = nir_channel(b, tex->src[ci].src.ssa, 1);
         if (tex->is_array) {
            nir_def *h = nir_load_ssbo(b, 1, 32, tb, nir_imm_int(b, 4), .align_mul = 4);
            y = nir_iadd(b, nir_imul(b, nir_channel(b, tex->src[ci].src.ssa, 2), h), y);
         }
         nir_def *texel = nir_iadd_imm(b, nir_iadd(b, nir_imul(b, y, w), coord), 1);
         return nir_load_ssbo(b, 4, 32, tb, nir_imul_imm(b, texel, 16), .align_mul = 16);
      }
   } else {
      nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
      deref = nir_src_as_deref(i->src[0]);
      coord = nir_channel(b, i->src[1].ssa, 0);
   }
   nir_variable *var = deref ? nir_deref_instr_get_variable(deref) : NULL;
   if (!var)
      return NULL;

   const nir_address_format fmt = borg_spirv_options.ssbo_addr_format;
   nir_def *idx = nir_vulkan_resource_index(b, nir_address_format_num_components(fmt),
                                            nir_address_format_bit_size(fmt),
                                            borg_deref_elem(b, deref),
                                            .desc_set = var->data.descriptor_set,
                                            .binding = var->data.binding,
                                            .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *desc = nir_load_vulkan_descriptor(b, nir_address_format_num_components(fmt),
                                              nir_address_format_bit_size(fmt), idx,
                                              .desc_type = nir_descriptor_type_storage_buffer);
   /* Robust: an index past the end stays at the last texel; the count is in the window's last 16
    * bytes (past the decoded texels the window holds whatever was there before). */
   nir_def *n = nir_load_ssbo(b, 1, 32, nir_channel(b, desc, 0),
                              nir_imm_int(b, BORG_CS_SLOT_BYTES - 16), .align_mul = 16);
   coord = nir_umin(b, coord, nir_iadd_imm(b, nir_umax(b, n, nir_imm_int(b, 1)), -1));
   nir_def *off = nir_imul_imm(b, coord, 16);
   if (instr->type == nir_instr_type_intrinsic &&
       borg_image_atomic(nir_instr_as_intrinsic(instr))) {
      nir_intrinsic_instr *at = nir_instr_as_intrinsic(instr);
      return at->intrinsic == nir_intrinsic_image_deref_atomic
                ? nir_ssbo_atomic(b, 32, nir_channel(b, desc, 0), off, at->src[3].ssa,
                                  .atomic_op = nir_intrinsic_atomic_op(at))
                : nir_ssbo_atomic_swap(b, 32, nir_channel(b, desc, 0), off, at->src[3].ssa,
                                       at->src[4].ssa, .atomic_op = nir_intrinsic_atomic_op(at));
   }
   if (instr->type == nir_instr_type_intrinsic &&
       nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_image_deref_store) {
      /* The driver encodes the changed texels back into the view's format after the dispatch. */
      nir_store_ssbo(b, nir_instr_as_intrinsic(instr)->src[3].ssa, nir_channel(b, desc, 0), off,
                     .write_mask = 0xf, .align_mul = 16);
      return NIR_LOWER_INSTR_PROGRESS_REPLACE;
   }
   return nir_load_ssbo(b, 4, 32, nir_channel(b, desc, 0), off, .align_mul = 16);
}

/* Cube sampling: the hardware takes the face (TEXA's layer) and the face coordinates s, t in
 * [0, 1]; the direction's major-axis projection is done here (Vulkan 16.5.4). The cube
 * becomes a 2D array sample whose layer is the face. An implicit-LOD sample gets an explicit
 * LOD from the direction's derivatives, which stay continuous where the quad's lanes pick
 * different faces (their projected (s, t) do not); gradients go through nir_lower_tex. */
static bool
borg_lower_cube(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE || tex->is_array)
      return false;
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (ci < 0)
      return false;
   b->cursor = nir_before_instr(instr);
   nir_def *c = tex->src[ci].src.ssa;
   nir_def *x = nir_channel(b, c, 0), *y = nir_channel(b, c, 1), *z = nir_channel(b, c, 2);
   /* Non-negative floats order like their bits: the comparisons are integer ones, two
    * instructions each. A sign test is the sign bit. */
   nir_def *ax = nir_fabs(b, x), *ay = nir_fabs(b, y), *az = nir_fabs(b, z);
   nir_def *xneg = nir_ilt_imm(b, x, 0), *yneg = nir_ilt_imm(b, y, 0), *zneg = nir_ilt_imm(b, z, 0);
   nir_def *nx = nir_fneg(b, x), *ny = nir_fneg(b, y), *nz = nir_fneg(b, z);
   /* per major axis: |ma|, sc, tc, face */
   nir_def *X[4] = { ax, nir_bcsel(b, xneg, z, nz), ny, nir_b2f32(b, xneg) };
   nir_def *Y[4] = { ay, x, nir_bcsel(b, yneg, nz, z), nir_fadd_imm(b, nir_b2f32(b, yneg), 2.0) };
   nir_def *Z[4] = { az, nir_bcsel(b, zneg, nx, x), ny, nir_fadd_imm(b, nir_b2f32(b, zneg), 4.0) };
   nir_def *x_over_y = nir_ult(b, ay, ax);                          /* X beats Y; ties go to Y */
   nir_def *not_z = nir_ior(b, nir_ult(b, az, ax), nir_ult(b, az, ay));   /* Z wins ties */
   nir_def *r[4];
   for (int i = 0; i < 4; i++)
      r[i] = nir_bcsel(b, not_z, nir_bcsel(b, x_over_y, X[i], Y[i]), Z[i]);
   nir_def *half_inv = nir_fmul_imm(b, nir_frcp(b, r[0]), 0.5f);
   nir_def *half = nir_imm_float(b, 0.5f);
   nir_def *st = nir_vec3(b, nir_ffma(b, r[1], half_inv, half), nir_ffma(b, r[2], half_inv, half),
                          r[3]);
   if (tex->op == nir_texop_tex || tex->op == nir_texop_txb) {
      /* With w = c x dc, d(s, t) * 2 |ma|^2 are w's two components off the major axis, so
       * |ds| + |dt| = (|wx| + |wy| + |wz| - |w[major]|) / (2 |ma|^2). */
      nir_def *rho = NULL;
      for (int axis = 0; axis < 2; axis++) {
         nir_def *d = axis ? nir_ddy(b, c) : nir_ddx(b, c);
         nir_def *dx = nir_channel(b, d, 0), *dy = nir_channel(b, d, 1), *dz = nir_channel(b, d, 2);
         nir_def *w[3] = { nir_fsub(b, nir_fmul(b, y, dz), nir_fmul(b, z, dy)),
                           nir_fsub(b, nir_fmul(b, z, dx), nir_fmul(b, x, dz)),
                           nir_fsub(b, nir_fmul(b, x, dy), nir_fmul(b, y, dx)) };
         nir_def *major = nir_bcsel(b, not_z, nir_bcsel(b, x_over_y, w[0], w[1]), w[2]);
         nir_def *sum = nir_fadd(b, nir_fadd(b, nir_fabs(b, w[0]), nir_fabs(b, w[1])),
                                 nir_fabs(b, w[2]));
         nir_def *off = nir_fsub(b, sum, nir_fabs(b, major));
         rho = rho ? nir_fmax(b, rho, off) : off;
      }
      nir_def *width = nir_i2f32(b, nir_channel(b, nir_get_texture_size(b, tex), 0));
      /* rho in face units * 2 |ma|^2 -> texels per pixel: * width / (2 |ma|^2) */
      rho = nir_fmul(b, nir_fmul(b, rho, width),
                     nir_fmul_imm(b, nir_fmul(b, half_inv, half_inv), 2.0f));
      nir_def *lod = nir_flog2(b, rho);
      const int bias = nir_tex_instr_src_index(tex, nir_tex_src_bias);
      if (bias >= 0) {
         lod = nir_fadd(b, lod, tex->src[bias].src.ssa);
         nir_tex_instr_remove_src(tex, bias);
      }
      nir_tex_instr_add_src(tex, nir_tex_src_lod, lod);
      tex->op = nir_texop_txl;
   }
   nir_src_rewrite(&tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src, st);
   tex->coord_components = 3;
   tex->is_array = true;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   return true;
}

#ifdef BORG_SMALL_NIR
/* nir_opt_algebraic's tables are 8.6 MB; the on-board build lowers only what the ISA lacks. */
static bool
borg_basic_alu_filter(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   const nir_op op = nir_instr_as_alu(instr)->op;
   return op == nir_op_fsub || op == nir_op_fdiv || op == nir_op_fsqrt;
}

static nir_def *
borg_basic_alu_lower(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
   switch (alu->op) {
   case nir_op_fsub:
      return nir_fadd(b, x, nir_fneg(b, nir_ssa_for_alu_src(b, alu, 1)));
   case nir_op_fdiv:
      return nir_fmul(b, x, nir_frcp(b, nir_ssa_for_alu_src(b, alu, 1)));
   default:
      return nir_frcp(b, nir_frsq(b, x));
   }
}
#endif

/* x / sqrt(y) as x * inversesqrt(y): one refined FRSQ instead of a refined sqrt and a division. */
static bool
borg_div_sqrt_filter(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_fdiv || alu->def.bit_size != 32)
      return false;
   nir_alu_instr *sq = nir_def_as_alu_or_null(alu->src[1].src.ssa);
   return sq && sq->op == nir_op_fsqrt && sq->def.num_components == 1;
}

static nir_def *
borg_div_sqrt_lower(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_alu_instr *sq = nir_def_as_alu_or_null(alu->src[1].src.ssa);
   b->fp_math_ctrl = alu->fp_math_ctrl;
   return nir_fmul(b, nir_ssa_for_alu_src(b, alu, 0), nir_frsq(b, nir_ssa_for_alu_src(b, sq, 0)));
}

/* FRCP and FRSQ are 10-bit table lookups; Vulkan wants
 * 2.5 ULP for 1/x and division, 2 for inversesqrt. */
static bool
borg_precise_filter(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.bit_size != 32 || alu->fp_math_ctrl == nir_fp_no_fast_math)
      return false;
   return alu->op == nir_op_fdiv || alu->op == nir_op_fsqrt || alu->op == nir_op_frcp ||
          alu->op == nir_op_frsq || alu->op == nir_op_fmod;
}

static nir_def *
borg_rcp_refined(nir_builder *b, nir_def *y)
{
   nir_def *r = nir_frcp(b, y);
   for (int i = 0; i < 2; i++)
      r = nir_ffma(b, r, nir_ffma(b, nir_fneg(b, y), r, nir_imm_float(b, 1.0f)), r);
   return r;
}

static nir_def *
borg_rsq_refined(nir_builder *b, nir_def *x)
{
   nir_def *r = nir_frsq(b, x);
   for (int i = 0; i < 2; i++) {
      nir_def *h = nir_fmul_imm(b, nir_fmul(b, x, r), 0.5f);
      r = nir_fmul(b, r, nir_ffma(b, nir_fneg(b, h), r, nir_imm_float(b, 1.5f)));
   }
   return r;
}

static nir_def *
borg_is_finite(nir_builder *b, nir_def *x)
{
   return nir_fge(b, nir_imm_float(b, FLT_MAX), nir_fabs(b, x));
}

/* True for a normal finite value; the refinement steps
 * turn zero, denormals and infinities into NaN. */
static nir_def *
borg_is_normal(nir_builder *b, nir_def *x)
{
   nir_def *ax = nir_fabs(b, x);
   return nir_iand(b, nir_fge(b, ax, nir_imm_float(b, FLT_MIN)), borg_is_finite(b, x));
}

/* x / y; a divisor of 2^120 and above is scaled down first so 1/y stays normal. */
static nir_def *
borg_fdiv_precise(nir_builder *b, nir_def *x, nir_def *y)
{
   nir_def *big = nir_fge(b, nir_fabs(b, y), nir_imm_float(b, 0x1p120f));
   nir_def *scale = nir_bcsel(b, big, nir_imm_float(b, 0x1p-64f), nir_imm_float(b, 1.0f));
   nir_def *ys = nir_fmul(b, y, scale), *xs = nir_fmul(b, x, scale);
   nir_def *r = borg_rcp_refined(b, ys);
   nir_def *q = nir_fmul(b, xs, r);
   nir_def *q2 = nir_ffma(b, nir_ffma(b, nir_fneg(b, ys), q, xs), r, q);
   nir_def *ok = nir_iand(b, borg_is_finite(b, x), borg_is_normal(b, y));
   return nir_bcsel(b, ok, nir_bcsel(b, borg_is_finite(b, q), q2, q),
                    nir_bcsel(b, borg_is_finite(b, y), nir_fmul(b, x, nir_frcp(b, y)),
                              nir_imm_float(b, 0.0f)));
}

/* nir_lower_idiv's remainder step r >= d ? r - d : r as
 * umin(r, r - d): r - d wraps above r when r < d. */
static bool
borg_rem_step(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_bcsel || alu->def.num_components != 1 || alu->def.bit_size != 32)
      return false;
   nir_alu_instr *ge = nir_def_as_alu_or_null(alu->src[0].src.ssa),
                 *sub = nir_def_as_alu_or_null(alu->src[1].src.ssa);
   if (!ge || ge->op != nir_op_uge || !sub || sub->op != nir_op_isub)
      return false;
   const nir_scalar r = nir_get_scalar(alu->src[2].src.ssa, alu->src[2].swizzle[0]);
   const nir_scalar d = nir_get_scalar(sub->src[1].src.ssa,
                                       sub->src[1].swizzle[alu->src[1].swizzle[0]]);
   if (!nir_scalar_equal(nir_get_scalar(ge->src[0].src.ssa,
                                        ge->src[0].swizzle[alu->src[0].swizzle[0]]), r) ||
       !nir_scalar_equal(nir_get_scalar(ge->src[1].src.ssa,
                                        ge->src[1].swizzle[alu->src[0].swizzle[0]]), d) ||
       !nir_scalar_equal(nir_get_scalar(sub->src[0].src.ssa,
                                        sub->src[0].swizzle[alu->src[1].swizzle[0]]), r))
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def_replace(&alu->def, nir_umin(b, nir_ssa_for_alu_src(b, alu, 2),
                                       nir_ssa_for_alu_src(b, alu, 1)));
   return true;
}

/* I2F is signed: an unsigned value below 2^31 converts with it alone, without select's split. */
static bool
borg_u2f_small(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if ((alu->op != nir_op_u2f32 && alu->op != nir_op_u2f16) ||
       nir_src_bit_size(alu->src[0].src) != 32)
      return false;
   for (unsigned i = 0; i < alu->def.num_components; i++) {
      nir_scalar s = nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[i]);
      if (nir_unsigned_upper_bound(b->shader, data, s) > INT32_MAX)
         return false;
   }
   alu->op = alu->op == nir_op_u2f32 ? nir_op_i2f32 : nir_op_i2f16;
   return true;
}

/* x / c as x * (1/c): one rounding of the reciprocal at compile time keeps it within 1.5 ULP. */
static nir_def *
borg_fdiv_const(nir_builder *b, const nir_alu_instr *alu, nir_def *x)
{
   const nir_alu_src *s = &alu->src[1];
   if (!nir_src_is_const(s->src))
      return NULL;
   nir_const_value r[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < alu->def.num_components; i++) {
      const float c = nir_src_comp_as_float(s->src, s->swizzle[i]), q = 1.0f / c;
      if (!isnormal(c) || !isnormal(q))
         return NULL;
      r[i] = nir_const_value_for_float(q, 32);
   }
   return nir_fmul(b, x, nir_build_imm(b, alu->def.num_components, 32, r));
}

static nir_def *
borg_precise_lower_exact(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *zero = nir_imm_float(b, 0.0f);
   switch (alu->op) {
   case nir_op_frcp:
      return borg_fdiv_precise(b, nir_imm_float(b, 1.0f), x);
   case nir_op_frsq:
      return nir_bcsel(b, borg_is_normal(b, x), borg_rsq_refined(b, x),
                       nir_bcsel(b, borg_is_finite(b, x), nir_frsq(b, x), zero));
   case nir_op_fdiv: {
      nir_def *q = borg_fdiv_const(b, alu, x);
      return q ? q : borg_fdiv_precise(b, x, nir_ssa_for_alu_src(b, alu, 1));
   }
   case nir_op_fmod: {
      nir_def *y = nir_ssa_for_alu_src(b, alu, 1);
      return nir_fsub(b, x, nir_fmul(b, y, nir_ffloor(b, borg_fdiv_precise(b, x, y))));
   }
   default: {
      nir_def *r = borg_rsq_refined(b, x);
      nir_def *s = nir_fmul(b, x, r);
      nir_def *s2 = nir_ffma(b, nir_ffma(b, nir_fneg(b, s), s, x), nir_fmul_imm(b, r, 0.5f), s);
      return nir_bcsel(b, borg_is_normal(b, x), s2, x);
   }
   }
}

static nir_def *
borg_precise_lower(nir_builder *b, nir_instr *instr, void *data)
{
   const unsigned ctrl = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_no_fast_math;
   nir_def *res = borg_precise_lower_exact(b, instr, data);
   b->fp_math_ctrl = ctrl;
   return res;
}

/* A fragment shader that loads many inputs and uniform vectors up front runs out of registers:
 * load the components one at a time and sink each load to its first use. */
static bool
borg_wide_loads(nir_shader *nir)
{
   unsigned comps = 0;
   nir_foreach_function_impl(impl, nir)
      nir_foreach_block(blk, impl)
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
            if (i->intrinsic == nir_intrinsic_load_input || i->intrinsic == nir_intrinsic_load_ubo)
               comps += i->def.num_components;
         }
   return comps >= 16;
}

static bool
borg_ubo_split_filter(const nir_instr *instr, const void *data)
{
   return instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_ubo &&
          nir_instr_as_intrinsic(instr)->def.num_components > 1;
}

static nir_def *
borg_ubo_split_lower(nir_builder *b, nir_instr *instr, void *data)
{
   nir_intrinsic_instr *ld = nir_instr_as_intrinsic(instr);
   nir_def *c[4];
   for (unsigned i = 0; i < ld->def.num_components; i++)
      c[i] = nir_load_ubo(b, 1, 32, ld->src[0].ssa, nir_iadd_imm(b, ld->src[1].ssa, 4 * i),
                          .access = nir_intrinsic_access(ld), .align_mul = 4, .align_offset = 0,
                          .range_base = nir_intrinsic_range_base(ld) + 4 * i, .range = 4);
   return nir_vec(b, c, ld->def.num_components);
}

/* A 32-bit word of a uniform load: its block, base offset and byte offset from the base. */
struct borg_word {
   nir_def *block;
   nir_scalar base;
   uint32_t byte;
};

static bool
borg_ubo_word(nir_scalar v, struct borg_word *w)
{
   if (!nir_scalar_is_intrinsic(v) || nir_scalar_intrinsic_op(v) != nir_intrinsic_load_ubo ||
       v.def->bit_size != 32)
      return false;
   nir_intrinsic_instr *ld = nir_def_as_intrinsic(v.def);
   *w = (struct borg_word){ ld->src[0].ssa, nir_get_scalar(ld->src[1].ssa, 0), 4 * v.comp };
   if (nir_scalar_is_alu(w->base) && nir_scalar_alu_op(w->base) == nir_op_iadd) {
      for (unsigned i = 0; i < 2; i++) {
         nir_scalar k = nir_scalar_chase_alu_src(w->base, i);
         if (nir_scalar_is_const(k)) {
            w->byte += nir_scalar_as_uint(k);
            w->base = nir_scalar_chase_alu_src(w->base, 1 - i);
            break;
         }
      }
   }
   return true;
}

/* i == 0 ? v.x : i == 1 ? v.y : ... over a uniform vector, i in range: one load of word i. */
static bool
borg_select_word(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_bcsel || alu->def.num_components != 1 || alu->def.bit_size != 32)
      return false;
   nir_scalar v = nir_get_scalar(&alu->def, 0), s = { 0 };
   struct borg_word w0 = { 0 };
   unsigned seen = 0;
   for (; nir_scalar_is_alu(v) && nir_scalar_alu_op(v) == nir_op_bcsel;
        v = nir_scalar_chase_alu_src(v, 2)) {
      nir_scalar c = nir_scalar_chase_alu_src(v, 0);
      if (!nir_scalar_is_alu(c) || nir_scalar_alu_op(c) != nir_op_ieq)
         break;
      nir_scalar x = nir_scalar_chase_alu_src(c, 0), k = nir_scalar_chase_alu_src(c, 1);
      if (nir_scalar_is_const(x)) {
         nir_scalar t = x;
         x = k;
         k = t;
      }
      struct borg_word w;
      if (!nir_scalar_is_const(k) || nir_scalar_as_uint(k) > 3 || x.def->bit_size != 32 ||
          !borg_ubo_word(nir_scalar_chase_alu_src(v, 1), &w))
         break;
      const uint32_t i = nir_scalar_as_uint(k);
      if (!seen) {
         s = x;
         w0 = w;
         w0.byte -= 4 * i;
      }
      if (!nir_scalar_equal(x, s) || w.block != w0.block || !nir_scalar_equal(w.base, w0.base) ||
          w.byte != w0.byte + 4 * i)
         break;
      seen |= 1u << i;
   }
   struct borg_word w;
   if (seen && seen != 0xf && borg_ubo_word(v, &w) && w.block == w0.block &&
       nir_scalar_equal(w.base, w0.base) && w.byte - w0.byte < 16 && w.byte % 4 == w0.byte % 4)
      seen |= 1u << (w.byte - w0.byte) / 4;
   const uint32_t top = seen ? nir_unsigned_upper_bound(b->shader, data, s) : 4;
   if (top > 3 || (seen & BITFIELD_MASK(top + 1)) != BITFIELD_MASK(top + 1))
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *off = nir_iadd(b, nir_iadd_imm(b, nir_channel(b, w0.base.def, w0.base.comp), w0.byte),
                           nir_ishl_imm(b, nir_channel(b, s.def, s.comp), 2));
   nir_def_replace(&alu->def, nir_load_ubo(b, 1, 32, w0.block, off, .align_mul = 4,
                                           .align_offset = 0, .range = ~0u));
   return true;
}

static bool
borg_select_words(nir_shader *nir)
{
   struct hash_table *range = _mesa_pointer_hash_table_create(NULL);
   const bool progress = nir_shader_alu_pass(nir, borg_select_word, nir_metadata_control_flow,
                                             range);
   _mesa_hash_table_destroy(range, NULL);
   return progress;
}

/* Repeat a scalar input or uniform load at each ALU use:
 * reloading is cheaper than holding the register. */
static int
borg_use_order(const void *a, const void *b)
{
   const nir_instr *x = nir_src_use_instr(*(nir_src *const *)a),
                   *y = nir_src_use_instr(*(nir_src *const *)b);
   return x->index < y->index ? -1 : x->index > y->index;
}

static nir_def *
borg_clone_before(nir_builder *b, nir_instr *instr, nir_instr *use)
{
   b->cursor = nir_before_instr(use);
   nir_instr *c = nir_instr_clone(b->shader, instr);
   nir_builder_instr_insert(b, c);
   return nir_instr_def(c);
}

static bool
borg_dup_load(nir_builder *b, nir_intrinsic_instr *ld, void *data)
{
   const bool vec_input = ld->intrinsic == nir_intrinsic_load_input &&
                          b->shader->info.stage == MESA_SHADER_VERTEX;
   if ((ld->intrinsic != nir_intrinsic_load_input && ld->intrinsic != nir_intrinsic_load_ubo) ||
       (ld->def.num_components != 1 && !vec_input))
      return false;
   unsigned n = 0;
   if (nir_def_used_by_if(&ld->def))
      return false;
   nir_foreach_use(use, &ld->def) {
      if (nir_src_use_instr(use)->type != nir_instr_type_alu)
         return false;
      n++;
   }
   if (n < 2)
      return false;
   nir_src *uses[64];
   unsigned k = 0;
   nir_foreach_use(use, &ld->def)
      if (k < 64)
         uses[k++] = use;
   if (vec_input)
      qsort(uses, k, sizeof(uses[0]), borg_use_order);
   /* A vertex input is a whole fetch: uses close together share one. */
   nir_instr *cur = nir_src_use_instr(uses[0]);
   nir_def *def = &ld->def;
   bool changed = false;
   for (unsigned i = 1; i < k; i++) {
      nir_instr *u = nir_src_use_instr(uses[i]);
      if (vec_input && u->block == cur->block && u->index - cur->index <= 16) {
         nir_src_rewrite(uses[i], def);
         continue;
      }
      def = borg_clone_before(b, &ld->instr, u);
      nir_src_rewrite(uses[i], def);
      cur = u;
      changed = true;
   }
   return changed;
}

static nir_cf_node *
borg_loop_of(nir_block *blk)
{
   nir_cf_node *n = blk->cf_node.parent;
   while (n && n->type != nir_cf_node_loop)
      n = n->parent;
   return n;
}

/* A comparison with a constant is built again in each other block that reads it, outside new
 * loops: only its other operand stays live, not one bool per comparison. */
static bool
borg_dup_compare(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (!nir_alu_instr_is_comparison(alu) || nir_op_infos[alu->op].num_inputs != 2 ||
       alu->def.num_components != 1 ||
       !(nir_src_is_const(alu->src[0].src) || nir_src_is_const(alu->src[1].src)))
      return false;
   nir_block *home = alu->instr.block;
   nir_src *uses[64];
   unsigned k = 0;
   nir_foreach_use(use, &alu->def) {
      nir_instr *u = nir_src_use_instr(use);
      if (k < 64 && u->type != nir_instr_type_phi && u->block != home &&
          borg_loop_of(u->block) == borg_loop_of(home))
         uses[k++] = use;
   }
   qsort(uses, k, sizeof(uses[0]), borg_use_order);
   nir_block *cur = NULL;
   nir_def *def = NULL;
   for (unsigned i = 0; i < k; i++) {
      nir_instr *u = nir_src_use_instr(uses[i]);
      if (u->block != cur) {
         def = borg_clone_before(b, &alu->instr, u);
         cur = u->block;
      }
      nir_src_rewrite(uses[i], def);
   }
   return k > 0;
}

/* Same for the constant + descriptor address a UBO load
 * adds, so it does not stay live between loads. */
static bool
borg_dup_addr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_iadd || !nir_src_is_const(alu->src[0].src))
      return false;
   unsigned k = 0;
   nir_src *uses[64];
   nir_foreach_use(use, &alu->def) {
      nir_instr *u = nir_src_use_instr(use);
      if (u->type != nir_instr_type_intrinsic ||
          nir_instr_as_intrinsic(u)->intrinsic != nir_intrinsic_load_ubo ||
          use != &nir_instr_as_intrinsic(u)->src[1] || k == 64)
         return false;
      uses[k++] = use;
   }
   for (unsigned i = 1; i < k; i++)
      nir_src_rewrite(uses[i], borg_clone_before(b, &alu->instr, nir_src_use_instr(uses[i])));
   return k > 1;
}

static bool
borg_has_local_array(nir_shader *nir)
{
   nir_foreach_function_temp_variable(var, nir_shader_get_entrypoint(nir)) {
      if (glsl_type_is_array(var->type))
         return true;
   }
   return false;
}

/* iabs's lowering is in nir_opt_algebraic_late, which borgc does not run. */
static bool
borg_iabs_filter(const nir_instr *instr, const void *data)
{
   return instr->type == nir_instr_type_alu && nir_instr_as_alu(instr)->op == nir_op_iabs;
}

static nir_def *
borg_iabs_lower(nir_builder *b, nir_instr *instr, void *data)
{
   nir_def *x = nir_ssa_for_alu_src(b, nir_instr_as_alu(instr), 0);
   return nir_imax(b, x, nir_ineg(b, x));
}

/* A boolean read from memory (shared, buffers) is true when not zero. */
static bool
borg_b2b1_filter(const nir_instr *instr, const void *data)
{
   return instr->type == nir_instr_type_alu && nir_instr_as_alu(instr)->op == nir_op_b2b1;
}

static nir_def *
borg_b2b1_lower(nir_builder *b, nir_instr *instr, void *data)
{
   return nir_ine_imm(b, nir_ssa_for_alu_src(b, nir_instr_as_alu(instr), 0), 0);
}

/* One channel of a vertex attribute or texel from its words, as the shader reads it. */
static nir_def *
borg_pull_channel(nir_builder *b, nir_def *const *words,
                  const struct util_format_channel_description *ch)
{
   nir_def *w = words[ch->shift / 32];
   const unsigned sh = ch->shift % 32, sz = ch->size, bits[1] = { sz };
   nir_def *v = w;
   if (sz < 32)
      v = ch->type == UTIL_FORMAT_TYPE_SIGNED
          ? nir_ishr_imm(b, nir_ishl_imm(b, w, 32 - sh - sz), 32 - sz)
          : nir_iand_imm(b, nir_ushr_imm(b, w, sh), (1u << sz) - 1);
   if (ch->type == UTIL_FORMAT_TYPE_FLOAT)
      return sz == 16 ? nir_channel(b, nir_unpack_half_2x16(b, v), 0) : v;
   if (ch->pure_integer)
      return v;
   const bool sgn = ch->type == UTIL_FORMAT_TYPE_SIGNED;
   if (ch->normalized)
      return sgn ? nir_format_snorm_to_float(b, v, bits) : nir_format_unorm_to_float(b, v, bits);
   return sgn ? nir_i2f32(b, v) : nir_u2f32(b, v);
}

/* An RGBA value from a texel's or attribute's words. */
static nir_def *
borg_unpack(nir_builder *b, nir_def *const *words, enum pipe_format f, unsigned n)
{
   const struct util_format_description *d = util_format_description(f);
   const bool pure = util_format_is_pure_integer(f);
   nir_def *chan[4];
   for (unsigned c = 0; c < 4; c++) {
      const unsigned s = d->swizzle[c];
      chan[c] = s <= PIPE_SWIZZLE_W ? borg_pull_channel(b, words, &d->channel[s])
                : s == PIPE_SWIZZLE_1 ? (pure ? nir_imm_int(b, 1) : nir_imm_float(b, 1.0f))
                : nir_imm_int(b, 0);
   }
   return nir_vec(b, chan, n);
}

/* The bytes an attribute's address is a multiple of (Vulkan's vertex input extraction): a packed
 * format's size, else its component's. */
static unsigned
borg_attr_align(const struct util_format_description *d)
{
   return d->is_array ? d->channel[0].size / 8 : d->block.bits / 8;
}

/* The words of `bytes` bytes at `addr`, a multiple of `align`, as if they started at bit 0. */
static void
borg_load_words(nir_builder *b, nir_def *addr, unsigned bytes, unsigned align, nir_def **w)
{
   const unsigned nw = DIV_ROUND_UP(bytes, 4);
   if (align >= 4) {
      nir_def *ld = nir_load_global(b, nw, 32, addr, .align_mul = 4);
      for (unsigned i = 0; i < nw; i++)
         w[i] = nir_channel(b, ld, i);
      return;
   }
   nir_def *word = nir_iand_imm(b, addr, ~3), *sh = nir_ishl_imm(b, nir_iand_imm(b, addr, 3), 3);
   /* Within one word: it is shifted down; across two, each word joins the next one's low bytes. */
   if (bytes <= align) {
      w[0] = nir_ushr(b, nir_load_global(b, 1, 32, word, .align_mul = 4), sh);
      return;
   }
   nir_def *l[5];
   for (unsigned i = 0; i <= nw; i++)
      l[i] = nir_load_global(b, 1, 32, nir_iadd_imm(b, word, 4 * i), .align_mul = 4);
   nir_def *up = nir_ixor(b, sh, nir_imm_int(b, 31));
   for (unsigned i = 0; i < nw; i++)
      w[i] = nir_ior(b, nir_ushr(b, l[i], sh), nir_ishl(b, nir_ishl_imm(b, l[i + 1], 1), up));
}

/* Vertex pulling: what a vertex shader's attribute loads read, built once at its top. */
struct borg_pull_state {
   const struct borg_vertex_pull *pull;
   nir_def *raw, *vid, *iid, *other; /* VertexIndex as drawn and as the shader sees it */
   nir_def *buf[16];                 /* base address, size */
   nir_def *step, *kill;             /* lines */
   nir_def *corner;                  /* points: (dx, dy, u, v) */
};

static nir_def *
borg_draw_words(nir_builder *b, unsigned word, unsigned n)
{
   const nir_address_format f = borg_spirv_options.ssbo_addr_format;
   nir_def *res = nir_vulkan_resource_index(b, nir_address_format_num_components(f),
                                            nir_address_format_bit_size(f), nir_imm_int(b, 0),
                                            .desc_set = 0, .binding = BORG_DRAW_SLOT,
                                            .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *desc = nir_load_vulkan_descriptor(b, nir_address_format_num_components(f),
                                              nir_address_format_bit_size(f), res,
                                              .desc_type = nir_descriptor_type_storage_buffer);
   return nir_load_ssbo(b, n, 32, nir_channel(b, desc, 0), nir_imm_int(b, 4 * word),
                        .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
}

/* An attribute; past its buffer it reads the buffer's last bytes (robustBufferAccess), whose
 * size the driver makes at least 16. */
static nir_def *
borg_pull_attr(nir_builder *b, const struct borg_pull_state *s, const struct borg_vertex_attr *a,
               nir_def *vid, unsigned n)
{
   const enum pipe_format f = util_format_linear(a->format); /* sRGB reads as UNORM */
   const struct util_format_description *d = util_format_description(f);
   const unsigned bytes = d->block.bits / 8;
   nir_def *buf = s->buf[a->binding];
   nir_def *off = nir_iadd_imm(b, nir_imul_imm(b, a->instance ? s->iid : vid, a->stride),
                               a->offset);
   off = nir_umin(b, off, nir_iadd_imm(b, nir_channel(b, buf, 1), -(int)bytes));
   nir_def *w[4];
   borg_load_words(b, nir_iadd(b, nir_channel(b, buf, 0), off), bytes, borg_attr_align(d), w);
   return borg_unpack(b, w, f, n);
}

/* Vertex `seq` of the draw: firstVertex + seq, or index[firstIndex + seq] + vertexOffset. */
static nir_def *
borg_draw_vertex(nir_builder *b, nir_def *dw, nir_def *seq, nir_def **restart)
{
   nir_def *at = nir_iadd(b, nir_channel(b, dw, 4), nir_imul(b, seq, nir_channel(b, dw, 3)));
   nir_def *w = nir_load_global(b, 1, 32, nir_iand_imm(b, at, ~3), .align_mul = 4);
   nir_def *mask = nir_channel(b, dw, 2);
   nir_def *i = nir_iand(b, nir_ushr(b, w, nir_ishl_imm(b, nir_iand_imm(b, at, 3), 3)), mask);
   nir_def *hit = nir_ieq(b, i, mask);
   *restart = *restart ? nir_ior(b, *restart, hit) : hit;
   return nir_bcsel(b, nir_ieq_imm(b, mask, 0), seq, nir_iadd(b, i, nir_channel(b, dw, 1)));
}

/* A point is a triangle around its square and a line two around its parallelogram: the
 * corner and the vertices from VertexIndex (docs/B1_geometry_front_end.md, Points and lines). */
static void
borg_prim_vertices(nir_builder *b, struct borg_pull_state *s)
{
   const unsigned prim = s->pull->prim, n = prim == BORG_PRIM_POINTS ? 3 : 6;
   /* Words FIRST to PIXEL + 1, then the target's size. */
   nir_def *dw = borg_draw_words(b, BORG_DRAW_FIRST, 8);
   nir_def *size = borg_draw_words(b, BORG_DRAW_PIXEL + 2, 2);
   /* raw / 3 and raw / 6, exact for every 32-bit raw */
   nir_def *p = nir_ushr_imm(b, nir_umul_high(b, s->raw, nir_imm_int(b, 0xaaaaaaab)), n / 3);
   nir_def *k = nir_isub(b, s->raw, nir_imul_imm(b, p, n));
   nir_def *first = nir_channel(b, dw, 0), *restart = NULL;
   if (prim == BORG_PRIM_POINTS) {
      s->vid = borg_draw_vertex(b, dw, nir_iadd(b, first, p), &restart);
      nir_def *far = nir_imm_float(b, 1.5f), *near = nir_imm_float(b, -0.5f);
      nir_def *cx = nir_bcsel(b, nir_ieq_imm(b, k, 1), far, near);
      nir_def *cy = nir_bcsel(b, nir_ieq_imm(b, k, 2), far, near);
      s->corner = nir_vec4(b, nir_fmul(b, cx, nir_fmul_imm(b, nir_channel(b, dw, 6), 2.0)),
                           nir_fmul(b, cy, nir_fmul_imm(b, nir_channel(b, dw, 7), 2.0)),
                           nir_fadd_imm(b, cx, 0.5), nir_fadd_imm(b, cy, 0.5));
      return;
   }
   /* Corners 0-5 take ends 0, 0, 1, 0, 1, 1 and sides -, +, -, +, +, -. */
   nir_def *end = nir_iand_imm(b, nir_ushr(b, nir_imm_int(b, 0x34), k), 1);
   nir_def *side = nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, nir_ushr(b, nir_imm_int(b, 0x1a),
                                                                       k), 1), 0),
                             nir_imm_float(b, 1.0f), nir_imm_float(b, -1.0f));
   nir_def *s0 = nir_iadd(b, first, prim == BORG_PRIM_LINE_STRIP ? p : nir_ishl_imm(b, p, 1));
   nir_def *other = nir_ixor(b, end, nir_imm_int(b, 1));
   s->vid = borg_draw_vertex(b, dw, nir_iadd(b, s0, end), &restart);
   s->other = borg_draw_vertex(b, dw, nir_iadd(b, s0, other), &restart);
   s->step = nir_vec4(b, nir_fmul(b, side, nir_channel(b, dw, 6)),
                      nir_fmul(b, side, nir_channel(b, dw, 7)), nir_channel(b, size, 0),
                      nir_channel(b, size, 1));
   nir_def *dead = nir_iand(b, restart, nir_ine_imm(b, nir_channel(b, dw, 5), 0));
   s->kill = nir_bcsel(b, dead, nir_imm_float(b, NAN), nir_imm_float(b, 0.0f));
}

static bool
borg_vertex_pull(nir_shader *nir, const struct borg_vertex_pull *pull)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   struct borg_pull_state s = { .pull = pull, .raw = nir_load_vertex_id(&b),
                                .iid = nir_load_instance_id(&b) };
   s.vid = s.raw;
   if (pull->prim != BORG_PRIM_TRIANGLES)
      borg_prim_vertices(&b, &s);
   for (unsigned l = 0; l < 16; l++) {
      const struct borg_vertex_attr *a = &pull->attr[l];
      if (a->format && !s.buf[a->binding])
         s.buf[a->binding] = borg_draw_words(&b, 2 * a->binding, 2);
   }
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_vertex_id && &intr->def != s.raw) {
            nir_def_replace(&intr->def, s.vid);
            continue;
         }
         if (intr->intrinsic != nir_intrinsic_load_input || !nir_src_is_const(intr->src[0]))
            continue;
         const int loc = (int)nir_intrinsic_io_semantics(intr).location - VERT_ATTRIB_GENERIC0 +
                         (int)nir_src_as_uint(intr->src[0]);
         const bool other = s.other && loc >= BORG_LINE_OTHER && loc < BORG_LINE_OTHER + 16;
         const int l = other ? loc - BORG_LINE_OTHER : loc;
         b.cursor = nir_before_instr(instr);
         nir_def *v;
         if (s.other && loc == BORG_LINE_STEP)
            v = s.step;
         else if (s.other && loc == BORG_LINE_KILL)
            v = nir_vec4(&b, s.kill, s.kill, s.kill, s.kill);
         else if (s.other && loc == BORG_LINE_VID)
            v = nir_vec4(&b, s.other, s.other, s.other, s.other);
         else if (l >= 0 && l < 16 && pull->attr[l].format)
            v = borg_pull_attr(&b, &s, &pull->attr[l], other ? s.other : s.vid, 4);
         else
            continue;
         nir_def_replace(&intr->def, nir_channels(&b, v, BITFIELD_RANGE(
            nir_intrinsic_component(intr), intr->def.num_components)));
      }
   }
   if (s.corner) {
      /* The epilogue (borgc epilogue_point_quads) moves the corner and writes gl_PointCoord. */
      b.cursor = nir_after_impl(impl);
      nir_store_output(&b, s.corner, nir_imm_int(&b, 0), .base = 31, .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = (nir_io_semantics){ .location = VARYING_SLOT_PNTC,
                                                           .num_slots = 1 });
   }
   return nir_progress(true, impl, nir_metadata_none);
}

static bool
borg_front_always_pass(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_front_face)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_true(b));
   return true;
}

static bool
borg_quantize_filter(const nir_instr *instr, const void *data)
{
   return instr->type == nir_instr_type_alu && nir_instr_as_alu(instr)->op == nir_op_fquantize2f16;
}

/* Through F2H and H2F; what would be a float16 denormal is a signed zero. */
static nir_def *
borg_quantize_lower(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_def *v = nir_ssa_for_alu_src(b, alu, 0), *r[NIR_MAX_VEC_COMPONENTS];
   b->fp_math_ctrl = nir_fp_exact;
   for (unsigned c = 0; c < v->num_components; c++) {
      nir_def *x = nir_channel(b, v, c);
      nir_def *half =
         nir_unpack_half_2x16(b, nir_pack_half_2x16(b, nir_vec2(b, x, nir_imm_float(b, 0.0f))));
      r[c] = nir_bcsel(b, nir_flt_imm(b, nir_fabs(b, x), ldexpf(1.0f, -14)),
                       nir_iand_imm(b, x, 0x80000000), nir_channel(b, half, 0));
   }
   return nir_vec(b, r, v->num_components);
}

static bool
borg_frexp_filter(const nir_instr *instr, const void *data)
{
   return instr->type == nir_instr_type_alu &&
          (nir_instr_as_alu(instr)->op == nir_op_frexp_sig ||
           nir_instr_as_alu(instr)->op == nir_op_frexp_exp);
}

/* Subnormals are normalized by an exact I2F of the mantissa,
 * x = m * 2^-149; zero, inf and NaN keep x and 0. */
static nir_def *
borg_frexp_lower(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *ef = nir_iand_imm(b, nir_ushr_imm(b, x, 23), 0xff);
   nir_def *m = nir_iand_imm(b, x, 0x7fffff);
   nir_def *den = nir_ieq_imm(b, ef, 0);
   nir_def *src = nir_bcsel(b, den, nir_i2f32(b, m), x);
   nir_def *e = nir_iadd(b, nir_iand_imm(b, nir_ushr_imm(b, src, 23), 0xff),
                         nir_bcsel(b, den, nir_imm_int(b, -126 - 149), nir_imm_int(b, -126)));
   nir_def *special = nir_ior(b, nir_iand(b, den, nir_ieq_imm(b, m, 0)), nir_ieq_imm(b, ef, 0xff));
   if (alu->op == nir_op_frexp_exp)
      return nir_bcsel(b, special, nir_imm_int(b, 0), e);
   nir_def *sig = nir_ior(b, nir_ior_imm(b, nir_iand_imm(b, src, 0x7fffff), 0x3f000000),
                          nir_iand_imm(b, x, 0x80000000));
   return nir_bcsel(b, special, x, sig);
}

static bool
borg_sincos_filter(const nir_instr *instr, const void *data)
{
   return instr->type == nir_instr_type_alu &&
          (nir_instr_as_alu(instr)->op == nir_op_fsin ||
           nir_instr_as_alu(instr)->op == nir_op_fcos);
}

/* sin(2 pi r) with r = t - round(t), t = x / 2pi (+ 1/4 for cos), r folded into [-1/4, 1/4];
 * the odd polynomial is a minimax fit, 7e-7 in FP32. */
static nir_def *
borg_sincos_lower(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *t = nir_fmul_imm(b, x, 0.5 / M_PI);
   if (alu->op == nir_op_fcos)
      t = nir_fadd_imm(b, t, 0.25);
   nir_def *r = nir_fsub(b, t, nir_ffloor(b, nir_fadd_imm(b, t, 0.5)));
   nir_def *m = nir_fsub(b, nir_imm_float(b, 0.25f),
                         nir_fabs(b, nir_fsub(b, nir_imm_float(b, 0.25f), nir_fabs(b, r))));
   r = nir_ior(b, m, nir_iand_imm(b, r, 0x80000000));
   nir_def *r2 = nir_fmul(b, r, r);
   nir_def *p = nir_fadd_imm(b, nir_fmul_imm(b, r2, -70.9936981), 81.3407974);
   p = nir_fadd_imm(b, nir_fmul(b, r2, p), -41.3371429);
   p = nir_fadd_imm(b, nir_fmul(b, r2, p), 6.28316402);
   return nir_fmul(b, r, p);
}

/* F2I truncates: trunc(x) = float(int(x)), floor(x) = trunc(x) - (x < trunc(x)), round_even from
 * trunc's fraction and parity; fmod(x, y) = x - y * floor(x / y). */
static bool
borg_trunc_filter(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   const nir_op op = nir_instr_as_alu(instr)->op;
   return op == nir_op_ftrunc || op == nir_op_ffloor || op == nir_op_fround_even ||
          op == nir_op_fmod || (op == nir_op_frem && nir_instr_as_alu(instr)->def.bit_size == 32);
}

static nir_def *
borg_trunc_lower(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
   if (alu->op == nir_op_fmod) {
      nir_def *y = nir_ssa_for_alu_src(b, alu, 1);
      return nir_fsub(b, x, nir_fmul(b, y, nir_ffloor(b, nir_fmul(b, x, nir_frcp(b, y)))));
   }
   if (alu->op == nir_op_frem) {
      /* x - y trunc(x/y) by FMA, then the quotient corrected by one, as rounding can still move
       * trunc to a neighbour. The result takes x's sign, |r| < |y|. */
      nir_def *y = nir_ssa_for_alu_src(b, alu, 1);
      nir_def *q = nir_ftrunc(b, nir_fmul(b, x, borg_rcp_refined(b, y)));
      nir_def *r = nir_ffma(b, nir_fneg(b, q), y, x);
      nir_def *ay = nir_fabs(b, y);
      nir_def *step = nir_bcsel(b, nir_flt_imm(b, x, 0.0), nir_fneg(b, ay), ay);
      r = nir_bcsel(b, nir_flt_imm(b, nir_fmul(b, r, x), 0.0), nir_fadd(b, r, step), r);
      return nir_bcsel(b, nir_fge(b, nir_fabs(b, r), ay), nir_fsub(b, r, step), r);
   }
   const uint32_t fp = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;   /* else nir_opt_algebraic turns i2f(f2i(x))
                                        back into ftrunc, forever */
   nir_def *i = nir_f2i32(b, x);
   nir_def *t = nir_i2f32(b, i);
   b->fp_math_ctrl = fp;
   nir_def *small = nir_flt(b, nir_fabs(b, x), nir_imm_float(b, 0x1p23f));
   /* |x| >= 2^23, inf and NaN are already integral; F2I would overflow. */
   t = nir_bcsel(b, small, t, x);
   if (alu->op == nir_op_ftrunc)
      return t;
   if (alu->op == nir_op_fround_even) {
      nir_def *f = nir_fabs(b, nir_fsub(b, x, t));
      nir_def *up = nir_ior(b, nir_flt(b, nir_imm_float(b, 0.5f), f),
                            nir_iand(b, nir_feq(b, f, nir_imm_float(b, 0.5f)),
                                     nir_ieq_imm(b, nir_iand_imm(b, i, 1), 1)));
      nir_def *step = nir_bcsel(b, up, nir_bcsel(b, nir_flt(b, x, nir_imm_float(b, 0.0f)),
                                                 nir_imm_float(b, -1.0f), nir_imm_float(b, 1.0f)),
                                                 nir_imm_float(b, 0.0f));
      nir_def *r = nir_ior(b, nir_fadd(b, t, step), nir_iand_imm(b, x, 0x80000000));
      return nir_bcsel(b, small, r, x);
   }
   return nir_fsub(b, t, nir_b2f32(b, nir_flt(b, x, t)));
}

/* No multiview: gl_ViewIndex is 0. */
static bool
borg_view_index_filter(const nir_instr *instr, const void *data)
{
   return instr->type == nir_instr_type_intrinsic &&
          (nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_view_index ||
           nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_layer_id);
}

static nir_def *
borg_view_index_lower(nir_builder *b, nir_instr *instr, void *data)
{
   return nir_imm_int(b, 0);
}

static bool
borg_blend_const_filter(const nir_instr *instr, const void *data)
{
   return instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_blend_const_color_rgba;
}

static nir_def *
borg_blend_const_lower(nir_builder *b, nir_instr *instr, void *data)
{
   const float *k = data;
   return nir_imm_vec4(b, k[0], k[1], k[2], k[3]);
}

/* The vertex id, instance id and base instance are the same everywhere in the shader: one load at
 * the top, so a branch holds nothing nir_opt_peephole_select refuses to flatten. */
static bool
borg_hoist_vertex_ids(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_def *first[nir_num_intrinsics] = { 0 };
   bool progress = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
         if (i->intrinsic != nir_intrinsic_load_vertex_id &&
             i->intrinsic != nir_intrinsic_load_instance_id &&
             i->intrinsic != nir_intrinsic_load_base_instance)
            continue;
         if (!first[i->intrinsic]) {
            nir_builder b = nir_builder_at(nir_before_impl(impl));
            first[i->intrinsic] = i->intrinsic == nir_intrinsic_load_base_instance ?
               nir_imm_int(&b, 0) : nir_load_system_value(&b, i->intrinsic, 0, 1, 32);
         }
         if (first[i->intrinsic] == &i->def)
            continue;
         nir_def_rewrite_uses(&i->def, first[i->intrinsic]);
         nir_instr_remove(instr);
         progress = true;
      }
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* The blended colour is clamped to what the format holds (the pack block only rounds). */
static bool
borg_clamp_color(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const enum pipe_format *format = data;
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;
   const unsigned loc = nir_intrinsic_io_semantics(intr).location;
   if (loc != FRAG_RESULT_DATA0 && loc != FRAG_RESULT_COLOR)
      return false;
   const bool unorm = util_format_is_unorm(*format) || util_format_is_srgb(*format);
   if (!unorm && !util_format_is_snorm(*format))
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *v = intr->src[0].ssa;
   v = unorm ? nir_fsat(b, v) : nir_fmin(b, nir_fmax(b, v, nir_imm_float(b, -1.0f)),
                                         nir_imm_float(b, 1.0f));
   nir_src_rewrite(&intr->src[0], v);
   return true;
}

static bool
borg_sample_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_sample_id)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_int(b, *(const int *)data));
   return true;
}

bool
borg_lower_sample_id(struct nir_shader *nir, int sample)
{
   NIR_PASS(_, nir, nir_lower_system_values);
   if (sample >= 0)
      return nir_shader_intrinsics_pass(nir, borg_sample_id, nir_metadata_control_flow, &sample);
   nir_foreach_function_impl(impl, nir)
      nir_foreach_block(block, impl)
         nir_foreach_instr(instr, block)
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_sample_id)
               return true;
   return false;
}

bool
borg_lower_a2c_discard(struct nir_shader *nir)
{
   nir_variable *out = NULL;
   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.location == FRAG_RESULT_DATA0 && glsl_type_is_vector(var->type) &&
          glsl_get_vector_elements(var->type) == 4 &&
          glsl_get_base_type(var->type) == GLSL_TYPE_FLOAT)
         out = var;
   }
   if (!out)
      return false;
   NIR_PASS(_, nir, nir_lower_returns);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_terminate_if(&b, nir_flt_imm(&b, nir_channel(&b, nir_load_var(&b, out), 3), 0.5));
   return nir_progress(true, impl, nir_metadata_none);
}

/* 16-bit storage: memory is accessed in words; a 16-bit store is an AND and an OR on its word. */
static nir_mem_access_size_align
borg_mem_size_align(nir_intrinsic_op intrin, uint8_t bytes, uint8_t bit_size, uint32_t align_mul,
                    uint32_t align_offset, bool offset_is_const, enum gl_access_qualifier access,
                    const void *data)
{
   const bool load = nir_intrinsic_infos[intrin].has_dest;
   const unsigned words = load ? DIV_ROUND_UP(bytes, 4)
                          : nir_combined_align(align_mul, align_offset) < 4
                          ? 1 : MAX2(bytes / 4, 1);
   return (nir_mem_access_size_align){
      .num_components = MIN2(words, 4), .bit_size = 32, .align = 4,
      .shift = nir_mem_access_shift_method_scalar,
   };
}

/* A 16-bit load at an unknown 2-byte alignment (nir_lower_mem_access_bit_sizes cannot): each
 * component from its word. */
static bool
borg_load_16bit_unaligned(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if ((intr->intrinsic != nir_intrinsic_load_ubo && intr->intrinsic != nir_intrinsic_load_ssbo &&
        intr->intrinsic != nir_intrinsic_load_push_constant) ||
       intr->def.bit_size != 16 || nir_intrinsic_align_mul(intr) >= 4)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *off = nir_get_io_offset_src(intr)->ssa, *comps[NIR_MAX_VEC_COMPONENTS];
   if (nir_intrinsic_has_base(intr)) {
      off = nir_iadd_imm(b, off, nir_intrinsic_base(intr));
      nir_intrinsic_set_range(intr, nir_intrinsic_base(intr) + nir_intrinsic_range(intr));
      nir_intrinsic_set_base(intr, 0);
   }
   for (unsigned c = 0; c < intr->def.num_components; c++) {
      nir_def *addr = nir_iadd_imm(b, off, 2 * c), *word = nir_iand_imm(b, addr, ~3);
      nir_intrinsic_instr *w = nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
      w->num_components = w->def.num_components = 1;
      w->def.bit_size = 32;
      nir_intrinsic_set_align(w, 4, 0);
      nir_builder_instr_insert(b, &w->instr);
      nir_src_rewrite(nir_get_io_offset_src(w), word);
      comps[c] = nir_u2u16(b, nir_ushr(b, &w->def, nir_imul_imm(b, nir_iand_imm(b, addr, 2), 8)));
   }
   nir_def_replace(&intr->def, nir_vec(b, comps, intr->def.num_components));
   return true;
}

/* An I/O array reached at a run-time index inside a loop, or outside any. */
static bool
borg_has_indirect_io(nir_shader *nir, nir_variable_mode mode, bool in_loop)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      bool loop = false;
      for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent)
         loop |= n->type == nir_cf_node_loop;
      nir_foreach_instr(instr, block)
         if (loop == in_loop && instr->type == nir_instr_type_deref &&
             nir_instr_as_deref(instr)->modes == mode &&
             nir_deref_instr_has_indirect(nir_instr_as_deref(instr)))
            return true;
   }
   return false;
}

/* A loop over an array unrolls, its trip count bounded
 * by the array: the indices become constants. */
static void
borg_unroll_early(nir_shader *nir)
{
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
      NIR_PASS(progress, nir, nir_opt_deref);
   } while (progress);
}

static bool
borg_has_16bit(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir)
      nir_foreach_block(block, impl)
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (def && def->bit_size == 16)
               return true;
         }
   return false;
}

/* A 16-bit value sits in the low half of a register;
 * the selector converts it, the rest is widened. */
static unsigned
borg_bit_size(const nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return 0;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (nir_op_infos[alu->op].is_conversion || nir_op_is_vec_or_mov(alu->op) ||
       alu->op == nir_op_bcsel ||
       alu->op == nir_op_pack_32_2x16_split || alu->op == nir_op_unpack_32_2x16_split_x ||
       alu->op == nir_op_unpack_32_2x16_split_y)
      return 0;
   if (alu->def.bit_size == 16)
      return 32;
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
      if (alu->src[i].src.ssa->bit_size == 16)
         return 32;
   return 0;
}

/* An atomic on a private variable: load, the operation, store; the old value is the result. */
static bool
borg_private_atomic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_deref_atomic &&
       intr->intrinsic != nir_intrinsic_deref_atomic_swap)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (!nir_deref_mode_is_one_of(deref, nir_var_shader_temp | nir_var_function_temp))
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *old = nir_load_deref(b, deref), *v = intr->src[1].ssa;
   const nir_atomic_op op = nir_intrinsic_atomic_op(intr);
   nir_def *new;
   if (op == nir_atomic_op_cmpxchg || op == nir_atomic_op_fcmpxchg)
      new = nir_bcsel(b, op == nir_atomic_op_cmpxchg ? nir_ieq(b, old, v) : nir_feq(b, old, v),
                      intr->src[2].ssa, old);
   else if (op == nir_atomic_op_xchg)
      new = v;
   else
      new = nir_build_alu2(b, nir_atomic_op_to_alu(op), old, v);
   nir_store_deref(b, deref, new, 1);
   nir_def_replace(&intr->def, old);
   return true;
}

void
borg_lower_nir_for_borgc(struct nir_shader *nir)
{
   borg_lower_nir_for_borgc_blend(nir, NULL);
}

static void
borg_pre_size(nir_def *def, unsigned *size, unsigned *align, nir_preamble_class *class_)
{
   *size = def->num_components;
   *align = def->num_components > 1 ? 4 : 1;
   *class_ = nir_preamble_class_general;
}

/* Divisions and transcendentals lower to tens of instructions. */
static float
borg_pre_cost(nir_instr *instr, const void *data)
{
   if (instr->type == nir_instr_type_intrinsic)
      return nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_push_constant;
   if (instr->type != nir_instr_type_alu)
      return 0;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_mov:
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
      return 0;
   case nir_op_udiv:
   case nir_op_idiv:
   case nir_op_umod:
   case nir_op_imod:
   case nir_op_irem:
   case nir_op_fdiv:
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_fsin:
   case nir_op_fcos:
   case nir_op_fpow:
      return 30.0f * alu->def.num_components;
   default:
      return alu->def.num_components;
   }
}

static float
borg_pre_rewrite_cost(nir_def *def, const void *data)
{
   return 2.0f * def->num_components;
}

static bool
borg_pre_avoid(const nir_instr *instr, const void *data)
{
   return false;
}

/* Straight-line arithmetic on push constants only: the vertex shader can run it as it is. */
static bool
borg_pre_plain(nir_function_impl *pre)
{
   if (!exec_list_is_singular(&pre->body))
      return false;
   bool push = false;
   nir_foreach_block(block, pre) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_store_preamble) {
               const unsigned bits = nir_src_bit_size(intr->src[0]);
               if (bits != 1 && bits != 32)
                  return false;
            } else if (intr->intrinsic != nir_intrinsic_load_push_constant) {
               return false;
            }
            push |= intr->intrinsic == nir_intrinsic_load_push_constant;
         } else if (instr->type != nir_instr_type_alu && instr->type != nir_instr_type_load_const &&
                    instr->type != nir_instr_type_undef) {
            return false;
         }
      }
   }
   return push;
}

/* Declared only: borgc takes a vertex shader's flat outputs from its variables. */
static void
borg_pre_var(nir_shader *vs, unsigned slot)
{
   nir_variable *var = nir_variable_create(vs, nir_var_shader_out, glsl_uvec4_type(), "borg_pre");
   var->data.location = VARYING_SLOT_VAR0 + slot;
   var->data.interpolation = INTERP_MODE_FLAT;
}

static void
borg_hoist_uniform(nir_shader *fs, struct borg_hoist *h)
{
   unsigned first = 0;
   nir_foreach_shader_in_variable(var, fs) {
      if (var->data.location >= VARYING_SLOT_VAR0)
         first = MAX2(first, var->data.location - VARYING_SLOT_VAR0 +
                      glsl_count_attribute_slots(var->type, false));
   }
   if (first >= 16)
      return;
   const nir_opt_preamble_options opts = {
      .def_size = borg_pre_size,
      .preamble_storage_size[nir_preamble_class_general] = 4 * (16 - first),
      .instr_cost_cb = borg_pre_cost,
      .rewrite_cost_cb = borg_pre_rewrite_cost,
      .avoid_instr_cb = borg_pre_avoid,
   };
   nir_shader *c = nir_shader_clone(NULL, fs);
   /* Always safe to read: then also from inside loops and branches. */
   nir_foreach_function_impl(impl, c) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_push_constant)
               nir_intrinsic_set_access(nir_instr_as_intrinsic(instr),
                                        nir_intrinsic_access(nir_instr_as_intrinsic(instr)) |
                                        ACCESS_CAN_SPECULATE);
         }
      }
   }
   unsigned size = 0;
   if (!nir_opt_preamble(c, &opts, &size) || !borg_pre_plain(nir_shader_get_preamble(c))) {
      ralloc_free(c);
      return;
   }
   h->pre = nir_shader_clone(NULL, c);
   h->first_slot = first;
   nir_function_impl *impl = nir_shader_get_entrypoint(c);
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_preamble)
            continue;
         const unsigned base = nir_intrinsic_base(intr), slot = first + base / 4;
         b.cursor = nir_before_instr(instr);
         nir_def *v = nir_load_input(&b, intr->def.num_components, 32, nir_imm_int(&b, 0),
                                     .component = base % 4, .dest_type = nir_type_uint32,
                                     .io_semantics = (nir_io_semantics){
                                        .location = VARYING_SLOT_VAR0 + slot, .num_slots = 1 });
         nir_def_replace(&intr->def, intr->def.bit_size == 1 ? nir_ine_imm(&b, v, 0) : v);
         h->slots |= 1ull << slot;
      }
   }
   exec_node_remove(&impl->preamble->node);
   impl->preamble = NULL;
   nir_progress(true, impl, nir_metadata_control_flow);
   nir_shader_replace(fs, c);
}

/* The fragment shader's preamble at the top of the vertex shader, its results as flat outputs. */
static void
borg_inline_uniform(nir_shader *vs, const struct borg_hoist *h)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(vs);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_store_output)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         const unsigned loc = nir_intrinsic_io_semantics(intr).location;
         if (loc >= VARYING_SLOT_VAR0 && nir_src_is_const(intr->src[1]) &&
             loc - VARYING_SLOT_VAR0 + nir_src_as_uint(intr->src[1]) >= h->first_slot)
            nir_instr_remove(instr);
      }
   }
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_inline_function_impl(&b, nir_shader_get_preamble(h->pre), NULL, NULL);
   nir_index_ssa_defs(impl);
   nir_def *comps[64] = { NULL };
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_preamble)
            continue;
         nir_builder c = nir_builder_at(nir_before_instr(instr));
         nir_def *v = intr->src[0].ssa;
         if (v->bit_size == 1)
            v = nir_b2i32(&c, v);
         for (unsigned i = 0; i < v->num_components; i++)
            comps[4 * h->first_slot + nir_intrinsic_base(intr) + i] = nir_channel(&c, v, i);
         nir_instr_remove(instr);
      }
   }
   /* Last: an output array of the vertex shader's own may run into these slots. */
   b.cursor = nir_after_impl(impl);
   u_foreach_bit64(slot, h->slots) {
      nir_def *v[4];
      for (unsigned i = 0; i < 4; i++)
         v[i] = comps[4 * slot + i] ? comps[4 * slot + i] : nir_imm_int(&b, 0);
      borg_pre_var(vs, slot);
      nir_store_output(&b, nir_vec(&b, v, 4), nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_uint32,
                       .io_semantics = (nir_io_semantics){ .location = VARYING_SLOT_VAR0 + slot,
                                                          .num_slots = 1 });
   }
   nir_progress(true, impl, nir_metadata_none);
}

void
borg_lower_nir_for_borgc_blend(struct nir_shader *nir, const struct borg_blend *blend)
{
   borg_lower_nir_for_borgc_hoist(nir, blend, NULL, NULL);
}

/* Variables that are private to borgc: a one-invocation workgroup's shared ones, depth and
 * stencil outputs under early fragment tests. */
static void
borg_demote_variables(struct nir_shader *nir)
{
   /* One invocation per workgroup: `shared` variables are private ones. */
   if (nir->info.stage == MESA_SHADER_COMPUTE && !nir->info.workgroup_size_variable &&
       nir->info.workgroup_size[0] * nir->info.workgroup_size[1] *
       nir->info.workgroup_size[2] == 1) {
      nir_foreach_variable_with_modes(var, nir, nir_var_mem_shared)
         var->data.mode = nir_var_shader_temp;
      nir_fixup_deref_modes(nir);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, borg_private_atomic, nir_metadata_control_flow,
               NULL);
   }
   /* Early fragment tests take the rasterized depth and stencil: the shader's are dead. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT && nir->info.fs.early_fragment_tests) {
      nir_foreach_shader_out_variable(var, nir)
         if (var->data.location == FRAG_RESULT_DEPTH || var->data.location == FRAG_RESULT_STENCIL)
            var->data.mode = nir_var_shader_temp;
      nir_fixup_deref_modes(nir);
   }
}

/* The passes vk_spirv_to_nir runs, for the CLI too (below). */
static void
borg_vulkan_preamble(struct nir_shader *nir)
{
   /* The Vulkan-runtime preamble.
    *
    * The driver gets this from vk_spirv_to_nir before its own passes run; the
    * offline CLI cannot, because vk_spirv_to_nir dereferences
    * device->physical->properties and standing up a device is exactly what the
    * CLI exists to avoid. So it lives here, where both front ends get it and
    * neither can drift. Every pass below is idempotent, so the driver running
    * it a second time costs a walk and changes nothing.
    *
    * Skipping it is not subtle: cube.frag calls linearToSrgb(), and WITHOUT
    * nir_inline_functions that call is never inlined, the output store stays a
    * store_deref borgc does not understand, and dead-code elimination then
    * deletes almost the whole shader -- 66 selected instructions emitting 7.
    * Local constant initializers have to be lowered before inlining or they
    * get initialized in the caller instead of the callee. */
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   nir_remove_non_entrypoints(nir);
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_lower_input_attachments, &(nir_input_attachment_options){ 0 });
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_deref);
   NIR_PASS(_, nir, nir_lower_variable_initializers, ~0);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_split_per_member_structs);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out | nir_var_system_value, NULL);
   NIR_PASS(_, nir, nir_lower_var_copies);
}

/* Constant arrays, I/O at a run-time index, local
 * arrays in scratch, outputs written in branches. */
static void
borg_lower_arrays(struct nir_shader *nir)
{
   /* SSA + system values (gl_VertexIndex → load_vertex_id), then lower the UBO
    * deref I/O to load_ubo with byte offsets. The Borg core has integer ops
    * (iadd/ishl), so the offset address arithmetic is selectable. */
   /* A constant array indexed by gl_VertexIndex (the usual vertex-less fullscreen
    * triangle/quad) becomes a bcsel chain. */
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   /* A constant array read by a dynamic index: one TEX of its row (borgc constant_load). Its
    * stores' indices must fold first (arr[i++] = c). */
   if ((nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_FRAGMENT) &&
       borg_has_local_array(nir)) {
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_large_constants, glsl_get_vec4_size_align_bytes, 0);
      NIR_PASS(_, nir, nir_lower_int64);
   }
   /* An I/O array at a run-time index: in a loop the loop is unrolled first, else fragment inputs
    * are copied to a local array in scratch (vertex outputs below). */
   const nir_variable_mode io = nir->info.stage == MESA_SHADER_FRAGMENT
                                ? nir_var_shader_in : nir_var_shader_out;
   if (borg_has_indirect_io(nir, io, true))
      borg_unroll_early(nir);
   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       borg_has_indirect_io(nir, nir_var_shader_in, false)) {
      NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries, nir_shader_get_entrypoint(nir),
               nir_var_shader_in);
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);
      NIR_PASS(_, nir, nir_split_var_copies);
      NIR_PASS(_, nir, nir_lower_var_copies);
      NIR_PASS(_, nir, nir_lower_vars_to_scratch, 0, glsl_get_natural_size_align_bytes,
               glsl_get_natural_size_align_bytes);
   }
   /* A local array over 4 words at a run-time index lives in scratch: an access is an address and a
    * load or store, where the if/else tree below touches every element. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT || nir->info.stage == MESA_SHADER_VERTEX)
      NIR_PASS(_, nir, nir_lower_vars_to_scratch, 16, glsl_get_natural_size_align_bytes,
               glsl_get_natural_size_align_bytes);
   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp | nir_var_shader_temp | nir_var_shader_in, UINT32_MAX);
   /* A vertex shader that writes an output in a branch: turn the branches into selects. */
   if (nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries, nir_shader_get_entrypoint(nir),
               nir_var_shader_out);
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);
      NIR_PASS(_, nir, nir_split_var_copies);
      NIR_PASS(_, nir, nir_lower_var_copies);
      /* An output array written at a run-time index is now a local one, kept in scratch. */
      if (nir->info.stage == MESA_SHADER_VERTEX)
         NIR_PASS(_, nir, nir_lower_vars_to_scratch, 0, glsl_get_natural_size_align_bytes,
                  glsl_get_natural_size_align_bytes);
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees, nir_var_function_temp,
               UINT32_MAX);
   }
}

/* SSA and system values; a vertex shader's branches become selects. */
static void
borg_lower_to_ssa(struct nir_shader *nir, const struct borg_lower_opts *opts)
{
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_lower_system_values);
   if (opts->front_always)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, borg_front_always_pass,
               nir_metadata_control_flow, NULL);
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      bool progress;
      NIR_PASS(_, nir, borg_hoist_vertex_ids);
      do {
         progress = false;
         const nir_opt_peephole_select_options sel = { .limit = 1024, .indirect_load_ok = true,
                                                      .expensive_alu_ok = true };
         NIR_PASS(progress, nir, nir_opt_peephole_select, &sel);
         NIR_PASS(progress, nir, nir_opt_dce);
         NIR_PASS(progress, nir, nir_opt_dead_cf);
      } while (progress);
   }
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* A storage image the shader only reads is sampled with texelFetch. */
      const nir_opt_access_options access = { .is_vulkan = true };
      NIR_PASS(_, nir, nir_opt_access, &access);
      NIR_PASS(_, nir, nir_lower_readonly_images_to_tex, false);
   }
}

/* UBO, SSBO, push constant and shared memory as explicit offsets, image access, 16-bit types. */
static void
borg_lower_memory(struct nir_shader *nir)
{
   NIR_PASS(_, nir, nir_shader_lower_instructions, borg_view_index_filter, borg_view_index_lower,
            NULL);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo,
            borg_spirv_options.ubo_addr_format);
   /* Storage buffers (compute): load/store/atomic_ssbo intrinsics. */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
            borg_spirv_options.ssbo_addr_format);
   if (nir->info.stage == MESA_SHADER_COMPUTE)
      NIR_PASS(_, nir, nir_shader_lower_instructions, borg_texel_buffer_filter,
               borg_texel_buffer_lower, NULL);
   else if (nir->info.stage == MESA_SHADER_FRAGMENT || nir->info.stage == MESA_SHADER_VERTEX)
      NIR_PASS(_, nir, nir_shader_lower_instructions, borg_frag_image_filter,
               borg_texel_buffer_lower, NULL);
   /* Push constants. Confirmed empirically (not assumed): with
    * push_const_addr_format left at its default, a `layout(push_constant)`
    * access arrives here as a plain load_deref, same as any other pointer,
    * and the flat selection walk below has no deref handling -- the whole
    * shader silently DCE'd to nothing (0 instructions selected) the first
    * time this was tried. Lowering to an explicit byte offset turns it into
    * nir_intrinsic_load_push_constant, which IS something a flat walk can
    * select from directly. */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      /* `shared` variables: one more memory window (compute.rs, after the binding windows). */
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
               glsl_get_natural_size_align_bytes);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared, nir_address_format_32bit_offset);
   }
   if (borg_has_16bit(nir)) {
      const nir_lower_mem_access_bit_sizes_options mem = {
         .callback = borg_mem_size_align, .may_lower_unaligned_stores_to_atomics = true,
         .modes = nir_var_mem_ubo | nir_var_mem_ssbo | nir_var_mem_push_const | nir_var_mem_shared,
      };
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, borg_load_16bit_unaligned,
               nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &mem);
      NIR_PASS(_, nir, nir_lower_fp16_casts, nir_lower_fp16_rtz | nir_lower_fp16_rtne);
      NIR_PASS(_, nir, nir_lower_pack);
      NIR_PASS(_, nir, nir_lower_bit_size, borg_bit_size, NULL);
   }
}

/* Varyings by location, vertex pulling, flat inputs and blending. */
static void
borg_lower_varyings(struct nir_shader *nir, const struct borg_blend *blend,
                    const struct borg_lower_opts *opts)
{
   uint64_t flat_slots = 0;
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      nir_foreach_shader_in_variable(var, nir)
         if (var->data.interpolation == INTERP_MODE_FLAT &&
             var->data.location >= VARYING_SLOT_VAR0) {
            const unsigned n = glsl_count_attribute_slots(var->type, false);
            for (unsigned i = 0; i < n; i++)
               flat_slots |= 1ull << (var->data.location - VARYING_SLOT_VAR0 + i);
         }
   /* Varying I/O → load_input/store_output(location). vec4-slot sizing. */
   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            borg_type_size, 0);
   if (opts->vertex_pull && nir->info.stage == MESA_SHADER_VERTEX) {
      /* A matrix column's offset into its location first. */
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, borg_vertex_pull, opts->vertex_pull);
   }
   if (flat_slots)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, borg_flat_input, nir_metadata_control_flow,
               &flat_slots);
   if (blend && nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, nir_lower_blend, &blend->opts);
      NIR_PASS(_, nir, nir_shader_lower_instructions, borg_blend_const_filter,
               borg_blend_const_lower, (void *)blend->konst);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, borg_clamp_color, nir_metadata_control_flow,
               (void *)&blend->opts.rt[0].format);
   }
}

/* Texture and arithmetic lowerings, and the uniform hoist; returns whether loads are
 * duplicated near their uses (borg_schedule). */
static bool
borg_lower_arith(struct nir_shader *nir, struct borg_hoist *h, const struct borg_lower_opts *opts)
{
   /* Lower/optimize toward the Borg ISA: scalarize, then fold and lower ALU ops
    * (fsub→fadd, fdiv→fmul·frcp via lower_fdiv, fdot→fmul+ffma, constant
    * folding) so the backend sees the small supported op set. */
   /* Projection divided out; explicit gradients become an explicit LOD (the sampler has none). */
   const nir_lower_tex_options tex_options = { .lower_txp = ~0u, .lower_txd = true };
   NIR_PASS(_, nir, nir_lower_tex, &tex_options);
   NIR_PASS(_, nir, nir_shader_instructions_pass, borg_lower_cube, nir_metadata_control_flow, NULL);
   /* Before frcp's refinement below: it needs the exact reciprocal. */
   NIR_PASS(_, nir, nir_opt_idiv_const, 32);
   NIR_PASS(_, nir, nir_lower_idiv, &(nir_lower_idiv_options){ 0 });
   NIR_PASS(_, nir, nir_shader_alu_pass, borg_rem_step, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_shader_lower_instructions, borg_div_sqrt_filter, borg_div_sqrt_lower, NULL);
   NIR_PASS(_, nir, nir_shader_lower_instructions, borg_precise_filter, borg_precise_lower, NULL);
   /* After the division lowering: a uniform divisor's reciprocal is a value of its own then. */
   if (h && nir->info.stage == MESA_SHADER_FRAGMENT) {
      ralloc_free(h->pre);
      *h = (struct borg_hoist){ 0 };
      borg_hoist_uniform(nir, h);
   } else if (h && h->pre && nir->info.stage == MESA_SHADER_VERTEX) {
      borg_inline_uniform(nir, h);
   }
   NIR_PASS(_, nir, nir_lower_flrp, 32, false);
   NIR_PASS(_, nir, nir_shader_lower_instructions, borg_quantize_filter, borg_quantize_lower, NULL);
   NIR_PASS(_, nir, nir_shader_lower_instructions, borg_frexp_filter, borg_frexp_lower, NULL);
   NIR_PASS(_, nir, nir_shader_lower_instructions, borg_sincos_filter, borg_sincos_lower, NULL);
   NIR_PASS(_, nir, nir_shader_lower_instructions, borg_iabs_filter, borg_iabs_lower, NULL);
   NIR_PASS(_, nir, nir_shader_lower_instructions, borg_b2b1_filter, borg_b2b1_lower, NULL);
   NIR_PASS(_, nir, nir_lower_alu);
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   const bool wide = (nir->info.stage == MESA_SHADER_FRAGMENT ||
                      (nir->info.stage == MESA_SHADER_VERTEX && opts->vertex_remat)) &&
                     borg_wide_loads(nir);
   if (wide && nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, nir_shader_lower_instructions, borg_ubo_split_filter, borg_ubo_split_lower,
               NULL);
      NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_in, NULL, NULL);
   }
   return wide;
}

/* The optimisation loop, then the late algebraic passes. */
static void
borg_optimize(struct nir_shader *nir, const struct borg_lower_opts *opts)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      /* An `if` on a constant (a specialization constant, say) loses its dead arm. */
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
      NIR_PASS(progress, nir, nir_shader_lower_instructions, borg_trunc_filter, borg_trunc_lower,
               NULL);
#ifdef BORG_SMALL_NIR
      NIR_PASS(progress, nir, nir_shader_lower_instructions, borg_basic_alu_filter,
               borg_basic_alu_lower, NULL);
#else
      NIR_PASS(progress, nir, nir_opt_algebraic);
      /* Algebraic lowerings (unpackUnorm4x8, say) emit vector ALU ops; the selector is scalar. */
      NIR_PASS(progress, nir, nir_lower_alu_to_scalar, NULL, NULL);
#endif
      /* Flatten if/else into bcsel selects where that is cheaper than
       * predication.
       *
       * Borg DOES have control flow now -- BRZ/BRNZ plus an execution mask
       * (EXPUSH/EXELSE/EXPOP), which borgc lowers nir_if onto. Flattening is
       * still preferable for a small `if`, since one bcsel beats five
       * instructions plus both arms executing. The limit is what decides
       * where that trade tips, and it is deliberately still high: lowering it
       * would change codegen for every existing shader, which is a separate
       * change with its own image comparison. Raising the mask's share of
       * control flow is a tuning exercise to do against measurements, not a
       * side effect of adding the capability.
       *
       * expensive_alu_ok so cube.frag's linearToSrgb pow branch does not block
       * flattening -- the whole select then collapses to one FSRGB op. */
      /* BORGC_NO_FLATTEN keeps every `if` as control flow, to exercise the mask path. */
      const nir_opt_peephole_select_options peephole_opts = {
         .limit = opts->no_flatten || getenv("BORGC_NO_FLATTEN") ? 1 : 64, .indirect_load_ok = true,
         .expensive_alu_ok = true,
         .discard_ok = true,
      };
      NIR_PASS(progress, nir, nir_opt_peephole_select, &peephole_opts);
      NIR_PASS(progress, nir, borg_select_words);
   } while (progress);
#ifndef BORG_SMALL_NIR
   NIR_PASS(_, nir, nir_opt_algebraic_late);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
#endif
}

/* Instructions moved and duplicated near their uses. */
static void
borg_schedule(struct nir_shader *nir, bool wide)
{
   struct hash_table *range = _mesa_pointer_hash_table_create(NULL);
   NIR_PASS(_, nir, nir_shader_alu_pass, borg_u2f_small, nir_metadata_control_flow, range);
   _mesa_hash_table_destroy(range, NULL);
   NIR_PASS(_, nir, nir_opt_gcm, false);
   NIR_PASS(_, nir, nir_opt_sink, nir_move_const_undef | nir_move_load_ubo | nir_move_load_input |
            nir_move_comparisons | nir_move_copies | nir_move_alu);

   nir_foreach_function_impl(impl, nir)
      nir_index_instrs(impl);
   NIR_PASS(_, nir, nir_shader_alu_pass, borg_dup_compare, nir_metadata_control_flow, NULL);
   if (wide) {
      nir_foreach_function_impl(impl, nir)
         nir_index_instrs(impl);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, borg_dup_load, nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, nir_shader_alu_pass, borg_dup_addr, nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, nir_opt_move,
               nir_move_load_ubo | nir_move_load_input | nir_move_const_undef | nir_move_alu);
   }
}

void
borg_lower_nir_for_borgc_hoist(struct nir_shader *nir, const struct borg_blend *blend,
                               struct borg_hoist *h, const struct borg_lower_opts *opts)
{
   const struct borg_lower_opts none = { 0 };
   if (!opts)
      opts = &none;
   borg_demote_variables(nir);
   borg_vulkan_preamble(nir);
   borg_lower_arrays(nir);
   borg_lower_to_ssa(nir, opts);
   borg_lower_memory(nir);
   borg_lower_varyings(nir, blend, opts);
   const bool wide = borg_lower_arith(nir, h, opts);
   borg_optimize(nir, opts);
   borg_schedule(nir, wide);
   if (getenv("BORGC_DUMP_NIR"))
      nir_print_shader(nir, stderr);
}
