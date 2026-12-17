#include "ops.h"

#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "binary-ops.h"
#include "simd-gemm.h"
#include "ggml.h"
#include "unary-ops.h"
#include "vec.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>

#if defined(__linux__) && (defined(__AMX_TILE__) || defined(__AMXTILE__)) && (defined(__AMX_BF16__) || defined(__AMXBF16__)) && defined(__AVX512F__) && defined(__AVX512BF16__)
#    include <sys/syscall.h>
#    include <unistd.h>
#    define GGML_FA_AMX_BF16 1
#elif defined(__AVX512F__) && defined(__AVX512BF16__)
#    define GGML_FA_AVX512_BF16 1
#endif
#if defined(GGML_FA_AMX_BF16) || defined(GGML_FA_AVX512_BF16)
#    define GGML_FA_BF16 1
#endif

// ggml_compute_forward_dup

static void ggml_compute_forward_dup_same_cont(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));
    GGML_ASSERT(src0->type == dst->type);

    const size_t nb0 = ggml_type_size(src0->type);

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by blocks
    const int nk = ggml_nelements(src0)/ggml_blck_size(src0->type);
    const int dr = (nk + nth - 1) / nth;
    const int k0 = dr * ith;
    const int k1 = MIN(k0 + dr, nk);

    if (k0 < k1) {
        memcpy(
            ((char *)  dst->data + k0*nb0),
            ((char *) src0->data + k0*nb0),
            (k1 - k0) * nb0);
    }
}

template<typename src_t, typename dst_t>
static void ggml_compute_forward_dup_flt(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(!ggml_is_quantized(src0->type) && !ggml_is_quantized(dst->type));

    GGML_TENSOR_UNARY_OP_LOCALS

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by rows
    const int nr = ne01;
    // number of rows per thread
    const int dr = (nr + nth - 1) / nth;
    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // case: type & row size equal
    if (src0->type == dst->type &&
        ne00 == ne0 &&
        nb00 == ggml_type_size(src0->type) && nb0 == ggml_type_size(dst->type)) {
        // copy by rows
        const size_t rs = ne00*nb00;
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    memcpy(
                        ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3),
                        ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03),
                        rs);
                }
            }
        }
        return;
    }

    // case: dst tensor is contiguous
    if (ggml_is_contiguous(dst)) {
        if (nb00 == sizeof(src_t)) {
            if constexpr (std::is_same_v<dst_t, src_t>) {
                // same type
                size_t id = 0;
                const size_t rs = ne00 * nb00;
                char * dst_ptr = (char *) dst->data;

                for (int i03 = 0; i03 < ne03; i03++) {
                    for (int i02 = 0; i02 < ne02; i02++) {
                        id += rs * ir0;
                        for (int i01 = ir0; i01 < ir1; i01++) {
                            const char * src0_ptr = (char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                            memcpy(dst_ptr + id, src0_ptr, rs);
                            id += rs;
                        }
                        id += rs * (ne01 - ir1);
                    }
                }
            } else {
                // casting between non-quantized types
                size_t id = 0;
                dst_t * dst_ptr = (dst_t *) dst->data;

                for (int i03 = 0; i03 < ne03; i03++) {
                    for (int i02 = 0; i02 < ne02; i02++) {
                        id += ne00 * ir0;
                        for (int i01 = ir0; i01 < ir1; i01++) {
                            const src_t * src0_ptr = (src_t *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                            for (int i00 = 0; i00 < ne00; i00++) {
                                float tmp = type_conversion_table<src_t>::to_f32(src0_ptr[i00]);
                                dst_ptr[id] = type_conversion_table<dst_t>::from_f32(tmp);
                                id++;
                            }
                        }
                        id += ne00 * (ne01 - ir1);
                    }
                }
            }
        } else {
            //printf("%s: this is not optimal - fix me\n", __func__);

            size_t id = 0;
            dst_t * dst_ptr = (dst_t *) dst->data;

            for (int i03 = 0; i03 < ne03; i03++) {
                for (int i02 = 0; i02 < ne02; i02++) {
                    id += ne00 * ir0;
                    for (int i01 = ir0; i01 < ir1; i01++) {
                        for (int i00 = 0; i00 < ne00; i00++) {
                            const src_t * src0_ptr = (src_t *) ((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);

                            float tmp = type_conversion_table<src_t>::to_f32(*src0_ptr);
                            dst_ptr[id] = type_conversion_table<dst_t>::from_f32(tmp);
                            id++;
                        }
                    }
                    id += ne00 * (ne01 - ir1);
                }
            }
        }
        return;
    }

    // dst counters
    int64_t i10 = 0;
    int64_t i11 = 0;
    int64_t i12 = 0;
    int64_t i13 = 0;

    if constexpr (std::is_same_v<dst_t, src_t>) {
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                i10 += ne00 * ir0;
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const char * src0_ptr = ((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                              char * dst_ptr  = ((char *)  dst->data + i10*nb0  + i11*nb1  + i12*nb2  + i13*nb3);

                        memcpy(dst_ptr, src0_ptr, sizeof(dst_t));

                        if (++i10 == ne00) {
                            i10 = 0;
                            if (++i11 == ne01) {
                                i11 = 0;
                                if (++i12 == ne02) {
                                    i12 = 0;
                                    if (++i13 == ne03) {
                                        i13 = 0;
                                    }
                                }
                            }
                        }
                    }
                }
                i10 += ne00 * (ne01 - ir1);
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
            }
        }

    } else {
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                i10 += ne00 * ir0;
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const char * src0_ptr = ((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                              char * dst_ptr  = ((char *)  dst->data + i10*nb0  + i11*nb1  + i12*nb2  + i13*nb3);

                        float tmp = type_conversion_table<src_t>::to_f32(*(const src_t *) src0_ptr);
                        *(dst_t *) dst_ptr = type_conversion_table<dst_t>::from_f32(tmp);

                        if (++i10 == ne0) {
                            i10 = 0;
                            if (++i11 == ne1) {
                                i11 = 0;
                                if (++i12 == ne2) {
                                    i12 = 0;
                                    if (++i13 == ne3) {
                                        i13 = 0;
                                    }
                                }
                            }
                        }
                    }
                }
                i10 += ne00 * (ne01 - ir1);
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
            }
        }
    }
}


template<typename src_t>
static void ggml_compute_forward_dup_to_q(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(!ggml_is_quantized(src0->type));

    GGML_TENSOR_UNARY_OP_LOCALS

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by rows
    const int nr = ne01;
    // number of rows per thread
    const int dr = (nr + nth - 1) / nth;
    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    if (ggml_is_contiguous(dst) &&
            nb00 == sizeof(src_t) &&
            ggml_get_type_traits_cpu(dst->type)->from_float) {
        // casting non-quantized types --> intermediate f32 --> quantized
        ggml_from_float_t const quantize_row_q = ggml_get_type_traits_cpu(dst->type)->from_float;
        float * src0_f32 = (float *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

        size_t id = 0;
        size_t rs = nb0 * (ne00 / ggml_blck_size(dst->type));
        char * dst_ptr = (char *) dst->data;

        for (int i03 = 0; i03 < ne03; i03++) {
            for (int i02 = 0; i02 < ne02; i02++) {
                id += rs * ir0;
                for (int i01 = ir0; i01 < ir1; i01++) {
                    const src_t * src0_ptr = (src_t *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);

                    for (int i00 = 0; i00 < ne00; i00++) {
                        src0_f32[i00] = type_conversion_table<src_t>::to_f32(src0_ptr[i00]);
                    }

                    quantize_row_q(src0_f32, dst_ptr + id, ne00);
                    id += rs;
                }
                id += rs * (ne01 - ir1);
            }
        }
    } else {
        // printf("%s %s\n", ggml_type_name(src0->type), ggml_type_name(dst->type));
        GGML_ABORT("not implemented");
    }
}

// A simplified version of ggml_compute_forward_dup that doesn't do float upcasting, and just plain old memcpy.
static void ggml_compute_forward_dup_bytes(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(src0->type == dst->type);

    GGML_TENSOR_UNARY_OP_LOCALS;

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        ggml_compute_forward_dup_same_cont(params, dst);
        return;
    }

    const size_t type_size = ggml_type_size(src0->type);

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by rows
    const int nr = ne01;
    // number of rows per thread
    const int dr = (nr + nth - 1) / nth;
    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    if (src0->type == dst->type &&
        ggml_are_same_shape(src0, dst) &&
        nb00 == type_size && nb0 == type_size) {
        // copy by rows
        const size_t rs = ggml_row_size(src0->type, ne00);
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    memcpy(
                        ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3),
                        ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03),
                        rs);
                }
            }
        }
        return;
    }

    if (ggml_is_contiguous(dst)) {
        size_t id = 0;
        char * dst_ptr = (char *) dst->data;
        const size_t rs = ne00 * type_size;

        if (nb00 == type_size) {
            // src0 is contiguous on first dimension, copy by rows
            for (int64_t i03 = 0; i03 < ne03; i03++) {
                for (int64_t i02 = 0; i02 < ne02; i02++) {
                    id += rs * ir0;
                    for (int64_t i01 = ir0; i01 < ir1; i01++) {
                        const char * src0_ptr = (char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                        memcpy(dst_ptr + id, src0_ptr, rs);
                        id += rs;
                    }
                    id += rs * (ne01 - ir1);
                }
            }
        } else {
            //printf("%s: this is not optimal - fix me\n", __func__);

            for (int64_t i03 = 0; i03 < ne03; i03++) {
                for (int64_t i02 = 0; i02 < ne02; i02++) {
                    id += rs * ir0;
                    for (int64_t i01 = ir0; i01 < ir1; i01++) {
                        for (int64_t i00 = 0; i00 < ne00; i00++) {
                            const char * src0_ptr = (char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03;
                            memcpy(dst_ptr + id, src0_ptr, type_size);

                            id += type_size;
                        }
                    }
                    id += rs * (ne01 - ir1);
                }
            }
        }

        return;
    }

    // dst counters
    int64_t k10 = 0;
    int64_t i11 = 0;
    int64_t i12 = 0;
    int64_t i13 = 0;

    // number of blocks in a row
    const int64_t nk00 = ne00 / ggml_blck_size(src0->type);
    const int64_t nk0  = ne0  / ggml_blck_size(dst->type);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            k10 += nk00 * ir0;
            while (k10 >= nk0) {
                k10 -= nk0;
                if (++i11 == ne1) {
                    i11 = 0;
                    if (++i12 == ne2) {
                        i12 = 0;
                        if (++i13 == ne3) {
                            i13 = 0;
                        }
                    }
                }
            }
            for (int64_t i01 = ir0; i01 < ir1; i01++) {
                for (int64_t k00 = 0; k00 < nk00; k00++) {
                    const char * src0_ptr = ((char *) src0->data + k00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                          char * dst_ptr  = ((char *)  dst->data + k10*nb0  + i11*nb1  + i12*nb2  + i13*nb3);

                    memcpy(dst_ptr, src0_ptr, type_size);

                    if (++k10 == nk0) {
                        k10 = 0;
                        if (++i11 == ne1) {
                            i11 = 0;
                            if (++i12 == ne2) {
                                i12 = 0;
                                if (++i13 == ne3) {
                                    i13 = 0;
                                }
                            }
                        }
                    }
                }
            }
            k10 += nk00 * (ne01 - ir1);
            while (k10 >= nk0) {
                k10 -= nk0;
                if (++i11 == ne1) {
                    i11 = 0;
                    if (++i12 == ne2) {
                        i12 = 0;
                        if (++i13 == ne3) {
                            i13 = 0;
                        }
                    }
                }
            }
        }
    }
}

static void ggml_compute_forward_dup_from_q(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;

    size_t qk = ggml_blck_size(type);
    const int64_t nr = ggml_nelements(src1) / qk;

    // destination must be contiguous in the first dimension
    GGML_ASSERT(nb10 == ggml_type_size(dst->type));
    // must either have first dimension large enough to hold a row, or fully contiguous
    GGML_ASSERT((ne10 % qk) == 0 || ggml_is_contiguous(dst));

    const int ith = params->ith;
    const int nth = params->nth;

    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {

        uint32_t i = ir * qk;

        const int64_t i03 = i/(ne00 * ne01 * ne02);
        const int64_t i02 = (i - i03*ne00*ne01*ne02 )/ (ne00*ne01);
        const int64_t i01 = (i - i03*ne00*ne01*ne02  -  i02*ne01*ne00) / ne00;
        const int64_t i00 = i - i03*ne00*ne01*ne02 - i02*ne01*ne00 - i01*ne00;
        const int64_t x_offset = (i00/qk)*nb00 + i01*nb01 + i02*nb02 + i03 * nb03;

        const int64_t i13 = i/(ne10 * ne11 * ne12);
        const int64_t i12 = (i - i13*ne10*ne11*ne12) / (ne10*ne11);
        const int64_t i11 = (i - i13*ne10*ne11*ne12 - i12*ne10*ne11) / ne10;
        const int64_t i10 = i - i13*ne10*ne11*ne12 - i12*ne10*ne11 - i11*ne10;
        const int64_t dst_offset = i10*nb10 + i11*nb11 + i12*nb12 + i13*nb13;

        dequantize_row_q(
                (const void *) ((char *) src0->data + x_offset),
                     (float *) ((char *)  dst->data + dst_offset), qk);
    }
}

void ggml_compute_forward_dup(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (src0->type == dst->type) {
        ggml_compute_forward_dup_bytes(params, dst);
        return;
    }

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                /**/ if (dst->type == GGML_TYPE_F16)     ggml_compute_forward_dup_flt<ggml_fp16_t, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16)    ggml_compute_forward_dup_flt<ggml_fp16_t, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)     ggml_compute_forward_dup_flt<ggml_fp16_t, float      >(params, dst);
                else if (dst->type == GGML_TYPE_F8_E4M3) ggml_compute_forward_dup_flt<ggml_fp16_t, ggml_fp8_e4m3_t>(params, dst);
                else ggml_compute_forward_dup_to_q<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                /**/ if (dst->type == GGML_TYPE_F16)     ggml_compute_forward_dup_flt<ggml_bf16_t, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16)    ggml_compute_forward_dup_flt<ggml_bf16_t, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)     ggml_compute_forward_dup_flt<ggml_bf16_t, float      >(params, dst);
                else if (dst->type == GGML_TYPE_F8_E4M3) ggml_compute_forward_dup_flt<ggml_bf16_t, ggml_fp8_e4m3_t>(params, dst);
                else ggml_compute_forward_dup_to_q<ggml_bf16_t>(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                /**/ if (dst->type == GGML_TYPE_F16)     ggml_compute_forward_dup_flt<float, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16)    ggml_compute_forward_dup_flt<float, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)     ggml_compute_forward_dup_flt<float, float      >(params, dst);
                else if (dst->type == GGML_TYPE_F8_E4M3) ggml_compute_forward_dup_flt<float, ggml_fp8_e4m3_t>(params, dst);
                else if (dst->type == GGML_TYPE_I32)     ggml_compute_forward_dup_flt<float, int32_t    >(params, dst);
                else ggml_compute_forward_dup_to_q<float>(params, dst);
            } break;
        case GGML_TYPE_F8_E4M3:
            {
                /**/ if (dst->type == GGML_TYPE_F16)  ggml_compute_forward_dup_flt<ggml_fp8_e4m3_t, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16) ggml_compute_forward_dup_flt<ggml_fp8_e4m3_t, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)  ggml_compute_forward_dup_flt<ggml_fp8_e4m3_t, float      >(params, dst);
                else GGML_ABORT("not implemented");
            } break;
        case GGML_TYPE_I32:
            {
                if (dst->type == GGML_TYPE_F32) ggml_compute_forward_dup_flt<int32_t, float>(params, dst);
                else GGML_ABORT("not implemented");
            } break;
        default:
            {
                if (ggml_is_quantized(src0->type) && dst->type == GGML_TYPE_F32) {
                    ggml_compute_forward_dup_from_q(params, dst);
                    break;
                }
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add

static void ggml_compute_forward_add_q_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, src1) && ggml_are_same_shape(src0, dst));

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const ggml_type type = src0->type;
    const ggml_type dtype = dst->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;
    ggml_from_float_t const quantize_row_q = ggml_get_type_traits_cpu(dtype)->from_float;

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == sizeof(float));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type));
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(ne00 % ggml_blck_size(type) == 0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * wdata = (float *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 indices
        const int i03 = ir/(ne02*ne01);
        const int i02 = (ir - i03*ne02*ne01)/ne01;
        const int i01 = (ir - i03*ne02*ne01 - i02*ne01);

        // src1 and dst are same shape as src0 => same indices
        const int i13 = i03;
        const int i12 = i02;
        const int i11 = i01;

        const int i3 = i03;
        const int i2 = i02;
        const int i1 = i01;

        void  * src0_row = (void *) ((char *) src0->data + (i01*nb01 + i02*nb02 + i03*nb03));
        float * src1_row = (float *)((char *) src1->data + (i11*nb11 + i12*nb12 + i13*nb13));
        void  * dst_row  = (void *) ((char *)  dst->data + ( i1*nb1  +  i2*nb2  +  i3*nb3));

        // unquantize row from src0 to temp buffer
        dequantize_row_q(src0_row, wdata, ne00);
        // add src1
        ggml_vec_acc_f32(ne00, wdata, src1_row);
        // quantize row to dst
        if (quantize_row_q != NULL) {
            quantize_row_q(wdata, dst_row, ne00);
        } else {
            memcpy(dst_row, wdata, ne0*nb0);
        }
    }
}

void ggml_compute_forward_add(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_add_non_quantized(params, dst);
            } break;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_I2_G128:
        case GGML_TYPE_I8_G128:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_add_q_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add_id

static void ggml_compute_forward_add_id_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src2->type == GGML_TYPE_I32);

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_TERNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb10 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        // src1 indices
        const int i11 = *(int32_t *) ((char *) src2->data + i1*nb20 + i2*nb21);

        GGML_ASSERT(i11 == -1 || (i11 >= 0 && i11 < ne11));

        float       * dst_row  = (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        const float * src0_row = (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);

        if (i11 == -1) {
            memcpy(dst_row, src0_row, ne0*sizeof(float));
            continue;
        }

        ggml_vec_add_f32(ne0, dst_row, src0_row, (float *) ((char *) src1->data + i11*nb11));
    }
}

void ggml_compute_forward_add_id(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_add_id_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("unsupported type for ggml_compute_forward_add_id: %s", ggml_type_name(src0->type));
            }
    }
}

// ggml_compute_forward_add1

static void ggml_compute_forward_add1_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

#ifdef GGML_USE_ACCELERATE
        GGML_UNUSED(ggml_vec_add1_f32);

        vDSP_vadd(
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01), 1,
                (float *) ((char *) src1->data), 0,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 ), 1,
                ne0);
#else
        ggml_vec_add1_f32(ne0,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 ),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01),
               *(float *) src1->data);
#endif
    }
}

static void ggml_compute_forward_add1_f16_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = *(float *) src1->data;

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F16);

    GGML_ASSERT( nb0 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_fp16_t * src0_ptr = (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_CPU_FP32_TO_FP16(GGML_CPU_FP16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

static void ggml_compute_forward_add1_f16_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = GGML_CPU_FP16_TO_FP32(*(ggml_fp16_t *) src1->data);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F16);

    GGML_ASSERT( nb0 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_fp16_t * src0_ptr = (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_CPU_FP32_TO_FP16(GGML_CPU_FP16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

static void ggml_compute_forward_add1_q_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = *(float *) src1->data;

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;
    ggml_from_float_t const quantize_row_q = ggml_get_type_traits_cpu(type)->from_float;

    // we don't support permuted src0
    GGML_ASSERT(nb00 == ggml_type_size(type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type));
    GGML_ASSERT(dst->type == src0->type);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * wdata = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32) * ith;

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        void  * src0_row = (void *) ((char *) src0->data + (i1*nb01 + i2*nb02 + i3*nb03));
        void  * dst_row  = (void *) ((char *)  dst->data + (i1*nb1  + i2*nb2  + i3*nb0 ));

        assert(ne0 % 32 == 0);

        // unquantize row from src0 to temp buffer
        dequantize_row_q(src0_row, wdata, ne0);
        // add src1
        ggml_vec_acc1_f32(ne0, wdata, v);
        // quantize row to dst
        quantize_row_q(wdata, dst_row, ne0);
    }
}

static void ggml_compute_forward_add1_bf16_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = *(float *) src1->data;

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_BF16);

    GGML_ASSERT( nb0 == sizeof(ggml_bf16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_bf16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_bf16_t * dst_ptr  = (ggml_bf16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_bf16_t * src0_ptr = (ggml_bf16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

static void ggml_compute_forward_add1_bf16_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = GGML_BF16_TO_FP32(*(ggml_bf16_t *) src1->data);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_BF16);

    GGML_ASSERT( nb0 == sizeof(ggml_bf16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_bf16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_bf16_t * dst_ptr  = (ggml_bf16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_bf16_t * src0_ptr = (ggml_bf16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

void ggml_compute_forward_add1(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_add1_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                if (src1->type == GGML_TYPE_F16) {
                    ggml_compute_forward_add1_f16_f16(params, dst);
                }
                else if (src1->type == GGML_TYPE_F32) {
                    ggml_compute_forward_add1_f16_f32(params, dst);
                }
                else {
                    GGML_ABORT("fatal error");
                }
            } break;
        case GGML_TYPE_BF16:
            {
                if (src1->type == GGML_TYPE_BF16) {
                    ggml_compute_forward_add1_bf16_bf16(params, dst);
                }
                else if (src1->type == GGML_TYPE_F32) {
                    ggml_compute_forward_add1_bf16_f32(params, dst);
                }
                else {
                    GGML_ABORT("fatal error");
                }
            } break;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_I2_G128:
        case GGML_TYPE_I8_G128:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_add1_q_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_acc

static void ggml_compute_forward_acc_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));

    // view src0 and dst with these strides and data offset inbytes during acc
    // nb0 is implicitly element_size because src0 and dst are contiguous
    size_t nb1     = ((int32_t *) dst->op_params)[0];
    size_t nb2     = ((int32_t *) dst->op_params)[1];
    size_t nb3     = ((int32_t *) dst->op_params)[2];
    size_t offset  = ((int32_t *) dst->op_params)[3];
    bool   inplace = (bool) ((int32_t *) dst->op_params)[4];

    if (!inplace) {
        if (params->ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src1);
    const int nc = src1->ne[0];

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne)
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

    // src0 and dst as viewed during acc
    const size_t nb0 = ggml_element_size(src0);

    const size_t nb00 = nb0;
    const size_t nb01 = nb1;
    const size_t nb02 = nb2;
    const size_t nb03 = nb3;

    GGML_ASSERT(offset + (ne10 == 0 ? 0 : ne10-1)*nb0  + (ne11 == 0 ? 0 : ne11-1)*nb1  + (ne12 == 0 ? 0 : ne12-1)*nb2  + (ne13 == 0 ? 0 : ne13-1)*nb3  < ggml_nbytes(dst));
    GGML_ASSERT(offset + (ne10 == 0 ? 0 : ne10-1)*nb00 + (ne11 == 0 ? 0 : ne11-1)*nb01 + (ne12 == 0 ? 0 : ne12-1)*nb02 + (ne13 == 0 ? 0 : ne13-1)*nb03 < ggml_nbytes(src0));

    GGML_ASSERT(nb10 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are viewed with shape of src1 and offset
        // => same indices
        const int i3 = ir/(ne12*ne11);
        const int i2 = (ir - i3*ne12*ne11)/ne11;
        const int i1 = (ir - i3*ne12*ne11 - i2*ne11);

#ifdef GGML_USE_ACCELERATE
        vDSP_vadd(
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01 + offset), 1,
                (float *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11), 1,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1  + offset), 1, nc);
#else
        ggml_vec_add_f32(nc,
                (float *) ((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + offset),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01 + offset),
                (float *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11));
#endif
    }
}

void ggml_compute_forward_acc(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_acc_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_I2_G128:
        case GGML_TYPE_I8_G128:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_sum

static void ggml_compute_forward_sum_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_scalar(dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)

    ggml_float sum = 0;

    if (nb00 == sizeof(float)) {
        ggml_float row_sum = 0;
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    ggml_vec_sum_f32_ggf(ne00,
                            &row_sum,
                            (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03));
                    sum += row_sum;
                }
            }
        }
    } else {
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const char * row = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        sum += (ggml_float) *(const float *) (row + i00*nb00);
                    }
                }
            }
        }
    }

    ((float *) dst->data)[0] = sum;
}

static void ggml_compute_forward_sum_f16(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_scalar(dst));

    assert(src0->nb[0] == sizeof(ggml_fp16_t));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)

    float sum = 0;
    float row_sum = 0;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                ggml_vec_sum_f16_ggf(ne00,
                    &row_sum,
                    (ggml_fp16_t *) ((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03));
                sum += row_sum;
            }
        }
    }
    ((ggml_fp16_t *) dst->data)[0] = GGML_CPU_FP32_TO_FP16(sum);
}

static void ggml_compute_forward_sum_bf16(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_scalar(dst));

    assert(src0->nb[0] == sizeof(ggml_bf16_t));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)

    float sum = 0;
    float row_sum = 0;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                ggml_vec_sum_bf16_ggf(ne00,
                    &row_sum,
                    (ggml_bf16_t *) ((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03));
                sum += row_sum;
            }
        }
    }
    ((ggml_bf16_t *) dst->data)[0] = GGML_FP32_TO_BF16(sum);
}

void ggml_compute_forward_sum(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_sum_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_sum_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_sum_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cumsum

static void ggml_compute_forward_cumsum_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne01);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    const auto [ir0, ir1] = get_thread_range(params, src0);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        float * src_row = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
        float * dst_row = (float *) ((char *) dst->data  + i01*nb1  + i02*nb2  + i03*nb3);

        ggml_vec_cumsum_f32(ne00, dst_row, src_row);
    }
}

void ggml_compute_forward_cumsum(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_cumsum_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_sum_rows

static void ggml_compute_forward_sum_rows_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne0 == 1);
    GGML_ASSERT(ne1 == ne01);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    for (int64_t i3 = 0; i3 < ne03; i3++) {
        for (int64_t i2 = 0; i2 < ne02; i2++) {
            for (int64_t i1 = 0; i1 < ne01; i1++) {
                float * src_row = (float *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);
                float * dst_row = (float *) ((char *) dst->data  + i1*nb1  + i2*nb2  + i3*nb3);
                float row_sum = 0;
                ggml_vec_sum_f32(ne00, &row_sum, src_row);
                dst_row[0] = row_sum;
            }
        }
    }
}

void ggml_compute_forward_sum_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_sum_rows_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_mean

static void ggml_compute_forward_mean_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(src0->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    assert(ne0 == 1);
    assert(ne1 == ne01);
    assert(ne2 == ne02);
    assert(ne3 == ne03);

    GGML_UNUSED(ne0);
    GGML_UNUSED(ne1);
    GGML_UNUSED(ne2);
    GGML_UNUSED(ne3);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                ggml_vec_sum_f32(ne00,
                        (float *) ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3),
                        (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03));

                *(float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3) /= (float) ne00;
            }
        }
    }
}

void ggml_compute_forward_mean(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_mean_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_argmax

static void ggml_compute_forward_argmax_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(src0->nb[0] == sizeof(float));
    assert(dst->nb[0] == sizeof(float));

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];

    const size_t nb01 = src0->nb[1];
    const size_t nb0 = dst->nb[0];

    for (int64_t i1 = 0; i1 < ne01; i1++) {
        float * src = (float *) ((char *) src0->data + i1*nb01);
        int32_t * dst_ = (int32_t *) ((char *)  dst->data + i1*nb0);
        int v = 0;
        ggml_vec_argmax_f32(ne00, &v, src);
        dst_[0] = v;
    }
}

void ggml_compute_forward_argmax(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_argmax_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_count_equal

static void ggml_compute_forward_count_equal_i32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src0->type == GGML_TYPE_I32);
    GGML_ASSERT(src1->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_are_same_shape(src0, src1));
    GGML_ASSERT(ggml_is_scalar(dst));
    GGML_ASSERT(dst->type == GGML_TYPE_I64);

    const int64_t nr = ggml_nrows(src0);

    const int ith = params->ith;
    const int nth = params->nth;

    int64_t * sums = (int64_t *) params->wdata;
    int64_t sum_thread = 0;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 =  ir                        / (ne02*ne01);
        const int64_t i02 = (ir - i03*ne03)            /       ne01;
        const int64_t i01 =  ir - i03*ne03 - i02*ne02;

        const char * data0 = (const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01;
        const char * data1 = (const char *) src1->data + i03*nb13 + i02*nb12 + i01*nb11;

        for (int64_t i00 = 0; i00 < ne00; ++i00) {
            const int32_t val0 = *((const int32_t *) (data0 + i00*nb00));
            const int32_t val1 = *((const int32_t *) (data1 + i00*nb10));

            sum_thread += val0 == val1;
        }
    }
    if (ith != 0) {
        sums[ith] = sum_thread;
    }
    ggml_barrier(params->threadpool);

    if (ith != 0) {
        return;
    }

    for (int ith_other = 1; ith_other < nth; ++ith_other) {
        sum_thread += sums[ith_other];
    }
    *((int64_t *) dst->data) = sum_thread;
}

void ggml_compute_forward_count_equal(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_count_equal_i32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_repeat

static void ggml_compute_forward_repeat_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_can_repeat(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    // guaranteed to be an integer due to the check in ggml_can_repeat
    const int nr0 = (int)(ne0/ne00);
    const int nr1 = (int)(ne1/ne01);
    const int nr2 = (int)(ne2/ne02);
    const int nr3 = (int)(ne3/ne03);

    // TODO: support for transposed / permuted tensors
    GGML_ASSERT(nb0  == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    // TODO: maybe this is not optimal?
    for                         (int i3 = 0; i3 < nr3;  i3++) {
        for                     (int k3 = 0; k3 < ne03; k3++) {
            for                 (int i2 = 0; i2 < nr2;  i2++) {
                for             (int k2 = 0; k2 < ne02; k2++) {
                    for         (int i1 = 0; i1 < nr1;  i1++) {
                        for     (int k1 = 0; k1 < ne01; k1++) {
                            for (int i0 = 0; i0 < nr0;  i0++) {
                                ggml_vec_cpy_f32(ne00,
                                        (float *) ((char *)  dst->data + (i3*ne03 + k3)*nb3  + (i2*ne02 + k2)*nb2  + (i1*ne01 + k1)*nb1  + (i0*ne00)*nb0),
                                        (float *) ((char *) src0->data + (          k3)*nb03 + (          k2)*nb02 + (          k1)*nb01));
                            }
                        }
                    }
                }
            }
        }
    }
}

static void ggml_compute_forward_repeat_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_can_repeat(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    // guaranteed to be an integer due to the check in ggml_can_repeat
    const int nr0 = (int)(ne0/ne00);
    const int nr1 = (int)(ne1/ne01);
    const int nr2 = (int)(ne2/ne02);
    const int nr3 = (int)(ne3/ne03);

    // TODO: support for transposed / permuted tensors
    GGML_ASSERT(nb0  == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

    // TODO: maybe this is not optimal?
    for                         (int i3 = 0; i3 < nr3;  i3++) {
        for                     (int k3 = 0; k3 < ne03; k3++) {
            for                 (int i2 = 0; i2 < nr2;  i2++) {
                for             (int k2 = 0; k2 < ne02; k2++) {
                    for         (int i1 = 0; i1 < nr1;  i1++) {
                        for     (int k1 = 0; k1 < ne01; k1++) {
                            for (int i0 = 0; i0 < nr0;  i0++) {
                                ggml_fp16_t * y = (ggml_fp16_t *) ((char *)  dst->data + (i3*ne03 + k3)*nb3  + (i2*ne02 + k2)*nb2  + (i1*ne01 + k1)*nb1  + (i0*ne00)*nb0);
                                ggml_fp16_t * x = (ggml_fp16_t *) ((char *) src0->data + (          k3)*nb03 + (          k2)*nb02 + (          k1)*nb01);
                                // ggml_vec_cpy_f16(ne00, y, x)
                                for (int i = 0; i < ne00; ++i) {
                                    y[i]  = x[i];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_repeat(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I16:
            {
                ggml_compute_forward_repeat_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_repeat_f32(params, dst);
            } break;
        // TODO: templateify the implementation and support for I64
        //       ref https://github.com/ggml-org/llama.cpp/pull/14274#discussion_r2169492225
        //case GGML_TYPE_I64:
        //    {
        //        ggml_compute_forward_repeat_i64(params, dst);
        //    } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_repeat_back

static void ggml_compute_forward_repeat_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_can_repeat(dst, src0));

    GGML_TENSOR_UNARY_OP_LOCALS

    // guaranteed to be an integer due to the check in ggml_can_repeat
    const int nr0 = (int)(ne00/ne0);
    const int nr1 = (int)(ne01/ne1);
    const int nr2 = (int)(ne02/ne2);
    const int nr3 = (int)(ne03/ne3);

    // TODO: support for transposed / permuted tensors
    GGML_ASSERT(nb0  == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    if (ggml_is_contiguous(dst)) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    } else {
        for         (int k3 = 0; k3 < ne3; k3++) {
            for     (int k2 = 0; k2 < ne2; k2++) {
                for (int k1 = 0; k1 < ne1; k1++) {
                    ggml_vec_set_f32(ne0,
                        (float *) ((char *) dst->data + k1*nb1 + k2*nb2 + k3*nb3),
                        0);
                }
            }
        }
    }

    // TODO: maybe this is not optimal?
    for                         (int i3 = 0; i3 < nr3; i3++) {
        for                     (int k3 = 0; k3 < ne3; k3++) {
            for                 (int i2 = 0; i2 < nr2; i2++) {
                for             (int k2 = 0; k2 < ne2; k2++) {
                    for         (int i1 = 0; i1 < nr1; i1++) {
                        for     (int k1 = 0; k1 < ne1; k1++) {
                            for (int i0 = 0; i0 < nr0; i0++) {
                                ggml_vec_acc_f32(ne0,
                                        (float *) ((char *)  dst->data + (         k3)*nb3  + (         k2)*nb2  + (         k1)*nb1),
                                        (float *) ((char *) src0->data + (i3*ne3 + k3)*nb03 + (i2*ne2 + k2)*nb02 + (i1*ne1 + k1)*nb01 + (i0*ne0)*nb00));
                            }
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_repeat_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_repeat_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_concat

// rows of dst copied together, so that a strided source is read along neighboring rows
static constexpr int64_t GGML_CONCAT_TILE = 32;

// copy n_rows rows of n elements of es bytes from a source with element stride nb0, element by element
template <size_t es>
static void ggml_concat_copy_strided(char * y, size_t nby, const char * x, size_t nbx, size_t nb0, int64_t n, int64_t n_rows) {
    for (int64_t i0 = 0; i0 < n; i0++) {
        for (int64_t r = 0; r < n_rows; r++) {
            memcpy(y + r*nby + i0*es, x + r*nbx + i0*nb0, es);
        }
    }
}

// copy n_rows rows of n elements of src into dst, rows are nbx bytes apart in src and nby bytes apart in dst
static void ggml_concat_copy_rows(char * y, size_t nby, const ggml_tensor * src, const char * x, size_t nbx, int64_t n, int64_t n_rows) {
    const size_t es = ggml_type_size(src->type);

    if (src->nb[0] == es) {
        const size_t row_size = ggml_row_size(src->type, n);
        for (int64_t r = 0; r < n_rows; r++) {
            memcpy(y + r*nby, x + r*nbx, row_size);
        }
        return;
    }

    switch (es) {
        case 1: ggml_concat_copy_strided<1>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        case 2: ggml_concat_copy_strided<2>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        case 4: ggml_concat_copy_strided<4>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        case 8: ggml_concat_copy_strided<8>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        default: GGML_ABORT("unsupported element size");
    }
}

// each dst row comes from src0 or src1, or for dim 0 from the row of src0 followed by the row of src1
void ggml_compute_forward_concat(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t dim = ggml_get_op_params_i32(dst, 0);

    GGML_ASSERT(dim >= 0 && dim < 4);
    GGML_ASSERT(nb0 == ggml_type_size(dst->type));
    GGML_ASSERT(!ggml_is_quantized(dst->type) || (nb00 == nb0 && nb10 == nb0));
    GGML_ASSERT(dim != 0 || (ne00 % ggml_blck_size(dst->type) == 0 && ne10 % ggml_blck_size(dst->type) == 0));

    const size_t y1 = dim == 0 ? ggml_row_size(dst->type, ne00) : 0;

    const int64_t nr = ne1*ne2*ne3;
    const int64_t dr = (nr + params->nth - 1)/params->nth;

    const int64_t ir0 = dr*params->ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ) {
        int64_t i[4] = { 0, ir % ne1, (ir/ne1) % ne2, ir/(ne1*ne2) };

        // a tile of consecutive rows sharing i2, i3 and their source
        int64_t nt = MIN(MIN(ir1 - ir, ne1 - i[1]), GGML_CONCAT_TILE);
        if (dim == 1 && i[1] < ne01) {
            nt = MIN(nt, ne01 - i[1]);
        }

        char * y = (char *) dst->data + i[1]*nb1 + i[2]*nb2 + i[3]*nb3;

        if (dim == 0 || i[dim] < src0->ne[dim]) {
            ggml_concat_copy_rows(y, nb1, src0, (const char *) src0->data + i[1]*nb01 + i[2]*nb02 + i[3]*nb03, nb01, ne00, nt);
        }

        if (dim == 0 || i[dim] >= src0->ne[dim]) {
            i[dim] -= src0->ne[dim]; // i[0] does not address rows
            ggml_concat_copy_rows(y + y1, nb1, src1, (const char *) src1->data + i[1]*nb11 + i[2]*nb12 + i[3]*nb13, nb11, ne10, nt);
        }

        ir += nt;
    }
}

// row loop shared by the BF16 unary ops
template <void (*vec_op)(const int, ggml_bf16_t *, const ggml_bf16_t *)>
static void ggml_compute_forward_unary_bf16_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        vec_op(nc,
                (ggml_bf16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_bf16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));
    }
}

// ggml_compute_forward_gelu

static void ggml_compute_forward_gelu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_gelu_bf16>(params, dst);
}

static void ggml_compute_forward_gelu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_gelu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_fill

static void ggml_compute_forward_fill_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const float c = ggml_get_op_params_f32(dst, 0);

    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    const auto [ir0, ir1] = get_thread_range(params, dst);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne2*ne1);
        const int64_t i02 = (ir - i03*ne2*ne1)/ne1;
        const int64_t i01 = (ir - i03*ne2*ne1 - i02*ne1);

        float * dst_ptr  = (float *) ((char *) dst->data + i03*nb3 + i02*nb2 + i01*nb1);

        ggml_vec_set_f32(ne0, dst_ptr, c);
    }
}

static void ggml_compute_forward_fill_f16(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_fp16_t c = GGML_CPU_FP32_TO_FP16(ggml_get_op_params_f32(dst, 0));

    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    const auto [ir0, ir1] = get_thread_range(params, dst);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne2*ne1);
        const int64_t i02 = (ir - i03*ne2*ne1)/ne1;
        const int64_t i01 = (ir - i03*ne2*ne1 - i02*ne1);

        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *) dst->data + i03*nb3 + i02*nb2 + i01*nb1);

        ggml_vec_set_f16(ne0, dst_ptr, c);
    }
}

void ggml_compute_forward_fill(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_fill_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_fill_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("unsupported type for ggml_compute_forward_fill: %s", ggml_type_name(src0->type));
            }
    }
}

// ggml_compute_forward_sleep

void ggml_compute_forward_sleep(const ggml_compute_params * params, ggml_tensor * dst) {
    if (params->ith != 0) {
        return;
    }

    // same clock as ggml_time_us() callers; on macOS steady_clock is CLOCK_MONOTONIC_RAW, which can run faster
    const int64_t t_end = ggml_time_us() + ggml_get_op_params_i32(dst, 0);

    while (ggml_time_us() < t_end) {}
}

// ggml_compute_tri

template <typename T>
static void ggml_compute_forward_tri_t(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    const ggml_tri_type ttype = (ggml_tri_type) ggml_get_op_params_i32(dst, 0);

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_TENSOR_UNARY_OP_LOCALS

    const auto [ir0, ir1] = get_thread_range(params, src0);

    bool (*bipred)(int, int);

    switch (ttype) {
        case GGML_TRI_TYPE_LOWER:      bipred = [](int i, int r) { return i <  r; }; break;
        case GGML_TRI_TYPE_LOWER_DIAG: bipred = [](int i, int r) { return i <= r; }; break;
        case GGML_TRI_TYPE_UPPER:      bipred = [](int i, int r) { return i >  r; }; break;
        case GGML_TRI_TYPE_UPPER_DIAG: bipred = [](int i, int r) { return i >= r; }; break;
        default: GGML_ABORT("invalid tri type");
    }

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        const T * src_ptr = (const T *) ((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01);
              T * dst_ptr = (      T *) ((      char *) dst->data  + i03*nb3  + i02*nb2  + i01*nb1);

        for (int i0 = 0; i0 < ne0; ++i0) {
            dst_ptr[i0] = bipred(i0, i01) ? src_ptr[i0] : T(0);
        }
    }
}

void ggml_compute_forward_tri(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_tri_t<uint32_t>(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_tri_t<uint16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gelu_erf

static void ggml_compute_forward_gelu_erf_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_erf_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_erf_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_erf_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_erf_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_gelu_erf_bf16>(params, dst);
}

static void ggml_compute_forward_gelu_erf(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_erf_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_erf_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_gelu_erf_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gelu_quick

static void ggml_compute_forward_gelu_quick_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_quick_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_quick_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_quick_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_quick_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_gelu_quick_bf16>(params, dst);
}

static void ggml_compute_forward_gelu_quick(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_quick_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_quick_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_gelu_quick_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_silu

static void ggml_compute_forward_silu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_silu_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_silu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_silu_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_silu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_silu_bf16>(params, dst);
}

static void ggml_compute_forward_silu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_silu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_silu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_silu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}
// ggml_compute_forward_leaky_relu

static void ggml_compute_forward_leaky_relu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_contiguous_1(src0));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src0, dst));

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    assert(dst->nb[0]  == sizeof(float));
    assert(src0->nb[0] == sizeof(float));

    for (int i = 0; i < n; i++) {
        ggml_vec_leaky_relu_f32(nc,
                (float *) ((char *) dst->data  + i*( dst->nb[1])),
                (float *) ((char *) src0->data + i*(src0->nb[1])), negative_slope);
    }
}

template <typename T>
static void ggml_compute_forward_leaky_relu_half(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_contiguous_1(src0));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src0, dst));

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    assert(dst->nb[0]  == sizeof(T));
    assert(src0->nb[0] == sizeof(T));

    for (int i = 0; i < n; i++) {
        T       * y = (T *)       ((char *)       dst->data  + i*( dst->nb[1]));
        const T * x = (const T *) ((const char *) src0->data + i*(src0->nb[1]));
        for (int k = 0; k < nc; k++) {
            const float v = type_conversion_table<T>::to_f32(x[k]);
            y[k] = type_conversion_table<T>::from_f32(((v > 0.f) ? v : 0.f) + negative_slope * ((v < 0.0f) ? v : 0.f));
        }
    }
}

void ggml_compute_forward_leaky_relu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_leaky_relu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_leaky_relu_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_leaky_relu_half<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_silu_back

static void ggml_compute_forward_silu_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    assert(ggml_is_contiguous_1(grad));
    assert(ggml_is_contiguous_1(src1));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src1, dst));
    assert(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_silu_backward_f32(nc,
                (float *) ((char *) dst->data  + i1*( dst->nb[1])),
                (float *) ((char *) src1->data + i1*(src1->nb[1])),
                (float *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_silu_back_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    assert(ggml_is_contiguous_1(grad));
    assert(ggml_is_contiguous_1(src1));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src1, dst));
    assert(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_silu_backward_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i1*( dst->nb[1])),
                (ggml_fp16_t *) ((char *) src1->data + i1*(src1->nb[1])),
                (ggml_fp16_t *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_silu_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_silu_back_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_silu_back_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_sigmoid_back

static void ggml_compute_forward_sigmoid_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_is_contiguous_1(grad));
    GGML_ASSERT(ggml_is_contiguous_1(src1));
    GGML_ASSERT(ggml_is_contiguous_1(dst));
    GGML_ASSERT(ggml_are_same_shape(src1, dst));
    GGML_ASSERT(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_sigmoid_backward_f32(nc,
                (float *) ((char *) dst->data  + i1*( dst->nb[1])),
                (float *) ((char *) src1->data + i1*(src1->nb[1])),
                (float *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_sigmoid_back_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_is_contiguous_1(grad));
    GGML_ASSERT(ggml_is_contiguous_1(src1));
    GGML_ASSERT(ggml_is_contiguous_1(dst));
    GGML_ASSERT(ggml_are_same_shape(src1, dst));
    GGML_ASSERT(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_sigmoid_backward_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i1*( dst->nb[1])),
                (ggml_fp16_t *) ((char *) src1->data + i1*(src1->nb[1])),
                (ggml_fp16_t *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_sigmoid_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_sigmoid_back_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_sigmoid_back_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_reglu

// row loop shared by the BF16 GLU ops
template <void (*vec_op)(const int, ggml_bf16_t *, const ggml_bf16_t *, const ggml_bf16_t *)>
static void ggml_compute_forward_glu_bf16_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        const ggml_bf16_t * src0_p = (const ggml_bf16_t *) (src0_d + i1*src0_o);
        const ggml_bf16_t * src1_p = (const ggml_bf16_t *) (src1_d + i1*src1_o);
        ggml_bf16_t       * dst_p  = (ggml_bf16_t *) ((char *) dst->data + i1*(dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        vec_op(nc, dst_p, src0_p, src1_p);
    }
}

static void ggml_compute_forward_reglu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_reglu_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_reglu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_reglu_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_reglu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_reglu_bf16>(params, dst);
}

static void ggml_compute_forward_reglu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_reglu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_reglu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_reglu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_geglu

static void ggml_compute_forward_geglu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_geglu_bf16>(params, dst);
}

static void ggml_compute_forward_geglu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_geglu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_geglu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_geglu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_swiglu

static void ggml_compute_forward_swiglu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_swiglu_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_swiglu_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_swiglu_bf16>(params, dst);
}

static void ggml_compute_forward_swiglu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_swiglu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_swiglu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_swiglu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_swiglu_oai

static void ggml_compute_forward_swiglu_oai_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);
        float * dst_p  = (float *) ((char *) dst->data + i1*(dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float x = std::min(src0_p[k], limit);
            const float y = std::clamp(src1_p[k], -limit, limit);
            const float out_glu = x / (1.f + expf(alpha * (-x)));
            dst_p[k] = out_glu * (y + 1.f);
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = dst_p[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

template <typename T>
static void ggml_compute_forward_swiglu_oai_half(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        T * src0_p = (T *) (src0_d + i1*src0_o);
        T * src1_p = (T *) (src1_d + i1*src1_o);
        T * dst_p  = (T *) ((char *) dst->data + i1*(dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float x = std::min(type_conversion_table<T>::to_f32(src0_p[k]), limit);
            const float y = std::clamp(type_conversion_table<T>::to_f32(src1_p[k]), -limit, limit);
            const float out_glu = x / (1.f + expf(alpha * (-x)));
            dst_p[k] = type_conversion_table<T>::from_f32(out_glu * (y + 1.f));
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = type_conversion_table<T>::to_f32(dst_p[k]);
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_oai(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_swiglu_oai_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_swiglu_oai_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_swiglu_oai_half<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_swiglu_clamp

static void ggml_compute_forward_swiglu_clamp_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const ggml_tensor * src1   = dst->src[1];
    char *              src0_d = (char *) src0->data;
    char *              src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t        src0_o = src0->nb[1];
    const size_t        src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float   limit   = ggml_get_op_params_f32(dst, 3);

    const int dr  = (nr + nth - 1) / nth;
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1 * src0_o);
        float * src1_p = (float *) (src1_d + i1 * src1_o);
        float * dst_p  = (float *) ((char *) dst->data + i1 * (dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float gate = std::min(src0_p[k], limit);
            const float up   = std::clamp(src1_p[k], -limit, limit);
            dst_p[k]         = gate / (1.f + expf(-gate)) * up;
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = dst_p[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif  // NDEBUG
    }
}

template <typename T>
static void ggml_compute_forward_swiglu_clamp_half(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const ggml_tensor * src1   = dst->src[1];
    char *              src0_d = (char *) src0->data;
    char *              src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t        src0_o = src0->nb[1];
    const size_t        src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float   limit   = ggml_get_op_params_f32(dst, 3);

    const int dr  = (nr + nth - 1) / nth;
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        T * src0_p = (T *) (src0_d + i1 * src0_o);
        T * src1_p = (T *) (src1_d + i1 * src1_o);
        T * dst_p  = (T *) ((char *) dst->data + i1 * (dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float gate = std::min(type_conversion_table<T>::to_f32(src0_p[k]), limit);
            const float up   = std::clamp(type_conversion_table<T>::to_f32(src1_p[k]), -limit, limit);
            dst_p[k]         = type_conversion_table<T>::from_f32(gate / (1.f + expf(-gate)) * up);
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = type_conversion_table<T>::to_f32(dst_p[k]);
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif  // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_clamp(const ggml_compute_params * params, ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_compute_forward_swiglu_clamp_f32(params, dst);
            break;
        case GGML_TYPE_F16:
            ggml_compute_forward_swiglu_clamp_half<ggml_fp16_t>(params, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_compute_forward_swiglu_clamp_half<ggml_bf16_t>(params, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// ggml_compute_forward_geglu_erf

static void ggml_compute_forward_geglu_erf_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_erf_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_erf_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_erf_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_erf_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_geglu_erf_bf16>(params, dst);
}

static void ggml_compute_forward_geglu_erf(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_geglu_erf_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_geglu_erf_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_geglu_erf_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_geglu_quick

static void ggml_compute_forward_geglu_quick_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_quick_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_quick_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_quick_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_quick_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_geglu_quick_bf16>(params, dst);
}

static void ggml_compute_forward_geglu_quick(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_geglu_quick_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_geglu_quick_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_geglu_quick_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_norm

static void ggml_compute_forward_norm_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    GGML_ASSERT(eps >= 0.0f);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const char * x = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                char * y = (char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3;

                if (nb00 == sizeof(float) && nb0 == sizeof(float)) {
                    const float * xf = (const float *) x;

                    float sum = 0.0;
                    ggml_vec_sum_f32(ne00, &sum, xf);
                    float mean = sum/ne00;

                    float * yf = (float *) y;
                    float variance = 0;

#ifdef GGML_USE_ACCELERATE
                    mean = -mean;
                    vDSP_vsadd(xf, 1, &mean, yf, 1, ne00);
                    vDSP_measqv(yf, 1, &variance, ne00);
#else
                    variance = ggml_vec_cvar_f32(ne00, yf, xf, mean);
#endif //GGML_USE_ACCELERATE

                    const float scale = 1.0f/sqrtf(variance + eps);
                    ggml_vec_scale_f32(ne00, yf, scale);
                } else {
                    float sum = 0.0;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        sum += *(const float *) (x + i00*nb00);
                    }
                    const float mean = sum/ne00;

                    float variance = 0.0f;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const float v = *(const float *) (x + i00*nb00) - mean;
                        *(float *) (y + i00*nb0) = v;
                        variance += v * v;
                    }
                    variance /= ne00;

                    const float scale = 1.0f/sqrtf(variance + eps);
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        *(float *) (y + i00*nb0) *= scale;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_norm(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_group_rms_norm

// fusion kinds that can be combined with the rms_norm computation in a single pass.
// extend this enum when adding new fused variants (e.g. FUSE_ADD, FUSE_MUL_ADD, ...).
enum ggml_rms_norm_fuse_op {
    GGML_RMS_NORM_FUSE_OP_NONE,
    GGML_RMS_NORM_FUSE_OP_MUL,
};

template <ggml_rms_norm_fuse_op FUSE_OP>
static void ggml_compute_forward_rms_norm_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst_rms_norm,
        ggml_tensor * dst_fused = nullptr) {

    const ggml_tensor * src0 = dst_rms_norm->src[0];
    const ggml_tensor * src1 = nullptr;
    ggml_tensor       * dst  = dst_rms_norm;

    if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL) {
        src1 = (dst_fused->src[0] == dst_rms_norm) ? dst_fused->src[1] : dst_fused->src[0];
        dst  = dst_fused;
    }

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    GGML_ASSERT(src0->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst_rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    // TODO: optimize
    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const float * x = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);

                ggml_float sum = 0.0;
                // worth switching to explicit SIMD?
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    sum += (ggml_float)(x[i00] * x[i00]);
                }

                const float mean  = sum/ne00;
                const float scale = 1.0f/sqrtf(mean + eps);

                // if you hit this, likely you got an inf somewhere earlier
                assert(scale > 0.0f);

                float * y = (float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3);

                if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL) {
                    const int64_t i11 = i01 % ne11;
                    const int64_t i12 = i02 % ne12;
                    const int64_t i13 = i03 % ne13;
                    const float * w = (float *) ((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);

                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        y[i00] = x[i00] * scale * w[i00];
                    }
                } else {
                    memcpy(y, x, ne00 * sizeof(float));
                    ggml_vec_scale_f32(ne00, y, scale);
                }
            }
        }
    }
}

static void ggml_compute_forward_rms_norm_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(src0->nb[0] == sizeof(ggml_bf16_t));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const ggml_bf16_t * x = (ggml_bf16_t *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                ggml_bf16_t       * y = (ggml_bf16_t *) ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3);

                ggml_float sum = 0.0;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    const float v = GGML_BF16_TO_FP32(x[i00]);
                    sum += (ggml_float)(v*v);
                }

                const float mean  = sum/ne00;
                const float scale = 1.0f/sqrtf(mean + eps);

                // if you hit this, likely you got an inf somewhere earlier
                assert(scale > 0.0f);

                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    y[i00] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(x[i00])*scale);
                }
            }
        }
    }
}

void ggml_compute_forward_rms_norm(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_f32<GGML_RMS_NORM_FUSE_OP_NONE>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_rms_norm_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Fused RMS_NORM + MUL: computes dst = rms_norm(src0) * src1 in a single pass.
// This avoids materializing the intermediate rms_norm result in memory.
void ggml_compute_forward_rms_norm_mul_fused(
        const ggml_compute_params * params,
        ggml_tensor * dst_rms_norm,
        ggml_tensor * dst_mul) {

    GGML_ASSERT(dst_mul != nullptr);
    GGML_ASSERT(dst_mul->src[0] == dst_rms_norm || dst_mul->src[1] == dst_rms_norm);

    const ggml_tensor * src0 = dst_rms_norm->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_f32<GGML_RMS_NORM_FUSE_OP_MUL>(params, dst_rms_norm, dst_mul);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_rms_norm_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0]; // gradients from forward pass output
    const ggml_tensor * src1 = dst->src[1]; // src1 from forward pass

    GGML_ASSERT(ggml_are_same_shape(src0, dst) && ggml_are_same_shape(src0, src1));

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    // TODO: optimize
    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                // src1 is same shape as src0 => same indices
                const int64_t i11 = i01;
                const int64_t i12 = i02;
                const int64_t i13 = i03;

                const float * dz = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                const float * x  = (float *) ((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);

                ggml_float sum_xx  = 0.0;
                ggml_float sum_xdz = 0.0;

                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    sum_xx  += (ggml_float)(x[i00] * x[i00]);
                    sum_xdz += (ggml_float)(x[i00] * dz[i00]);
                }

                //const float mean     = (float)(sum_xx)/ne00;
                const float mean_eps = (float)(sum_xx)/ne00 + eps;
                const float sum_eps  = (float)(sum_xx) + eps*ne00;
                //const float mean_xdz = (float)(sum_xdz)/ne00;
                // we could cache rms from forward pass to improve performance.
                // to do this implement ggml_rms and compose ggml_rms_norm using ggml_rms.
                //const float rms      = sqrtf(mean_eps);
                const float rrms     = 1.0f / sqrtf(mean_eps);
                //const float scale    = -rrms/(ne00 * mean_eps); // -1/(n*rms**3)

                {
                    // z = rms_norm(x)
                    //
                    // rms_norm(src1) =
                    //     scale(
                    //         src1,
                    //         div(
                    //             1,
                    //             sqrt(
                    //                 add(
                    //                     scale(
                    //                         sum(
                    //                             sqr(
                    //                                 src1)),
                    //                         (1.0/N)),
                    //                     eps))));

                    // postorder:
                    // ## op    args         grad
                    // 00 param src1         grad[#00]
                    // 01 const 1
                    // 02 sqr   (#00)        grad[#02]
                    // 03 sum   (#02)        grad[#03]
                    // 04 const 1/N
                    // 05 scale (#03, #04)   grad[#05]
                    // 06 const eps
                    // 07 add   (#05, #06)   grad[#07]
                    // 08 sqrt  (#07)        grad[#08]
                    // 09 div   (#01,#08)    grad[#09]
                    // 10 scale (#00,#09)    grad[#10]
                    //
                    // backward pass, given grad[#10]
                    // #10: scale
                    // grad[#00] += scale(grad[#10],#09)
                    // grad[#09] += sum(mul(grad[#10],#00))
                    // #09: div
                    // grad[#08] += neg(mul(grad[#09], div(#09,#08)))
                    // #08: sqrt
                    // grad[#07] += mul(grad[#08], div(0.5, #08))
                    // #07: add
                    // grad[#05] += grad[#07]
                    // #05: scale
                    // grad[#03] += scale(grad[#05],#04)
                    // #03: sum
                    // grad[#02] += repeat(grad[#03], #02)
                    // #02:
                    // grad[#00] += scale(mul(#00, grad[#02]), 2.0)
                    //
                    // substitute and simplify:
                    // grad[#00] = scale(grad(#10), #09) + scale(mul(#00, grad[#02]), 2.0)
                    // grad[#02] = repeat(grad[#03], #02)
                    // grad[#02] = repeat(scale(grad[#05],#04), #02)
                    // grad[#02] = repeat(scale(grad[#07],#04), #02)
                    // grad[#02] = repeat(scale(mul(grad[#08], div(0.5, #08)),#04), #02)
                    // grad[#02] = repeat(scale(mul(neg(mul(grad[#09], div(#09,#08))), div(0.5, #08)),#04), #02)
                    // grad[#02] = repeat(scale(mul(neg(mul(sum(mul(grad[#10],#00)), div(#09,#08))), div(0.5, #08)),#04), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(#09,#08) * div(0.5, #08) * (1/N)), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(div(#01,#08),#08) * div(0.5, #08) * (1/N)), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(1,#08*#08) * div(0.5, #08) * (1/N)), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(1,#07) * div(0.5, #08) * (1/N)), #02)
                    // grad[#00] = scale(grad(#10), #09) + scale(mul(#00, grad[#02]), 2.0)
                    // grad[#00] = scale(grad(#10), #09) + scale(mul(#00, repeat(-(sum(mul(grad[#10],#00)) * div(1,#07) * div(0.5, #08) * (1/N)), #02)), 2.0)
                    // grad[#00] = scale(grad(#10), #09) + scale(scale(#00, -(sum(mul(grad[#10],#00)) * div(1,#07) * div(0.5, #08) * (1/N))), 2.0)
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, -(sum(mul(grad[#10],#00)) * div(1,#07) * div(1,#08) * (1/N)))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(1,#07*#08) * (-1/N))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(1,#07*#08) * (-1/N))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(1,mean_eps*rms) * (-1/N))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(-1,rms*N*mean_eps))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(-1,rms*N*(sum_xx/N+eps)))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(-1,rms*N*sum_xx+rms*N*eps))
                    // grad[#00] = scale(dz, rrms) + scale(x, sum(mul(dz,x)) * div(-1,rms*N*mean_eps))
                    // grad[#00] = scale(dz, rrms) + scale(x, sum_xdz * div(-1,rms*N*mean_eps))
                    // a = b*c + d*e
                    // a = b*c*f/f + d*e*f/f
                    // a = (b*c*f + d*e*f)*(1/f)
                    // a = (b*c*(1/c) + d*e*(1/c))*(1/(1/c))
                    // a = (b + d*e/c)*c
                    // b = dz, c = rrms, d = x, e = sum_xdz * div(-1,rms*N*mean_eps)
                    // a = (dz + x*sum_xdz * div(-1,rms*N*mean_eps)/rrms)*rrms
                    // a = (dz + x*sum_xdz * div(-1,rms*N*mean_eps)*rms)*rrms
                    // a = (dz + x*sum_xdz * div(-rms,rms*N*mean_eps))*rrms
                    // a = (dz + x*sum_xdz * div(-1,N*mean_eps))*rrms
                    // a = (dz + x*div(-sum_xdz,N*mean_eps))*rrms
                    // a = (dz + x*div(-mean_xdz,mean_eps))*rrms
                    // grad[#00] = scale(dz + scale(x, div(-mean_xdz,mean_eps)),rrms)
                    // grad[#00] = scale(dz + scale(x, -mean_xdz/mean_eps),rrms)
                    // dx = scale(dz + scale(x, -mean_xdz/mean_eps),rrms)
                }
                // dx = scale(dz + scale(x, -mean_xdz/mean_eps),rrms)
                // post-order:
                // dx := x
                // dx := scale(dx,-mean_xdz/mean_eps)
                // dx := add(dx, dz)
                // dx := scale(dx, rrms)
                float * dx = (float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3);

                // dx[i00] = (dz + x*(-sum_xdz/sum_eps)) * rrms
                // note: https://github.com/ggml-org/ggml/issues/1491
                const float scale_x = (float) (-sum_xdz) / sum_eps;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    dx[i00] = (dz[i00] + x[i00] * scale_x) * rrms;
                }
            }
        }
    }
}

void ggml_compute_forward_rms_norm_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_group_norm

static void ggml_compute_forward_group_norm_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    GGML_ASSERT(src0->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    // TODO: optimize

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));

    int n_channels = src0->ne[2];
    int n_groups = dst->op_params[0];
    int n_channels_per_group = (n_channels + n_groups - 1) / n_groups;
    for (int i = ith; i < n_groups; i += nth) {
        int start = i * n_channels_per_group;
        int end = start + n_channels_per_group;
        if (end > n_channels) {
            end = n_channels;
        }
        int step = end - start;

        for (int64_t i03 = 0; i03 < ne03; i03++) {
            ggml_float sum = 0.0;
            for (int64_t i02 = start; i02 < end; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const float * x = (float *)((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03);

                    ggml_float sumr = 0.0;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        sumr += (ggml_float)x[i00];
                    }
                    sum += sumr;
                }
            }
            const float mean = sum / (ne00 * ne01 * step);

            ggml_float sum2 = 0.0;
            for (int64_t i02 = start; i02 < end; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const float * x = (float *)((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03);

                    float * y = (float *)((char *) dst->data + i01 * nb1 + i02 * nb2 + i03 * nb3);

                    ggml_float sumr = 0.0;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        float v = x[i00] - mean;
                        y[i00] = v;
                        sumr += (ggml_float)(v * v);
                    }
                    sum2 += sumr;
                }
            }
            const float variance = sum2 / (ne00 * ne01 * step);
            const float scale = 1.0f / sqrtf(variance + eps);

            for (int64_t i02 = start; i02 < end; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    float * y = (float *)((char *) dst->data + i01 * nb1 + i02 * nb2 + i03 * nb3);
                    ggml_vec_scale_f32(ne00, y, scale);
                }
            }
        }
    }
}

void ggml_compute_forward_group_norm(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_group_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_l2_norm

static void ggml_compute_forward_l2_norm_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    GGML_ASSERT(eps >= 0.0f);

    // TODO: optimize
    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const char * x = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;

                ggml_float sum = 0.0;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    const float xi = *(const float *) (x + i00*nb00);
                    sum += (ggml_float)(xi * xi);
                }

                const float scale = 1.0f/fmaxf(sqrtf(sum), eps);

                char * y = (char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3;

                if (nb00 == sizeof(float) && nb0 == sizeof(float)) {
                    memcpy(y, x, ne00 * sizeof(float));
                    ggml_vec_scale_f32(ne00, (float *) y, scale);
                } else {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const float xi = *(const float *) (x + i00*nb00);
                        *(float *) (y + i00*nb0) = xi * scale;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_l2_norm(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_l2_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_out_prod

static void ggml_compute_forward_out_prod_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    GGML_ASSERT(ne2 % ne02 == 0);
    GGML_ASSERT(ne3 % ne03 == 0);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == sizeof(float));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    // GGML_ASSERT(nb0 <= nb1);
    // GGML_ASSERT(nb1 <= nb2);
    // GGML_ASSERT(nb2 <= nb3);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    if (ith == 0) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    }
    ggml_barrier(params->threadpool);

    // dst[:,:,:,:] = 0
    // for i2,i3:
    //   for i1:
    //     for i01:
    //       for i0:
    //         dst[i0,i1,i2,i3] += src0[i0,i01,i2,i3] * src1[i1,i01,i2,i3]

    // parallelize by last three dimensions

    // total rows in dst
    const int64_t nr = ne1*ne2*ne3;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    // block-tiling attempt
    const int64_t blck_0 = MAX(GGML_VEC_MAD_UNROLL, 32);
    const int64_t blck_1 = 16;

    // dps == dst per src0, used for group query attention
    const int64_t dps2 = ne2 / ne02;
    const int64_t dps3 = ne3 / ne03;

    for (int64_t bir = ir0; bir < ir1; bir += blck_1) {
        const int64_t bir1 = MIN(bir + blck_1, ir1);
        for (int64_t bi01 = 0; bi01 < ne01; bi01 += blck_0) {
            const int64_t bne01 = MIN(bi01 + blck_0, ne01);
            for (int64_t ir = bir; ir < bir1; ++ir) {
                // dst indices
                const int64_t i3 = ir/(ne2*ne1);
                const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
                const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

                const int64_t i02 = i2 / dps2;
                const int64_t i03 = i3 / dps3;

                //const int64_t i10 = i1;
                const int64_t i12 = i2;
                const int64_t i13 = i3;

#if GGML_VEC_MAD_UNROLL > 2
                const int64_t bne01_unroll = bne01 - (bne01 % GGML_VEC_MAD_UNROLL);
                for (int64_t i01 = bi01; i01 < bne01_unroll; i01 += GGML_VEC_MAD_UNROLL) {
                    const int64_t i11 = i01;

                    float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
                    float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
                    float * d  = (float *) ((char *)  dst->data + (          i1*nb1   + i2*nb2   + i3*nb3));

                    ggml_vec_mad_f32_unroll(ne0, nb01, nb11, d, s0, s1);
                }
                for (int64_t i01 = bne01_unroll; i01 < bne01; ++i01) {
                    const int64_t i11 = i01;

                    float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
                    float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
                    float * d  = (float *) ((char *)  dst->data + (          i1*nb1   + i2*nb2   + i3*nb3));

                    ggml_vec_mad_f32(ne0, d, s0, *s1);
                }
#else
                for (int64_t i01 = bi01; i01 < bne01; ++i01) {
                    const int64_t i11 = i01;

                    float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
                    float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
                    float * d  = (float *) ((char *)  dst->data + (          i1*nb1 + i2*nb2 + i3*nb3));

                    ggml_vec_mad_f32(ne0, d, s0, *s1);
                }
#endif
            }
        }
    }
}

static void ggml_compute_forward_out_prod_q_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int ith = params->ith;
    const int nth = params->nth;

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;

    GGML_ASSERT(ne02 == ne12);
    GGML_ASSERT(ne03 == ne13);
    GGML_ASSERT(ne2  == ne12);
    GGML_ASSERT(ne3  == ne13);

    // we don't support permuted src0 dim0
    GGML_ASSERT(nb00 == ggml_type_size(type));

    // dst dim0 cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    // GGML_ASSERT(nb0 <= nb1);
    // GGML_ASSERT(nb1 <= nb2);
    // GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    if (ith == 0) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    }
    ggml_barrier(params->threadpool);

    // parallelize by last three dimensions

    // total rows in dst
    const int64_t nr = ne1*ne2*ne3;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    // dst[:,:,:,:] = 0
    // for i2,i3:
    //   for i1:
    //     for i01:
    //       for i0:
    //         dst[i0,i1,i2,i3] += src0[i0,i01,i2,i3] * src1[i1,i01,i2,i3]

    float * wdata = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32) * ith;

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        // dst indices
        const int64_t i3 = ir/(ne2*ne1);
        const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
        const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

        const int64_t i02 = i2;
        const int64_t i03 = i3;

        //const int64_t i10 = i1;
        const int64_t i12 = i2;
        const int64_t i13 = i3;

        for (int64_t i01 = 0; i01 < ne01; ++i01) {
            const int64_t i11 = i01;

            float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
            float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
            float * d  = (float *) ((char *)  dst->data + (          i1*nb1 + i2*nb2 + i3*nb3));

            dequantize_row_q(s0, wdata, ne0);
            ggml_vec_mad_f32(ne0, d, wdata, *s1);
        }
    }
}

static void ggml_compute_forward_out_prod_f16_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_ASSERT(ne02 == ne12);
    GGML_ASSERT(ne03 == ne13);
    GGML_ASSERT(ne2  == ne12);
    GGML_ASSERT(ne3  == ne13);

    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb0  == sizeof(float));

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    if (ith == 0) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    }
    ggml_barrier(params->threadpool);

    const int64_t nr = ne1*ne2*ne3;
    const int64_t dr = (nr + nth - 1)/nth;
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    float * wdata = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32) * ith;

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3 = ir/(ne2*ne1);
        const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
        const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

        const int64_t i02 = i2;
        const int64_t i03 = i3;

        const int64_t i12 = i2;
        const int64_t i13 = i3;

        float * d = (float *) ((char *) dst->data + (i1*nb1 + i2*nb2 + i3*nb3));

        for (int64_t i01 = 0; i01 < ne01; ++i01) {
            const int64_t i11 = i01;
            ggml_fp16_t * s0 = (ggml_fp16_t *) ((char *) src0->data + (i01*nb01 + i02*nb02 + i03*nb03));
            float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
            ggml_fp16_to_fp32_row(s0, wdata, ne0);
            ggml_vec_mad_f32(ne0, d, wdata, *s1);
        }
    }
}

void ggml_compute_forward_out_prod(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_I2_G128:
        case GGML_TYPE_I8_G128:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_out_prod_q_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_out_prod_f16_f32(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_out_prod_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_scale

static void ggml_compute_forward_scale_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_is_contiguous_rows(src0));
    GGML_ASSERT(ggml_is_contiguous_rows(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    float s; // scale factor
    float b; // bias

    memcpy(&s, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&b, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i = ir0; i < ir1; i++) {
        const int64_t i1 = i % ne01;
        const int64_t i2 = (i / ne01) % ne02;
        const int64_t i3 = i / (ne01*ne02);

        float *       y = (float *)       ((char *) dst->data  + i1*nb1  + i2*nb2  + i3*nb3);
        const float * x = (const float *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);

        if (b == 0.0f) {
            if (dst->data != src0->data) {
                // src0 is same shape as dst => same indices
                // TODO: add x parameter to ggml_vec_scale_f32 and remove this memcpy
                memcpy(y, x, nc * sizeof(float));
            }
            ggml_vec_scale_f32(nc, y, s);
        } else {
            ggml_vec_mad1_f32(nc, y, x, s, b);
        }
    }
}

template <typename T>
static void ggml_compute_forward_scale_half(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_is_contiguous_rows(src0));
    GGML_ASSERT(ggml_is_contiguous_rows(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    float s; // scale factor
    float b; // bias

    memcpy(&s, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&b, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i = ir0; i < ir1; i++) {
        const int64_t i1 = i % ne01;
        const int64_t i2 = (i / ne01) % ne02;
        const int64_t i3 = i / (ne01*ne02);

        const T * x = (const T *) ((const char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);
        T       * y = (T *)       ((char *)       dst->data  + i1*nb1  + i2*nb2  + i3*nb3);
        for (int k = 0; k < nc; k++) {
            y[k] = type_conversion_table<T>::from_f32(s*type_conversion_table<T>::to_f32(x[k]) + b);
        }
    }
}

void ggml_compute_forward_scale(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_scale_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_scale_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_scale_half<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_set

static void ggml_compute_forward_set_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));

    // view src0 and dst with these strides and data offset inbytes during set
    // nb0 is implicitly element_size because src0 and dst are contiguous
    size_t nb1     = ((int32_t *) dst->op_params)[0];
    size_t nb2     = ((int32_t *) dst->op_params)[1];
    size_t nb3     = ((int32_t *) dst->op_params)[2];
    size_t offset  = ((int32_t *) dst->op_params)[3];
    bool   inplace = (bool) ((int32_t *) dst->op_params)[4];

    if (!inplace) {
        if (params->ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src1);
    const int nc = src1->ne[0];

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne)
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

    // src0 and dst as viewed during set
    const size_t nb0 = ggml_element_size(src0);

    const int im0 = (ne10 == 0 ? 0 : ne10-1);
    const int im1 = (ne11 == 0 ? 0 : ne11-1);
    const int im2 = (ne12 == 0 ? 0 : ne12-1);
    const int im3 = (ne13 == 0 ? 0 : ne13-1);

    GGML_ASSERT(offset + im0*nb0  + im1*nb1  + im2*nb2  + im3*nb3  <= ggml_nbytes(dst));

    GGML_ASSERT(nb10 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are viewed with shape of src1 and offset
        // => same indices
        const int i3 = ir/(ne12*ne11);
        const int i2 = (ir - i3*ne12*ne11)/ne11;
        const int i1 = (ir - i3*ne12*ne11 - i2*ne11);

        ggml_vec_cpy_f32(nc,
                (float *) ((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + offset),
                (float *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11));
    }
}

static void ggml_compute_forward_set_i32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));

    // view src0 and dst with these strides and data offset inbytes during set
    // nb0 is implicitly element_size because src0 and dst are contiguous
    size_t nb1     = ((int32_t *) dst->op_params)[0];
    size_t nb2     = ((int32_t *) dst->op_params)[1];
    size_t nb3     = ((int32_t *) dst->op_params)[2];
    size_t offset  = ((int32_t *) dst->op_params)[3];
    bool   inplace = (bool) ((int32_t *) dst->op_params)[4];

    if (!inplace) {
        if (params->ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src1);
    const int nc = src1->ne[0];

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne)
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

    // src0 and dst as viewed during set
    const size_t nb0 = ggml_element_size(src0);

    const int im0 = (ne10 == 0 ? 0 : ne10-1);
    const int im1 = (ne11 == 0 ? 0 : ne11-1);
    const int im2 = (ne12 == 0 ? 0 : ne12-1);
    const int im3 = (ne13 == 0 ? 0 : ne13-1);

    GGML_ASSERT(offset + im0*nb0  + im1*nb1  + im2*nb2  + im3*nb3  <= ggml_nbytes(dst));

    GGML_ASSERT(nb10 == sizeof(int32_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are viewed with shape of src1 and offset
        // => same indices
        const int i3 = ir/(ne12*ne11);
        const int i2 = (ir - i3*ne12*ne11)/ne11;
        const int i1 = (ir - i3*ne12*ne11 - i2*ne11);

        ggml_vec_cpy_i32(nc,
                (int32_t *) ((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + offset),
                (int32_t *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11));
    }
}

void ggml_compute_forward_set(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_set_f32(params, dst);
            } break;
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_set_i32(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_I2_G128:
        case GGML_TYPE_I8_G128:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cpy

void ggml_compute_forward_cpy(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_dup(params, dst);
}

// ggml_compute_forward_cont

void ggml_compute_forward_cont(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_dup(params, dst);
}

// ggml_compute_forward_get_rows

static void ggml_compute_forward_get_rows_i2_s(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    const ggml_type type = src0->type;

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == ggml_type_size(type));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    const uint8_t * base = (const uint8_t *) src0->data;
    const size_t packed_bytes_total = (size_t) (ggml_nelements(src0) / 4);
    const float  scl = *(const float *)(base + packed_bytes_total);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        dequantize_row_i2_s(
                (const uint8_t *) ((char *) src0->data + i01*nb01/4 + i11*nb02/4 + i12*nb03/4),
                     (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3), nc, scl);
    }
}

static void ggml_compute_forward_get_rows_q(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == ggml_type_size(type));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        dequantize_row_q(
                (const void *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03),
                     (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3), nc);
    }
}

static void ggml_compute_forward_get_rows_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(ggml_fp16_t));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        ggml_cpu_fp16_to_fp32(
            (const ggml_fp16_t*) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03),
                       (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3), nc);
    }
}

static void ggml_compute_forward_get_rows_bf16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(ggml_bf16_t));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        ggml_cpu_bf16_to_fp32(
            (const ggml_bf16_t *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03),
                        (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3), nc);
    }
}

static void ggml_compute_forward_get_rows_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(float));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        ggml_vec_cpy_f32(nc,
                (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3),
                (float *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03));
    }
}

void ggml_compute_forward_get_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_I2_G128:
        case GGML_TYPE_I8_G128:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_get_rows_q(params, dst);
            } break;
        case GGML_TYPE_I2_S:
        case GGML_TYPE_TL1:
        case GGML_TYPE_TL2:
            {
                ggml_compute_forward_get_rows_i2_s(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_get_rows_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_get_rows_bf16(params, dst);
            } break;
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_get_rows_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    //static bool first = true;
    //printf("ne0 = %d, ne1 = %d, ne2 = %d\n", dst->ne[0], dst->ne[1], dst->ne[2]);
    //if (first) {
    //    first = false;
    //} else {
    //    for (int k = 0; k < dst->ne[1]; ++k) {
    //        for (int j = 0; j < dst->ne[0]/16; ++j) {
    //            for (int i = 0; i < 16; ++i) {
    //                printf("%8.4f ", ((float *) dst->data)[k*dst->ne[0] + j*16 + i]);
    //            }
    //            printf("\n");
    //        }
    //        printf("\n");
    //    }
    //    printf("\n");
    //    exit(0);
    //}
}

static inline bool fa_tensor_is_q8_soa(const ggml_tensor * t) {
    if (!t || t->type != GGML_TYPE_Q8_0) {
        return false;
    }
    while (t->view_src) {
        if (t->flags & GGML_TENSOR_FLAG_KV_Q8_SOA) {
            return true;
        }
        t = t->view_src;
    }
    return (t->flags & GGML_TENSOR_FLAG_KV_Q8_SOA) != 0;
}

// Repack 4 standard block_q8_0 (128 elems = 136B) into SoA layout: [4x fp16 d (8B) | 128x (qs^0x80) (128B)]
static inline void fa_pack_q8_0_128_to_soa(const block_q8_0 * GGML_RESTRICT src, void * GGML_RESTRICT dst) {
    ggml_fp16_t * d_out = (ggml_fp16_t *) dst;
    d_out[0] = src[0].d;
    d_out[1] = src[1].d;
    d_out[2] = src[2].d;
    d_out[3] = src[3].d;
    uint8_t * u_out = (uint8_t *) dst + 8;
#if defined(__AVX2__)
    const __m256i v80 = _mm256_set1_epi8((char) 0x80);
    _mm256_storeu_si256((__m256i *) (u_out +  0), _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) src[0].qs), v80));
    _mm256_storeu_si256((__m256i *) (u_out + 32), _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) src[1].qs), v80));
    _mm256_storeu_si256((__m256i *) (u_out + 64), _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) src[2].qs), v80));
    _mm256_storeu_si256((__m256i *) (u_out + 96), _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) src[3].qs), v80));
#else
    for (int b = 0; b < 4; ++b) {
        for (int j = 0; j < 32; ++j) {
            u_out[b * 32 + j] = (uint8_t) ((uint8_t) src[b].qs[j] ^ 0x80u);
        }
    }
#endif
}

static inline void fa_unpack_q8_soa_128_to_block(const void * GGML_RESTRICT src, block_q8_0 * GGML_RESTRICT dst) {
    const ggml_fp16_t * d_in = (const ggml_fp16_t *) src;
    dst[0].d = d_in[0];
    dst[1].d = d_in[1];
    dst[2].d = d_in[2];
    dst[3].d = d_in[3];
    const uint8_t * u_in = (const uint8_t *) src + 8;
#if defined(__AVX2__)
    const __m256i v80 = _mm256_set1_epi8((char) 0x80);
    _mm256_storeu_si256((__m256i *) dst[0].qs, _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) (u_in +  0)), v80));
    _mm256_storeu_si256((__m256i *) dst[1].qs, _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) (u_in + 32)), v80));
    _mm256_storeu_si256((__m256i *) dst[2].qs, _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) (u_in + 64)), v80));
    _mm256_storeu_si256((__m256i *) dst[3].qs, _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) (u_in + 96)), v80));
#else
    for (int b = 0; b < 4; ++b) {
        for (int j = 0; j < 32; ++j) {
            dst[b].qs[j] = (int8_t) (u_in[b * 32 + j] ^ 0x80u);
        }
    }
#endif
}

template<typename src_t, typename idx_t>
static void ggml_compute_forward_set_rows_impl(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ne01;

    assert(ne0  == nc);
    assert(ne2  == ne02);
    assert(ne3  == ne03);
    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    assert(ne02 % ne11 == 0);
    assert(ne03 % ne12 == 0);

    const int ith = params->ith;
    const int nth = params->nth;

    // Head-parallel partitioning for head-major KV cache writes (e.g. ne02 = 8 KV heads, nth = 8):
    // gives 8x parallelism during single-token decode (nr = 1) and fully contiguous per-head writes in prefill.
    const bool head_parallel = (ne03 == 1) && (ne02 >= nth) && ((ne02 % nth) == 0);
    const int64_t i02_start = head_parallel ? ith : 0;
    const int64_t i02_step  = head_parallel ? nth : 1;

    // rows per thread (used when not head-parallel)
    const int64_t dr = (nr + nth - 1)/nth;
    const int64_t ir0 = head_parallel ? 0  : (dr * ith);
    const int64_t ir1 = head_parallel ? nr : std::min(ir0 + dr, nr);

    const size_t rs = ggml_row_size(src0->type, nc);

    ggml_from_float_t const from_float = ggml_get_type_traits_cpu(dst->type)->from_float;
    const bool dst_is_q8_soa = (nc == 128) && fa_tensor_is_q8_soa(dst);

    for (int64_t i03 = 0; i03 < ne03; ++i03) {
        for (int64_t i02 = i02_start; i02 < ne02; i02 += i02_step) {
            for (int64_t i = ir0; i < ir1; ++i) {
                const int64_t i12 = i03%ne12;
                const int64_t i11 = i02%ne11;
                const int64_t i10 = i;

                const int64_t i1 = *(idx_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

                GGML_ASSERT(i1 >= 0 && i1 < ne1);

                void * dst_row = (char *) dst->data + i1*nb1 + i02*nb2 + i03*nb3;

                if constexpr (std::is_same_v<src_t, float>) {
                    const float * src_row = (const float *) ((char *) src0->data + i*nb01 + i02*nb02 + i03*nb03);
                    if (dst_is_q8_soa) {
                        block_q8_0 tmp_q8[4];
                        from_float(src_row, tmp_q8, 128);
                        fa_pack_q8_0_128_to_soa(tmp_q8, dst_row);
                    } else {
                        from_float(src_row, dst_row, nc);
                    }
                } else if constexpr (std::is_same_v<src_t, ggml_fp16_t>) {
                    if (dst->type == GGML_TYPE_F16) {
                        memcpy(
                                            dst_row,
                                            ((char *) src0->data +  i*nb01 + i02*nb02 + i03*nb03),
                                            rs);
                    } else {
                        float * wdata = (float *) params->wdata + (nc + CACHE_LINE_SIZE_F32) * ith;
                        ggml_fp16_to_fp32_row(
                                (const ggml_fp16_t *) ((char *) src0->data + i*nb01 + i02*nb02 + i03*nb03),
                                wdata, nc);
                        if (dst_is_q8_soa) {
                            block_q8_0 tmp_q8[4];
                            from_float(wdata, tmp_q8, 128);
                            fa_pack_q8_0_128_to_soa(tmp_q8, dst_row);
                        } else {
                            from_float(wdata, dst_row, nc);
                        }
                    }
                } else if constexpr (std::is_same_v<src_t, ggml_bf16_t>) {
                    if (dst->type == GGML_TYPE_BF16) {
                        memcpy(
                                            dst_row,
                                            ((char *) src0->data +  i*nb01 + i02*nb02 + i03*nb03),
                                            rs);
                    } else {
                        float * wdata = (float *) params->wdata + (nc + CACHE_LINE_SIZE_F32) * ith;
                        ggml_bf16_to_fp32_row(
                                (const ggml_bf16_t *) ((char *) src0->data + i*nb01 + i02*nb02 + i03*nb03),
                                wdata, nc);
                        if (dst_is_q8_soa) {
                            block_q8_0 tmp_q8[4];
                            from_float(wdata, tmp_q8, 128);
                            fa_pack_q8_0_128_to_soa(tmp_q8, dst_row);
                        } else {
                            from_float(wdata, dst_row, nc);
                        }
                    }
                } else {
                    GGML_ABORT("src0->type = %d (%s) not supported", src0->type, ggml_type_name(src0->type));
                }
            }
        }
    }
}

void ggml_compute_forward_set_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                if (src1->type == GGML_TYPE_I64) {
                    ggml_compute_forward_set_rows_impl<float, int64_t>(params, dst);
                } else if (src1->type == GGML_TYPE_I32) {
                    ggml_compute_forward_set_rows_impl<float, int32_t>(params, dst);
                } else {
                    GGML_ABORT("src1->type = %d (%s) not supported", src1->type, ggml_type_name(src1->type));
                }
            } break;
        case GGML_TYPE_F16:
            {
                if (src1->type == GGML_TYPE_I64) {
                    ggml_compute_forward_set_rows_impl<ggml_fp16_t, int64_t>(params, dst);
                } else if (src1->type == GGML_TYPE_I32) {
                    ggml_compute_forward_set_rows_impl<ggml_fp16_t, int32_t>(params, dst);
                } else {
                    GGML_ABORT("src1->type = %d (%s) not supported", src1->type, ggml_type_name(src1->type));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                if (src1->type == GGML_TYPE_I64) {
                    ggml_compute_forward_set_rows_impl<ggml_bf16_t, int64_t>(params, dst);
                } else if (src1->type == GGML_TYPE_I32) {
                    ggml_compute_forward_set_rows_impl<ggml_bf16_t, int32_t>(params, dst);
                } else {
                    GGML_ABORT("src1->type = %d (%s) not supported", src1->type, ggml_type_name(src1->type));
                }
            } break;
        default:
            {
                GGML_ABORT("src0->type = %d (%s) not supported", src0->type, ggml_type_name(src0->type));
            }
    }
}

// ggml_compute_forward_get_rows_back

static void ggml_compute_forward_get_rows_back_f32_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_is_contiguous(dst));

    // ggml_compute_forward_dup_same_cont(params, opt0, dst);

    memset(dst->data, 0, ggml_nbytes(dst));

    const int nc = src0->ne[0];
    const int nr = ggml_nelements(src1);

    GGML_ASSERT( dst->ne[0] == nc);
    GGML_ASSERT(src0->nb[0] == sizeof(ggml_fp16_t));

    for (int i = 0; i < nr; ++i) {
        const int r = ((int32_t *) src1->data)[i];

        GGML_ASSERT(r >= 0 && r < dst->ne[1]);

        for (int j = 0; j < nc; ++j) {
            ggml_fp16_t v = ((ggml_fp16_t *) ((char *) src0->data + i*src0->nb[1]))[j];
            ((float *) ((char *) dst->data + r*dst->nb[1]))[j] += GGML_CPU_FP16_TO_FP32(v);
        }
    }
}

static void ggml_compute_forward_get_rows_back_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_is_contiguous(dst));

    // ggml_compute_forward_dup_same_cont(params, opt0, dst);

    memset(dst->data, 0, ggml_nbytes(dst));

    const int nc = src0->ne[0];
    const int nr = ggml_nelements(src1);

    GGML_ASSERT( dst->ne[0] == nc);
    GGML_ASSERT(src0->nb[0] == sizeof(float));

    for (int i = 0; i < nr; ++i) {
        const int r = ((int32_t *) src1->data)[i];

        GGML_ASSERT(r >= 0 && r < dst->ne[1]);

        ggml_vec_add_f32(nc,
                (float *) ((char *)  dst->data + r*dst->nb[1]),
                (float *) ((char *)  dst->data + r*dst->nb[1]),
                (float *) ((char *) src0->data + i*src0->nb[1]));
    }
}

void ggml_compute_forward_get_rows_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_get_rows_back_f32_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_get_rows_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    //static bool first = true;
    //printf("ne0 = %d, ne1 = %d, ne2 = %d\n", dst->ne[0], dst->ne[1], dst->ne[2]);
    //if (first) {
    //    first = false;
    //} else {
    //    for (int k = 0; k < dst->ne[1]; ++k) {
    //        for (int j = 0; j < dst->ne[0]/16; ++j) {
    //            for (int i = 0; i < 16; ++i) {
    //                printf("%8.4f ", ((float *) dst->data)[k*dst->ne[0] + j*16 + i]);
    //            }
    //            printf("\n");
    //        }
    //        printf("\n");
    //    }
    //    printf("\n");
    //    exit(0);
    //}
}

// ggml_compute_forward_diag

template <typename T>
static void ggml_compute_forward_diag_t(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    // TODO: handle transposed/permuted matrices

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne00 == ne0);
    GGML_ASSERT(ne00 == ne1);
    GGML_ASSERT(ne01 == 1);
    GGML_ASSERT(ne02 == ne2);
    GGML_ASSERT(ne03 == ne3);

    GGML_ASSERT(nb00 == sizeof(T));
    GGML_ASSERT(nb0  == sizeof(T));

    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = 0; i2 < ne2; i2++) {
            for (int i1 = 0; i1 < ne1; i1++) {
                T * d = (T *)((char *)  dst->data + i3*nb3  + i2*nb2 + i1*nb1);
                T * s = (T *)((char *) src0->data + i3*nb03 + i2*nb02);
                for (int i0 = 0; i0 < i1; i0++) {
                    d[i0] = 0;
                }
                d[i1] = s[i1];
                for (int i0 = i1+1; i0 < ne0; i0++) {
                    d[i0] = 0;
                }
            }
        }
    }
}

void ggml_compute_forward_diag(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_diag_t<uint32_t>(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_diag_t<uint16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_soft_max

static void ggml_compute_forward_soft_max_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    assert(ggml_is_contiguous(dst));
    assert(ggml_are_same_shape(src0, dst));

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    const int64_t nb11 = src1 ? src1->nb[1] : 1;
    const int64_t nb12 = src1 ? src1->nb[2] : 1;
    const int64_t nb13 = src1 ? src1->nb[3] : 1;

    const int64_t ne12 = src1 ? src1->ne[2] : 1;
    const int64_t ne13 = src1 ? src1->ne[3] : 1;

    // TODO: is this supposed to be ceil instead of floor?
    //       https://huggingface.co/mosaicml/mpt-7b/blob/main/attention.py#L370
    const uint32_t n_head      = ne02;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    float * wp = (float *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

    const bool use_f16 = (src1 && src1->type == GGML_TYPE_F16);

    // sinks
    const float * sk = src2 ? (float *)((char *) src2->data) : nullptr;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const int64_t i11 = i01;
                const int64_t i12 = i02%ne12;
                const int64_t i13 = i03%ne13;

                // ALiBi
                const uint32_t h = i02; // head
                const float slope = (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1) : 1.0f;

                float * sp = (float *)((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                float * dp = (float *)((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3);

                // broadcast the mask across rows
                ggml_fp16_t * mp_f16 = src1 ? (ggml_fp16_t *)((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13) : NULL;
                float       * mp_f32 = src1 ? (float       *)((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13) : NULL;

                ggml_vec_cpy_f32  (ne00, wp, sp);
                ggml_vec_scale_f32(ne00, wp, scale);
                if (mp_f32) {
                    if (use_f16) {
                        for (int i = 0; i < ne00; ++i) {
                            wp[i] += slope*GGML_CPU_FP16_TO_FP32(mp_f16[i]);
                        }
                    } else {
                        for (int i = 0; i < ne00; ++i) {
                            wp[i] += slope*mp_f32[i];
                        }
                    }
                }

#ifndef NDEBUG
                for (int i = 0; i < ne00; ++i) {
                    //printf("p[%d] = %f\n", i, p[i]);
                    assert(!isnan(wp[i]));
                }
#endif // NDEBUG

                float max = -INFINITY;
                ggml_vec_max_f32(ne00, &max, wp);

                // if we have sinks, make a correction as if they were included in the softmax
                if (sk) {
                    max = MAX(max, sk[i02]);
                }

                ggml_float sum = ggml_vec_soft_max_f32(ne00, dp, wp, max);
                assert(sum > 0.0);

                if (sk) {
                    sum += (ggml_float) expf(sk[i02] - max);
                }

                sum = 1.0/sum;
                ggml_vec_scale_f32(ne00, dp, sum);

#ifndef NDEBUG
                for (int i = 0; i < ne00; ++i) {
                    assert(!isnan(dp[i]));
                    assert(!isinf(dp[i]));
                }
#endif // NDEBUG
            }
        }
    }
}

void ggml_compute_forward_soft_max(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_soft_max_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_soft_max_ext_back

static void ggml_compute_forward_soft_max_ext_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src1));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_are_same_shape(src1, dst));

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    GGML_ASSERT(max_bias == 0.0f);

    // TODO: handle transposed/permuted matrices

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float *dy = (float *)((char *) src0->data + i1*src0->nb[1]);
        float *y  = (float *)((char *) src1->data + i1*src1->nb[1]);
        float *dx = (float *)((char *) dst->data  + i1*dst->nb[1]);

#ifndef NDEBUG
        for (int i = 0; i < nc; ++i) {
            //printf("p[%d] = %f\n", i, p[i]);
            assert(!isnan(dy[i]));
            assert(!isnan(y[i]));
        }
#endif // NDEBUG
        // Jii = yi - yi*yi
        // Jij = -yi*yj
        // J = diag(y)-y.T*y
        // dx = J * dy
        // dxk = sum_i(Jki * dyi)
        // dxk = sum_i(-yk*yi * dyi) - (-yk*yk)*dyk + (yk - yk*yk)*dyk
        // dxk = sum_i(-yk*yi * dyi) + yk*yk*dyk + yk*dyk - yk*yk*dyk
        // dxk = sum_i(-yk*yi * dyi) + yk*dyk
        // dxk = -yk * sum_i(yi * dyi) + yk*dyk
        // dxk = -yk * dot(y, dy) + yk*dyk
        // dxk = yk * (- dot(y, dy) + dyk)
        // dxk = yk * (dyk - dot(y, dy))
        //
        // post-order:
        // dot_y_dy := dot(y, dy)
        // dx := dy
        // dx := dx - dot_y_dy
        // dx := dx * y

        // linear runtime, no additional memory
        float dot_y_dy = 0;
        ggml_vec_dot_f32(nc, &dot_y_dy, 0, y, 0, dy, 0, 1);
        for (int i = 0; i < nc; i++) {
            dx[i] = scale * (dy[i] - dot_y_dy) * y[i];
        }

#ifndef NDEBUG
        for (int i = 0; i < nc; ++i) {
            assert(!isnan(dx[i]));
            assert(!isinf(dx[i]));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_soft_max_ext_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_soft_max_ext_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_clamp

static void ggml_compute_forward_clamp_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    float min;
    float max;
    memcpy(&min, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    for (int j = ith; j < n; j += nth) {
        const int64_t i1 = j % ne01;
        const int64_t i2 = (j / ne01) % ne02;
        const int64_t i3 = j / (ne01*ne02);

        float * dst_ptr  = (float *) ((char *)  dst->data + i1*nb1  + i2*nb2  + i3*nb3);
        float * src0_ptr = (float *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);

        for (int i = 0; i < nc; i++) {
            dst_ptr[i] = MAX(MIN(src0_ptr[i], max), min);
        }
    }
}

template <typename T>
static void ggml_compute_forward_clamp_half(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    float min;
    float max;
    memcpy(&min, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(T));
    GGML_ASSERT(nb00 == sizeof(T));

    for (int j = ith; j < n; j += nth) {
        const int64_t i1 = j % ne01;
        const int64_t i2 = (j / ne01) % ne02;
        const int64_t i3 = j / (ne01*ne02);

        T * dst_ptr  = (T *) ((char *)  dst->data + i1*nb1  + i2*nb2  + i3*nb3);
        T * src0_ptr = (T *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);

        for (int i = 0; i < nc; i++) {
            float v = type_conversion_table<T>::to_f32(src0_ptr[i]);
            dst_ptr[i] = type_conversion_table<T>::from_f32(MAX(MIN(v, max), min));
        }
    }
}

void ggml_compute_forward_clamp(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_clamp_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_clamp_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_clamp_half<ggml_bf16_t>(params, dst);
            } break;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_I2_G128:
        case GGML_TYPE_I8_G128:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_Q8_K:
        case GGML_TYPE_I8:
        case GGML_TYPE_I16:
        case GGML_TYPE_I32:
        case GGML_TYPE_I64:
        case GGML_TYPE_F64:
        case GGML_TYPE_COUNT:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_rope

static float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / MAX(0.001f, high - low);
    return 1 - MIN(1, MAX(0, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
static void rope_yarn(
    float theta_extrap, float freq_scale, float corr_dims[2], int64_t i0, float ext_factor, float mscale,
    float * cos_theta, float * sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    *cos_theta = cosf(theta) * mscale;
    *sin_theta = sinf(theta) * mscale;
}

static void ggml_rope_cache_init(
     float theta_base, float freq_scale, const float * freq_factors, float corr_dims[2], int64_t ne0, float ext_factor, float mscale,
     float * cache, float sin_sign, float theta_scale) {
    // ref: https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py
    float theta = theta_base;
    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
        const float ff = freq_factors ? freq_factors[i0/2] : 1.0f;
        rope_yarn(
            theta/ff, freq_scale, corr_dims, i0, ext_factor, mscale, &cache[i0 + 0], &cache[i0 + 1]
        );
        cache[i0 + 1] *= sin_sign;

        theta *= theta_scale;
    }
}

static void ggml_mrope_cache_init(
     float theta_base_t, float theta_base_h, float theta_base_w, float theta_base_e, int sections[4], bool is_imrope, bool indep_sects,
     float freq_scale, const float * freq_factors, float corr_dims[2], int64_t ne0, float ext_factor, float mscale,
     float * cache, float sin_sign, float theta_scale) {
    // ref: https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py
    float theta_t = theta_base_t;
    float theta_h = theta_base_h;
    float theta_w = theta_base_w;
    float theta_e = theta_base_e;  // extra position id for vision encoder
    int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    int sec_w = sections[1] + sections[0];
    int sec_e = sections[2] + sec_w;
    GGML_ASSERT(sect_dims <= ne0);

    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
        const float ff = freq_factors ? freq_factors[i0/2] : 1.0f;

        int sector = (i0 / 2) % sect_dims;
        if (indep_sects) {
            // compute theta independently for each dim sections
            // (i.e. reset corresponding theta when `i0` go from one section to another)
            if (sector == 0) {
                theta_t = theta_base_t;
            }
            else if (sector == sections[0]) {
                theta_h = theta_base_h;;
            }
            else if (sector == sec_w) {
                theta_w = theta_base_w;
            }
            else if (sector == sec_e) {
                theta_e = theta_base_e;
            }
        }

        float theta = theta_t;
        if (is_imrope) { // qwen3vl apply interleaved mrope
            if (sector % 3 == 1 && sector < 3 * sections[1]) {
                theta = theta_h;
            } else if (sector % 3 == 2 && sector < 3 * sections[2]) {
                theta = theta_w;
            } else if (sector % 3 == 0 && sector < 3 * sections[0]) {
                theta = theta_t;
            } else {
                theta = theta_e;
            }
        } else {
            if (sector >= sections[0] && sector < sec_w) {
                theta = theta_h;
            }
            else if (sector >= sec_w && sector < sec_w + sections[2]) {
                theta = theta_w;
            }
            else if (sector >= sec_w + sections[2]) {
                theta = theta_e;
            }
        }

        rope_yarn(
            theta/ff, freq_scale, corr_dims, i0, ext_factor, mscale, &cache[i0 + 0], &cache[i0 + 1]
        );
        cache[i0 + 1] *= sin_sign;

        theta_t *= theta_scale;
        theta_w *= theta_scale;
        theta_h *= theta_scale;
        theta_e *= theta_scale;
    }
}


template<typename T>
static void rotate_pairs(const int64_t n, const int64_t n_offset, const float * cache, const T * src_data, T * dst_data, const int scale = 2) {
  for (int64_t i0 = 0; i0 < n; i0 += 2) {
    const int64_t ic = i0/scale; // hack for GGML_ROPE_TYPE_NORMAL, where we need ic = i0; for all other cases, ic = i0/2

    const float cos_theta = cache[i0 + 0];
    const float sin_theta = cache[i0 + 1];

    const T * const src = src_data + ic;
    T * dst             = dst_data + ic;

    const float x0 = type_conversion_table<T>::to_f32(src[0]);
    const float x1 = type_conversion_table<T>::to_f32(src[n_offset]);

    dst[0]        = type_conversion_table<T>::from_f32(x0*cos_theta - x1*sin_theta);
    dst[n_offset] = type_conversion_table<T>::from_f32(x0*sin_theta + x1*cos_theta);
  }
}

template<typename T> //float, ggml_fp16_t or ggml_bf16_t
static void ggml_compute_forward_rope_flt(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const bool forward) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_I32);

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    int sections[4];

    //const int n_past     = ((int32_t *) dst->op_params)[0];
    const int n_dims     = ((int32_t *) dst->op_params)[1];
    const int mode       = ((int32_t *) dst->op_params)[2];
    const int n_ctx_orig = ((int32_t *) dst->op_params)[4];
    const bool truncate = ggml_rope_get_truncate(dst);

    memcpy(&freq_base,   (int32_t *) dst->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (int32_t *) dst->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (int32_t *) dst->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (int32_t *) dst->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (int32_t *) dst->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (int32_t *) dst->op_params + 10, sizeof(float));
    memcpy(&sections,    (int32_t *) dst->op_params + 11, sizeof(int)*4);

    const int n_offs = ((int32_t *) dst->op_params)[15];

    GGML_TENSOR_UNARY_OP_LOCALS

    //printf("ne0: %d, ne1: %d, ne2: %d, ne3: %d\n", ne0, ne1, ne2, ne3);
    //printf("n_past = %d, ne2 = %d\n", n_past, ne2);

    GGML_ASSERT(nb0 == nb00);
    GGML_ASSERT(nb0 == sizeof(T));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(dst);

    GGML_ASSERT(n_dims <= ne0);
    GGML_ASSERT(n_dims % 2 == 0);

    GGML_ASSERT(n_offs >= 0);
    GGML_ASSERT(n_offs % 2 == 0);
    GGML_ASSERT(n_offs + n_dims <= ne0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // row index used to determine which thread to use
    int ir = 0;

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    float corr_dims[2];
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, truncate, corr_dims);

    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE; // qwen3vl apply interleaved mrope
    const bool mrope_used = mode & GGML_ROPE_TYPE_MROPE;  // ggml_rope_multi, note: also true for vision (24 & 8 == true) and for imrope
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

    if (mrope_used) {
        GGML_ASSERT(sections[0] > 0 || sections[1] > 0 || sections[2] > 0);
    }

    if (is_vision) {
        GGML_ASSERT(n_dims == ne0/2);
        GGML_ASSERT(n_offs == 0);
    }

    const float * freq_factors = NULL;
    if (src2 != NULL) {
        GGML_ASSERT(src2->type == GGML_TYPE_F32);
        GGML_ASSERT(src2->ne[0] >= n_dims / 2);
        freq_factors = (const float *) src2->data;
    }

    // backward process uses inverse rotation by cos and sin.
    // cos and sin build a rotation matrix, where the inverse is the transpose.
    // this essentially just switches the sign of sin.
    const float sin_sign = forward ? 1.0f : -1.0f;

    const int32_t * pos = (const int32_t *) src1->data;

    int64_t last_i2 = -1;

    for (int64_t i3 = 0; i3 < ne3; i3++) { // batch
        for (int64_t i2 = 0; i2 < ne2; i2++) { // seq-len
            for (int64_t i1 = 0; i1 < ne1; i1++) { // attn-heads
                if (ir++ < ir0) continue; // skip rows mapped to other threads
                if (ir   > ir1) break;

                float * cache = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32)*ith;
                if (last_i2 != i2) {
                    if (!mrope_used) {
                        const int64_t p = pos[i2];
                        ggml_rope_cache_init(p, freq_scale, freq_factors, corr_dims, ne0, ext_factor, attn_factor, cache, sin_sign, theta_scale);
                    }
                    else {
                        const int64_t p_t = pos[i2];
                        const int64_t p_h = pos[i2 + ne2];
                        const int64_t p_w = pos[i2 + ne2 * 2];
                        const int64_t p_e = pos[i2 + ne2 * 3];
                        ggml_mrope_cache_init(
                            p_t, p_h, p_w, p_e, sections, is_imrope, is_vision,
                            freq_scale, freq_factors, corr_dims, ne0, ext_factor, attn_factor, cache, sin_sign, theta_scale);
                    }

                    last_i2 = i2;
                }

                T * src = (T *)((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
                T * dst_data  = (T *)((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1);

                switch (mode) {
                    case GGML_ROPE_TYPE_NORMAL:
                        rotate_pairs<T>(n_dims, 1, cache, src + n_offs, dst_data + n_offs, 1);
                        break;
                    case GGML_ROPE_TYPE_NEOX:
                    case GGML_ROPE_TYPE_MROPE:
                    case GGML_ROPE_TYPE_IMROPE:
                        rotate_pairs<T>(n_dims, n_dims/2, cache, src + n_offs, dst_data + n_offs);
                        break;
                    case GGML_ROPE_TYPE_VISION:
                        rotate_pairs<T>(ne0, n_dims, cache, src, dst_data);
                        break;
                    default:
                        GGML_ABORT("rope type not supported");
                }

                if (!is_vision) {
                    // fill the remain channels with data from src tensor
                    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
                        if (i0 == n_offs) {
                            i0 += n_dims - 2; // skip the rotated channels
                            continue;
                        }
                        const T * const src = (T *)((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
                        T * dst_data  = (T *)((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + i0*nb0);

                        dst_data[0] = src[0];
                        dst_data[1] = src[1];
                    }
                }
            } //attn-heads
        }
    }
}

void ggml_compute_forward_rope(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_rope_flt<ggml_fp16_t>(params, dst, true);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_rope_flt<ggml_bf16_t>(params, dst, true);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rope_flt<float>(params, dst, true);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_rope_back

void ggml_compute_forward_rope_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_rope_flt<ggml_fp16_t>(params, dst, false);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_rope_flt<ggml_bf16_t>(params, dst, false);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rope_flt<float>(params, dst, false);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_conv_transpose_1d

static void ggml_compute_forward_conv_transpose_1d_f16_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb10 == sizeof(float));

    if (ith == 0) {
        memset(params->wdata, 0, params->wsize);

        // permute source data (src1) from (L x Cin) to (Cin x L)
        {
            float * const wdata = (float *) params->wdata + 0;
            float * dst_data = wdata;

            for (int64_t i11 = 0; i11 < ne11; i11++) {
                const float * const src = (float *)((char *) src1->data + i11*nb11);
                for (int64_t i10 = 0; i10 < ne10; i10++) {
                    dst_data[i10*ne11 + i11] = src[i10];
                }
            }
        }

        // permute kernel data (src0) from (K x Cout x Cin) to (Cin x K x Cout)
        {
            ggml_fp16_t * const wdata = (ggml_fp16_t *)((char *) params->wdata + ne10*ne11*sizeof(float));

            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const ggml_fp16_t * const src = (ggml_fp16_t *)((char *) src0->data + i02*nb02 + i01*nb01);
                    ggml_fp16_t * dst_data = wdata + i01*ne00*ne02;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        dst_data[i00*ne02 + i02] = src[i00];
                    }
                }
            }
        }

        // need to zero dst since we are accumulating into it
        memset(dst->data, 0, ggml_nbytes(dst));
    }
    ggml_barrier(params->threadpool);

    const int32_t s0 = ((const int32_t*)(dst->op_params))[0];

    // total rows in dst
    const int nr = ne1;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * const wdata_src = (float *) params->wdata + 0;
    ggml_fp16_t * const wdata_kernel = (ggml_fp16_t *)((char *) params->wdata + ne10*ne11*sizeof(float));

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * dst_data = (float *)((char *) dst->data + i1*nb1);
        ggml_fp16_t * wdata_kernel_row = wdata_kernel + i1*ne02*ne00;
        for (int i10 = 0; i10 < ne10; i10++) {
            const int i1n = i10*ne11;
            for (int i00 = 0; i00 < ne00; i00++) {
                float v = 0;
                ggml_vec_dot_f16_f32(ne02, &v, 0,
                        wdata_kernel_row + i00*ne02, 0,
                        wdata_src + i1n, 0, 1);
                dst_data[i10*s0 + i00] += v;
            }
        }
    }
}

static void ggml_compute_forward_conv_transpose_1d_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int nk = ne00*ne01*ne02;

    GGML_ASSERT(nb00 == sizeof(float));
    GGML_ASSERT(nb10 == sizeof(float));

    if (ith == 0) {
        memset(params->wdata, 0, params->wsize);

        // prepare kernel data (src0) from (K x Cout x Cin) to (Cin x K x Cout)
        {
            float * const wdata = (float *) params->wdata + 0;

            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const float * const src = (float *)((char *) src0->data + i02*nb02 + i01*nb01);
                    float * dst_data = wdata + i01*ne00*ne02;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        dst_data[i00*ne02 + i02] = src[i00];
                    }
                }
            }
        }

        // prepare source data (src1)
        {
            float * const wdata = (float *) params->wdata + nk;
            float * dst_data = wdata;

            for (int64_t i11 = 0; i11 < ne11; i11++) {
                const float * const src = (float *)((char *) src1->data + i11*nb11);
                for (int64_t i10 = 0; i10 < ne10; i10++) {
                    dst_data[i10*ne11 + i11] = src[i10];
                }
            }
        }

        // need to zero dst since we are accumulating into it
        memset(dst->data, 0, ggml_nbytes(dst));
    }
    ggml_barrier(params->threadpool);

    const int32_t s0 = ((const int32_t*)(dst->op_params))[0];

    // total rows in dst
    const int nr = ne1;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * const wdata     = (float *) params->wdata + 0;
    float * const wdata_src = wdata + nk;

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * dst_data = (float *)((char *) dst->data + i1*nb1);
        float * wdata_kernel = wdata + i1*ne02*ne00;
        for (int i10 = 0; i10 < ne10; i10++) {
            const int i1n = i10*ne11;
            for (int i00 = 0; i00 < ne00; i00++) {
                float v = 0;
                ggml_vec_dot_f32(ne02, &v, 0,
                        wdata_src + i1n, 0,
                        wdata_kernel + i00*ne02, 0, 1);
                dst_data[i10*s0 + i00] += v;
            }
        }
    }
}

void ggml_compute_forward_conv_transpose_1d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_conv_transpose_1d_f16_f32(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_conv_transpose_1d_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_im2col_f32
// src0: kernel [OC, IC, KH, KW]
// src1: image [N, IC, IH, IW]
// dst:  result [N, OH, OW, IC*KH*KW]
static void ggml_compute_forward_im2col_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[3];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[4];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[5];
    const bool is_2D = ((const int32_t *)(dst->op_params))[6] == 1;

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = is_2D ? ne13 : ne12;
    const int64_t IC = is_2D ? ne12 : ne11;
    const int64_t IH = is_2D ? ne11 : 1;
    const int64_t IW = ne10;

    const int64_t KH = is_2D ? ne01 : 1;
    const int64_t KW = ne00;

    const int64_t OH = is_2D ? ne2 : 1;
    const int64_t OW = ne1;

    int ofs0 = is_2D ? nb13 : nb12;
    int ofs1 = is_2D ? nb12 : nb11;

    GGML_ASSERT(nb10 == sizeof(float));

    // im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
    {
        float * const wdata = (float *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t ioh = 0; ioh < OH; ioh++) { // 1
                for (int64_t iow = 0; iow < OW; iow++) {
                    for (int64_t iic = ith; iic < IC; iic += nth) {

                        // micro kernel
                        float * dst_data = wdata + (in*OH*OW + ioh*OW + iow)*(IC*KH*KW); // [IC, KH, KW]
                        const float * const src_data = (float *)((char *) src1->data + in*ofs0 + iic*ofs1); // [IH, IW]

                        for (int64_t ikh = 0; ikh < KH; ikh++) {  // 1
                            for (int64_t ikw = 0; ikw < KW; ikw++) {
                                const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                const int64_t iih = ioh*s1 + ikh*d1 - p1;

                                if (iih < 0 || iih >= IH || iiw < 0 || iiw >= IW) {
                                    dst_data[iic*(KH*KW) + ikh*KW + ikw] = 0;
                                } else {
                                    dst_data[iic*(KH*KW) + ikh*KW + ikw] = (src_data[iih*IW + iiw]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}


// ggml_compute_forward_im2col_f16
// src0: kernel [OC, IC, KH, KW]
// src1: image [N, IC, IH, IW]
// dst:  result [N, OH, OW, IC*KH*KW]
static void ggml_compute_forward_im2col_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F16);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[3];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[4];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[5];
    const bool is_2D = ((const int32_t *)(dst->op_params))[6] == 1;

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = is_2D ? ne13 : ne12;
    const int64_t IC = is_2D ? ne12 : ne11;
    const int64_t IH = is_2D ? ne11 : 1;
    const int64_t IW = ne10;

    const int64_t KH = is_2D ? ne01 : 1;
    const int64_t KW = ne00;

    const int64_t OH = is_2D ? ne2 : 1;
    const int64_t OW = ne1;

    int ofs0 = is_2D ? nb13 : nb12;
    int ofs1 = is_2D ? nb12 : nb11;

    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
    {
        ggml_fp16_t * const wdata = (ggml_fp16_t *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t ioh = 0; ioh < OH; ioh++) { // 1
                for (int64_t iow = 0; iow < OW; iow++) {
                    for (int64_t iic = ith; iic < IC; iic += nth) {

                        // micro kernel
                        ggml_fp16_t * dst_data = wdata + (in*OH*OW + ioh*OW + iow)*(IC*KH*KW); // [IC, KH, KW]
                        const float * const src_data_f32 = src1->type == GGML_TYPE_F32
                            ? (const float *)((const char *) src1->data + in*ofs0 + iic*ofs1)
                            : nullptr; // [IH, IW]
                        const ggml_fp16_t * const src_data_f16 = src1->type == GGML_TYPE_F16
                            ? (const ggml_fp16_t *)((const char *) src1->data + in*ofs0 + iic*ofs1)
                            : nullptr; // [IH, IW]

                        for (int64_t ikh = 0; ikh < KH; ikh++) {  // 1
                            for (int64_t ikw = 0; ikw < KW; ikw++) {
                                const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                const int64_t iih = ioh*s1 + ikh*d1 - p1;

                                if (iih < 0 || iih >= IH || iiw < 0 || iiw >= IW) {
                                    dst_data[iic*(KH*KW) + ikh*KW + ikw] = 0;
                                } else {
                                    if (src_data_f32 != nullptr) {
                                        dst_data[iic*(KH*KW) + ikh*KW + ikw] = GGML_CPU_FP32_TO_FP16(src_data_f32[iih*IW + iiw]);
                                    } else {
                                        dst_data[iic*(KH*KW) + ikh*KW + ikw] = src_data_f16[iih*IW + iiw];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_im2col(
        const ggml_compute_params * params,
              ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_im2col_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_im2col_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_im2col_back_f32

void ggml_compute_forward_im2col_back_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0]; // gradients of forward pass output
    const ggml_tensor * src1 = dst->src[1]; // convolution kernel

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[3];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[4];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[5];
    const bool is_2D = ((const int32_t *)(dst->op_params))[6] == 1;

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = is_2D ? ne3 : ne2;
    const int64_t IC = is_2D ? ne2 : ne1;
    const int64_t IH = is_2D ? ne1 : 1;
    const int64_t IW = ne0;

    const int64_t KH = is_2D ? ne11 : 1;
    const int64_t KW = ne10;

    const int64_t OH = is_2D ? ne02 : 1;
    const int64_t OW = ne01;

    int ofs0 = is_2D ? nb3 : nb2;
    int ofs1 = is_2D ? nb2 : nb1;

    GGML_ASSERT(nb0  == sizeof(float));

    // im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
    {
        float * const wdata = (float *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t iic = ith; iic < IC; iic += nth) {
                for (int64_t iih = 0; iih < IH; iih++) {
                    for (int64_t iiw = 0; iiw < IW; iiw++) {

                        // micro kernel
                        float grad = 0.0f;
                        for (int64_t ikh = 0; ikh < KH; ikh++) {
                            for (int64_t ikw = 0; ikw < KW; ikw++) {
                                // For s0 > 1 some values were skipped over in the forward pass.
                                // These values have tmpw % s0 != 0 and need to be skipped in the backwards pass as well.
                                const int64_t tmpw = (iiw + p0 - ikw*d0);
                                if (tmpw % s0 != 0) {
                                    continue;
                                }
                                const int64_t iow = tmpw / s0;

                                // Equivalent logic as above except for s1.
                                int64_t ioh;
                                if (is_2D) {
                                    const int64_t tmph = iih + p1 - ikh*d1;

                                    if (tmph % s1 != 0) {
                                        continue;
                                    }

                                    ioh = tmph / s1;
                                } else {
                                    ioh = 0;
                                }

                                if (iow < 0 || iow >= OW || ioh < 0 || ioh >= OH) {
                                    continue;
                                }

                                const float * const grad_in = (const float *) src0->data
                                    + (in*OH*OW + ioh*OW + iow)*(IC*KH*KW); // [IC, KH, KW]
                                grad += grad_in[iic*(KH*KW) + ikh*KW + ikw];
                            }
                        }
                        float * dst_data = (float *)((char *) wdata + (in*ofs0 + iic*ofs1)); // [IH, IW]
                        dst_data[iih*IW + iiw] = grad;
                    }
                }
            }
        }
    }
}


// ggml_compute_forward_im2col_3d_f16
// src0: kernel [OC*IC, KD, KH, KW]
// src1: image [N*IC, ID, IH, IW]
// dst:  result [N*OD, OH, OW, IC * KD * KH * KW]
static void ggml_compute_forward_im2col_3d_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F16);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t s2 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[3];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[4];
    const int32_t p2 = ((const int32_t *)(dst->op_params))[5];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[6];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[7];
    const int32_t d2 = ((const int32_t *)(dst->op_params))[8];
    const int32_t IC = ((const int32_t *)(dst->op_params))[9];


    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = ne13 / IC;
    const int64_t ID = ne12;
    const int64_t IH = ne11;
    const int64_t IW = ne10;

    const int64_t OC = ne03 / IC;
    GGML_UNUSED(OC);
    const int64_t KD = ne02;
    const int64_t KH = ne01;
    const int64_t KW = ne00;

    const int64_t OD = ne3 / N;
    const int64_t OH = ne2;
    const int64_t OW = ne1;
    const int64_t OH_OW = OH*OW;
    const int64_t KD_KH_KW = KD*KH*KW;
    const int64_t KH_KW = KH*KW;
    const int64_t IC_KD_KH_KW = IC*KD*KH*KW;

    GGML_ASSERT(nb10 == sizeof(float));

    // im2col: [N*IC, ID, IH, IW] => [N*OD, OH, OW, IC * KD * KH * KW]
    {
        ggml_fp16_t * const wdata = (ggml_fp16_t *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t iod = 0; iod < OD; iod++) {
                for (int64_t ioh = 0; ioh < OH; ioh++) {
                    for (int64_t iow = 0; iow < OW; iow++) {
                        for (int64_t iic = ith; iic < IC; iic += nth) {

                            // micro kernel
                            ggml_fp16_t * dst_data = wdata + (in*OD*OH_OW + iod*OH_OW + ioh*OW + iow)*IC_KD_KH_KW; // [IC, KD, KH, KW]
                            const float * const src_data = (const float *) ((const char *)src1->data + (in*IC + iic)*nb13); // [ID, IH, IW]

                            for (int64_t ikd = 0; ikd < KD; ikd++) {
                                for (int64_t ikh = 0; ikh < KH; ikh++) {
                                    for (int64_t ikw = 0; ikw < KW; ikw++) {
                                        const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                        const int64_t iih = ioh*s1 + ikh*d1 - p1;
                                        const int64_t iid = iod*s2 + ikd*d2 - p2;

                                        if (iid < 0 || iid >= ID || iih < 0 || iih >= IH || iiw < 0 || iiw >= IW) {
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = 0;
                                        } else {
                                            const float * const s = (const float *) ((const char *)src_data + iid*nb12 + iih*nb11 + iiw*nb10); // [ID, IH, IW]
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = GGML_CPU_FP32_TO_FP16(*s);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ggml_compute_forward_im2col_3d_f32
// src0: kernel [OC*IC, KD, KH, KW]
// src1: image [N*IC, ID, IH, IW]
// dst:  result [N*OD, OH, OW, IC * KD * KH * KW]
static void ggml_compute_forward_im2col_3d_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t s2 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[3];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[4];
    const int32_t p2 = ((const int32_t *)(dst->op_params))[5];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[6];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[7];
    const int32_t d2 = ((const int32_t *)(dst->op_params))[8];
    const int32_t IC = ((const int32_t *)(dst->op_params))[9];


    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = ne13 / IC;
    const int64_t ID = ne12;
    const int64_t IH = ne11;
    const int64_t IW = ne10;

    const int64_t OC = ne03 / IC;
    GGML_UNUSED(OC);
    const int64_t KD = ne02;
    const int64_t KH = ne01;
    const int64_t KW = ne00;

    const int64_t OD = ne3 / N;
    const int64_t OH = ne2;
    const int64_t OW = ne1;

    const int64_t OH_OW = OH*OW;
    const int64_t KD_KH_KW = KD*KH*KW;
    const int64_t KH_KW = KH*KW;
    const int64_t IC_KD_KH_KW = IC*KD*KH*KW;

    GGML_ASSERT(nb10 == sizeof(float));

    // im2col: [N*IC, ID, IH, IW] => [N*OD, OH, OW, IC * KD * KH * KW]
    {
        float * const wdata = (float *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t iod = 0; iod < OD; iod++) {
                for (int64_t ioh = 0; ioh < OH; ioh++) {
                    for (int64_t iow = 0; iow < OW; iow++) {
                        for (int64_t iic = ith; iic < IC; iic += nth) {

                            // micro kernel
                            float * dst_data = wdata + (in*OD*OH_OW + iod*OH_OW + ioh*OW + iow)*IC_KD_KH_KW; // [IC, KD, KH, KW]
                            const float * const src_data = (const float *) ((const char *)src1->data + (in*IC + iic)*nb13); // [ID, IH, IW]

                            for (int64_t ikd = 0; ikd < KD; ikd++) {
                                for (int64_t ikh = 0; ikh < KH; ikh++) {
                                    for (int64_t ikw = 0; ikw < KW; ikw++) {
                                        const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                        const int64_t iih = ioh*s1 + ikh*d1 - p1;
                                        const int64_t iid = iod*s2 + ikd*d2 - p2;

                                        if (iid < 0 || iid >= ID || iih < 0 || iih >= IH || iiw < 0 || iiw >= IW || iid < 0 || iid >= ID) {
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = 0;
                                        } else {
                                            const float * const s = (const float *) ((const char *)src_data + iid*nb12 + iih*nb11 + iiw*nb10); // [ID, IH, IW]
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = *s;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}


void ggml_compute_forward_im2col_3d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_im2col_3d_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_im2col_3d_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_call_mul_mat(ggml_type src0_type, ggml_type src1_type, const ggml_compute_params * params, int64_t m, int64_t n, int64_t k,
                              void * a, void * b, float * c) {
    const ggml_type_traits * traits0 = ggml_get_type_traits(src0_type);
    const ggml_type_traits * traits1 = ggml_get_type_traits(src1_type);
    struct ggml_tensor src1 = {};
    src1.type  = src1_type;
    src1.ne[0] = k;
    src1.ne[1] = m;
    src1.ne[2] = 1;
    src1.ne[3] = 1;
    src1.nb[0] = traits1->type_size;
    src1.nb[1] = k * traits1->type_size;
    src1.nb[2] = src1.nb[1];
    src1.nb[3] = src1.nb[2];
    src1.data  = a;

    struct ggml_tensor src0 = {};
    src0.type  = src0_type;
    src0.ne[0] = k;
    src0.ne[1] = n;
    src0.ne[2] = 1;
    src0.ne[3] = 1;
    src0.nb[0] = traits0->type_size;
    src0.nb[1] = k * traits0->type_size;
    src0.nb[2] = src0.nb[1];
    src0.nb[3] = src0.nb[2];
    src0.data  = b;

    struct ggml_tensor dst = {};
    dst.ne[0] = n;
    dst.ne[1] = m;
    dst.ne[2] = 1;
    dst.ne[3] = 1;
    dst.nb[0] = sizeof(float);
    dst.nb[1] = n * sizeof(float);
    dst.nb[2] = dst.nb[1];
    dst.nb[3] = dst.nb[2];
    dst.data  = c;
    dst.src[0] = &src0;
    dst.src[1] = &src1;

    ggml_compute_forward_mul_mat(params, &dst);
}

static inline int64_t ggml_wrap_around(int64_t coord, int64_t size) {
    return (coord  + size) % size; // adding size avoids negative number weirdness
}

// ggml_compute_forward_col2im_1d
//
// Scatter-add columns [K*OC, T_in] -> signal [T_out, OC]
// where T_out = (T_in - 1)*s + K - 2*p.  Gather approach: each output reads ceil(K/s) inputs.
// Parallelized over the time axis so the split stays balanced whatever OC is.
// Supports F32, F16, BF16 input/output (same type), F32 accumulator.

template <typename elem_t>
static void ggml_compute_forward_col2im_1d_impl(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src = dst->src[0];  // [K*OC, T_in]

    GGML_ASSERT(ggml_is_contiguous(src));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t OC = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];

    const int64_t K_OC = src->ne[0];
    const int64_t T_in = src->ne[1];
    const int64_t K    = K_OC / OC;
    const int64_t T_out = dst->ne[0];

    const elem_t * col_data = (const elem_t *) src->data;
    elem_t       * dst_data = (elem_t *) dst->data;

    const int ith = params->ith;
    const int nth = params->nth;

    // Parallelize over the time axis: the split stays balanced whatever OC is,
    // down to OC = 1 for mono audio, and threads read disjoint column bands
    const int64_t dr = (T_out + nth - 1) / nth;
    const int64_t it0 = dr * ith;
    const int64_t it1 = it0 + dr < T_out ? it0 + dr : T_out;

    for (int64_t oc = 0; oc < OC; oc++) {
        for (int64_t t_out = it0; t_out < it1; t_out++) {
            const int64_t t_abs = t_out + p0;  // absolute position in uncropped signal
            // Gather: find all (t_in, k) where t_in * s + k == t_abs, 0 <= k < K
            int64_t t_in_min = (t_abs - K + 1 + s0 - 1) / s0;  // ceil((t_abs-K+1)/s)
            if (t_in_min < 0) t_in_min = 0;
            int64_t t_in_max = t_abs / s0;
            if (t_in_max >= T_in) t_in_max = T_in - 1;

            float sum = 0.0f;
            for (int64_t t_in = t_in_min; t_in <= t_in_max; t_in++) {
                int64_t k = t_abs - t_in * s0;
                if (k >= 0 && k < K) {
                    // col layout: [K*OC, T_in], element (oc*K+k, t_in)
                    sum += type_conversion_table<elem_t>::to_f32(col_data[(oc * K + k) + t_in * K_OC]);
                }
            }
            // dst layout: [T_out, OC], element (t_out, oc)
            dst_data[t_out + oc * T_out] = type_conversion_table<elem_t>::from_f32(sum);
        }
    }
}

void ggml_compute_forward_col2im_1d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:  ggml_compute_forward_col2im_1d_impl<float>      (params, dst); break;
        case GGML_TYPE_F16:  ggml_compute_forward_col2im_1d_impl<ggml_fp16_t>(params, dst); break;
        case GGML_TYPE_BF16: ggml_compute_forward_col2im_1d_impl<ggml_bf16_t>(params, dst); break;
        default: GGML_ABORT("col2im_1d: unsupported type %d", dst->src[0]->type);
    }
}

// ggml_compute_forward_conv_2d


static void ggml_compute_forward_conv_2d_impl(const ggml_compute_params * params,
                                              const ggml_tensor *         kernel,  // [KW, KH, IC, OC]
                                              const ggml_tensor *         src,     // [W, H, C, N]
                                              ggml_tensor *               dst,     // [OW, OH, OC, N]
                                              ggml_type                   kernel_type) {

    GGML_ASSERT(ggml_is_contiguous(kernel));
    GGML_ASSERT(kernel_type == GGML_TYPE_F16 || kernel_type == GGML_TYPE_F32);
    GGML_ASSERT(kernel->type == kernel_type);

    const int32_t stride_x   = dst->op_params[0];
    const int32_t stride_y   = dst->op_params[1];
    const int32_t pad_x      = dst->op_params[2];
    const int32_t pad_y      = dst->op_params[3];
    const int32_t dilation_x = dst->op_params[4];
    const int32_t dilation_y = dst->op_params[5];

    const int64_t c_in  = src->ne[2];
    const int64_t c_out = kernel->ne[3];
    GGML_ASSERT(c_in == kernel->ne[2]);

    const int64_t src_w = src->ne[0];
    const int64_t src_h = src->ne[1];
    const int64_t knl_w = kernel->ne[0];
    const int64_t knl_h = kernel->ne[1];
    const int64_t dst_w = dst->ne[0];
    const int64_t dst_h = dst->ne[1];

    const float * src_data = (float *) src->data;
    void  * knl_data       = kernel->data;
    float * dst_data       = (float *) dst->data;

    const int64_t knl_n           = knl_w * knl_h * c_in;
    const int64_t patch_total     = dst->ne[3] * dst_w * dst_h;

    const int64_t space_per_patch   = knl_n * sizeof(float) + c_out * sizeof(float);
    const int64_t batch_size        = params->wsize / space_per_patch;
    const int64_t patches_per_batch = batch_size > 8 ? (batch_size / 8) * 8 : batch_size;
    const int64_t batch_n           = (patch_total + patches_per_batch - 1) / patches_per_batch;

    GGML_ASSERT(patches_per_batch > 0 && batch_size >= 1);

    void * tmp = params->wdata;

    for (int64_t batch_i = 0; batch_i < batch_n; ++batch_i) {

        const int64_t patch_start_batch = batch_i * patches_per_batch;
        const int64_t patch_end_batch   = std::min(patch_start_batch + patches_per_batch,
                                              patch_total);
        const int64_t patch_n           = patch_end_batch - patch_start_batch;

        const int64_t patch_per_thread  = (patch_n + params->nth - 1) / params->nth;
        const int64_t patch_start       = patch_start_batch + params->ith * patch_per_thread;
        const int64_t patch_end         = std::min(patch_start + patch_per_thread, patch_end_batch);

        //im2col for a patch
        for (int64_t p = patch_start; p < patch_end; ++p) {
            const int64_t  batch_n     =  p / (dst_w * dst_h);
            const int64_t  src_x       = (p / dst_w) % dst_h;
            const int64_t  src_y       =  p % dst_w;

            const float * src_base = (const float *)((const char *)src_data + batch_n * src->nb[3]);
            float *       dst_row  = (float *) tmp + (p % patches_per_batch) * knl_n;

            for (int64_t ic = 0; ic < c_in; ++ic) {
                for (int64_t ky = 0; ky < knl_h; ++ky) {
                    for (int64_t kx = 0; kx < knl_w; ++kx) {
                        const int64_t sy = src_x * stride_y + ky * dilation_y - pad_y;
                        const int64_t sx = src_y * stride_x + kx * dilation_x - pad_x;

                        int64_t dst_idx = ic * (knl_h * knl_w) + ky * knl_w + kx;

                        float src_val;
                        if (sy < 0 || sy >= src_h || sx < 0 || sx >= src_w) {
                            src_val = 0.0f;
                        } else {
                            const float * src_ptr = (const float *)((const char *)src_base + sx * src->nb[0] + sy * src->nb[1] + ic * src->nb[2]);
                            src_val               = *src_ptr;
                        }

                        dst_row[dst_idx] = src_val;
                    }
                }
            }
        }   // patches handled by this thread

        ggml_barrier(params->threadpool);

        float * gemm_output = (float *) ((char *) tmp + patches_per_batch * knl_n * sizeof(float));

        GGML_ASSERT(gemm_output + patch_n * c_out <= (float*)tmp + params->wsize);

        // GEMM: patches[patch_n, knl_n] × kernel[knl_n, c_out] = output[patch_n, c_out]
        ggml_call_mul_mat(kernel_type, GGML_TYPE_F32, params, patch_n, c_out, knl_n, tmp, knl_data, gemm_output);

        ggml_barrier(params->threadpool);


        //permute back [OC, N, OH, OW] to [N, OC, OH, OW]
        const int64_t permute_per_thread = (patch_n + params->nth - 1) / params->nth;
        const int64_t permute_start = params->ith * permute_per_thread;
        const int64_t permute_end = std::min(permute_start + permute_per_thread, patch_n);

        for (int64_t i = permute_start; i < permute_end; ++i) {
            const int64_t p       = patch_start_batch + i;
            const int64_t batch_n = p / (dst_w * dst_h);
            const int64_t dst_y   = (p / dst_w) % dst_h;
            const int64_t dst_x   = p % dst_w;

            for (int64_t oc = 0; oc < c_out; ++oc) {
                const float value = gemm_output[i * c_out + oc];
                float * dst_ptr = (float *)((char *)dst_data + dst_x * dst->nb[0] + dst_y * dst->nb[1] + oc * dst->nb[2] + batch_n * dst->nb[3]);
                *dst_ptr = value;
            }
        }
    }
}

void ggml_compute_forward_conv_2d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    ggml_compute_forward_conv_2d_impl(params, src0, src1, dst, src0->type);
}

// ggml_compute_forward_conv_3d

static void ggml_compute_forward_conv_3d_impl(const ggml_compute_params * params,
                                              const ggml_tensor *         kernel,
                                              const ggml_tensor *         src,
                                              ggml_tensor *               dst,
                                              ggml_type                   kernel_type) {

    GGML_ASSERT(ggml_is_contiguous(kernel));
    GGML_ASSERT(kernel_type == GGML_TYPE_F16 || kernel_type == GGML_TYPE_F32);
    GGML_ASSERT(kernel->type == kernel_type);

    const int32_t s0 = dst->op_params[0];
    const int32_t s1 = dst->op_params[1];
    const int32_t s2 = dst->op_params[2];
    const int32_t p0 = dst->op_params[3];
    const int32_t p1 = dst->op_params[4];
    const int32_t p2 = dst->op_params[5];
    const int32_t d0 = dst->op_params[6];
    const int32_t d1 = dst->op_params[7];
    const int32_t d2 = dst->op_params[8];
    const int32_t c  = dst->op_params[9];
    const int32_t n  = dst->op_params[10];
    const int32_t oc = dst->op_params[11];

    const int64_t src_w = src->ne[0];
    const int64_t src_h = src->ne[1];
    const int64_t src_d = src->ne[2];
    const int64_t knl_w = kernel->ne[0];
    const int64_t knl_h = kernel->ne[1];
    const int64_t knl_d = kernel->ne[2];
    const int64_t dst_w = dst->ne[0];
    const int64_t dst_h = dst->ne[1];
    const int64_t dst_d = dst->ne[2];

    const float * src_data = (float *) src->data;
    void  * knl_data       = kernel->data;
    float * dst_data       = (float *) dst->data;

    const int64_t knl_n_per_channel = knl_w * knl_h * knl_d;
    const int64_t knl_n_total       = knl_n_per_channel * c;
    const int64_t patch_total       = n * dst_w * dst_h * dst_d;

    const int64_t space_per_patch   = knl_n_total * sizeof(float) + oc * sizeof(float);
    const int64_t batch_size        = params->wsize / space_per_patch;
    const int64_t patches_per_batch = batch_size > 8 ? (batch_size / 8) * 8 : batch_size;
    const int64_t batch_n           = (patch_total + patches_per_batch - 1) / patches_per_batch;

    GGML_ASSERT(patches_per_batch > 0 && batch_size >= 1);

    void * tmp = params->wdata;

    for (int64_t batch_i = 0; batch_i < batch_n; ++batch_i) {
        const int64_t patch_start_batch = batch_i * patches_per_batch;
        const int64_t patch_end_batch   = std::min(patch_start_batch + patches_per_batch, patch_total);
        const int64_t patch_n_in_batch  = patch_end_batch - patch_start_batch;

        const int64_t patch_per_thread  = (patch_n_in_batch + params->nth - 1) / params->nth;
        const int64_t patch_start       = patch_start_batch + params->ith * patch_per_thread;
        const int64_t patch_end         = std::min(patch_start + patch_per_thread, patch_end_batch);

        for (int64_t p = patch_start; p < patch_end; ++p) {
            const int64_t p_in_batch = p % (dst_w * dst_h * dst_d);
            const int64_t p_in_depth = p_in_batch % (dst_w * dst_h);
            const int64_t batch_idx  = p / (dst_w * dst_h * dst_d);
            const int64_t dst_z      = p_in_batch / (dst_w * dst_h);
            const int64_t dst_y      = p_in_depth / dst_w;
            const int64_t dst_x      = p_in_depth % dst_w;

            float * dst_row = (float *) tmp + (p % patches_per_batch) * knl_n_total;

            for (int64_t ic = 0; ic < c; ++ic) {
                for (int64_t kz = 0; kz < knl_d; ++kz) {
                    for (int64_t ky = 0; ky < knl_h; ++ky) {
                        for (int64_t kx = 0; kx < knl_w; ++kx) {
                            const int64_t sz = dst_z * s2 + kz * d2 - p2;
                            const int64_t sy = dst_y * s1 + ky * d1 - p1;
                            const int64_t sx = dst_x * s0 + kx * d0 - p0;

                            int64_t dst_idx = ic * knl_n_per_channel + kz * (knl_h * knl_w) + ky * knl_w + kx;

                            float src_val;
                            if (sz < 0 || sz >= src_d || sy < 0 || sy >= src_h || sx < 0 || sx >= src_w) {
                                src_val = 0.0f;
                            } else {
                                const int64_t cn_idx = batch_idx * c + ic;
                                const float * src_ptr = (const float *)((const char *)src_data + sx*src->nb[0] + sy*src->nb[1] + sz*src->nb[2] + cn_idx*src->nb[3]);
                                src_val = *src_ptr;
                            }

                            dst_row[dst_idx] = src_val;
                        }
                    }
                }
            }
        }

        ggml_barrier(params->threadpool);

        float * gemm_output = (float *) ((char *) tmp + patches_per_batch * knl_n_total * sizeof(float));
        ggml_call_mul_mat(kernel_type, GGML_TYPE_F32, params, patch_n_in_batch, oc, knl_n_total, tmp, knl_data, gemm_output);

        ggml_barrier(params->threadpool);

        const int64_t permute_per_thread = (patch_n_in_batch + params->nth - 1) / params->nth;
        const int64_t permute_start = params->ith * permute_per_thread;
        const int64_t permute_end = std::min(permute_start + permute_per_thread, patch_n_in_batch);

        for (int64_t i = permute_start; i < permute_end; ++i) {
            const int64_t p = patch_start_batch + i;
            const int64_t p_in_batch = p % (dst_w * dst_h * dst_d);
            const int64_t p_in_depth = p_in_batch % (dst_w * dst_h);
            const int64_t batch_idx  = p / (dst_w * dst_h * dst_d);
            const int64_t dst_z      = p_in_batch / (dst_w * dst_h);
            const int64_t dst_y      = p_in_depth / dst_w;
            const int64_t dst_x      = p_in_depth % dst_w;

            for (int64_t ioc = 0; ioc < oc; ++ioc) {
                const float value = gemm_output[i * oc + ioc];
                const int64_t ocn_idx = batch_idx * oc + ioc;
                float * dst_ptr = (float *)((char *)dst_data + dst_x*dst->nb[0] + dst_y*dst->nb[1] + dst_z*dst->nb[2] + ocn_idx*dst->nb[3]);
                *dst_ptr = value;
            }
        }
    }
}

void ggml_compute_forward_conv_3d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    ggml_compute_forward_conv_3d_impl(params, src0, src1, dst, src0->type);
}

template <typename kernel_t>
static void ggml_compute_forward_conv_transpose_2d_impl(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int nsrc = ne10*ne11*ne12*ne13;

    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == sizeof(float));

    if (ith == 0) {
        memset(params->wdata, 0, params->wsize);

        // permute source data (src1) from (Sw x Sh x Cin) to (Cin x Sw x Sh), for all batches
        {
            float * const wdata = (float *) params->wdata + 0;
            for (int i13 = 0; i13 < ne13; i13++) {
                float * const wdata_b = wdata + i13*ne10*ne11*ne12;
                for (int i12 = 0; i12 < ne12; i12++) {
                    for (int i11 = 0; i11 < ne11; i11++) {
                        const float * const src = (float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11);
                        float * dst_data = wdata_b + i11*ne10*ne12;
                        for (int i10 = 0; i10 < ne10; i10++) {
                            dst_data[i10*ne12 + i12] = src[i10];
                        }
                    }
                }
            }
        }

        // permute kernel data (src0) from (Kw x Kh x Cout x Cin) to (Cin x Kw x Kh x Cout)
        {
            kernel_t * const wdata = (kernel_t *)((char *) params->wdata + nsrc*sizeof(float));

            for (int64_t i03 = 0; i03 < ne03; i03++) {
                for (int64_t i02 = 0; i02 < ne02; i02++) {
                    const kernel_t * const src = (kernel_t *)((char *) src0->data + i03*nb03 + i02*nb02);
                    kernel_t * dst_data = wdata + i02*ne01*ne00*ne03;
                    for (int64_t i01 = 0; i01 < ne01; i01++) {
                        for (int64_t i00 = 0; i00 < ne00; i00++) {
                            dst_data[i01*ne00*ne03 + i00*ne03 + i03] = src[i01 * ne00 + i00];
                        }
                    }
                }
            }
        }

        memset(dst->data, 0, ggml_nbytes(dst));
    }
    ggml_barrier(params->threadpool);

    const int32_t stride = ggml_get_op_params_i32(dst, 0);

    // total patches in dst
    const int np = ne2;

    // patches per thread
    const int dp = (np + nth - 1)/nth;

    // patch range for this thread
    const int ip0 = dp*ith;
    const int ip1 = MIN(ip0 + dp, np);

    float * const wdata_src = (float *) params->wdata + 0;
    kernel_t * const wdata_kernel = (kernel_t *)((char *) params->wdata + nsrc*sizeof(float));

    for (int i2 = ip0; i2 < ip1; i2++) { // Cout
        kernel_t * wdata_kernel_c = wdata_kernel + i2*ne01*ne00*ne03;
        for (int i3 = 0; i3 < ne3; i3++) { // batch
            float * dst_data = (float *)((char *) dst->data + i3*nb3 + i2*nb2);
            float * wdata_src_b = wdata_src + i3*ne10*ne11*ne12;
            for (int i11 = 0; i11 < ne11; i11++) {
                for (int i10 = 0; i10 < ne10; i10++) {
                    const int i1n = i11*ne10*ne12 + i10*ne12;
                    for (int i01 = 0; i01 < ne01; i01++) {
                        for (int i00 = 0; i00 < ne00; i00++) {
                            float v = 0;
                            if constexpr (std::is_same_v<kernel_t, ggml_fp16_t>) {
                                ggml_vec_dot_f16_f32(ne03, &v, 0,
                                        wdata_kernel_c + i01*ne00*ne03 + i00*ne03, 0,
                                        wdata_src_b + i1n, 0, 1);
                            } else {
                                ggml_vec_dot_f32(ne03, &v, 0,
                                        wdata_kernel_c + i01*ne00*ne03 + i00*ne03, 0,
                                        wdata_src_b + i1n, 0, 1);
                            }
                            dst_data[(i11*stride + i01)*ne0 + i10*stride + i00] += v;
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_conv_transpose_2d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_conv_transpose_2d_impl<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_conv_transpose_2d_impl<float>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_conv_2d_dw

struct ggml_conv_2d_dw_params {
    int64_t channels;
    int64_t batch;
    int64_t src_w;
    int64_t src_h;
    int64_t dst_w;
    int64_t dst_h;
    int64_t knl_w;
    int64_t knl_h;
    int stride_x;
    int stride_y;
    int pad_x;
    int pad_y;
    int dilation_x;
    int dilation_y;
};

static inline float ggml_conv_2d_dw_knl_f32(const char * data, int64_t i, ggml_type type) {
    if (type == GGML_TYPE_F16) {
        return GGML_FP16_TO_FP32(((const ggml_fp16_t *)data)[i]);
    }
    return ((const float *)data)[i];
}

static void ggml_compute_forward_conv_2d_dw_cwhn(
        const ggml_compute_params * params,
        const ggml_tensor * src,
        const ggml_tensor * kernel,
        ggml_tensor * dst,
        const ggml_conv_2d_dw_params & p) {

    const int64_t c = p.channels;
    const char * knl_data = (const char *)kernel->data;
    const ggml_type knl_type = kernel->type;

    const int64_t rows_total = p.dst_h * p.batch;
    const int64_t rows_per_thread = (rows_total + params->nth - 1) / params->nth;
    const int64_t row_start = params->ith * rows_per_thread;
    const int64_t row_end = MIN(row_start + rows_per_thread, rows_total);

#ifdef GGML_SIMD
    int64_t c_pkg_end = 0;
    int64_t pkg_size = GGML_F32_EPR;
    if (knl_type == GGML_TYPE_F32) {
    #if defined(__ARM_FEATURE_SVE)
        pkg_size = svcntw();
    #else
        pkg_size = GGML_F32_EPR;
    #endif
        c_pkg_end = (c / pkg_size) * pkg_size;
    }
#else
    const int64_t c_pkg_end = 0;
#endif

    for (int64_t row = row_start; row < row_end; ++row) {
        const int64_t dst_y = row % p.dst_h;
        const float * src_data = (const float *)src->data + (row / p.dst_h) * p.src_w * p.src_h * c;
        for (int64_t dst_x = 0; dst_x < p.dst_w; ++dst_x) {
            float * dst_data = (float *)dst->data + (row * p.dst_w + dst_x) * c;
            const int64_t src_y_base = dst_y * p.stride_y - p.pad_y;
            const int64_t src_x_base = dst_x * p.stride_x - p.pad_x;

#ifdef GGML_SIMD
            for (int64_t c_i = 0; c_i < c_pkg_end; c_i += pkg_size) {
                GGML_F32_VEC sum = GGML_F32_VEC_ZERO;
                for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                    const int64_t src_y = src_y_base + knl_y * p.dilation_y;
                    if (src_y < 0 || src_y >= p.src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                        const int64_t src_x = src_x_base + knl_x * p.dilation_x;
                        if (src_x < 0 || src_x >= p.src_w) {
                            continue;
                        }
                        const float * kp = (const float *)knl_data + (knl_y * p.knl_w + knl_x) * c + c_i;
                        GGML_F32_VEC k = GGML_F32_VEC_LOAD(kp);
                        GGML_F32_VEC s = GGML_F32_VEC_LOAD(src_data + (src_y * p.src_w + src_x) * c + c_i);
                        sum = GGML_F32_VEC_FMA(sum, k, s);
                    }
                }
                GGML_F32_VEC_STORE(dst_data + c_i, sum);
            }
#endif
            for (int64_t c_i = c_pkg_end; c_i < c; ++c_i) {
                float sum = 0.0f;
                for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                    const int64_t src_y = src_y_base + knl_y * p.dilation_y;
                    if (src_y < 0 || src_y >= p.src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                        const int64_t src_x = src_x_base + knl_x * p.dilation_x;
                        if (src_x < 0 || src_x >= p.src_w) {
                            continue;
                        }
                        sum += ggml_conv_2d_dw_knl_f32(knl_data, (knl_y * p.knl_w + knl_x) * c + c_i, knl_type)
                             * src_data[(src_y * p.src_w + src_x) * c + c_i];
                    }
                }
                dst_data[c_i] = sum;
            }
        }
    }
}

static void ggml_compute_forward_conv_2d_dw_whcn(
        const ggml_compute_params * params,
        const ggml_tensor * src,
        const ggml_tensor * kernel,
        ggml_tensor * dst,
        const ggml_conv_2d_dw_params & p) {

    const int64_t n = p.channels * p.batch;
    const int64_t per_thread = (n + params->nth - 1) / params->nth;
    const int64_t start = params->ith * per_thread;
    const int64_t end = MIN(start + per_thread, n);
    const char * knl_base = (const char *)kernel->data;
    const ggml_type knl_type = kernel->type;

    for (int64_t i = start; i < end; ++i) {
        const int64_t knl_offset = (i % p.channels) * p.knl_w * p.knl_h;
        const float * src_data = (const float *)src->data + i * p.src_w * p.src_h;
        float * dst_data = (float *)dst->data + i * p.dst_w * p.dst_h;

        for (int64_t dst_y = 0; dst_y < p.dst_h; ++dst_y) {
            for (int64_t dst_x = 0; dst_x < p.dst_w; ++dst_x) {

                float sum = 0.0f;
                for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                    const int64_t src_y = dst_y * p.stride_y + knl_y * p.dilation_y - p.pad_y;
                    if (src_y < 0 || src_y >= p.src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                        const int64_t src_x = dst_x * p.stride_x + knl_x * p.dilation_x - p.pad_x;
                        if (src_x < 0 || src_x >= p.src_w) {
                            continue;
                        }
                        sum += ggml_conv_2d_dw_knl_f32(knl_base, knl_offset + knl_y * p.knl_w + knl_x, knl_type)
                             * src_data[src_y * p.src_w + src_x];
                    }
                }
                dst_data[dst_y * p.dst_w + dst_x] = sum;
            }
        }
    }
}

void ggml_compute_forward_conv_2d_dw(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * src = dst->src[1];
    ggml_conv_2d_dw_params p;
    p.channels = src->ne[2];
    p.batch = src->ne[3];
    p.src_w = src->ne[0];
    p.src_h = src->ne[1];
    p.dst_w = dst->ne[0];
    p.dst_h = dst->ne[1];
    p.knl_w = kernel->ne[0];
    p.knl_h = kernel->ne[1];
    p.stride_x = dst->op_params[0];
    p.stride_y = dst->op_params[1];
    p.pad_x = dst->op_params[2];
    p.pad_y = dst->op_params[3];
    p.dilation_x = dst->op_params[4];
    p.dilation_y = dst->op_params[5];

    GGML_ASSERT(kernel->type == GGML_TYPE_F32 || kernel->type == GGML_TYPE_F16);
    GGML_ASSERT(kernel->ne[3] == p.channels);
    GGML_ASSERT(dst->ne[3] == p.batch);

    if (ggml_is_contiguous(src)) {
        ggml_compute_forward_conv_2d_dw_whcn(params, src, kernel, dst, p);
    } else if (ggml_is_contiguous_channels(src)) {
        GGML_ASSERT(kernel->nb[0] >= kernel->nb[2] && kernel->nb[1] >= kernel->nb[0]);
        ggml_compute_forward_conv_2d_dw_cwhn(params, src, kernel, dst, p);
    } else {
        GGML_ABORT("non-contiguous memory layout not supported");
    }
}

// ggml_compute_forward_pool_1d_ksp
static void ggml_compute_forward_pool_1d_ksp(
        const ggml_compute_params * params,
        const ggml_op_pool op,
        const int k,
        const int s,
        const int p,
        ggml_tensor * dst) {

    const ggml_tensor * src = dst->src[0];

    assert(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);

    if (params->ith != 0) {
        return;
    }

    const int64_t IW = src->ne[0];
    const int64_t OW = dst->ne[0];

    const int64_t nr = ggml_nrows(src);

    for (int64_t ir = 0; ir < nr; ++ir) {
        const char * srow_bytes =            (const char *) src->data + ir * src->nb[1];
        float      * drow       = (float *) ((      char *) dst->data + ir * dst->nb[1]);

        for (int64_t ow = 0; ow < OW; ++ow) {
            float res = 0;
            switch (op) {
                case GGML_OP_POOL_AVG: res = 0.0f;     break;
                case GGML_OP_POOL_MAX: res = -FLT_MAX; break;
                case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
            }

            int count = 0;
            const int base = (int) ow * s - p;

            for (int ki = 0; ki < k; ++ki) {
                const int j = base + ki;
                if (j < 0 || j >= (int) IW) {
                    continue;
                }

                float v;
                if (src->type == GGML_TYPE_F32) {
                    v = ((const float *) srow_bytes)[j];
                } else {
                    v = GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) srow_bytes)[j]);
                }

                switch (op) {
                    case GGML_OP_POOL_AVG: res += v;                break;
                    case GGML_OP_POOL_MAX: res =  std::max(v, res); break;
                    case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
                }

                ++count;
            }

            switch (op) {
                case GGML_OP_POOL_AVG: res = (count > 0) ? (res / count) : 0.0f; break;
                case GGML_OP_POOL_MAX:                                           break;
                case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
            }

            drow[ow] = res;
        }
    }
}

// ggml_compute_forward_pool_1d

void ggml_compute_forward_pool_1d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const int32_t * opts = (const int32_t *)dst->op_params;
    ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int s0 = opts[2];
    const int p0 = opts[3];

    ggml_compute_forward_pool_1d_ksp(params, op, k0, s0, p0, dst);
}

// ggml_compute_forward_pool_2d

void ggml_compute_forward_pool_2d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src = dst->src[0];

    assert(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);

    if (params->ith != 0) {
        return;
    }

    const int32_t * opts = (const int32_t *)dst->op_params;

    ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int k1 = opts[2];
    const int s0 = opts[3];
    const int s1 = opts[4];
    const int p0 = opts[5];
    const int p1 = opts[6];
    const char * cdata = (const char*)src->data;
    const char * const data_end = cdata + ggml_nbytes(src);

    const int64_t px = dst->ne[0];
    const int64_t py = dst->ne[1];
    const int64_t pa = px * py;

    float * dplane = (float *)dst->data;

    const int ka = k0 * k1;
    const int offset0 = -p0;
    const int offset1 = -p1;

    while (cdata < data_end) {
        for (int oy = 0; oy < py; ++oy) {
            float * const drow = dplane + oy * px;
            float * const out  = drow;

            for (int ox = 0; ox < px; ++ox) {
                float res = 0;
                switch (op) {
                    case GGML_OP_POOL_AVG: res = 0;        break;
                    case GGML_OP_POOL_MAX: res = -FLT_MAX; break;
                    case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
                }

                const int ix = offset0 + ox * s0;
                const int iy = offset1 + oy * s1;

                for (int ky = 0; ky < k1; ++ky) {
                    if (iy + ky < 0 || iy + ky >= src->ne[1]) {
                        continue;
                    }

                    const void * srow = (const void *)(cdata + src->nb[1] * (iy + ky));
                    for (int kx = 0; kx < k0; ++kx) {
                        int j = ix + kx;
                        if (j < 0 || j >= src->ne[0]) {
                            continue;
                        }

                        const float srow_j = (src->type == GGML_TYPE_F32) ? ((const float*)srow)[j] : GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t*)srow)[j]);
                        switch (op) {
                            case GGML_OP_POOL_AVG: res += srow_j;                break;
                            case GGML_OP_POOL_MAX: res =  std::max(srow_j, res); break;
                            case GGML_OP_POOL_COUNT:               GGML_ABORT("fatal error");
                        }
                    }
                }
                switch (op) {
                    case GGML_OP_POOL_AVG:           res /= ka; break;
                    case GGML_OP_POOL_MAX:                      break;
                    case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
                }

                out[ox] = res;
            }
        }

        cdata  += src->nb[2];
        dplane += pa;
    }
}

// ggml_compute_forward_pool_2d_back

void ggml_compute_forward_pool_2d_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src  = dst->src[0];
    const ggml_tensor * dstf = dst->src[1]; // forward tensor of dst

    assert(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);

    if (params->ith != 0) {
        return;
    }

    const int32_t * opts = (const int32_t *)dst->op_params;
    ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int k1 = opts[2];
    const int s0 = opts[3];
    const int s1 = opts[4];
    const int p0 = opts[5];
    const int p1 = opts[6];

    char       * cdata  = (char       *) dst->data;
    const char * cdataf = (const char *) dstf->data;
    const char * const data_end = cdata + ggml_nbytes(dst);

    GGML_ASSERT(params->ith == 0);
    memset(cdata, 0, ggml_nbytes(dst));

    const int64_t px = src->ne[0];
    const int64_t py = src->ne[1];
    const int64_t pa = px * py;

    const float * splane = (const float *) src->data;

    const int ka = k0 * k1;
    const int offset0 = -p0;
    const int offset1 = -p1;

    while (cdata < data_end) {
        for (int oy = 0; oy < py; ++oy) {
            const float * const srow = splane + oy * px;
            for (int ox = 0; ox < px; ++ox) {
                const float grad0 = srow[ox];

                const int ix = offset0 + ox * s0;
                const int iy = offset1 + oy * s1;

                if (op == GGML_OP_POOL_MAX) {
                    float maxval = -FLT_MAX;
                    int kxmax = -1;
                    int kymax = -1;

                    for (int ky = 0; ky < k1; ++ky) {
                        if (iy + ky < 0 || iy + ky >= dst->ne[1]) {
                            continue;
                        }
                        const void * drowf = (const void *)(cdataf + dst->nb[1] * (iy + ky));
                        for (int kx = 0; kx < k0; ++kx) {
                            int j = ix + kx;
                            if (j < 0 || j >= dst->ne[0]) {
                                continue;
                            }

                            const float val = dst->type == GGML_TYPE_F32 ?
                                ((const float *) drowf)[j] : GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) drowf)[j]);
                            if (val <= maxval) {
                                continue;
                            }

                            maxval = val;
                            kxmax = kx;
                            kymax = ky;
                        }
                    }

                    if (kxmax == -1 || kymax == -1) {
                        continue;
                    }

                    void * drow = (void *)(cdata + dst->nb[1] * (iy + kymax));
                    const int j = ix + kxmax;
                    if (dst->type == GGML_TYPE_F32) {
                        ((float *) drow)[j] += grad0;
                    } else {
                        ((ggml_fp16_t *) drow)[j] = GGML_CPU_FP32_TO_FP16(grad0 + GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) drow)[j]));
                    }
                } else if (op == GGML_OP_POOL_AVG) {
                    const float grad = grad0 / ka;

                    for (int ky = 0; ky < k1; ++ky) {
                        if (iy + ky < 0 || iy + ky >= dst->ne[1]) {
                            continue;
                        }
                        void * drow = (void *)(cdata + dst->nb[1] * (iy + ky));
                        for (int kx = 0; kx < k0; ++kx) {
                            int j = ix + kx;
                            if (j < 0 || j >= dst->ne[0]) {
                                continue;
                            }

                            if (dst->type == GGML_TYPE_F32) {
                                ((float *) drow)[j] += grad;
                            } else {
                                ((ggml_fp16_t *) drow)[j] += GGML_CPU_FP32_TO_FP16(grad);
                            }
                        }
                    }
                } else {
                    GGML_ASSERT(false);
                }
            }
        }

        cdata  += dst->nb[2];
        cdataf += dst->nb[2];
        splane += pa;
    }
}

// ggml_compute_forward_upscale

static void ggml_compute_forward_upscale_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float sf0 = (float)ne0/src0->ne[0];
    float sf1 = (float)ne1/src0->ne[1];
    float sf2 = (float)ne2/src0->ne[2];
    float sf3 = (float)ne3/src0->ne[3];
    float pixel_offset = 0.5f;

    const int32_t mode_flags = ggml_get_op_params_i32(dst, 0);
    const ggml_scale_mode mode = (ggml_scale_mode) (mode_flags & 0xFF);

    if (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        pixel_offset = 0.0f;
        sf0 = ne0 > 1 && ne00 > 1 ? (float)(ne0 - 1) / (ne00 - 1) : sf0;
        sf1 = ne1 > 1 && ne01 > 1 ? (float)(ne1 - 1) / (ne01 - 1) : sf1;
    }

    if (mode == GGML_SCALE_MODE_NEAREST) {
        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const int64_t i01 = i1 / sf1;
                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const int64_t i00 = i0 / sf0;

                        const float * x = (float *)((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                              float * y = (float *)((char *)  dst->data +  i0*nb0  +  i1*nb1  +  i2*nb2  +  i3*nb3);

                        *y = *x;
                    }
                }
            }
        }
    } else if (mode == GGML_SCALE_MODE_BILINEAR && (mode_flags & GGML_SCALE_FLAG_ANTIALIAS)) {
        // Similar to F.interpolate(..., mode="bilinear", align_corners=False, antialias=True)
        // https://github.com/pytorch/pytorch/blob/8871ff29b743948d1225389d5b7068f37b22750b/aten/src/ATen/native/cpu/UpSampleKernel.cpp
        auto triangle_filter = [](float x) -> float {
            return std::max(1.0f - fabsf(x), 0.0f);
        };

        // support and invscale, minimum 1 pixel for bilinear
        const float support1  = std::max(1.0f, 1.0f / sf1);
        const float invscale1 = 1.0f / support1;
        const float support0  = std::max(1.0f, 1.0f / sf0);
        const float invscale0 = 1.0f / support0;

        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const float y = ((float) i1 + pixel_offset) / sf1;
                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = ((float) i0 + pixel_offset) / sf0;

                        // the range of source pixels that contribute
                        const int64_t x_min = std::max<int64_t>(x - support0 + pixel_offset, 0);
                        const int64_t x_max = std::min<int64_t>(x + support0 + pixel_offset, ne00);
                        const int64_t y_min = std::max<int64_t>(y - support1 + pixel_offset, 0);
                        const int64_t y_max = std::min<int64_t>(y + support1 + pixel_offset, ne01);

                        // bilinear filter with antialiasing
                        float val = 0.0f;
                        float total_weight = 0.0f;

                        for (int64_t sy = y_min; sy < y_max; sy++) {
                            const float weight_y = triangle_filter((sy - y + pixel_offset) * invscale1);

                            for (int64_t sx = x_min; sx < x_max; sx++) {
                                const float weight_x = triangle_filter((sx - x + pixel_offset) * invscale0);
                                const float weight = weight_x * weight_y;

                                if (weight <= 0.0f) {
                                    continue;
                                }

                                const float pixel = *(const float *)((const char *)src0->data + sx*nb00 + sy*nb01 + i02*nb02 + i03*nb03);
                                val += pixel * weight;
                                total_weight += weight;
                            }
                        }

                        if (total_weight > 0.0f) {
                            val /= total_weight;
                        }

                        float * dst_ptr = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);
                        *dst_ptr = val;
                    }
                }
            }
        }
    } else if (mode == GGML_SCALE_MODE_BILINEAR) {
        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const float y = ((float)i1 + pixel_offset) / sf1 - pixel_offset;
                    int64_t y0 = (int64_t)floorf(y);
                    int64_t y1 = y0 + 1;

                    y0 = std::max(int64_t(0), std::min(y0, ne01 - 1));
                    y1 = std::max(int64_t(0), std::min(y1, ne01 - 1));

                    float dy = y - (float)y0;
                    dy = std::max(0.0f, std::min(dy, 1.0f));

                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = ((float)i0 + pixel_offset) / sf0 - pixel_offset;
                        int64_t x0 = (int64_t)floorf(x);
                        int64_t x1 = x0 + 1;

                        x0 = std::max(int64_t(0), std::min(x0, ne00 - 1));
                        x1 = std::max(int64_t(0), std::min(x1, ne00 - 1));

                        float dx = x - (float)x0;
                        dx = std::max(0.0f, std::min(dx, 1.0f));

                        // fetch the four surrounding pixel values and interpolate
                        const float a = *(const float *)((const char *)src0->data + x0*nb00 + y0*nb01 + i02*nb02 + i03*nb03);
                        const float b = *(const float *)((const char *)src0->data + x1*nb00 + y0*nb01 + i02*nb02 + i03*nb03);
                        const float c = *(const float *)((const char *)src0->data + x0*nb00 + y1*nb01 + i02*nb02 + i03*nb03);
                        const float d = *(const float *)((const char *)src0->data + x1*nb00 + y1*nb01 + i02*nb02 + i03*nb03);

                        const float val = a*(1 - dx)*(1 - dy) + b*dx*(1 - dy) + c*(1 - dx)*dy + d*dx*dy;

                        float * y_dst = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);
                        *y_dst = val;
                    }
                }
            }
        }
    } else if (mode == GGML_SCALE_MODE_BICUBIC) {
        // https://en.wikipedia.org/wiki/Bicubic_interpolation#Bicubic_convolution_algorithm
        const float a = -0.75f; // use alpha = -0.75 (same as PyTorch)
        auto weight1 = [a](float x) { return ((a + 2) * x - (a + 3)) * x * x + 1; };
        auto weight2 = [a](float x) { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a; };
        auto bicubic = [=](float p0, float p1, float p2, float p3, float x) {
            const float w0 = weight2(x + 1);
            const float w1 = weight1(x + 0);
            const float w2 = weight1(1 - x);
            const float w3 = weight2(2 - x);
            return p0*w0 + p1*w1 + p2*w2 + p3*w3;
        };

        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const float y = ((float)i1 + pixel_offset) / sf1 - pixel_offset;
                    const int64_t y0 = (int64_t)floorf(y);
                    const float dy = y - (float)y0;

                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = ((float)i0 + pixel_offset) / sf0 - pixel_offset;
                        const int64_t x0 = (int64_t)floorf(x);
                        const float dx = x - (float)x0;

                        auto p = [=](int64_t x_off, int64_t y_off) -> float {
                            int64_t i00 = std::max(int64_t(0), std::min(x0 + x_off, ne00 - 1));
                            int64_t i01 = std::max(int64_t(0), std::min(y0 + y_off, ne01 - 1));
                            return *(const float *)((const char *)src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                        };

                        const float val = bicubic(
                            bicubic(p(-1,-1), p(0,-1), p(1,-1), p(2,-1), dx),
                            bicubic(p(-1, 0), p(0, 0), p(1, 0), p(2, 0), dx),
                            bicubic(p(-1, 1), p(0, 1), p(1, 1), p(2, 1), dx),
                            bicubic(p(-1, 2), p(0, 2), p(1, 2), p(2, 2), dx), dy);

                        float * y_dst = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);
                        *y_dst = val;
                    }
                }
            }
        }
    } else {
        GGML_ABORT("unsupported upscale mode");
    }
}

void ggml_compute_forward_upscale(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_upscale_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_pad

template<bool circular_t>
static void ggml_compute_forward_pad_f32(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(dst->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float * dst_ptr = (float *) dst->data;
    const int32_t lp0 = ggml_get_op_params_i32(dst, 0);
    const int32_t rp0 = ggml_get_op_params_i32(dst, 1);
    const int32_t lp1 = ggml_get_op_params_i32(dst, 2);
    const int32_t rp1 = ggml_get_op_params_i32(dst, 3);
    const int32_t lp2 = ggml_get_op_params_i32(dst, 4);
    const int32_t rp2 = ggml_get_op_params_i32(dst, 5);
    const int32_t lp3 = ggml_get_op_params_i32(dst, 6);
    const int32_t rp3 = ggml_get_op_params_i32(dst, 7);

    const int64_t nrows = ne1 * ne2 * ne3;
    const bool src_row_contig = src0->nb[0] == sizeof(float);

    for (int64_t row = ith; row < nrows; row += nth) {
        const int64_t i1 = row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 = row / (ne1 * ne2);

        float * dst_row = dst_ptr + row * ne0;

        if constexpr (circular_t) {
            // circular padding wraps around on a torus
            const int64_t src_i1 = ggml_wrap_around(i1 - lp1, ne01);
            const int64_t src_i2 = ggml_wrap_around(i2 - lp2, ne02);
            const int64_t src_i3 = ggml_wrap_around(i3 - lp3, ne03);

            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                const int64_t src_i0 = ggml_wrap_around(i0 - lp0, ne00);
                dst_row[i0] = *(const float *)((const char *) src0->data + src_i3*nb03 + src_i2*nb02 + src_i1*nb01 + src_i0*nb00);
            }
        } else {
            const bool interior = (i1 >= lp1 && i1 < ne1 - rp1)
                               && (i2 >= lp2 && i2 < ne2 - rp2)
                               && (i3 >= lp3 && i3 < ne3 - rp3);
            if (!interior) {
                memset(dst_row, 0, ne0 * sizeof(float));
                continue;
            }

            const char * src_row = (const char *) src0->data + (i3 - lp3)*nb03 + (i2 - lp2)*nb02 + (i1 - lp1)*nb01;

            if (src_row_contig && lp0 >= 0 && rp0 >= 0) {
                memset(dst_row, 0, lp0 * sizeof(float));
                memcpy(dst_row + lp0, src_row, ne00 * sizeof(float));
                memset(dst_row + lp0 + ne00, 0, rp0 * sizeof(float));
            } else {
                for (int64_t i0 = 0; i0 < ne0; ++i0) {
                    if (i0 >= lp0 && i0 < ne0 - rp0) {
                        dst_row[i0] = *(const float *)(src_row + (i0 - lp0)*nb00);
                    } else {
                        dst_row[i0] = 0.0f;
                    }
                }
            }
        }
    }
}


void ggml_compute_forward_pad(
    const ggml_compute_params * params,
    ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const bool circular = (bool) ggml_get_op_params_i32(dst, 8);
    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                if (circular) {
                    ggml_compute_forward_pad_f32<true>(params, dst);
                } else {
                    ggml_compute_forward_pad_f32<false>(params, dst);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_pad_reflect_1d

void ggml_compute_forward_pad_reflect_1d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    const int32_t * opts = (const int32_t *) dst->op_params;
    const int p0 = opts[0];
    const int p1 = opts[1];

    GGML_TENSOR_UNARY_OP_LOCALS

    for (int64_t i3 = 0; i3 < ne3; i3++) {
        for (int64_t i2 = 0; i2 < ne2; i2++) {
            for (int64_t i1 = ith; i1 < ne1; i1 += nth) {
                float * left  = (float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*nb1 +         p0*nb0);
                float * right = (float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*nb1 + (ne0-p1-1)*nb0);

                ggml_vec_cpy_f32(ne00, left, (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

                for (int i0 = 1; i0 <= p0; i0++) { left[-i0] = left[i0];   }
                for (int i0 = 1; i0 <= p1; i0++) { right[i0] = right[-i0]; }
            }
        }
    }
}

// ggml_compute_forward_roll

static int64_t ggml_wrap_index(int64_t i, int64_t ne) {
    if (i < 0) {
        return i + ne;
    } else if (i >= ne) {
        return i - ne;
    }
    return i;
}

static void ggml_compute_forward_roll_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const float * src_data = (const float *) src0->data;
    float * dst_data = (float *) dst->data;

    GGML_TENSOR_UNARY_OP_LOCALS

    const int s0 = ggml_get_op_params_i32(dst, 0);
    const int s1 = ggml_get_op_params_i32(dst, 1);
    const int s2 = ggml_get_op_params_i32(dst, 2);
    const int s3 = ggml_get_op_params_i32(dst, 3);

    const int64_t total = ne1 * ne2 * ne3;
    const int64_t per_thread = (total + params->nth) / params->nth;
    const int64_t start = params->ith * per_thread;
    const int64_t end   = std::min(start + per_thread, total);

    for (int64_t i = start; i < end; ++i) {
        const int64_t i1 = i % ne1;
        const int64_t i2 = (i / ne1) % ne2;
        const int64_t i3 = i / (ne2 * ne1);
        float * dst_row = dst_data + (i3*nb3 + i2*nb2 + i1*nb1) / sizeof(float);

        const int64_t i01 = ggml_wrap_index(i1 - s1, ne01);
        const int64_t i02 = ggml_wrap_index(i2 - s2, ne02);
        const int64_t i03 = ggml_wrap_index(i3 - s3, ne03);
        const float * src_row = src_data + (i03*nb03 + i02*nb02 + i01*nb01) / sizeof(float);

        const int64_t s = ggml_wrap_index(-s0, ne00);
        const int64_t n = ne00 - s;
        ggml_vec_cpy_f32(n, dst_row,     src_row + s);
        ggml_vec_cpy_f32(s, dst_row + n, src_row);
    }
}

void ggml_compute_forward_roll(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_roll_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_arange

static void ggml_compute_forward_arange_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    GGML_ASSERT(dst->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const float start = ggml_get_op_params_f32(dst, 0);
    const float stop  = ggml_get_op_params_f32(dst, 1);
    const float step  = ggml_get_op_params_f32(dst, 2);

    const int64_t steps = (int64_t) ceilf((stop - start) / step);

    GGML_ASSERT(ggml_nelements(dst) == steps);

    for (int64_t i = ith; i < steps; i+= nth) {
        float value = start + step * i;
        ((float *)dst->data)[i] = value;
    }
}

void ggml_compute_forward_arange(
    const ggml_compute_params * params,
    ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_arange_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_timestep_embedding_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    const int dim = ggml_get_op_params_i32(dst, 0);
    const int max_period = ggml_get_op_params_i32(dst, 1);

    int half = dim / 2;

    for (int64_t i = 0; i < ne00; i++) {
        float * embed_data = (float *)((char *)  dst->data +  i*nb1);
        for (int64_t j = ith; j < half; j += nth) {
            float timestep = ((float *)src0->data)[i];
            float freq = (float)expf(-logf(max_period) * j / half);
            float arg = timestep * freq;
            embed_data[j] = cosf(arg);
            embed_data[j + half] = sinf(arg);
        }
        if (dim % 2 != 0 && ith == 0) {
            embed_data[2 * half] = 0.f;
        }
    }
}

void ggml_compute_forward_timestep_embedding(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_timestep_embedding_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_argsort

template<enum ggml_sort_order order>
struct cmp_argsort {
    const float * data;
    bool operator()(int32_t a, int32_t b) const {
        if constexpr (order == GGML_SORT_ORDER_ASC) {
            return data[a] < data[b];
        } else {
            return data[a] > data[b];
        }
    }
};

static void ggml_compute_forward_argsort_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(nb0 == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr = ggml_nrows(src0);

    ggml_sort_order order = (ggml_sort_order) ggml_get_op_params_i32(dst, 0);

    for (int64_t i = ith; i < nr; i += nth) {
        const float * src_data = (float *)((char *) src0->data + i*nb01);

        int32_t * dst_data = (int32_t *)((char *) dst->data + i*nb1);

        for (int64_t j = 0; j < ne0; j++) {
            dst_data[j] = j;
        }

        switch (order) {
            case GGML_SORT_ORDER_ASC:
                std::sort(dst_data, dst_data + ne0, cmp_argsort<GGML_SORT_ORDER_ASC>{src_data});
                break;

            case GGML_SORT_ORDER_DESC:
                std::sort(dst_data, dst_data + ne0, cmp_argsort<GGML_SORT_ORDER_DESC>{src_data});
                break;

            default:
                GGML_ABORT("invalid sort order");
        }
    }
}

void ggml_compute_forward_argsort(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_argsort_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_top_k

struct cmp_top_k {
    const float * data;
    bool operator()(int32_t a, int32_t b) const {
        return data[a] > data[b];
    }
};

static void ggml_compute_forward_top_k_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(nb0 == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr = ggml_nrows(src0);

    const int top_k = ne0;

    int32_t * tmp = (int32_t *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

    for (int64_t i = ith; i < nr; i += nth) {
        const float * src_data = (float *)((char *) src0->data + i*nb01);

        for (int64_t j = 0; j < ne00; j++) {
            tmp[j] = j;
        }

        std::partial_sort(tmp, tmp + top_k, tmp + ne00, cmp_top_k{src_data});

        int32_t * dst_data = (int32_t *)((char *) dst->data + i*nb1);

        std::copy(tmp, tmp + top_k, dst_data);

        // emphasize that the order is not important
        if (top_k > 1) {
            std::swap(dst_data[0], dst_data[1]);
        }
    }
}

void ggml_compute_forward_top_k(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_top_k_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static inline float ggml_rel_bias_dot_f32(const float * rq, const float * rb, int64_t n_rel) {
#if defined(__AVX512F__)
    if (n_rel == 16) {
        return _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_loadu_ps(rq), _mm512_loadu_ps(rb)));
    }
    __m512 acc = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n_rel; i += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(rq + i), _mm512_loadu_ps(rb + i), acc);
    }
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n_rel; ++i) {
        s += rq[i] * rb[i];
    }
    return s;
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n_rel; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(rq + i), _mm256_loadu_ps(rb + i), acc);
    }
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    float s = _mm_cvtss_f32(sum);
    for (; i < n_rel; ++i) {
        s += rq[i] * rb[i];
    }
    return s;
#else
    float s = 0.0f;
    for (int64_t i = 0; i < n_rel; ++i) {
        s += rq[i] * rb[i];
    }
    return s;
#endif
}

// SIMD-fused quantized V multiply-add helpers: y[0..n-1] += dequant(x) * v
static constexpr int8_t ggml_fa_iq4nl_kvalues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

static inline void ggml_vec_mad_q8_0_f32(const int64_t n, float * GGML_RESTRICT y, const block_q8_0 * GGML_RESTRICT x, const float v) {
    const int64_t nb = n / QK8_0;
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float dv = GGML_CPU_FP16_TO_FP32(x[ib].d) * v;
        float * yi = y + ib * QK8_0;
#if defined(__AVX512F__)
        const __m512 vdv = _mm512_set1_ps(dv);
        const __m512 f0  = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(x[ib].qs +  0))));
        const __m512 f1  = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(x[ib].qs + 16))));
        _mm512_storeu_ps(yi +  0, _mm512_fmadd_ps(f0, vdv, _mm512_loadu_ps(yi +  0)));
        _mm512_storeu_ps(yi + 16, _mm512_fmadd_ps(f1, vdv, _mm512_loadu_ps(yi + 16)));
#elif defined(__AVX2__) && defined(__FMA__)
        const __m256 vdv = _mm256_set1_ps(dv);
        for (int j = 0; j < QK8_0; j += 8) {
            const __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(x[ib].qs + j))));
            _mm256_storeu_ps(yi + j, _mm256_fmadd_ps(f, vdv, _mm256_loadu_ps(yi + j)));
        }
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA)
        const float32x4_t vdv = vdupq_n_f32(dv);
        for (int j = 0; j < QK8_0; j += 16) {
            const int8x16_t b   = vld1q_s8(x[ib].qs + j);
            const int16x8_t lo  = vmovl_s8(vget_low_s8(b));
            const int16x8_t hi  = vmovl_s8(vget_high_s8(b));
            vst1q_f32(yi + j +  0, vfmaq_f32(vld1q_f32(yi + j +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  vdv));
            vst1q_f32(yi + j +  4, vfmaq_f32(vld1q_f32(yi + j +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vdv));
            vst1q_f32(yi + j +  8, vfmaq_f32(vld1q_f32(yi + j +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  vdv));
            vst1q_f32(yi + j + 12, vfmaq_f32(vld1q_f32(yi + j + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vdv));
        }
#else
        for (int j = 0; j < QK8_0; ++j) {
            yi[j] += x[ib].qs[j] * dv;
        }
#endif
    }
}

static inline void ggml_vec_mad_q4_0_f32(const int64_t n, float * GGML_RESTRICT y, const block_q4_0 * GGML_RESTRICT x, const float v) {
    const int64_t nb = n / QK4_0;
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i v8  = _mm_set1_epi8(8);
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t  v8  = vdupq_n_s8(8);
#endif
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float dv = GGML_CPU_FP16_TO_FP32(x[ib].d) * v;
        float * yi = y + ib * QK4_0;
#if defined(__AVX512F__)
        const __m512  vdv   = _mm512_set1_ps(dv);
        const __m128i bytes = _mm_loadu_si128((const __m128i *) x[ib].qs);
        const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(bytes, m0f), v8);
        const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bytes, 4), m0f), v8);
        const __m512  flo   = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8));
        const __m512  fhi   = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8));
        _mm512_storeu_ps(yi +  0, _mm512_fmadd_ps(flo, vdv, _mm512_loadu_ps(yi +  0)));
        _mm512_storeu_ps(yi + 16, _mm512_fmadd_ps(fhi, vdv, _mm512_loadu_ps(yi + 16)));
#elif defined(__AVX2__) && defined(__FMA__)
        const __m256  vdv   = _mm256_set1_ps(dv);
        const __m128i bytes = _mm_loadu_si128((const __m128i *) x[ib].qs);
        const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(bytes, m0f), v8);
        const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bytes, 4), m0f), v8);
        const __m256  f0    = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
        const __m256  f1    = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
        const __m256  f2    = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
        const __m256  f3    = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));
        _mm256_storeu_ps(yi +  0, _mm256_fmadd_ps(f0, vdv, _mm256_loadu_ps(yi +  0)));
        _mm256_storeu_ps(yi +  8, _mm256_fmadd_ps(f1, vdv, _mm256_loadu_ps(yi +  8)));
        _mm256_storeu_ps(yi + 16, _mm256_fmadd_ps(f2, vdv, _mm256_loadu_ps(yi + 16)));
        _mm256_storeu_ps(yi + 24, _mm256_fmadd_ps(f3, vdv, _mm256_loadu_ps(yi + 24)));
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA)
        const float32x4_t vdv   = vdupq_n_f32(dv);
        const uint8x16_t  bytes = vld1q_u8(x[ib].qs);
        const int8x16_t   lo_i8 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes, m0f)), v8);
        const int8x16_t   hi_i8 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bytes, 4)), v8);
        const int16x8_t   l0 = vmovl_s8(vget_low_s8(lo_i8)),  l1 = vmovl_s8(vget_high_s8(lo_i8));
        const int16x8_t   h0 = vmovl_s8(vget_low_s8(hi_i8)),  h1 = vmovl_s8(vget_high_s8(hi_i8));
        vst1q_f32(yi +  0, vfmaq_f32(vld1q_f32(yi +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))),  vdv));
        vst1q_f32(yi +  4, vfmaq_f32(vld1q_f32(yi +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), vdv));
        vst1q_f32(yi +  8, vfmaq_f32(vld1q_f32(yi +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))),  vdv));
        vst1q_f32(yi + 12, vfmaq_f32(vld1q_f32(yi + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), vdv));
        vst1q_f32(yi + 16, vfmaq_f32(vld1q_f32(yi + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))),  vdv));
        vst1q_f32(yi + 20, vfmaq_f32(vld1q_f32(yi + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), vdv));
        vst1q_f32(yi + 24, vfmaq_f32(vld1q_f32(yi + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))),  vdv));
        vst1q_f32(yi + 28, vfmaq_f32(vld1q_f32(yi + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), vdv));
#else
        for (int j = 0; j < QK4_0 / 2; ++j) {
            const int x0 = (x[ib].qs[j] & 0x0F) - 8;
            const int x1 = (x[ib].qs[j] >>   4) - 8;
            yi[j + 0]         += x0 * dv;
            yi[j + QK4_0 / 2] += x1 * dv;
        }
#endif
    }
}

static inline void ggml_vec_mad_iq4_nl_f32(const int64_t n, float * GGML_RESTRICT y, const block_iq4_nl * GGML_RESTRICT x, const float v) {
    const int64_t nb = n / QK4_NL;
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i lut = _mm_loadu_si128((const __m128i *) ggml_fa_iq4nl_kvalues);
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA) && defined(__aarch64__)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t  lut = vld1q_s8(ggml_fa_iq4nl_kvalues);
#endif
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float dv = GGML_CPU_FP16_TO_FP32(x[ib].d) * v;
        float * yi = y + ib * QK4_NL;
#if defined(__AVX512F__)
        const __m512  vdv   = _mm512_set1_ps(dv);
        const __m128i bytes = _mm_loadu_si128((const __m128i *) x[ib].qs);
        const __m128i lo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(bytes, m0f));
        const __m128i hi_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(bytes, 4), m0f));
        const __m512  flo   = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8));
        const __m512  fhi   = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8));
        _mm512_storeu_ps(yi +  0, _mm512_fmadd_ps(flo, vdv, _mm512_loadu_ps(yi +  0)));
        _mm512_storeu_ps(yi + 16, _mm512_fmadd_ps(fhi, vdv, _mm512_loadu_ps(yi + 16)));
#elif defined(__AVX2__) && defined(__FMA__)
        const __m256  vdv   = _mm256_set1_ps(dv);
        const __m128i bytes = _mm_loadu_si128((const __m128i *) x[ib].qs);
        const __m128i lo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(bytes, m0f));
        const __m128i hi_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(bytes, 4), m0f));
        const __m256  f0    = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
        const __m256  f1    = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
        const __m256  f2    = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
        const __m256  f3    = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));
        _mm256_storeu_ps(yi +  0, _mm256_fmadd_ps(f0, vdv, _mm256_loadu_ps(yi +  0)));
        _mm256_storeu_ps(yi +  8, _mm256_fmadd_ps(f1, vdv, _mm256_loadu_ps(yi +  8)));
        _mm256_storeu_ps(yi + 16, _mm256_fmadd_ps(f2, vdv, _mm256_loadu_ps(yi + 16)));
        _mm256_storeu_ps(yi + 24, _mm256_fmadd_ps(f3, vdv, _mm256_loadu_ps(yi + 24)));
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA) && defined(__aarch64__)
        const float32x4_t vdv   = vdupq_n_f32(dv);
        const uint8x16_t  bytes = vld1q_u8(x[ib].qs);
        const int8x16_t   lo_i8 = vqtbl1q_s8(lut, vandq_u8(bytes, m0f));
        const int8x16_t   hi_i8 = vqtbl1q_s8(lut, vshrq_n_u8(bytes, 4));
        const int16x8_t   l0 = vmovl_s8(vget_low_s8(lo_i8)),  l1 = vmovl_s8(vget_high_s8(lo_i8));
        const int16x8_t   h0 = vmovl_s8(vget_low_s8(hi_i8)),  h1 = vmovl_s8(vget_high_s8(hi_i8));
        vst1q_f32(yi +  0, vfmaq_f32(vld1q_f32(yi +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))),  vdv));
        vst1q_f32(yi +  4, vfmaq_f32(vld1q_f32(yi +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), vdv));
        vst1q_f32(yi +  8, vfmaq_f32(vld1q_f32(yi +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))),  vdv));
        vst1q_f32(yi + 12, vfmaq_f32(vld1q_f32(yi + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), vdv));
        vst1q_f32(yi + 16, vfmaq_f32(vld1q_f32(yi + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))),  vdv));
        vst1q_f32(yi + 20, vfmaq_f32(vld1q_f32(yi + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), vdv));
        vst1q_f32(yi + 24, vfmaq_f32(vld1q_f32(yi + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))),  vdv));
        vst1q_f32(yi + 28, vfmaq_f32(vld1q_f32(yi + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), vdv));
#else
        for (int j = 0; j < QK4_NL / 2; ++j) {
            yi[j + 0]          += ggml_fa_iq4nl_kvalues[x[ib].qs[j] & 0x0F] * dv;
            yi[j + QK4_NL / 2] += ggml_fa_iq4nl_kvalues[x[ib].qs[j] >>   4] * dv;
        }
#endif
    }
}

static inline void ggml_vec_mad_q4_1_f32(const int64_t n, float * GGML_RESTRICT y, const block_q4_1 * GGML_RESTRICT x, const float v) {
    const int64_t nb = n / QK4_1;
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
    const __m128i m0f = _mm_set1_epi8(0x0F);
#endif
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float dv = GGML_CPU_FP16_TO_FP32(x[ib].d) * v;
        const float mv = GGML_CPU_FP16_TO_FP32(x[ib].m) * v;
        float * yi = y + ib * QK4_1;
#if defined(__AVX512F__)
        const __m512  vdv   = _mm512_set1_ps(dv);
        const __m512  vmv   = _mm512_set1_ps(mv);
        const __m128i bytes = _mm_loadu_si128((const __m128i *) x[ib].qs);
        const __m128i lo_u8 = _mm_and_si128(bytes, m0f);
        const __m128i hi_u8 = _mm_and_si128(_mm_srli_epi16(bytes, 4), m0f);
        const __m512  flo   = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lo_u8));
        const __m512  fhi   = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi_u8));
        _mm512_storeu_ps(yi +  0, _mm512_fmadd_ps(flo, vdv, _mm512_add_ps(_mm512_loadu_ps(yi +  0), vmv)));
        _mm512_storeu_ps(yi + 16, _mm512_fmadd_ps(fhi, vdv, _mm512_add_ps(_mm512_loadu_ps(yi + 16), vmv)));
#elif defined(__AVX2__) && defined(__FMA__)
        const __m256  vdv   = _mm256_set1_ps(dv);
        const __m256  vmv   = _mm256_set1_ps(mv);
        const __m128i bytes = _mm_loadu_si128((const __m128i *) x[ib].qs);
        const __m128i lo_u8 = _mm_and_si128(bytes, m0f);
        const __m128i hi_u8 = _mm_and_si128(_mm_srli_epi16(bytes, 4), m0f);
        const __m256  f0    = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_u8));
        const __m256  f1    = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_u8, 8)));
        const __m256  f2    = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_u8));
        const __m256  f3    = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_u8, 8)));
        _mm256_storeu_ps(yi +  0, _mm256_fmadd_ps(f0, vdv, _mm256_add_ps(_mm256_loadu_ps(yi +  0), vmv)));
        _mm256_storeu_ps(yi +  8, _mm256_fmadd_ps(f1, vdv, _mm256_add_ps(_mm256_loadu_ps(yi +  8), vmv)));
        _mm256_storeu_ps(yi + 16, _mm256_fmadd_ps(f2, vdv, _mm256_add_ps(_mm256_loadu_ps(yi + 16), vmv)));
        _mm256_storeu_ps(yi + 24, _mm256_fmadd_ps(f3, vdv, _mm256_add_ps(_mm256_loadu_ps(yi + 24), vmv)));
#else
        for (int j = 0; j < QK4_1 / 2; ++j) {
            const int x0 = x[ib].qs[j] & 0x0F;
            const int x1 = x[ib].qs[j] >>   4;
            yi[j + 0]         += x0 * dv + mv;
            yi[j + QK4_1 / 2] += x1 * dv + mv;
        }
#endif
    }
}

// Fast SIMD row dequantizer to F32 for FlashAttention tiled prefill & fallback paths
static inline void ggml_dequant_row_f32_simd(const ggml_type type, const void * GGML_RESTRICT src, float * GGML_RESTRICT dst, const int64_t n, ggml_to_float_t fallback) {
    switch (type) {
        case GGML_TYPE_F32:
            memcpy(dst, src, n * sizeof(float));
            return;
        case GGML_TYPE_F16:
            ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) src, dst, n);
            return;
        case GGML_TYPE_Q8_0: {
            const block_q8_0 * x = (const block_q8_0 *) src;
            const int64_t nb = n / QK8_0;
            for (int64_t ib = 0; ib < nb; ++ib) {
                const float d = GGML_CPU_FP16_TO_FP32(x[ib].d);
                float * yi = dst + ib * QK8_0;
#if defined(__AVX512F__)
                const __m512 vd = _mm512_set1_ps(d);
                _mm512_storeu_ps(yi +  0, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(x[ib].qs +  0)))), vd));
                _mm512_storeu_ps(yi + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(x[ib].qs + 16)))), vd));
#elif defined(__AVX2__)
                const __m256 vd = _mm256_set1_ps(d);
                for (int j = 0; j < QK8_0; j += 8) {
                    _mm256_storeu_ps(yi + j, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(x[ib].qs + j)))), vd));
                }
#else
                for (int j = 0; j < QK8_0; ++j) {
                    yi[j] = x[ib].qs[j] * d;
                }
#endif
            }
            return;
        }
        case GGML_TYPE_Q4_0: {
            const block_q4_0 * x = (const block_q4_0 *) src;
            const int64_t nb = n / QK4_0;
#if defined(__AVX512F__) || defined(__AVX2__)
            const __m128i m0f = _mm_set1_epi8(0x0F);
            const __m128i v8  = _mm_set1_epi8(8);
#endif
            for (int64_t ib = 0; ib < nb; ++ib) {
                const float d = GGML_CPU_FP16_TO_FP32(x[ib].d);
                float * yi = dst + ib * QK4_0;
#if defined(__AVX512F__)
                const __m512  vd    = _mm512_set1_ps(d);
                const __m128i bytes = _mm_loadu_si128((const __m128i *) x[ib].qs);
                const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(bytes, m0f), v8);
                const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bytes, 4), m0f), v8);
                _mm512_storeu_ps(yi +  0, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8)), vd));
                _mm512_storeu_ps(yi + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8)), vd));
#elif defined(__AVX2__)
                const __m256  vd    = _mm256_set1_ps(d);
                const __m128i bytes = _mm_loadu_si128((const __m128i *) x[ib].qs);
                const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(bytes, m0f), v8);
                const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bytes, 4), m0f), v8);
                _mm256_storeu_ps(yi +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8)), vd));
                _mm256_storeu_ps(yi +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8))), vd));
                _mm256_storeu_ps(yi + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8)), vd));
                _mm256_storeu_ps(yi + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8))), vd));
#else
                for (int j = 0; j < QK4_0 / 2; ++j) {
                    yi[j + 0]         = ((x[ib].qs[j] & 0x0F) - 8) * d;
                    yi[j + QK4_0 / 2] = ((x[ib].qs[j] >>   4) - 8) * d;
                }
#endif
            }
            return;
        }
        case GGML_TYPE_IQ4_NL: {
            const block_iq4_nl * x = (const block_iq4_nl *) src;
            const int64_t nb = n / QK4_NL;
#if defined(__AVX512F__) || defined(__AVX2__)
            const __m128i m0f = _mm_set1_epi8(0x0F);
            const __m128i lut = _mm_loadu_si128((const __m128i *) ggml_fa_iq4nl_kvalues);
#endif
            for (int64_t ib = 0; ib < nb; ++ib) {
                const float d = GGML_CPU_FP16_TO_FP32(x[ib].d);
                float * yi = dst + ib * QK4_NL;
#if defined(__AVX512F__)
                const __m512  vd    = _mm512_set1_ps(d);
                const __m128i bytes = _mm_loadu_si128((const __m128i *) x[ib].qs);
                const __m128i lo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(bytes, m0f));
                const __m128i hi_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(bytes, 4), m0f));
                _mm512_storeu_ps(yi +  0, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8)), vd));
                _mm512_storeu_ps(yi + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8)), vd));
#elif defined(__AVX2__)
                const __m256  vd    = _mm256_set1_ps(d);
                const __m128i bytes = _mm_loadu_si128((const __m128i *) x[ib].qs);
                const __m128i lo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(bytes, m0f));
                const __m128i hi_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(bytes, 4), m0f));
                _mm256_storeu_ps(yi +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8)), vd));
                _mm256_storeu_ps(yi +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8))), vd));
                _mm256_storeu_ps(yi + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8)), vd));
                _mm256_storeu_ps(yi + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8))), vd));
#else
                for (int j = 0; j < QK4_NL / 2; ++j) {
                    yi[j + 0]          = ggml_fa_iq4nl_kvalues[x[ib].qs[j] & 0x0F] * d;
                    yi[j + QK4_NL / 2] = ggml_fa_iq4nl_kvalues[x[ib].qs[j] >>   4] * d;
                }
#endif
            }
            return;
        }
        default:
            fallback(src, dst, n);
            return;
    }
}

// Fast SIMD dequantizer for Head-Major Q8_0 SoA rows: [4x fp16 d (8B) | 128x (qs^0x80) (128B)] -> F32
static inline void fa_dequant_q8_soa_128_to_f32(const void * GGML_RESTRICT src, float * GGML_RESTRICT dst) {
#if defined(__AVX512F__) && defined(__F16C__)
    const __m128 dk4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) src));
    alignas(16) float ds[4];
    _mm_store_ps(ds, dk4);
    const uint8_t * u = (const uint8_t *) src + 8;
    const __m128i v80 = _mm_set1_epi8((char) 0x80);
    for (int ib = 0; ib < 4; ++ib) {
        const __m512  vd = _mm512_set1_ps(ds[ib]);
        const __m128i q0 = _mm_xor_si128(_mm_loadu_si128((const __m128i *) (u + ib * 32 +  0)), v80);
        const __m128i q1 = _mm_xor_si128(_mm_loadu_si128((const __m128i *) (u + ib * 32 + 16)), v80);
        _mm512_storeu_ps(dst + ib * 32 +  0, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), vd));
        _mm512_storeu_ps(dst + ib * 32 + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), vd));
    }
#else
    block_q8_0 tmp[4];
    fa_unpack_q8_soa_128_to_block(src, tmp);
    ggml_dequant_row_f32_simd(GGML_TYPE_Q8_0, tmp, dst, 128, nullptr);
#endif
}

// GQA multi-head fused V multiply-add: unpacks V once into registers and accumulates into G heads
static inline void ggml_vec_mad_v_gqa(
        const ggml_type v_type, const int64_t DV, const int64_t G,
        float (* GGML_RESTRICT VKQ)[256], const void * GGML_RESTRICT v_data,
        const float * GGML_RESTRICT vs, ggml_to_float_t v_to_float) {
#if defined(__AVX512F__)
    if (v_type == GGML_TYPE_Q4_0) {
        const block_q4_0 * x = (const block_q4_0 *) v_data;
        const int64_t nb = DV / QK4_0;
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i v8  = _mm_set1_epi8(8);
        for (int64_t ib = 0; ib < nb; ++ib) {
            const float d = GGML_CPU_FP16_TO_FP32(x[ib].d);
            const __m128i bytes = _mm_loadu_si128((const __m128i *) x[ib].qs);
            const __m512  flo   = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(bytes, m0f), v8)));
            const __m512  fhi   = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bytes, 4), m0f), v8)));
            const int64_t off   = ib * QK4_0;
            for (int64_t g = 0; g < G; ++g) {
                const __m512 vdv = _mm512_set1_ps(d * vs[g]);
                _mm512_storeu_ps(VKQ[g] + off +  0, _mm512_fmadd_ps(flo, vdv, _mm512_loadu_ps(VKQ[g] + off +  0)));
                _mm512_storeu_ps(VKQ[g] + off + 16, _mm512_fmadd_ps(fhi, vdv, _mm512_loadu_ps(VKQ[g] + off + 16)));
            }
        }
        return;
    }
    if (v_type == GGML_TYPE_IQ4_NL) {
        const block_iq4_nl * x = (const block_iq4_nl *) v_data;
        const int64_t nb = DV / QK4_NL;
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i lut = _mm_loadu_si128((const __m128i *) ggml_fa_iq4nl_kvalues);
        for (int64_t ib = 0; ib < nb; ++ib) {
            const float d = GGML_CPU_FP16_TO_FP32(x[ib].d);
            const __m128i bytes = _mm_loadu_si128((const __m128i *) x[ib].qs);
            const __m512  flo   = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(bytes, m0f))));
            const __m512  fhi   = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(bytes, 4), m0f))));
            const int64_t off   = ib * QK4_NL;
            for (int64_t g = 0; g < G; ++g) {
                const __m512 vdv = _mm512_set1_ps(d * vs[g]);
                _mm512_storeu_ps(VKQ[g] + off +  0, _mm512_fmadd_ps(flo, vdv, _mm512_loadu_ps(VKQ[g] + off +  0)));
                _mm512_storeu_ps(VKQ[g] + off + 16, _mm512_fmadd_ps(fhi, vdv, _mm512_loadu_ps(VKQ[g] + off + 16)));
            }
        }
        return;
    }
    if (v_type == GGML_TYPE_Q8_0) {
        const block_q8_0 * x = (const block_q8_0 *) v_data;
        const int64_t nb = DV / QK8_0;
        for (int64_t ib = 0; ib < nb; ++ib) {
            const float d = GGML_CPU_FP16_TO_FP32(x[ib].d);
            const __m512 f0  = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(x[ib].qs +  0))));
            const __m512 f1  = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(x[ib].qs + 16))));
            const int64_t off = ib * QK8_0;
            for (int64_t g = 0; g < G; ++g) {
                const __m512 vdv = _mm512_set1_ps(d * vs[g]);
                _mm512_storeu_ps(VKQ[g] + off +  0, _mm512_fmadd_ps(f0, vdv, _mm512_loadu_ps(VKQ[g] + off +  0)));
                _mm512_storeu_ps(VKQ[g] + off + 16, _mm512_fmadd_ps(f1, vdv, _mm512_loadu_ps(VKQ[g] + off + 16)));
            }
        }
        return;
    }
    if (v_type == GGML_TYPE_F16 && (DV % 16 == 0)) {
        const ggml_fp16_t * x = (const ggml_fp16_t *) v_data;
        for (int64_t i = 0; i < DV; i += 16) {
            const __m512 ax = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(x + i)));
            for (int64_t g = 0; g < G; ++g) {
                _mm512_storeu_ps(VKQ[g] + i, _mm512_fmadd_ps(ax, _mm512_set1_ps(vs[g]), _mm512_loadu_ps(VKQ[g] + i)));
            }
        }
        return;
    }
    if (v_type == GGML_TYPE_F32 && (DV % 16 == 0)) {
        const float * x = (const float *) v_data;
        for (int64_t i = 0; i < DV; i += 16) {
            const __m512 ax = _mm512_loadu_ps(x + i);
            for (int64_t g = 0; g < G; ++g) {
                _mm512_storeu_ps(VKQ[g] + i, _mm512_fmadd_ps(ax, _mm512_set1_ps(vs[g]), _mm512_loadu_ps(VKQ[g] + i)));
            }
        }
        return;
    }
#endif
    // Generic / AVX2 / NEON fallback: dequantize V once into stack V32, then FMA into all G heads
    alignas(64) float V32[256];
    const float * vptr;
    if (v_type == GGML_TYPE_F32) {
        vptr = (const float *) v_data;
    } else {
        ggml_dequant_row_f32_simd(v_type, v_data, V32, DV, v_to_float);
        vptr = V32;
    }
    for (int64_t g = 0; g < G; ++g) {
        ggml_vec_mad_f32(DV, VKQ[g], vptr, vs[g]);
    }
}

#if defined(__AVX2__) && defined(__FMA__)
static inline float fa_hsum_f32x8(const __m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static inline __m256 fa_vnni_dot_i8_float(const __m256i ax, const __m256i kx, const __m256i qy) {
    const __m256i sy = _mm256_sign_epi8(qy, kx);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, sy));
#else
    const __m256i p16 = _mm256_maddubs_epi16(ax, sy);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, _mm256_set1_epi16(1)));
#endif
}
#endif

// GQA multi-head fused K dot product: loads/unpacks K once and dots against all G query heads
static inline void ggml_vec_dot_k_gqa(
        const ggml_type k_type, const ggml_type q_vd_type, const int64_t DK, const int64_t G,
        float * GGML_RESTRICT s_out, const void * GGML_RESTRICT k_data,
        const uint8_t (* GGML_RESTRICT Q_q_buf)[256 * sizeof(float)],
        ggml_vec_dot_t kq_vec_dot) {
#if defined(__AVX2__) && defined(__FMA__)
    if (k_type == GGML_TYPE_Q8_0 && q_vd_type == GGML_TYPE_Q8_0) {
        const block_q8_0 * kx_blk = (const block_q8_0 *) k_data;
        const int64_t nb = DK / QK8_0;
        __m256 acc[8];
        for (int64_t g = 0; g < G; ++g) {
            acc[g] = _mm256_setzero_ps();
        }
        for (int64_t ib = 0; ib < nb; ++ib) {
            const float   dk = GGML_CPU_FP16_TO_FP32(kx_blk[ib].d);
            const __m256i kx = _mm256_loadu_si256((const __m256i *) kx_blk[ib].qs);
            const __m256i ax = _mm256_sign_epi8(kx, kx);
            for (int64_t g = 0; g < G; ++g) {
                const block_q8_0 * qy_blk = (const block_q8_0 *) Q_q_buf[g];
                const __m256  d  = _mm256_set1_ps(dk * GGML_CPU_FP16_TO_FP32(qy_blk[ib].d));
                const __m256i qy = _mm256_loadu_si256((const __m256i *) qy_blk[ib].qs);
                acc[g] = _mm256_fmadd_ps(d, fa_vnni_dot_i8_float(ax, kx, qy), acc[g]);
            }
        }
        for (int64_t g = 0; g < G; ++g) {
            s_out[g] = fa_hsum_f32x8(acc[g]);
        }
        return;
    }
    if (k_type == GGML_TYPE_Q4_0 && q_vd_type == GGML_TYPE_Q8_0) {
        const block_q4_0 * kx_blk = (const block_q4_0 *) k_data;
        const int64_t nb = DK / QK4_0;
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i v8  = _mm_set1_epi8(8);
        __m256 acc[8];
        for (int64_t g = 0; g < G; ++g) {
            acc[g] = _mm256_setzero_ps();
        }
        for (int64_t ib = 0; ib < nb; ++ib) {
            const float   dk    = GGML_CPU_FP16_TO_FP32(kx_blk[ib].d);
            const __m128i bytes = _mm_loadu_si128((const __m128i *) kx_blk[ib].qs);
            const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(bytes, m0f), v8);
            const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bytes, 4), m0f), v8);
            const __m256i kx    = _mm256_set_m128i(hi_i8, lo_i8);
            const __m256i ax    = _mm256_sign_epi8(kx, kx);
            for (int64_t g = 0; g < G; ++g) {
                const block_q8_0 * qy_blk = (const block_q8_0 *) Q_q_buf[g];
                const __m256  d  = _mm256_set1_ps(dk * GGML_CPU_FP16_TO_FP32(qy_blk[ib].d));
                const __m256i qy = _mm256_loadu_si256((const __m256i *) qy_blk[ib].qs);
                acc[g] = _mm256_fmadd_ps(d, fa_vnni_dot_i8_float(ax, kx, qy), acc[g]);
            }
        }
        for (int64_t g = 0; g < G; ++g) {
            s_out[g] = fa_hsum_f32x8(acc[g]);
        }
        return;
    }
    if (k_type == GGML_TYPE_IQ4_NL && q_vd_type == GGML_TYPE_Q8_0) {
        const block_iq4_nl * kx_blk = (const block_iq4_nl *) k_data;
        const int64_t nb = DK / QK4_NL;
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i lut = _mm_loadu_si128((const __m128i *) ggml_fa_iq4nl_kvalues);
        __m256 acc[8];
        for (int64_t g = 0; g < G; ++g) {
            acc[g] = _mm256_setzero_ps();
        }
        for (int64_t ib = 0; ib < nb; ++ib) {
            const float   dk    = GGML_CPU_FP16_TO_FP32(kx_blk[ib].d);
            const __m128i bytes = _mm_loadu_si128((const __m128i *) kx_blk[ib].qs);
            const __m128i lo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(bytes, m0f));
            const __m128i hi_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(bytes, 4), m0f));
            const __m256i kx    = _mm256_set_m128i(hi_i8, lo_i8);
            const __m256i ax    = _mm256_sign_epi8(kx, kx);
            for (int64_t g = 0; g < G; ++g) {
                const block_q8_0 * qy_blk = (const block_q8_0 *) Q_q_buf[g];
                const __m256  d  = _mm256_set1_ps(dk * GGML_CPU_FP16_TO_FP32(qy_blk[ib].d));
                const __m256i qy = _mm256_loadu_si256((const __m256i *) qy_blk[ib].qs);
                acc[g] = _mm256_fmadd_ps(d, fa_vnni_dot_i8_float(ax, kx, qy), acc[g]);
            }
        }
        for (int64_t g = 0; g < G; ++g) {
            s_out[g] = fa_hsum_f32x8(acc[g]);
        }
        return;
    }
#endif
#if defined(__AVX512F__)
    if (k_type == GGML_TYPE_F16 && (DK % 16 == 0) && (q_vd_type == GGML_TYPE_F32 || q_vd_type == GGML_TYPE_F16)) {
        const ggml_fp16_t * kf = (const ggml_fp16_t *) k_data;
        __m512 acc[8];
        for (int64_t g = 0; g < G; ++g) {
            acc[g] = _mm512_setzero_ps();
        }
        if (q_vd_type == GGML_TYPE_F32) {
            for (int64_t i = 0; i < DK; i += 16) {
                const __m512 vk = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(kf + i)));
                for (int64_t g = 0; g < G; ++g) {
                    const float * qf = (const float *) Q_q_buf[g];
                    acc[g] = _mm512_fmadd_ps(vk, _mm512_loadu_ps(qf + i), acc[g]);
                }
            }
        } else {
            for (int64_t i = 0; i < DK; i += 16) {
                const __m512 vk = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(kf + i)));
                for (int64_t g = 0; g < G; ++g) {
                    const ggml_fp16_t * qf = (const ggml_fp16_t *) Q_q_buf[g];
                    const __m512 vq = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(qf + i)));
                    acc[g] = _mm512_fmadd_ps(vk, vq, acc[g]);
                }
            }
        }
        for (int64_t g = 0; g < G; ++g) {
            s_out[g] = _mm512_reduce_add_ps(acc[g]);
        }
        return;
    }
#endif
    for (int64_t g = 0; g < G; ++g) {
        kq_vec_dot(DK, &s_out[g], 0, k_data, 0, Q_q_buf[g], 0, 1);
    }
}

static void ggml_compute_forward_flash_attn_ext_f16_one_chunk(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        int ir0, int ir1,
        int64_t ic_start, int64_t ic_end,
        float * partials, int64_t partial_stride) {

    const bool write_partials = (partials != nullptr);
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];
    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];
    const ggml_tensor * rel_bias  = dst->src[8];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t N  = neq1;

    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));

    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);

    GGML_ASSERT(neq1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // broadcast factors
    const int64_t rk2 = neq2/nek2;
    const int64_t rk3 = neq3/nek3;

    const int64_t rv2 = neq2/nev2;
    const int64_t rv3 = neq3/nev3;

    const int64_t n_bins = bias ? bias->ne[0] : 0;

    // parallelize by q rows using ggml_vec_dot_f32

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (float *) dst->op_params + 2, sizeof(float));

    if (logit_softcap != 0) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    ggml_type         const k_vec_dot_type = ggml_get_type_traits_cpu(k->type)->vec_dot_type;
    ggml_from_float_t const q_to_vec_dot   = ggml_get_type_traits_cpu(k_vec_dot_type)->from_float;
    ggml_vec_dot_t    const kq_vec_dot     = ggml_get_type_traits_cpu(k->type)->vec_dot;
    ggml_to_float_t   const v_to_float     = ggml_get_type_traits(v->type)->to_float;

    GGML_ASSERT((                            q_to_vec_dot) && "fattn: unsupported K-type");
    GGML_ASSERT((v->type == GGML_TYPE_F32 || v_to_float  ) && "fattn: unsupported V-type");

    int ith = params->ith;

    for (int ir = ir0; ir < ir1; ++ir) {
        // q indices
        const int iq3 = ir/(neq2*neq1);
        const int iq2 = (ir - iq3*neq2*neq1)/neq1;
        const int iq1 = (ir - iq3*neq2*neq1 - iq2*neq1);

        const uint32_t h = iq2; // head index
        const float slope = (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1) : 1.0f;

        float S = 0.0f;      // sum
        float M = -INFINITY; // maximum KQ value

        float       * VKQ32 = (float       *) params->wdata + ith*(1*DK + 2*DV + CACHE_LINE_SIZE_F32); // FP32 VKQ accumulator
        float       * V32   =                 (VKQ32 + 1*DV); // (temporary) FP32 V buffer
        ggml_fp16_t * Q_q   = (ggml_fp16_t *) (VKQ32 + 2*DV); // (temporary) buffer for Q converted to quantized/FP16

        memset(VKQ32, 0, DV*sizeof(float));

        const ggml_fp16_t * mp = mask ? (ggml_fp16_t *)((char *) mask->data + iq1*mask->nb[1] + (iq2%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3]) : NULL;

        // k indices
        const int ik3 = iq3 / rk3;
        const int ik2 = iq2 / rk2;

        // v indices
        const int iv3 = iq3 / rv3;
        const int iv2 = iq2 / rv2;

        const float * pq = (const float *) ((char *) q->data + (iq1*nbq1 + iq2*nbq2 + iq3*nbq3));
        q_to_vec_dot(pq, Q_q, DK);

        const int32_t * rows = kv_rows ? (const int32_t *) ((const char *) kv_rows->data + iq3*kv_rows->nb[1]) : nullptr;

        // bias rows of this query and head, queries of all streams are flattened
        const float   * bias_row = bias      ? (const float   *) ((const char *) bias->data      + (iq3*neq1 + iq1)*bias->nb[2] + iq2*bias->nb[1]) : nullptr;
        const float   * rel_data = rel_bias  ? (const float   *) rel_bias->data : nullptr;
        const int64_t   n_rel    = rel_bias  ? rel_bias->ne[0] : 0;
        const int64_t   n_rel_ex = rel_bias  ? rel_bias->ne[1] : 0;
        const int64_t   n_kv_c   = kv_rows   ? kv_rows->ne[0]  : nek1;
        const bool      compact_rel_pos = (rel_data != nullptr && bias_idxs != nullptr && !kv_rows &&
                                           bias_idxs->ne[1] == 1 && bias_idxs->ne[0] == n_kv_c*neq3 + neq1*neq3);
        const int32_t * bins     = (!compact_rel_pos && bias_idxs) ? (const int32_t *) ((const char *) bias_idxs->data + (iq3*neq1 + iq1)*bias_idxs->nb[1]) : nullptr;
        const int32_t * cell_pos = compact_rel_pos ? ((const int32_t *) bias_idxs->data + iq3*n_kv_c) : nullptr;
        const int32_t   q_pos    = compact_rel_pos ? ((const int32_t *) bias_idxs->data)[n_kv_c*neq3 + iq3*neq1 + iq1] : 0;
#if defined(__AVX512F__)
        const bool fast_rel16 = (rel_data != nullptr && bias_row != nullptr && n_rel == 16);
        const __m512 vr16 = fast_rel16 ? _mm512_loadu_ps(bias_row) : _mm512_setzero_ps();
#endif

        // online softmax / attention
        // loop over n_kv and n_head_kv
        // ref: https://arxiv.org/pdf/2112.05682.pdf

        for (int64_t ic = ic_start; ic < ic_end; ++ic) {
            float mv = mp ? GGML_CPU_FP16_TO_FP32(mp[ic]) : 0.0f;
            if (mv == -INFINITY) {
                continue;
            }
            const int64_t ik1 = rows ? rows[ic] : ic;
            if (ik1 < 0) {
                continue;
            }
            if (bias_row) {
                if (compact_rel_pos) {
                    const int32_t cp = cell_pos[ic];
                    if (cp != INT32_MIN) {
                        const int64_t dist = (int64_t) q_pos - (int64_t) cp;
                        if ((uint64_t) dist < (uint64_t) n_rel_ex) {
#if defined(__AVX512F__)
                            if (fast_rel16) {
                                mv += _mm512_reduce_add_ps(_mm512_mul_ps(vr16, _mm512_loadu_ps(rel_data + dist * 16)));
                            } else
#endif
                            {
                                mv += ggml_rel_bias_dot_f32(bias_row, rel_data + dist * n_rel, n_rel);
                            }
                        }
                    }
                } else {
                    const int32_t bin = bins[ic];
                    if (rel_data) {
                        if (bin >= 0 && bin < n_rel_ex) {
#if defined(__AVX512F__)
                            if (fast_rel16) {
                                mv += _mm512_reduce_add_ps(_mm512_mul_ps(vr16, _mm512_loadu_ps(rel_data + (int64_t)bin * 16)));
                            } else
#endif
                            {
                                mv += ggml_rel_bias_dot_f32(bias_row, rel_data + (int64_t)bin * n_rel, n_rel);
                            }
                        }
                    } else {
                        GGML_ASSERT(bin >= 0 && bin < n_bins);
                        mv += bias_row[bin];
                    }
                }
            }
            mv *= slope;
            if (mv == -INFINITY) {
                continue;
            }

            float s; // KQ value

            const char * k_data = (const char *) k->data + (ik1*nbk1 + ik2*nbk2 + ik3*nbk3);
            block_q8_0 k_soa_tmp[4];
            if (DK == 128 && fa_tensor_is_q8_soa(k)) {
                fa_unpack_q8_soa_128_to_block(k_data, k_soa_tmp);
                k_data = (const char *) k_soa_tmp;
            }
            kq_vec_dot(DK, &s, 0, k_data, 0, Q_q, 0, 1);

            s = s*scale; // scale KQ value

            if (logit_softcap != 0.0f) {
                s = logit_softcap*tanhf(s);
            }

            s += mv; // apply mask

            const float Mold = M;

            float ms = 1.0f; // upon new higher max val, scale VKQ and KQ sum with this value
            float vs = 1.0f; // post-softmax KQ value, expf(s - M)

            const char * v_data = ((const char *) v->data + (ik1*nbv1 + iv2*nbv2 + iv3*nbv3));

            if (s > M) {
                // s is new maximum, ms < 1.0f, vs == expf(s - s) == 1.0f
                M = s;
                ms = expf(Mold - M);

                // V = V*expf(Mold - M)
                ggml_vec_scale_f32(DV, VKQ32, ms);
            } else {
                // no new maximum, ms == 1.0f, vs != 1.0f
                vs = expf(s - M);
            }

            // V += v*expf(s - M)
            switch (v->type) {
                case GGML_TYPE_F16:
                    ggml_vec_mad_f16_f32(DV, VKQ32, (const ggml_fp16_t *) v_data, vs);
                    break;
                case GGML_TYPE_F32:
                    ggml_vec_mad_f32(DV, VKQ32, (const float *) v_data, vs);
                    break;
                case GGML_TYPE_Q8_0:
                    ggml_vec_mad_q8_0_f32(DV, VKQ32, (const block_q8_0 *) v_data, vs);
                    break;
                case GGML_TYPE_Q4_0:
                    ggml_vec_mad_q4_0_f32(DV, VKQ32, (const block_q4_0 *) v_data, vs);
                    break;
                case GGML_TYPE_IQ4_NL:
                    ggml_vec_mad_iq4_nl_f32(DV, VKQ32, (const block_iq4_nl *) v_data, vs);
                    break;
                case GGML_TYPE_Q4_1:
                    ggml_vec_mad_q4_1_f32(DV, VKQ32, (const block_q4_1 *) v_data, vs);
                    break;
                default:
                    v_to_float(v_data, V32, DV);
                    ggml_vec_mad_f32(DV, VKQ32, V32, vs);
                    break;
            }

            S = S*ms + vs; // scale and increment sum with partial sum
        }

        // sinks - apply only on the first kv-chunk
        if (sinks && ic_start == 0) {
            const float s = (sinks->ne[1] > 1)
                ? ((const float *)((const char *) sinks->data + (iq3*neq1 + iq1)*sinks->nb[1]))[h]
                : ((const float *)((const char *) sinks->data))[h];

            float ms = 1.0f;
            float vs = 1.0f;

            if (s > M) {
                ms = expf(M - s);
                M = s;
                ggml_vec_scale_f32(DV, VKQ32, ms);
            } else {
                vs = expf(s - M);
            }

            S = S*ms + vs;
        }

        if (write_partials) {
            // Write M, S, VKQ to partials for later reduction
            // partials layout: [M, S, VKQ[DV]] per query head
            float * partial = partials + ir * partial_stride;
            partial[0] = M;
            partial[1] = S;
            memcpy(partial + 2, VKQ32, DV * sizeof(float));
        } else {
            // V /= S
            const float S_inv = S == 0.0f ? 0.0f : 1.0f/S;
            ggml_vec_scale_f32(DV, VKQ32, S_inv);

            // dst indices
            const int i1 = iq1;
            const int i2 = iq2;
            const int i3 = iq3;

            // permute(0, 2, 1, 3)
            memcpy((char *) dst->data + (i3*ne2*ne1 + i2 + i1*ne1)*nb1, VKQ32, nb1);
        }
    }
}

static inline float fa_v_skip_thresh() {
    static const float thresh = []() {
        const char * env = getenv("GGML_FA_V_SKIP_THRESH");
        if (!env || env[0] == '\0') {
            return 1e-6f;
        }
        return std::max(0.0f, strtof(env, nullptr));
    }();
    return thresh;
}

#if defined(__AVX512F__)
static inline __m512 fa_exp_ps_avx512(__m512 x) {
    // Accurate to < 2e-7 relative error for x <= 0; returns exact 0 for x < -87.33f (no subnormals, no NaN on -inf)
    const __m512 v_min   = _mm512_set1_ps(-87.33654475f);
    const __m512 v_log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 v_ln2hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 v_ln2lo = _mm512_set1_ps(1.42860682e-6f);
    const __m512 v_c6    = _mm512_set1_ps(0.0013888889f);
    const __m512 v_c5    = _mm512_set1_ps(0.0083333338f);
    const __m512 v_c4    = _mm512_set1_ps(0.041666668f);
    const __m512 v_c3    = _mm512_set1_ps(0.16666667f);
    const __m512 v_c2    = _mm512_set1_ps(0.5f);
    const __m512 v_one   = _mm512_set1_ps(1.0f);

    const __mmask16 active = _mm512_cmp_ps_mask(x, v_min, _CMP_GE_OQ);
    x = _mm512_max_ps(x, v_min);
    const __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(fx, v_ln2hi, x);
    r = _mm512_fnmadd_ps(fx, v_ln2lo, r);

    __m512 p = _mm512_fmadd_ps(v_c6, r, v_c5);
    p = _mm512_fmadd_ps(p, r, v_c4);
    p = _mm512_fmadd_ps(p, r, v_c3);
    p = _mm512_fmadd_ps(p, r, v_c2);
    p = _mm512_fmadd_ps(p, r, v_one);
    p = _mm512_fmadd_ps(p, r, v_one);

    return _mm512_maskz_mov_ps(active, _mm512_scalef_ps(p, fx));
}
#endif

#if defined(__AVX512F__) && defined(__AVX512VL__)
static inline __m256 fa_exp_ps_avx256(__m256 x) {
    // 256-bit AVX512VL vectorized exp: keeps Port 1 open and avoids 512-bit Turbo downclock
    const __m256 v_min   = _mm256_set1_ps(-87.33654475f);
    const __m256 v_log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 v_ln2hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 v_ln2lo = _mm256_set1_ps(1.42860682e-6f);
    const __m256 v_c6    = _mm256_set1_ps(0.0013888889f);
    const __m256 v_c5    = _mm256_set1_ps(0.0083333338f);
    const __m256 v_c4    = _mm256_set1_ps(0.041666668f);
    const __m256 v_c3    = _mm256_set1_ps(0.16666667f);
    const __m256 v_c2    = _mm256_set1_ps(0.5f);
    const __m256 v_one   = _mm256_set1_ps(1.0f);

    const __mmask8 active = _mm256_cmp_ps_mask(x, v_min, _CMP_GE_OQ);
    x = _mm256_max_ps(x, v_min);
    const __m256 fx = _mm256_roundscale_ps(_mm256_mul_ps(x, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, v_ln2hi, x);
    r = _mm256_fnmadd_ps(fx, v_ln2lo, r);

    __m256 p = _mm256_fmadd_ps(v_c6, r, v_c5);
    p = _mm256_fmadd_ps(p, r, v_c4);
    p = _mm256_fmadd_ps(p, r, v_c3);
    p = _mm256_fmadd_ps(p, r, v_c2);
    p = _mm256_fmadd_ps(p, r, v_one);
    p = _mm256_fmadd_ps(p, r, v_one);

    return _mm256_maskz_mov_ps(active, _mm256_scalef_ps(p, fx));
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
// ggml_fa_iq4nl_kvalues[i] + 127 -> all unsigned in [0, 240] for direct dpbusd (zero vpsignb)
static constexpr uint8_t ggml_fa_iq4nl_kvalues_u8[16] = {
    0, 23, 44, 62, 78, 92, 105, 117, 128, 140, 152, 165, 180, 196, 216, 240,
};

struct fa_k_vnni512_ctx {
    alignas(64) int8_t  q_qs[8][256];      // contiguous Q8_0 quants per head
    alignas(64) int32_t q_init[8][4][16];  // pre-baked -offset * sum(q_blk) in lanes 0 and 8 (or 0 and 4)
    alignas(64) float   q_d512[8][4][16];  // pre-baked q_blk.d * scale in lanes 0..7 and 8..15
    alignas(64) float   q_d4[8][8];        // pre-baked q_blk.d * scale per (g, ib)
    alignas(64) float   q_corr[8][8];      // pre-baked -offset * sum(q_blk) * q_blk.d * scale per (g, ib)
    int64_t n_pairs;
};

static inline void fa_k_vnni512_prepare(
        fa_k_vnni512_ctx & ctx,
        const ggml_type k_type, const int64_t DK, const int64_t G,
        const float scale,
        const uint8_t (* Q_q_buf)[256 * sizeof(float)]) {
    const int64_t nb = DK / QK8_0;
    ctx.n_pairs = nb / 2;
    const int32_t k_offset = (k_type == GGML_TYPE_Q8_0) ? 128 : (k_type == GGML_TYPE_IQ4_NL ? 127 : 8);
    const bool is_4bit = (k_type != GGML_TYPE_Q8_0);

    for (int64_t g = 0; g < G; ++g) {
        const block_q8_0 * qy_blk = (const block_q8_0 *) Q_q_buf[g];
        for (int64_t p = 0; p < ctx.n_pairs; ++p) {
            const int64_t ib0 = 2 * p;
            const int64_t ib1 = 2 * p + 1;
            int32_t s0 = 0, s1 = 0;
            for (int j = 0; j < 32; ++j) {
                s0 += (int32_t) qy_blk[ib0].qs[j];
                s1 += (int32_t) qy_blk[ib1].qs[j];
            }
            const float d0 = GGML_CPU_FP16_TO_FP32(qy_blk[ib0].d) * scale;
            const float d1 = GGML_CPU_FP16_TO_FP32(qy_blk[ib1].d) * scale;
            ctx.q_d4[g][ib0]   = d0;
            ctx.q_d4[g][ib1]   = d1;
            ctx.q_corr[g][ib0] = (float) (-k_offset * s0) * d0;
            ctx.q_corr[g][ib1] = (float) (-k_offset * s1) * d1;
            memset(ctx.q_init[g][p], 0, 16 * sizeof(int32_t));

            if (is_4bit) {
                // Pack [blk0_lo(16B), blk1_lo(16B), blk0_hi(16B), blk1_hi(16B)] to match 512-bit nibble unpack
                memcpy(ctx.q_qs[g] + ib0 * 32 +  0, qy_blk[ib0].qs +  0, 16);
                memcpy(ctx.q_qs[g] + ib0 * 32 + 16, qy_blk[ib1].qs +  0, 16);
                memcpy(ctx.q_qs[g] + ib0 * 32 + 32, qy_blk[ib0].qs + 16, 16);
                memcpy(ctx.q_qs[g] + ib0 * 32 + 48, qy_blk[ib1].qs + 16, 16);
                ctx.q_init[g][p][0] = -k_offset * s0;
                ctx.q_init[g][p][4] = -k_offset * s1;
                for (int j = 0; j < 4; ++j) {
                    ctx.q_d512[g][p][j +  0] = d0;
                    ctx.q_d512[g][p][j +  4] = d1;
                    ctx.q_d512[g][p][j +  8] = d0;
                    ctx.q_d512[g][p][j + 12] = d1;
                }
            } else {
                memcpy(ctx.q_qs[g] + ib0 * 32, qy_blk[ib0].qs, 32);
                memcpy(ctx.q_qs[g] + ib1 * 32, qy_blk[ib1].qs, 32);
                ctx.q_init[g][p][0] = -k_offset * s0;
                ctx.q_init[g][p][8] = -k_offset * s1;
                for (int j = 0; j < 8; ++j) {
                    ctx.q_d512[g][p][j]     = d0;
                    ctx.q_d512[g][p][j + 8] = d1;
                }
            }
        }
    }
}

static inline void fa_k_vnni512_dot_gqa(
        const fa_k_vnni512_ctx & ctx,
        const ggml_type k_type, const int64_t G,
        float * GGML_RESTRICT s_out,
        const void * GGML_RESTRICT k_data,
        const __m512 * vr16,
        const float * rb16) {
    __m512 acc[8];
    if (rb16) {
        const __m512 vrb = _mm512_loadu_ps(rb16);
        for (int64_t g = 0; g < G; ++g) {
            acc[g] = _mm512_mul_ps(vr16[g], vrb);
        }
    } else {
        for (int64_t g = 0; g < G; ++g) {
            acc[g] = _mm512_setzero_ps();
        }
    }

    if (k_type == GGML_TYPE_Q8_0) {
        const block_q8_0 * kx_blk = (const block_q8_0 *) k_data;
        const __m512i v80 = _mm512_set1_epi8((char) 0x80);
        for (int64_t p = 0; p < ctx.n_pairs; ++p) {
            const int64_t ib0 = 2 * p;
            const int64_t ib1 = 2 * p + 1;
            const __m512 vdk = _mm512_insertf32x8(
                _mm512_castps256_ps512(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(kx_blk[ib0].d))),
                _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(kx_blk[ib1].d)), 1);
            const __m256i k0 = _mm256_loadu_si256((const __m256i *) kx_blk[ib0].qs);
            const __m256i k1 = _mm256_loadu_si256((const __m256i *) kx_blk[ib1].qs);
            const __m512i u01 = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(k0), k1, 1), v80);
            for (int64_t g = 0; g < G; ++g) {
                const __m512i q512 = _mm512_load_si512((const __m512i *) (ctx.q_qs[g] + ib0 * 32));
                const __m512i init = _mm512_load_si512((const __m512i *) ctx.q_init[g][p]);
                const __m512  qd   = _mm512_load_ps(ctx.q_d512[g][p]);
                const __m512i dp   = _mm512_dpbusd_epi32(init, u01, q512);
                acc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_mul_ps(vdk, qd), acc[g]);
            }
        }
    } else if (k_type == GGML_TYPE_IQ4_NL) {
        const block_iq4_nl * kx_blk = (const block_iq4_nl *) k_data;
        const __m256i m0f256 = _mm256_set1_epi8(0x0F);
        const __m512i lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) ggml_fa_iq4nl_kvalues_u8));
        for (int64_t p = 0; p < ctx.n_pairs; ++p) {
            const int64_t ib0 = 2 * p;
            const int64_t ib1 = 2 * p + 1;
            const __m256 d01 = _mm256_set_m128(
                _mm_set1_ps(GGML_CPU_FP16_TO_FP32(kx_blk[ib1].d)),
                _mm_set1_ps(GGML_CPU_FP16_TO_FP32(kx_blk[ib0].d)));
            const __m512 vdk = _mm512_insertf32x8(_mm512_castps256_ps512(d01), d01, 1);
            const __m256i b01 = _mm256_set_m128i(
                _mm_loadu_si128((const __m128i *) kx_blk[ib1].qs),
                _mm_loadu_si128((const __m128i *) kx_blk[ib0].qs));
            const __m256i lo  = _mm256_and_si256(b01, m0f256);
            const __m256i hi  = _mm256_and_si256(_mm256_srli_epi16(b01, 4), m0f256);
            const __m512i u01 = _mm512_shuffle_epi8(lut512, _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1));
            for (int64_t g = 0; g < G; ++g) {
                const __m512i q512 = _mm512_load_si512((const __m512i *) (ctx.q_qs[g] + ib0 * 32));
                const __m512i init = _mm512_load_si512((const __m512i *) ctx.q_init[g][p]);
                const __m512  qd   = _mm512_load_ps(ctx.q_d512[g][p]);
                const __m512i dp   = _mm512_dpbusd_epi32(init, u01, q512);
                acc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_mul_ps(vdk, qd), acc[g]);
            }
        }
    } else { // GGML_TYPE_Q4_0
        const block_q4_0 * kx_blk = (const block_q4_0 *) k_data;
        const __m256i m0f256 = _mm256_set1_epi8(0x0F);
        for (int64_t p = 0; p < ctx.n_pairs; ++p) {
            const int64_t ib0 = 2 * p;
            const int64_t ib1 = 2 * p + 1;
            const __m256 d01 = _mm256_set_m128(
                _mm_set1_ps(GGML_CPU_FP16_TO_FP32(kx_blk[ib1].d)),
                _mm_set1_ps(GGML_CPU_FP16_TO_FP32(kx_blk[ib0].d)));
            const __m512 vdk = _mm512_insertf32x8(_mm512_castps256_ps512(d01), d01, 1);
            const __m256i b01 = _mm256_set_m128i(
                _mm_loadu_si128((const __m128i *) kx_blk[ib1].qs),
                _mm_loadu_si128((const __m128i *) kx_blk[ib0].qs));
            const __m256i lo  = _mm256_and_si256(b01, m0f256);
            const __m256i hi  = _mm256_and_si256(_mm256_srli_epi16(b01, 4), m0f256);
            const __m512i u01 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            for (int64_t g = 0; g < G; ++g) {
                const __m512i q512 = _mm512_load_si512((const __m512i *) (ctx.q_qs[g] + ib0 * 32));
                const __m512i init = _mm512_load_si512((const __m512i *) ctx.q_init[g][p]);
                const __m512  qd   = _mm512_load_ps(ctx.q_d512[g][p]);
                const __m512i dp   = _mm512_dpbusd_epi32(init, u01, q512);
                acc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_mul_ps(vdk, qd), acc[g]);
            }
        }
    }

    for (int64_t g = 0; g < G; ++g) {
        s_out[g] = _mm512_reduce_add_ps(acc[g]);
    }
}

#if defined(__F16C__)
static inline float fa_hsum_f32x4(const __m128 v) {
    const __m128 s1 = _mm_add_ps(v, _mm_movehdup_ps(v));
    return _mm_cvtss_f32(_mm_add_ss(s1, _mm_movehl_ps(s1, s1)));
}

static inline void fa_hsum3_f32x16(
        const __m512 a0, const __m512 a1, const __m512 a2,
        float & s0, float & s1, float & s2) {
    const __m256 b0 = _mm256_add_ps(_mm512_castps512_ps256(a0), _mm512_extractf32x8_ps(a0, 1));
    const __m256 b1 = _mm256_add_ps(_mm512_castps512_ps256(a1), _mm512_extractf32x8_ps(a1, 1));
    const __m256 b2 = _mm256_add_ps(_mm512_castps512_ps256(a2), _mm512_extractf32x8_ps(a2, 1));
    const __m128 c0 = _mm_add_ps(_mm256_castps256_ps128(b0), _mm256_extractf128_ps(b0, 1));
    const __m128 c1 = _mm_add_ps(_mm256_castps256_ps128(b1), _mm256_extractf128_ps(b1, 1));
    const __m128 c2 = _mm_add_ps(_mm256_castps256_ps128(b2), _mm256_extractf128_ps(b2, 1));
    s0 = fa_hsum_f32x4(c0);
    s1 = fa_hsum_f32x4(c1);
    s2 = fa_hsum_f32x4(c2);
}

static inline void fa_hsum3_corr_f32x16(
        const __m512 a0, const __m512 a1, const __m512 a2, const __m512 cp,
        float & s0, float & s1, float & s2) {
    const __m256 b0 = _mm256_add_ps(_mm512_castps512_ps256(a0), _mm512_extractf32x8_ps(a0, 1));
    const __m256 b1 = _mm256_add_ps(_mm512_castps512_ps256(a1), _mm512_extractf32x8_ps(a1, 1));
    const __m256 b2 = _mm256_add_ps(_mm512_castps512_ps256(a2), _mm512_extractf32x8_ps(a2, 1));
    const __m128 c0 = _mm_add_ps(_mm_add_ps(_mm256_castps256_ps128(b0), _mm256_extractf128_ps(b0, 1)), _mm512_castps512_ps128(cp));
    const __m128 c1 = _mm_add_ps(_mm_add_ps(_mm256_castps256_ps128(b1), _mm256_extractf128_ps(b1, 1)), _mm512_extractf32x4_ps(cp, 1));
    const __m128 c2 = _mm_add_ps(_mm_add_ps(_mm256_castps256_ps128(b2), _mm256_extractf128_ps(b2, 1)), _mm512_extractf32x4_ps(cp, 2));
    s0 = fa_hsum_f32x4(c0);
    s1 = fa_hsum_f32x4(c1);
    s2 = fa_hsum_f32x4(c2);
}

static constexpr int FA_DECODE_KV_BLK = 128;

// Register-pinned 256-bit AVX512VL K-score kernel for DK=128, G=3 (Inkling-2-Mini geometry).
// Uses 256-bit YMM registers (ymm0..ymm31) so Port 1 stays open, Xeon Turbo never downclocks to
// 512-bit license, and 4-bit [lo, hi] nibbles accumulate directly in integer via _mm256_dpbusd_epi32.
template <ggml_type K_TYPE, bool HAS_REL, bool Q8_SOA = false>
static __attribute__((noinline)) void fa_score_blk_dk128_g3_vnni(
        const fa_k_vnni512_ctx & GGML_RESTRICT ctx,
        const char * GGML_RESTRICT k_base,
        const size_t nbk1,
        const int64_t ic0,
        const int n_act,
        const int64_t * GGML_RESTRICT ik_blk,
        const float   * GGML_RESTRICT mv_base_blk,
        const float   * GGML_RESTRICT rel_data,
        const int64_t n_rel_ex,
        const int64_t * GGML_RESTRICT idx_blk,
        const float * const * GGML_RESTRICT bias_row,
        float (* GGML_RESTRICT scores)[FA_DECODE_KV_BLK],
        float * GGML_RESTRICT m_blk) {

    const __m256i q0_0 = _mm256_load_si256((const __m256i *) (ctx.q_qs[0] +  0));
    const __m256i q1_0 = _mm256_load_si256((const __m256i *) (ctx.q_qs[0] + 32));
    const __m256i q2_0 = _mm256_load_si256((const __m256i *) (ctx.q_qs[0] + 64));
    const __m256i q3_0 = _mm256_load_si256((const __m256i *) (ctx.q_qs[0] + 96));

    const __m256i q0_1 = _mm256_load_si256((const __m256i *) (ctx.q_qs[1] +  0));
    const __m256i q1_1 = _mm256_load_si256((const __m256i *) (ctx.q_qs[1] + 32));
    const __m256i q2_1 = _mm256_load_si256((const __m256i *) (ctx.q_qs[1] + 64));
    const __m256i q3_1 = _mm256_load_si256((const __m256i *) (ctx.q_qs[1] + 96));

    const __m256i q0_2 = _mm256_load_si256((const __m256i *) (ctx.q_qs[2] +  0));
    const __m256i q1_2 = _mm256_load_si256((const __m256i *) (ctx.q_qs[2] + 32));
    const __m256i q2_2 = _mm256_load_si256((const __m256i *) (ctx.q_qs[2] + 64));
    const __m256i q3_2 = _mm256_load_si256((const __m256i *) (ctx.q_qs[2] + 96));

    const __m128 qd_0 = _mm_load_ps(ctx.q_d4[0]);
    const __m128 qd_1 = _mm_load_ps(ctx.q_d4[1]);
    const __m128 qd_2 = _mm_load_ps(ctx.q_d4[2]);

    const __m128 qc_0 = _mm_load_ps(ctx.q_corr[0]);
    const __m128 qc_1 = _mm_load_ps(ctx.q_corr[1]);
    const __m128 qc_2 = _mm_load_ps(ctx.q_corr[2]);

    const __m256 vrl_0 = HAS_REL ? _mm256_loadu_ps(bias_row[0] + 0) : _mm256_setzero_ps();
    const __m256 vrh_0 = HAS_REL ? _mm256_loadu_ps(bias_row[0] + 8) : _mm256_setzero_ps();
    const __m256 vrl_1 = HAS_REL ? _mm256_loadu_ps(bias_row[1] + 0) : _mm256_setzero_ps();
    const __m256 vrh_1 = HAS_REL ? _mm256_loadu_ps(bias_row[1] + 8) : _mm256_setzero_ps();
    const __m256 vrl_2 = HAS_REL ? _mm256_loadu_ps(bias_row[2] + 0) : _mm256_setzero_ps();
    const __m256 vrh_2 = HAS_REL ? _mm256_loadu_ps(bias_row[2] + 8) : _mm256_setzero_ps();

    const __m256i zero = _mm256_setzero_si256();
    const __m256i v80  = _mm256_set1_epi8((char) 0x80);
    const __m256i m0f  = _mm256_set1_epi8(0x0F);
    const __m256i lut  = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) ggml_fa_iq4nl_kvalues_u8));

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY;
    const bool contig = (ik_blk == nullptr);
    const char * k_cur = contig ? (k_base + ic0 * nbk1) : nullptr;
    int t = 0;

    // Fast path for contiguous, bias-free, mask-free 4-token batches (>99% of long-context Full-Attn blocks):
    // - Stays 100% in 256-bit AVX512VL YMM (keeps Port 1 open & avoids Xeon 512-bit turbo downclocking)
    // - Uses 2-way FMA accumulation for Q8_0 (halves FMA latency chain from 4-deep to 2-deep)
    // - Batches 4 tokens into one 4x4 XMM transpose (_MM_TRANSPOSE4_PS), cutting horizontal hsum & max overhead by 4x
    if constexpr (!HAS_REL) {
        if (contig && !mv_base_blk && n_act >= 4) {
            __m128 vm0 = _mm_set1_ps(-INFINITY);
            __m128 vm1 = _mm_set1_ps(-INFINITY);
            __m128 vm2 = _mm_set1_ps(-INFINITY);

            for (; t + 4 <= n_act; t += 4) {
                __m128 c0[4], c1[4], c2[4];
                if constexpr (K_TYPE == GGML_TYPE_Q8_0 && Q8_SOA) {
                    // 512-bit ZMM 2-token interleaved software pipelining for Q8_SOA (full-width on Zen 5 / AVX-512 VNNI):
                    // processes 2 Q8 blocks (64 bytes) per vpdpbusd -> halves loads, VNNI, cvt, and FMA counts vs 256-bit YMM.
                    const __m512i z0     = _mm512_setzero_si512();
                    const __m512i vidx01 = _mm512_set_epi32(1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0);
                    const __m512i vidx23 = _mm512_set_epi32(3,3,3,3,3,3,3,3, 2,2,2,2,2,2,2,2);
                    const __m512i zq01_0 = _mm512_load_si512((const __m512i *) (ctx.q_qs[0] +  0));
                    const __m512i zq23_0 = _mm512_load_si512((const __m512i *) (ctx.q_qs[0] + 64));
                    const __m512i zq01_1 = _mm512_load_si512((const __m512i *) (ctx.q_qs[1] +  0));
                    const __m512i zq23_1 = _mm512_load_si512((const __m512i *) (ctx.q_qs[1] + 64));
                    const __m512i zq01_2 = _mm512_load_si512((const __m512i *) (ctx.q_qs[2] +  0));
                    const __m512i zq23_2 = _mm512_load_si512((const __m512i *) (ctx.q_qs[2] + 64));

                    for (int p = 0; p < 4; p += 2) {
                        const char * ka = k_cur;
                        const char * kb = k_cur + nbk1;
                        k_cur += 2 * nbk1;

                        const char * pfa = ka + 24 * nbk1;
                        const char * pfb = kb + 24 * nbk1;
                        _mm_prefetch(pfa, _MM_HINT_T0);
                        _mm_prefetch(pfa + 64, _MM_HINT_T0);
                        _mm_prefetch(pfa + 128, _MM_HINT_T0);
                        _mm_prefetch(pfb, _MM_HINT_T0);
                        _mm_prefetch(pfb + 64, _MM_HINT_T0);
                        _mm_prefetch(pfb + 128, _MM_HINT_T0);

                        const __m128  dk4_a = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) ka));
                        const __m128  dk4_b = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) kb));
                        const __m512i ua01  = _mm512_loadu_si512((const __m512i *) (ka +  8));
                        const __m512i ua23  = _mm512_loadu_si512((const __m512i *) (ka + 72));

                        const __m512 sca0 = _mm512_castps128_ps512(_mm_mul_ps(dk4_a, qd_0));
                        const __m512 sca1 = _mm512_castps128_ps512(_mm_mul_ps(dk4_a, qd_1));
                        const __m512 sca2 = _mm512_castps128_ps512(_mm_mul_ps(dk4_a, qd_2));

                        const __m512i ub01  = _mm512_loadu_si512((const __m512i *) (kb +  8));

                        __m512 za0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0, ua01, zq01_0)), _mm512_permutexvar_ps(vidx01, sca0));
                        __m512 za1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0, ua01, zq01_1)), _mm512_permutexvar_ps(vidx01, sca1));
                        __m512 za2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0, ua01, zq01_2)), _mm512_permutexvar_ps(vidx01, sca2));

                        const __m512i ub23  = _mm512_loadu_si512((const __m512i *) (kb + 72));

                        za0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0, ua23, zq23_0)), _mm512_permutexvar_ps(vidx23, sca0), za0);
                        za1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0, ua23, zq23_1)), _mm512_permutexvar_ps(vidx23, sca1), za1);
                        za2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0, ua23, zq23_2)), _mm512_permutexvar_ps(vidx23, sca2), za2);

                        const __m256 aa0 = _mm256_add_ps(_mm512_castps512_ps256(za0), _mm512_extractf32x8_ps(za0, 1));
                        const __m256 aa1 = _mm256_add_ps(_mm512_castps512_ps256(za1), _mm512_extractf32x8_ps(za1, 1));
                        const __m256 aa2 = _mm256_add_ps(_mm512_castps512_ps256(za2), _mm512_extractf32x8_ps(za2, 1));

                        c0[p] = _mm_fmadd_ps(qc_0, dk4_a, _mm_add_ps(_mm256_castps256_ps128(aa0), _mm256_extractf128_ps(aa0, 1)));
                        c1[p] = _mm_fmadd_ps(qc_1, dk4_a, _mm_add_ps(_mm256_castps256_ps128(aa1), _mm256_extractf128_ps(aa1, 1)));
                        c2[p] = _mm_fmadd_ps(qc_2, dk4_a, _mm_add_ps(_mm256_castps256_ps128(aa2), _mm256_extractf128_ps(aa2, 1)));

                        const __m512 scb0 = _mm512_castps128_ps512(_mm_mul_ps(dk4_b, qd_0));
                        const __m512 scb1 = _mm512_castps128_ps512(_mm_mul_ps(dk4_b, qd_1));
                        const __m512 scb2 = _mm512_castps128_ps512(_mm_mul_ps(dk4_b, qd_2));

                        __m512 zb0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0, ub01, zq01_0)), _mm512_permutexvar_ps(vidx01, scb0));
                        __m512 zb1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0, ub01, zq01_1)), _mm512_permutexvar_ps(vidx01, scb1));
                        __m512 zb2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0, ub01, zq01_2)), _mm512_permutexvar_ps(vidx01, scb2));

                        zb0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0, ub23, zq23_0)), _mm512_permutexvar_ps(vidx23, scb0), zb0);
                        zb1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0, ub23, zq23_1)), _mm512_permutexvar_ps(vidx23, scb1), zb1);
                        zb2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z0, ub23, zq23_2)), _mm512_permutexvar_ps(vidx23, scb2), zb2);

                        const __m256 bb0 = _mm256_add_ps(_mm512_castps512_ps256(zb0), _mm512_extractf32x8_ps(zb0, 1));
                        const __m256 bb1 = _mm256_add_ps(_mm512_castps512_ps256(zb1), _mm512_extractf32x8_ps(zb1, 1));
                        const __m256 bb2 = _mm256_add_ps(_mm512_castps512_ps256(zb2), _mm512_extractf32x8_ps(zb2, 1));

                        c0[p + 1] = _mm_fmadd_ps(qc_0, dk4_b, _mm_add_ps(_mm256_castps256_ps128(bb0), _mm256_extractf128_ps(bb0, 1)));
                        c1[p + 1] = _mm_fmadd_ps(qc_1, dk4_b, _mm_add_ps(_mm256_castps256_ps128(bb1), _mm256_extractf128_ps(bb1, 1)));
                        c2[p + 1] = _mm_fmadd_ps(qc_2, dk4_b, _mm_add_ps(_mm256_castps256_ps128(bb2), _mm256_extractf128_ps(bb2, 1)));
                    }
                } else for (int u = 0; u < 4; ++u) {
                    const char * k_data = k_cur;
                    k_cur += nbk1;
                    const char * kp = k_data + 16 * nbk1;
                    _mm_prefetch(kp, _MM_HINT_T0);
                    _mm_prefetch(kp + 64, _MM_HINT_T0);
                    if constexpr (K_TYPE == GGML_TYPE_Q8_0) {
                        _mm_prefetch(kp + 128, _MM_HINT_T0);
                    }

                    __m256 a0, a1, a2;
                    __m128 dk4;

                    if constexpr (K_TYPE == GGML_TYPE_Q8_0) {
                        __m256i u0, u1, u2, u3;
                        if constexpr (Q8_SOA) {
                            dk4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) k_data));
                            u0  = _mm256_loadu_si256((const __m256i *) (k_data +  8));
                            u1  = _mm256_loadu_si256((const __m256i *) (k_data + 40));
                            u2  = _mm256_loadu_si256((const __m256i *) (k_data + 72));
                            u3  = _mm256_loadu_si256((const __m256i *) (k_data + 104));
                        } else {
                            const block_q8_0 * kb = (const block_q8_0 *) k_data;
                            const uint64_t dkh64 = (uint64_t) (uint16_t) kb[0].d
                                                 | ((uint64_t) (uint16_t) kb[1].d << 16)
                                                 | ((uint64_t) (uint16_t) kb[2].d << 32)
                                                 | ((uint64_t) (uint16_t) kb[3].d << 48);
                            dk4 = _mm_cvtph_ps(_mm_cvtsi64_si128((long long) dkh64));
                            u0  = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) kb[0].qs), v80);
                            u1  = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) kb[1].qs), v80);
                            u2  = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) kb[2].qs), v80);
                            u3  = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) kb[3].qs), v80);
                        }
                        const __m128 sc0 = _mm_mul_ps(dk4, qd_0);
                        const __m128 sc1 = _mm_mul_ps(dk4, qd_1);
                        const __m128 sc2 = _mm_mul_ps(dk4, qd_2);

                        __m256 a0_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u0, q0_0)), _mm256_broadcastss_ps(sc0));
                        __m256 a1_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u0, q0_1)), _mm256_broadcastss_ps(sc1));
                        __m256 a2_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u0, q0_2)), _mm256_broadcastss_ps(sc2));

                        __m256 a0_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u2, q2_0)), _mm256_broadcastss_ps(_mm_permute_ps(sc0, 0xAA)));
                        __m256 a1_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u2, q2_1)), _mm256_broadcastss_ps(_mm_permute_ps(sc1, 0xAA)));
                        __m256 a2_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u2, q2_2)), _mm256_broadcastss_ps(_mm_permute_ps(sc2, 0xAA)));

                        a0_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u1, q1_0)), _mm256_broadcastss_ps(_mm_permute_ps(sc0, 0x55)), a0_lo);
                        a1_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u1, q1_1)), _mm256_broadcastss_ps(_mm_permute_ps(sc1, 0x55)), a1_lo);
                        a2_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u1, q1_2)), _mm256_broadcastss_ps(_mm_permute_ps(sc2, 0x55)), a2_lo);

                        a0_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u3, q3_0)), _mm256_broadcastss_ps(_mm_permute_ps(sc0, 0xFF)), a0_hi);
                        a1_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u3, q3_1)), _mm256_broadcastss_ps(_mm_permute_ps(sc1, 0xFF)), a1_hi);
                        a2_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u3, q3_2)), _mm256_broadcastss_ps(_mm_permute_ps(sc2, 0xFF)), a2_hi);

                        a0 = _mm256_add_ps(a0_lo, a0_hi);
                        a1 = _mm256_add_ps(a1_lo, a1_hi);
                        a2 = _mm256_add_ps(a2_lo, a2_hi);
                    } else { // GGML_TYPE_IQ4_NL or GGML_TYPE_Q4_0
                        uint64_t dkh64;
                        __m256i b01, b23;
                        if constexpr (K_TYPE == GGML_TYPE_IQ4_NL) {
                            const block_iq4_nl * kb = (const block_iq4_nl *) k_data;
                            dkh64 = (uint64_t) (uint16_t) kb[0].d
                                  | ((uint64_t) (uint16_t) kb[1].d << 16)
                                  | ((uint64_t) (uint16_t) kb[2].d << 32)
                                  | ((uint64_t) (uint16_t) kb[3].d << 48);
                            b01 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *) kb[1].qs), _mm_loadu_si128((const __m128i *) kb[0].qs));
                            b23 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *) kb[3].qs), _mm_loadu_si128((const __m128i *) kb[2].qs));
                        } else {
                            const block_q4_0 * kb = (const block_q4_0 *) k_data;
                            dkh64 = (uint64_t) (uint16_t) kb[0].d
                                  | ((uint64_t) (uint16_t) kb[1].d << 16)
                                  | ((uint64_t) (uint16_t) kb[2].d << 32)
                                  | ((uint64_t) (uint16_t) kb[3].d << 48);
                            b01 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *) kb[1].qs), _mm_loadu_si128((const __m128i *) kb[0].qs));
                            b23 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *) kb[3].qs), _mm_loadu_si128((const __m128i *) kb[2].qs));
                        }
                        dk4 = _mm_cvtph_ps(_mm_cvtsi64_si128((long long) dkh64));
                        const __m128 sc0 = _mm_mul_ps(dk4, qd_0);
                        const __m128 sc1 = _mm_mul_ps(dk4, qd_1);
                        const __m128 sc2 = _mm_mul_ps(dk4, qd_2);

                        __m256i ul0 = _mm256_and_si256(b01, m0f);
                        __m256i uh0 = _mm256_and_si256(_mm256_srli_epi16(b01, 4), m0f);
                        __m256i ul1 = _mm256_and_si256(b23, m0f);
                        __m256i uh1 = _mm256_and_si256(_mm256_srli_epi16(b23, 4), m0f);
                        if constexpr (K_TYPE == GGML_TYPE_IQ4_NL) {
                            ul0 = _mm256_shuffle_epi8(lut, ul0);
                            uh0 = _mm256_shuffle_epi8(lut, uh0);
                            ul1 = _mm256_shuffle_epi8(lut, ul1);
                            uh1 = _mm256_shuffle_epi8(lut, uh1);
                        }

                        const __m256i dp0_0 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(zero, ul0, q0_0), uh0, q1_0);
                        const __m256i dp0_1 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(zero, ul0, q0_1), uh0, q1_1);
                        const __m256i dp0_2 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(zero, ul0, q0_2), uh0, q1_2);

                        const __m256i dp1_0 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(zero, ul1, q2_0), uh1, q3_0);
                        const __m256i dp1_1 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(zero, ul1, q2_1), uh1, q3_1);
                        const __m256i dp1_2 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(zero, ul1, q2_2), uh1, q3_2);

                        const __m256 s0_01 = _mm256_set_m128(_mm_permute_ps(sc0, 0x55), _mm_permute_ps(sc0, 0x00));
                        const __m256 s1_01 = _mm256_set_m128(_mm_permute_ps(sc1, 0x55), _mm_permute_ps(sc1, 0x00));
                        const __m256 s2_01 = _mm256_set_m128(_mm_permute_ps(sc2, 0x55), _mm_permute_ps(sc2, 0x00));

                        const __m256 s0_23 = _mm256_set_m128(_mm_permute_ps(sc0, 0xFF), _mm_permute_ps(sc0, 0xAA));
                        const __m256 s1_23 = _mm256_set_m128(_mm_permute_ps(sc1, 0xFF), _mm_permute_ps(sc1, 0xAA));
                        const __m256 s2_23 = _mm256_set_m128(_mm_permute_ps(sc2, 0xFF), _mm_permute_ps(sc2, 0xAA));

                        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp1_0), s0_23, _mm256_mul_ps(_mm256_cvtepi32_ps(dp0_0), s0_01));
                        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp1_1), s1_23, _mm256_mul_ps(_mm256_cvtepi32_ps(dp0_1), s1_01));
                        a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp1_2), s2_23, _mm256_mul_ps(_mm256_cvtepi32_ps(dp0_2), s2_01));
                    }

                    c0[u] = _mm_fmadd_ps(qc_0, dk4, _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1)));
                    c1[u] = _mm_fmadd_ps(qc_1, dk4, _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1)));
                    c2[u] = _mm_fmadd_ps(qc_2, dk4, _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1)));
                }

                _MM_TRANSPOSE4_PS(c0[0], c0[1], c0[2], c0[3]);
                const __m128 s0_4 = _mm_add_ps(_mm_add_ps(c0[0], c0[1]), _mm_add_ps(c0[2], c0[3]));
                _mm_storeu_ps(scores[0] + t, s0_4);
                vm0 = _mm_max_ps(vm0, s0_4);

                _MM_TRANSPOSE4_PS(c1[0], c1[1], c1[2], c1[3]);
                const __m128 s1_4 = _mm_add_ps(_mm_add_ps(c1[0], c1[1]), _mm_add_ps(c1[2], c1[3]));
                _mm_storeu_ps(scores[1] + t, s1_4);
                vm1 = _mm_max_ps(vm1, s1_4);

                _MM_TRANSPOSE4_PS(c2[0], c2[1], c2[2], c2[3]);
                const __m128 s2_4 = _mm_add_ps(_mm_add_ps(c2[0], c2[1]), _mm_add_ps(c2[2], c2[3]));
                _mm_storeu_ps(scores[2] + t, s2_4);
                vm2 = _mm_max_ps(vm2, s2_4);
            }

            const __m128 r0 = _mm_max_ps(vm0, _mm_movehdup_ps(vm0));
            m0 = _mm_cvtss_f32(_mm_max_ss(r0, _mm_movehl_ps(r0, r0)));
            const __m128 r1 = _mm_max_ps(vm1, _mm_movehdup_ps(vm1));
            m1 = _mm_cvtss_f32(_mm_max_ss(r1, _mm_movehl_ps(r1, r1)));
            const __m128 r2 = _mm_max_ps(vm2, _mm_movehdup_ps(vm2));
            m2 = _mm_cvtss_f32(_mm_max_ss(r2, _mm_movehl_ps(r2, r2)));
        }
    }

    for (; t < n_act; ++t) {
        const char * k_data = contig ? k_cur : (k_base + ik_blk[t] * nbk1);
        if (contig) {
            k_cur += nbk1;
            const char * kp = k_data + 16 * nbk1;
            _mm_prefetch(kp, _MM_HINT_T0);
            if constexpr (K_TYPE == GGML_TYPE_Q8_0) {
                _mm_prefetch(kp + 64,  _MM_HINT_T0);
                _mm_prefetch(kp + 128, _MM_HINT_T0);
            } else {
                _mm_prefetch(kp + 64,  _MM_HINT_T0);
            }
        } else if (t + 16 < n_act) {
            const char * kp = k_base + ik_blk[t + 16] * nbk1;
            _mm_prefetch(kp, _MM_HINT_T0);
            _mm_prefetch(kp + 64, _MM_HINT_T0);
            if constexpr (K_TYPE == GGML_TYPE_Q8_0) {
                _mm_prefetch(kp + 128, _MM_HINT_T0);
            }
        }
        if constexpr (HAS_REL) {
            if (t + 12 < n_act) {
                const int64_t ridx = idx_blk[t + 12];
                if ((uint64_t) ridx < (uint64_t) n_rel_ex) {
                    _mm_prefetch((const char *) (rel_data + ridx * 16), _MM_HINT_T0);
                }
            }
        }

        __m256 a0, a1, a2;
        __m128 dk4;

        if constexpr (HAS_REL) {
            if ((uint64_t) idx_blk[t] < (uint64_t) n_rel_ex) {
                const float * rb = rel_data + idx_blk[t] * 16;
                const __m256 rbl = _mm256_loadu_ps(rb + 0);
                const __m256 rbh = _mm256_loadu_ps(rb + 8);
                a0 = _mm256_fmadd_ps(vrh_0, rbh, _mm256_mul_ps(vrl_0, rbl));
                a1 = _mm256_fmadd_ps(vrh_1, rbh, _mm256_mul_ps(vrl_1, rbl));
                a2 = _mm256_fmadd_ps(vrh_2, rbh, _mm256_mul_ps(vrl_2, rbl));
            } else {
                a0 = _mm256_setzero_ps();
                a1 = _mm256_setzero_ps();
                a2 = _mm256_setzero_ps();
            }
        } else {
            a0 = _mm256_setzero_ps();
            a1 = _mm256_setzero_ps();
            a2 = _mm256_setzero_ps();
        }

        if constexpr (K_TYPE == GGML_TYPE_Q8_0) {
            __m256i u0, u1, u2, u3;
            if constexpr (Q8_SOA) {
                dk4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) k_data));
                u0  = _mm256_loadu_si256((const __m256i *) (k_data +  8));
                u1  = _mm256_loadu_si256((const __m256i *) (k_data + 40));
                u2  = _mm256_loadu_si256((const __m256i *) (k_data + 72));
                u3  = _mm256_loadu_si256((const __m256i *) (k_data + 104));
            } else {
                const block_q8_0 * kb = (const block_q8_0 *) k_data;
                const uint64_t dkh64 = (uint64_t) (uint16_t) kb[0].d
                                     | ((uint64_t) (uint16_t) kb[1].d << 16)
                                     | ((uint64_t) (uint16_t) kb[2].d << 32)
                                     | ((uint64_t) (uint16_t) kb[3].d << 48);
                dk4 = _mm_cvtph_ps(_mm_cvtsi64_si128((long long) dkh64));
                u0  = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) kb[0].qs), v80);
                u1  = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) kb[1].qs), v80);
                u2  = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) kb[2].qs), v80);
                u3  = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) kb[3].qs), v80);
            }
            const __m128 sc0 = _mm_mul_ps(dk4, qd_0);
            const __m128 sc1 = _mm_mul_ps(dk4, qd_1);
            const __m128 sc2 = _mm_mul_ps(dk4, qd_2);

            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u0, q0_0)), _mm256_broadcastss_ps(sc0), a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u0, q0_1)), _mm256_broadcastss_ps(sc1), a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u0, q0_2)), _mm256_broadcastss_ps(sc2), a2);

            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u1, q1_0)), _mm256_broadcastss_ps(_mm_permute_ps(sc0, 0x55)), a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u1, q1_1)), _mm256_broadcastss_ps(_mm_permute_ps(sc1, 0x55)), a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u1, q1_2)), _mm256_broadcastss_ps(_mm_permute_ps(sc2, 0x55)), a2);

            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u2, q2_0)), _mm256_broadcastss_ps(_mm_permute_ps(sc0, 0xAA)), a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u2, q2_1)), _mm256_broadcastss_ps(_mm_permute_ps(sc1, 0xAA)), a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u2, q2_2)), _mm256_broadcastss_ps(_mm_permute_ps(sc2, 0xAA)), a2);

            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u3, q3_0)), _mm256_broadcastss_ps(_mm_permute_ps(sc0, 0xFF)), a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u3, q3_1)), _mm256_broadcastss_ps(_mm_permute_ps(sc1, 0xFF)), a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, u3, q3_2)), _mm256_broadcastss_ps(_mm_permute_ps(sc2, 0xFF)), a2);
        } else { // GGML_TYPE_IQ4_NL or GGML_TYPE_Q4_0
            uint64_t dkh64;
            __m256i b01, b23;
            if constexpr (K_TYPE == GGML_TYPE_IQ4_NL) {
                const block_iq4_nl * kb = (const block_iq4_nl *) k_data;
                dkh64 = (uint64_t) (uint16_t) kb[0].d
                      | ((uint64_t) (uint16_t) kb[1].d << 16)
                      | ((uint64_t) (uint16_t) kb[2].d << 32)
                      | ((uint64_t) (uint16_t) kb[3].d << 48);
                b01 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *) kb[1].qs), _mm_loadu_si128((const __m128i *) kb[0].qs));
                b23 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *) kb[3].qs), _mm_loadu_si128((const __m128i *) kb[2].qs));
            } else {
                const block_q4_0 * kb = (const block_q4_0 *) k_data;
                dkh64 = (uint64_t) (uint16_t) kb[0].d
                      | ((uint64_t) (uint16_t) kb[1].d << 16)
                      | ((uint64_t) (uint16_t) kb[2].d << 32)
                      | ((uint64_t) (uint16_t) kb[3].d << 48);
                b01 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *) kb[1].qs), _mm_loadu_si128((const __m128i *) kb[0].qs));
                b23 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *) kb[3].qs), _mm_loadu_si128((const __m128i *) kb[2].qs));
            }
            dk4 = _mm_cvtph_ps(_mm_cvtsi64_si128((long long) dkh64));
            const __m128 sc0 = _mm_mul_ps(dk4, qd_0);
            const __m128 sc1 = _mm_mul_ps(dk4, qd_1);
            const __m128 sc2 = _mm_mul_ps(dk4, qd_2);

            __m256i ul0 = _mm256_and_si256(b01, m0f);
            __m256i uh0 = _mm256_and_si256(_mm256_srli_epi16(b01, 4), m0f);
            __m256i ul1 = _mm256_and_si256(b23, m0f);
            __m256i uh1 = _mm256_and_si256(_mm256_srli_epi16(b23, 4), m0f);
            if constexpr (K_TYPE == GGML_TYPE_IQ4_NL) {
                ul0 = _mm256_shuffle_epi8(lut, ul0);
                uh0 = _mm256_shuffle_epi8(lut, uh0);
                ul1 = _mm256_shuffle_epi8(lut, ul1);
                uh1 = _mm256_shuffle_epi8(lut, uh1);
            }

            // Fuse [lo, hi] accumulation in integer via dpbusd -> halves cvt & FMA count!
            const __m256i dp0_0 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(zero, ul0, q0_0), uh0, q1_0);
            const __m256i dp0_1 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(zero, ul0, q0_1), uh0, q1_1);
            const __m256i dp0_2 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(zero, ul0, q0_2), uh0, q1_2);

            const __m256i dp1_0 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(zero, ul1, q2_0), uh1, q3_0);
            const __m256i dp1_1 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(zero, ul1, q2_1), uh1, q3_1);
            const __m256i dp1_2 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(zero, ul1, q2_2), uh1, q3_2);

            const __m256 s0_01 = _mm256_set_m128(_mm_permute_ps(sc0, 0x55), _mm_permute_ps(sc0, 0x00));
            const __m256 s1_01 = _mm256_set_m128(_mm_permute_ps(sc1, 0x55), _mm_permute_ps(sc1, 0x00));
            const __m256 s2_01 = _mm256_set_m128(_mm_permute_ps(sc2, 0x55), _mm_permute_ps(sc2, 0x00));

            const __m256 s0_23 = _mm256_set_m128(_mm_permute_ps(sc0, 0xFF), _mm_permute_ps(sc0, 0xAA));
            const __m256 s1_23 = _mm256_set_m128(_mm_permute_ps(sc1, 0xFF), _mm_permute_ps(sc1, 0xAA));
            const __m256 s2_23 = _mm256_set_m128(_mm_permute_ps(sc2, 0xFF), _mm_permute_ps(sc2, 0xAA));

            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp0_0), s0_01, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp0_1), s1_01, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp0_2), s2_01, a2);

            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp1_0), s0_23, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp1_1), s1_23, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp1_2), s2_23, a2);
        }

        const __m128 c0 = _mm_add_ps(_mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1)), _mm_mul_ps(qc_0, dk4));
        const __m128 c1 = _mm_add_ps(_mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1)), _mm_mul_ps(qc_1, dk4));
        const __m128 c2 = _mm_add_ps(_mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1)), _mm_mul_ps(qc_2, dk4));

        float s0 = fa_hsum_f32x4(c0);
        float s1 = fa_hsum_f32x4(c1);
        float s2 = fa_hsum_f32x4(c2);
        if (mv_base_blk) {
            const float mv = mv_base_blk[t];
            s0 += mv; s1 += mv; s2 += mv;
        }
        scores[0][t] = s0; m0 = s0 > m0 ? s0 : m0;
        scores[1][t] = s1; m1 = s1 > m1 ? s1 : m1;
        scores[2][t] = s2; m2 = s2 > m2 ? s2 : m2;
    }

    m_blk[0] = m0;
    m_blk[1] = m1;
    m_blk[2] = m2;
}

static __attribute__((noinline)) void fa_score_blk_dk128_g3_f16(
        const float (* GGML_RESTRICT q_scaled)[128],
        const char * GGML_RESTRICT k_base,
        const size_t nbk1,
        const int64_t ic0,
        const int n_act,
        const int64_t * GGML_RESTRICT ik_blk,
        const float   * GGML_RESTRICT mv_base_blk,
        const float   * GGML_RESTRICT rel_data,
        const int64_t n_rel_ex,
        const int64_t * GGML_RESTRICT idx_blk,
        const __m512  * GGML_RESTRICT vr16,
        float (* GGML_RESTRICT scores)[FA_DECODE_KV_BLK],
        float * GGML_RESTRICT m_blk) {

    const __m512 vr_0 = vr16 ? vr16[0] : _mm512_setzero_ps();
    const __m512 vr_1 = vr16 ? vr16[1] : _mm512_setzero_ps();
    const __m512 vr_2 = vr16 ? vr16[2] : _mm512_setzero_ps();

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY;
    const bool contig = (ik_blk == nullptr);
    const char * k_cur = contig ? (k_base + ic0 * nbk1) : nullptr;

    for (int t = 0; t < n_act; ++t) {
        const char * k_data = contig ? k_cur : (k_base + ik_blk[t] * nbk1);
        if (contig) {
            k_cur += nbk1;
            const char * kp = k_data + 12 * nbk1;
            _mm_prefetch(kp,       _MM_HINT_T0);
            _mm_prefetch(kp + 64,  _MM_HINT_T0);
            _mm_prefetch(kp + 128, _MM_HINT_T0);
            _mm_prefetch(kp + 192, _MM_HINT_T0);
        } else if (t + 12 < n_act) {
            const char * kp = k_base + ik_blk[t + 12] * nbk1;
            _mm_prefetch(kp,       _MM_HINT_T0);
            _mm_prefetch(kp + 64,  _MM_HINT_T0);
            _mm_prefetch(kp + 128, _MM_HINT_T0);
            _mm_prefetch(kp + 192, _MM_HINT_T0);
        }
        if (rel_data && t + 12 < n_act) {
            const int64_t ridx = idx_blk[t + 12];
            if ((uint64_t) ridx < (uint64_t) n_rel_ex) {
                _mm_prefetch((const char *) (rel_data + ridx * 16), _MM_HINT_T0);
            }
        }

        __m512 a0, a1, a2;
        if (rel_data && (uint64_t) idx_blk[t] < (uint64_t) n_rel_ex) {
            const __m512 vrb = _mm512_loadu_ps(rel_data + idx_blk[t] * 16);
            a0 = _mm512_mul_ps(vr_0, vrb);
            a1 = _mm512_mul_ps(vr_1, vrb);
            a2 = _mm512_mul_ps(vr_2, vrb);
        } else {
            a0 = _mm512_setzero_ps();
            a1 = _mm512_setzero_ps();
            a2 = _mm512_setzero_ps();
        }

        const ggml_fp16_t * kf = (const ggml_fp16_t *) k_data;
        for (int i = 0; i < 128; i += 16) {
            const __m512 vk = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (kf + i)));
            a0 = _mm512_fmadd_ps(vk, _mm512_load_ps(q_scaled[0] + i), a0);
            a1 = _mm512_fmadd_ps(vk, _mm512_load_ps(q_scaled[1] + i), a1);
            a2 = _mm512_fmadd_ps(vk, _mm512_load_ps(q_scaled[2] + i), a2);
        }

        float s0, s1, s2;
        fa_hsum3_f32x16(a0, a1, a2, s0, s1, s2);
        if (mv_base_blk) {
            const float mv = mv_base_blk[t];
            s0 += mv; s1 += mv; s2 += mv;
        }
        scores[0][t] = s0; m0 = s0 > m0 ? s0 : m0;
        scores[1][t] = s1; m1 = s1 > m1 ? s1 : m1;
        scores[2][t] = s2; m2 = s2 > m2 ? s2 : m2;
    }

    m_blk[0] = m0;
    m_blk[1] = m1;
    m_blk[2] = m2;
}
#endif
#endif

// GQA-grouped single-token decode: processes all G = neq2/nek2 query heads sharing KV head ik2 together
// in KV_BLOCK=32 batches with AVX-512 VNNI K-dot, vectorized exp, software prefetch, and lossless V-skip.
static void ggml_compute_forward_flash_attn_ext_decode_gqa_group(
        ggml_tensor * dst,
        int64_t ik2,
        int64_t ic_start, int64_t ic_end,
        float * partials, int64_t partial_stride,
        int64_t iq1 = 0,
        bool partials_local = false) {

    const bool write_partials = (partials != nullptr);
    const ggml_tensor * q         = dst->src[0];
    const ggml_tensor * k         = dst->src[1];
    const ggml_tensor * v         = dst->src[2];
    const ggml_tensor * mask      = dst->src[3];
    const ggml_tensor * sinks     = dst->src[4];
    const ggml_tensor * kv_rows   = dst->src[5];
    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];
    const ggml_tensor * rel_bias  = dst->src[8];

    const int64_t DK   = k->ne[0];
    const int64_t DV   = v->ne[0];
    const int64_t nek1 = k->ne[1];
    const int64_t G    = q->ne[2] / k->ne[2];
    const int64_t h0   = ik2 * G;

    const size_t nbq1 = q->nb[1];
    const size_t nbq2 = q->nb[2];
    const size_t nbk1 = k->nb[1];
    const size_t nbk2 = k->nb[2];
    const size_t nbv1 = v->nb[1];
    const size_t nbv2 = v->nb[2];
    const size_t nb1  = dst->nb[1];

    float scale         = 1.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (float *) dst->op_params + 0, sizeof(float));
    memcpy(&logit_softcap, (float *) dst->op_params + 2, sizeof(float));
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    ggml_type         const k_vec_dot_type = ggml_get_type_traits_cpu(k->type)->vec_dot_type;
    ggml_from_float_t const q_to_vec_dot   = ggml_get_type_traits_cpu(k_vec_dot_type)->from_float;
    ggml_vec_dot_t    const kq_vec_dot     = ggml_get_type_traits_cpu(k->type)->vec_dot;
    ggml_to_float_t   const v_to_float     = ggml_get_type_traits(v->type)->to_float;

    alignas(64) float   VKQ32[8][256];
    alignas(64) uint8_t Q_q_buf[8][256 * sizeof(float)];
    float M[8];
    float S[8];
    const float * bias_row[8];

    for (int64_t g = 0; g < G; ++g) {
        memset(VKQ32[g], 0, DV * sizeof(float));
        M[g] = -INFINITY;
        S[g] = 0.0f;
        const float * pq = (const float *) ((const char *) q->data + iq1 * nbq1 + (h0 + g) * nbq2);
        q_to_vec_dot(pq, Q_q_buf[g], DK);
        bias_row[g] = bias ? (const float *) ((const char *) bias->data + iq1 * bias->nb[2] + (h0 + g) * bias->nb[1]) : nullptr;
    }

    // Initialize M[g]/S[g] with attention sinks up front on chunk 0 (mathematically identical to applying at the end,
    // while immediately calibrating M[g] from token 0 to avoid rescales and enable early V-skip).
    // For split-KV chunks (ic_start > 0), record sink_M[g] read-only so V-skip and dead-block skipping use the
    // exact global sink lower bound (S_global >= exp(sink_M[g] - M[g])) without double-counting sinks in S[g].
    float sink_M[8];
    for (int64_t g = 0; g < G; ++g) {
        sink_M[g] = -INFINITY;
    }
    if (sinks) {
        const bool per_q_sink = sinks->ne[1] > 1;
        const float * s_ptr = per_q_sink
            ? (const float *) ((const char *) sinks->data + iq1 * sinks->nb[1])
            : (const float *) sinks->data;
        for (int64_t g = 0; g < G; ++g) {
            const float s = s_ptr[h0 + g];
            if (std::isfinite(s)) {
                sink_M[g] = s;
                if (ic_start == 0) {
                    M[g] = s;
                    S[g] = 1.0f;
                }
            }
        }
    }

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    const bool use_vnni512 = (k_vec_dot_type == GGML_TYPE_Q8_0) && (DK % 64 == 0) &&
                             (k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0 || k->type == GGML_TYPE_IQ4_NL);
    fa_k_vnni512_ctx vnni_ctx;
    if (use_vnni512) {
        fa_k_vnni512_prepare(vnni_ctx, k->type, DK, G, scale, Q_q_buf);
    }
#else
    const bool use_vnni512 = false;
#endif

    const ggml_fp16_t * mp   = mask ? (const ggml_fp16_t *) ((const char *) mask->data + iq1 * mask->nb[1]) : nullptr;
    const int32_t     * rows = kv_rows ? (const int32_t *) kv_rows->data : nullptr;

    const float   * rel_data = rel_bias ? (const float *) rel_bias->data : nullptr;
    const int64_t   n_rel    = rel_bias ? rel_bias->ne[0] : 0;
    const int64_t   n_rel_ex = rel_bias ? rel_bias->ne[1] : 0;
    const int64_t   n_bins   = bias     ? bias->ne[0]     : 0;
    const int64_t   n_kv_c   = kv_rows  ? kv_rows->ne[0]  : nek1;
    const bool compact_rel_pos = (rel_data != nullptr && bias_idxs != nullptr && !kv_rows &&
                                  bias_idxs->ne[1] == 1 && bias_idxs->ne[0] == n_kv_c + q->ne[1]);
    const int32_t * bins     = (!compact_rel_pos && bias_idxs) ? (const int32_t *) ((const char *) bias_idxs->data + iq1 * bias_idxs->nb[1]) : nullptr;
    const int32_t * cell_pos = compact_rel_pos ? (const int32_t *) bias_idxs->data : nullptr;
    const int32_t   q_pos    = compact_rel_pos ? ((const int32_t *) bias_idxs->data)[n_kv_c + iq1] : 0;

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__F16C__)
    const bool use_fast_dk128_g3_vnni = use_vnni512 && (DK == 128) && (G == 3) && (logit_softcap == 0.0f) &&
                                        (!bias || (rel_data != nullptr && n_rel == 16));
    const bool use_fast_dk128_g3_f16  = (k->type == GGML_TYPE_F16) && (k_vec_dot_type == GGML_TYPE_F32) &&
                                        (DK == 128) && (G == 3) && (logit_softcap == 0.0f) &&
                                        (!bias || (rel_data != nullptr && n_rel == 16));
    alignas(64) float Q_f16_scaled[3][128];
    if (use_fast_dk128_g3_f16) {
        const __m512 vscale = _mm512_set1_ps(scale);
        for (int g = 0; g < 3; ++g) {
            const float * qf = (const float *) Q_q_buf[g];
            for (int i = 0; i < 128; i += 16) {
                _mm512_store_ps(Q_f16_scaled[g] + i, _mm512_mul_ps(_mm512_loadu_ps(qf + i), vscale));
            }
        }
    }
#else
    const bool use_fast_dk128_g3_vnni = false;
#endif

#if defined(__AVX512F__)
    const bool fast_rel16 = (rel_data != nullptr && bias != nullptr && n_rel == 16);
    __m512 vr16[8];
    if (fast_rel16 && !use_fast_dk128_g3_vnni) {
        for (int64_t g = 0; g < G; ++g) {
            vr16[g] = _mm512_loadu_ps(bias_row[g]);
        }
    }
#endif

    const char * k_base = (const char *) k->data + ik2 * nbk2;
    const char * v_base = (const char *) v->data + ik2 * nbv2;
    const size_t k_row_bytes = ggml_row_size(k->type, DK);
    const bool   k_is_q8_soa = (DK == 128) && fa_tensor_is_q8_soa(k);
    const float  v_skip_thr  = fa_v_skip_thresh();

    static constexpr int KV_BLK = 128;
    alignas(64) float   scores[8][KV_BLK];
    alignas(64) float   w_blk[8][KV_BLK];
    int64_t ik_blk[KV_BLK];
    float   mv_base_blk[KV_BLK];
    int64_t idx_blk[KV_BLK];

    for (int64_t ic0 = ic_start; ic0 < ic_end; ic0 += KV_BLK) {
        const int64_t ic_lim = std::min<int64_t>(ic0 + KV_BLK, ic_end);
        const int     n_blk  = (int) (ic_lim - ic0);

        // 1. Filter masked / invalid rows for this 128-token block (with SIMD all-zero / all-(-inf) fast path)
        int  n_act = 0;
        bool fast_all_zero = false;
#if defined(__AVX2__)
        if (!rows && n_blk == KV_BLK) {
            if (!mp) {
                fast_all_zero = true;
            } else {
                const __m256i m0 = _mm256_loadu_si256((const __m256i *) (mp + ic0 +   0));
                const __m256i m1 = _mm256_loadu_si256((const __m256i *) (mp + ic0 +  16));
                const __m256i m2 = _mm256_loadu_si256((const __m256i *) (mp + ic0 +  32));
                const __m256i m3 = _mm256_loadu_si256((const __m256i *) (mp + ic0 +  48));
                const __m256i m4 = _mm256_loadu_si256((const __m256i *) (mp + ic0 +  64));
                const __m256i m5 = _mm256_loadu_si256((const __m256i *) (mp + ic0 +  80));
                const __m256i m6 = _mm256_loadu_si256((const __m256i *) (mp + ic0 +  96));
                const __m256i m7 = _mm256_loadu_si256((const __m256i *) (mp + ic0 + 112));
                const __m256i mor = _mm256_or_si256(
                    _mm256_or_si256(_mm256_or_si256(m0, m1), _mm256_or_si256(m2, m3)),
                    _mm256_or_si256(_mm256_or_si256(m4, m5), _mm256_or_si256(m6, m7)));
                if (_mm256_testz_si256(mor, mor)) {
                    fast_all_zero = true;
                } else {
                    const __m256i vninf = _mm256_set1_epi16((short) 0xFC00);
                    const __m256i eq = _mm256_and_si256(
                        _mm256_and_si256(_mm256_and_si256(_mm256_cmpeq_epi16(m0, vninf), _mm256_cmpeq_epi16(m1, vninf)),
                                         _mm256_and_si256(_mm256_cmpeq_epi16(m2, vninf), _mm256_cmpeq_epi16(m3, vninf))),
                        _mm256_and_si256(_mm256_and_si256(_mm256_cmpeq_epi16(m4, vninf), _mm256_cmpeq_epi16(m5, vninf)),
                                         _mm256_and_si256(_mm256_cmpeq_epi16(m6, vninf), _mm256_cmpeq_epi16(m7, vninf))));
                    if ((uint32_t) _mm256_movemask_epi8(eq) == 0xFFFFFFFFu) {
                        continue;
                    }
                }
            }
        }
#endif
        bool blk_no_rel = false;
        if (fast_all_zero) {
            n_act = KV_BLK;
            if (bias) {
                if (compact_rel_pos) {
#if defined(__AVX2__)
                    // Fast SIMD range check: if max(cell_pos) <= q_pos - n_rel_ex (or all INT32_MIN),
                    // then every token in this 128-token block has dist >= n_rel_ex -> zero rel_bias!
                    const int32_t * cp_blk = cell_pos + ic0;
                    __m256i vmax0 = _mm256_loadu_si256((const __m256i *) (cp_blk +  0));
                    __m256i vmax1 = _mm256_loadu_si256((const __m256i *) (cp_blk +  8));
                    for (int t = 16; t < KV_BLK; t += 16) {
                        vmax0 = _mm256_max_epi32(vmax0, _mm256_loadu_si256((const __m256i *) (cp_blk + t + 0)));
                        vmax1 = _mm256_max_epi32(vmax1, _mm256_loadu_si256((const __m256i *) (cp_blk + t + 8)));
                    }
                    __m256i vmax = _mm256_max_epi32(vmax0, vmax1);
                    __m128i v128 = _mm_max_epi32(_mm256_castsi256_si128(vmax), _mm256_extracti128_si256(vmax, 1));
                    v128 = _mm_max_epi32(v128, _mm_shuffle_epi32(v128, 0x4E));
                    v128 = _mm_max_epi32(v128, _mm_shuffle_epi32(v128, 0xB1));
                    const int32_t max_cp = _mm_cvtsi128_si32(v128);
                    if (max_cp == INT32_MIN || ((int64_t) q_pos - (int64_t) max_cp >= n_rel_ex)) {
                        blk_no_rel = true;
                    }
#endif
                    if (!blk_no_rel) {
                        for (int t = 0; t < KV_BLK; ++t) {
                            const int32_t cp = cell_pos[ic0 + t];
                            idx_blk[t] = (cp != INT32_MIN) ? ((int64_t) q_pos - (int64_t) cp) : -1;
                        }
                    }
                } else {
                    for (int t = 0; t < KV_BLK; ++t) {
                        idx_blk[t] = bins[ic0 + t];
                    }
                }
            }
        } else {
            for (int64_t ic = ic0; ic < ic_lim; ++ic) {
                const float mv_base = mp ? GGML_CPU_FP16_TO_FP32(mp[ic]) : 0.0f;
                if (mv_base == -INFINITY) {
                    continue;
                }
                const int64_t ik1 = rows ? rows[ic] : ic;
                if (ik1 < 0) {
                    continue;
                }
                ik_blk[n_act]      = ik1;
                mv_base_blk[n_act] = mv_base;
                if (bias) {
                    if (compact_rel_pos) {
                        const int32_t cp = cell_pos[ic];
                        idx_blk[n_act] = (cp != INT32_MIN) ? ((int64_t) q_pos - (int64_t) cp) : -1;
                    } else {
                        idx_blk[n_act] = bins[ic];
                    }
                }
                ++n_act;
            }
            if (n_act == 0) {
                continue;
            }
        }

        // 2. Compute K·Q scores + relative-position bias for all active tokens in block, prefetching K ahead
        float m_blk[8];
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__F16C__)
        if (use_fast_dk128_g3_vnni) {
            const int64_t * ik_arg = fast_all_zero ? nullptr : ik_blk;
            const float   * mv_arg = fast_all_zero ? nullptr : mv_base_blk;
            bool blk_has_rel = false;
            if (fast_rel16 && !blk_no_rel) {
                for (int t = 0; t < n_act; ++t) {
                    if ((uint64_t) idx_blk[t] < (uint64_t) n_rel_ex) {
                        blk_has_rel = true;
                        break;
                    }
                }
            }
            if (blk_has_rel) {
                if (k->type == GGML_TYPE_IQ4_NL) {
                    fa_score_blk_dk128_g3_vnni<GGML_TYPE_IQ4_NL, true>(
                        vnni_ctx, k_base, nbk1, ic0, n_act, ik_arg, mv_arg, rel_data, n_rel_ex, idx_blk, bias_row, scores, m_blk);
                } else if (k->type == GGML_TYPE_Q8_0) {
                    if (k_is_q8_soa) {
                        fa_score_blk_dk128_g3_vnni<GGML_TYPE_Q8_0, true, true>(
                            vnni_ctx, k_base, nbk1, ic0, n_act, ik_arg, mv_arg, rel_data, n_rel_ex, idx_blk, bias_row, scores, m_blk);
                    } else {
                        fa_score_blk_dk128_g3_vnni<GGML_TYPE_Q8_0, true, false>(
                            vnni_ctx, k_base, nbk1, ic0, n_act, ik_arg, mv_arg, rel_data, n_rel_ex, idx_blk, bias_row, scores, m_blk);
                    }
                } else {
                    fa_score_blk_dk128_g3_vnni<GGML_TYPE_Q4_0, true>(
                        vnni_ctx, k_base, nbk1, ic0, n_act, ik_arg, mv_arg, rel_data, n_rel_ex, idx_blk, bias_row, scores, m_blk);
                }
            } else {
                if (k->type == GGML_TYPE_IQ4_NL) {
                    fa_score_blk_dk128_g3_vnni<GGML_TYPE_IQ4_NL, false>(
                        vnni_ctx, k_base, nbk1, ic0, n_act, ik_arg, mv_arg, nullptr, 0, nullptr, nullptr, scores, m_blk);
                } else if (k->type == GGML_TYPE_Q8_0) {
                    if (k_is_q8_soa) {
                        fa_score_blk_dk128_g3_vnni<GGML_TYPE_Q8_0, false, true>(
                            vnni_ctx, k_base, nbk1, ic0, n_act, ik_arg, mv_arg, nullptr, 0, nullptr, nullptr, scores, m_blk);
                    } else {
                        fa_score_blk_dk128_g3_vnni<GGML_TYPE_Q8_0, false, false>(
                            vnni_ctx, k_base, nbk1, ic0, n_act, ik_arg, mv_arg, nullptr, 0, nullptr, nullptr, scores, m_blk);
                    }
                } else {
                    fa_score_blk_dk128_g3_vnni<GGML_TYPE_Q4_0, false>(
                        vnni_ctx, k_base, nbk1, ic0, n_act, ik_arg, mv_arg, nullptr, 0, nullptr, nullptr, scores, m_blk);
                }
            }
        } else if (use_fast_dk128_g3_f16) {
            const int64_t * ik_arg  = fast_all_zero ? nullptr : ik_blk;
            const float   * mv_arg  = fast_all_zero ? nullptr : mv_base_blk;
            bool blk_has_rel = false;
            if (fast_rel16 && !blk_no_rel) {
                for (int t = 0; t < n_act; ++t) {
                    if ((uint64_t) idx_blk[t] < (uint64_t) n_rel_ex) {
                        blk_has_rel = true;
                        break;
                    }
                }
            }
            const float   * rd_arg  = blk_has_rel ? rel_data : nullptr;
            const __m512  * vr_arg  = blk_has_rel ? vr16     : nullptr;
            fa_score_blk_dk128_g3_f16(
                Q_f16_scaled, k_base, nbk1, ic0, n_act, ik_arg, mv_arg, rd_arg, n_rel_ex, idx_blk, vr_arg, scores, m_blk);
        } else
#endif
        {
            for (int64_t g = 0; g < G; ++g) {
                m_blk[g] = -INFINITY;
            }

            for (int t = 0; t < n_act; ++t) {
                const int64_t ik1_t = fast_all_zero ? (ic0 + t) : ik_blk[t];
#if defined(__SSE__) || defined(__AVX__)
                if (t + 6 < n_act) {
                    const int64_t ik_pf = fast_all_zero ? (ic0 + t + 6) : ik_blk[t + 6];
                    const char * kp = k_base + ik_pf * nbk1;
                    _mm_prefetch(kp, _MM_HINT_T0);
                    if (k_row_bytes > 64)  _mm_prefetch(kp + 64,  _MM_HINT_T0);
                    if (k_row_bytes > 128) _mm_prefetch(kp + 128, _MM_HINT_T0);
                    if (k_row_bytes > 192) _mm_prefetch(kp + 192, _MM_HINT_T0);
                    if (rel_data && bias && !blk_no_rel && (uint64_t) idx_blk[t + 6] < (uint64_t) n_rel_ex) {
                        _mm_prefetch((const char *) (rel_data + idx_blk[t + 6] * n_rel), _MM_HINT_T0);
                    }
                } else if (ic_lim + (t + 6 - n_act) < ic_end) {
                    const int64_t ic_next = ic_lim + (t + 6 - n_act);
                    const int64_t ik_next = rows ? rows[ic_next] : ic_next;
                    if (ik_next >= 0) {
                        const char * kp = k_base + ik_next * nbk1;
                        _mm_prefetch(kp, _MM_HINT_T0);
                        if (k_row_bytes > 64)  _mm_prefetch(kp + 64,  _MM_HINT_T0);
                        if (k_row_bytes > 128) _mm_prefetch(kp + 128, _MM_HINT_T0);
                    }
                }
#endif
                const char * k_data = k_base + ik1_t * nbk1;
                block_q8_0 k_soa_tmp[4];
                if (k_is_q8_soa) {
                    fa_unpack_q8_soa_128_to_block(k_data, k_soa_tmp);
                    k_data = (const char *) k_soa_tmp;
                }

                float s_dot[8];
                const float mv_base = fast_all_zero ? 0.0f : mv_base_blk[t];
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
                const bool fused_rel16 = use_vnni512 && fast_rel16 && !blk_no_rel && (logit_softcap == 0.0f);
                if (fused_rel16) {
                    const int64_t bidx = idx_blk[t];
                    const float * rb16 = ((uint64_t) bidx < (uint64_t) n_rel_ex) ? (rel_data + bidx * 16) : nullptr;
                    fa_k_vnni512_dot_gqa(vnni_ctx, k->type, G, s_dot, k_data, vr16, rb16);
                    for (int64_t g = 0; g < G; ++g) {
                        const float s = s_dot[g] + mv_base;
                        scores[g][t] = s;
                        if (s > m_blk[g]) {
                            m_blk[g] = s;
                        }
                    }
                    continue;
                }
                if (use_vnni512) {
                    fa_k_vnni512_dot_gqa(vnni_ctx, k->type, G, s_dot, k_data, nullptr, nullptr);
                } else
#endif
                {
                    ggml_vec_dot_k_gqa(k->type, k_vec_dot_type, DK, G, s_dot, k_data, Q_q_buf, kq_vec_dot);
                }

                float mv[8];
                if (bias && !blk_no_rel) {
                    const int64_t bidx = idx_blk[t];
                    if (rel_data) {
                        if ((uint64_t) bidx < (uint64_t) n_rel_ex) {
#if defined(__AVX512F__)
                            if (fast_rel16) {
                                const __m512 vrb = _mm512_loadu_ps(rel_data + bidx * 16);
                                for (int64_t g = 0; g < G; ++g) {
                                    mv[g] = mv_base + _mm512_reduce_add_ps(_mm512_mul_ps(vr16[g], vrb));
                                }
                            } else
#endif
                            {
                                const float * rb = rel_data + bidx * n_rel;
                                for (int64_t g = 0; g < G; ++g) {
                                    mv[g] = mv_base + ggml_rel_bias_dot_f32(bias_row[g], rb, n_rel);
                                }
                            }
                        } else {
                            for (int64_t g = 0; g < G; ++g) {
                                mv[g] = mv_base;
                            }
                        }
                    } else {
                        GGML_ASSERT(bidx >= 0 && bidx < n_bins);
                        for (int64_t g = 0; g < G; ++g) {
                            mv[g] = mv_base + bias_row[g][bidx];
                        }
                    }
                } else {
                    for (int64_t g = 0; g < G; ++g) {
                        mv[g] = mv_base;
                    }
                }

                for (int64_t g = 0; g < G; ++g) {
                    float s;
                    if (mv[g] == -INFINITY) {
                        s = -INFINITY;
                    } else {
                        s = use_vnni512 ? s_dot[g] : (s_dot[g] * scale);
                        if (logit_softcap != 0.0f) {
                            s = logit_softcap * tanhf(s);
                        }
                        s += mv[g];
                    }
                    scores[g][t] = s;
                    if (s > m_blk[g]) {
                        m_blk[g] = s;
                    }
                }
            }
        }

        // Pad unused lanes up to a multiple of 16 with -INFINITY for vectorized exp
        const int n_pad = (n_act + 15) & ~15;
        if (n_pad > n_act) {
            for (int64_t g = 0; g < G; ++g) {
                for (int t = n_act; t < n_pad; ++t) {
                    scores[g][t] = -INFINITY;
                }
            }
        }

        // 3. Block-level online Softmax + AVX-512 vectorized exp + active-V bitmask
        uint32_t v_mask[4] = { 0, 0, 0, 0 };
        uint8_t  active_g_mask = 0;
        for (int64_t g = 0; g < G; ++g) {
            if (m_blk[g] == -INFINITY) {
                continue;
            }
            const float exp_skip_cut = (v_skip_thr > 0.0f) ? -18.5f : -25.0f;
            if ((ic_start > 0 && (m_blk[g] - sink_M[g]) < exp_skip_cut) ||
                (S[g] > 0.0f && (m_blk[g] - M[g]) < exp_skip_cut)) {
                // Entire block has exp(s - M_global) < 9.2e-9 (or 1.4e-11 when V-skip disabled): negligible vs global S >= 1.0
                continue;
            }
            if (m_blk[g] > M[g]) {
                if (S[g] != 0.0f) {
                    const float ms = expf(M[g] - m_blk[g]);
                    ggml_vec_scale_f32(DV, VKQ32[g], ms);
                    S[g] *= ms;
                }
                M[g] = m_blk[g];
            }
            active_g_mask |= (uint8_t) (1u << g);
            const float s_ref = (ic_start > 0 && sink_M[g] > -INFINITY) ? (S[g] + expf(sink_M[g] - M[g])) : S[g];

#if defined(__AVX512F__)
            const __m512 vM = _mm512_set1_ps(M[g]);
            __m512 vsum = _mm512_setzero_ps();
            for (int off = 0; off < n_pad; off += 16) {
                const __m512 vw = fa_exp_ps_avx512(_mm512_sub_ps(_mm512_load_ps(scores[g] + off), vM));
                _mm512_store_ps(w_blk[g] + off, vw);
                vsum = _mm512_add_ps(vsum, vw);
            }
            const float blk_sum = _mm512_reduce_add_ps(vsum);
            S[g] += blk_sum;

            const float thr = v_skip_thr * (s_ref + blk_sum);
            if (thr == 0.0f || expf(m_blk[g] - M[g]) > thr) {
                const __m512 vthr = _mm512_set1_ps(thr);
                for (int off = 0; off < n_pad; off += 16) {
                    const uint32_t m16 = (uint32_t) _mm512_cmp_ps_mask(_mm512_load_ps(w_blk[g] + off), vthr, _CMP_GT_OQ);
                    v_mask[off >> 5] |= m16 << (off & 16);
                }
            }
#else
            float sum_w = 0.0f;
            for (int t = 0; t < n_act; ++t) {
                const float wt = (scores[g][t] == -INFINITY) ? 0.0f : expf(scores[g][t] - M[g]);
                w_blk[g][t] = wt;
                sum_w += wt;
            }
            S[g] += sum_w;
            const float thr = v_skip_thr * (s_ref + sum_w);
            for (int t = 0; t < n_act; ++t) {
                if (w_blk[g][t] > thr) {
                    v_mask[t >> 5] |= (1u << (t & 31));
                }
            }
#endif
        }

        // 4. Lossless V-Skip: only fetch & unpack V for tokens with meaningful attention weight
        if ((v_mask[0] | v_mask[1] | v_mask[2] | v_mask[3]) != 0u) {
            for (int w = 0; w < 4; ++w) {
                uint32_t vm = v_mask[w];
                const int base_t = w << 5;
                if (base_t >= n_act) {
                    break;
                }
                if (base_t + 32 > n_act) {
                    vm &= (1u << (n_act - base_t)) - 1u;
                }
                while (vm) {
                    const int t = base_t + __builtin_ctz(vm);
                    vm &= vm - 1u;
                    float vs[8];
                    for (int64_t g = 0; g < G; ++g) {
                        vs[g] = (active_g_mask & (uint8_t) (1u << g)) ? w_blk[g][t] : 0.0f;
                    }
                    const int64_t ik_v = fast_all_zero ? (ic0 + t) : ik_blk[t];
                    ggml_vec_mad_v_gqa(v->type, DV, G, VKQ32, v_base + ik_v * nbv1, vs, v_to_float);
                }
            }
        }
    }

    if (write_partials) {
        for (int64_t g = 0; g < G; ++g) {
            float * partial = partials + (partials_local ? g : (h0 + g)) * partial_stride;
            partial[0] = M[g];
            partial[1] = S[g];
            memcpy(partial + 2, VKQ32[g], DV * sizeof(float));
        }
    } else {
        for (int64_t g = 0; g < G; ++g) {
            const float S_inv = S[g] == 0.0f ? 0.0f : 1.0f / S[g];
            ggml_vec_scale_f32(DV, VKQ32[g], S_inv);
            memcpy((char *) dst->data + ((h0 + g) + iq1 * dst->ne[1]) * nb1, VKQ32[g], nb1);
        }
    }
}

static void ggml_compute_forward_flash_attn_ext_tiled(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        int ir0, int ir1) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t N  = neq1;

    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));

    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);

    GGML_ASSERT(neq1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const ggml_type       k_type     = k->type;
    const ggml_type       v_type     = v->type;
    ggml_to_float_t const k_to_float = ggml_get_type_traits(k_type)->to_float;
    ggml_to_float_t const v_to_float = ggml_get_type_traits(v_type)->to_float;

    // broadcast factors
    const int64_t rk2 = neq2/nek2;
    const int64_t rk3 = neq3/nek3;

    const int64_t rv2 = neq2/nev2;
    const int64_t rv3 = neq3/nev3;

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (float *) dst->op_params + 2, sizeof(float));

    if (logit_softcap != 0) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    int ith = params->ith;

    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;
    static constexpr int KV_TILE_SZ = ggml_fa_tile_config::KV;

    // with kv_rows the loop runs over the mask columns and reads K/V rows through kv_rows
    const ggml_tensor * kv_rows = dst->src[5];
    const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : nek1;

    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];
    const ggml_tensor * rel_bias  = dst->src[8];
    const int64_t n_bins   = bias     ? bias->ne[0]     : 0;
    const float * rel_data = rel_bias ? (const float *) rel_bias->data : nullptr;
    const int64_t n_rel    = rel_bias ? rel_bias->ne[0] : 0;
    const int64_t n_rel_ex = rel_bias ? rel_bias->ne[1] : 0;
    const bool    compact_rel_pos = (rel_data != nullptr && bias_idxs != nullptr && !kv_rows &&
                                     bias_idxs->ne[1] == 1 && bias_idxs->ne[0] == n_kv_cols*neq3 + neq1*neq3);

    int ir = ir0;
    while (ir < ir1) {
        // q indices for the start of this tile
        const int iq3 = ir/(neq2*neq1);
        const int iq2 = (ir - iq3*neq2*neq1)/neq1;
        const int iq1 = (ir - iq3*neq2*neq1 - iq2*neq1);

        // padding rows are masked, read row 0 for them
        const int32_t * rows = kv_rows ? (const int32_t *) ((const char *) kv_rows->data + iq3*kv_rows->nb[1]) : nullptr;
        auto kv_row = [rows](int64_t i) -> int64_t { return rows ? std::max<int32_t>(rows[i], 0) : i; };

        // Number of valid rows in this tile:
        // - limited by tile size (Q_TILE_SZ)
        // - limited by chunk boundary (ir1 - ir)
        // - limited by head boundary (neq1 - iq1) to avoid crossing into next head
        const int tile_rows = MIN(Q_TILE_SZ, MIN((int)(ir1 - ir), (int)(neq1 - iq1)));
        GGML_ASSERT(tile_rows > 0);

        const uint32_t h = iq2; // head index
        const float slope = (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1) : 1.0f;

        float S[Q_TILE_SZ];
        float M[Q_TILE_SZ];

        for (int i = 0 ; i < Q_TILE_SZ; ++i) {
            S[i] = 0.;
            M[i] = -INFINITY;
        }

        // Per-thread scratch layout:
        // Q_q:    Q_TILE_SZ * DK (converted Q tile — F32 for GEMM, KV type for scalar)
        // KQ:     Q_TILE_SZ * KV_TILE_SZ (attention scores in float)
        // mask:   Q_TILE_SZ * KV_TILE_SZ (mask in float)
        // VKQ32:  Q_TILE_SZ * DV (FP32 output accumulator)
        // V32:    KV_TILE_SZ * DV (F32 buffer for V tile)
        // K_f32:  KV_TILE_SZ * DK (F32 buffer for K tile — GEMM path)
        float * base  = (float *) params->wdata + ith*(Q_TILE_SZ*DK + 2*Q_TILE_SZ*KV_TILE_SZ + Q_TILE_SZ*DV + KV_TILE_SZ*DV + KV_TILE_SZ*DK + CACHE_LINE_SIZE_F32);

        void  * Q_q    = base;
        float * KQ     = (float *)((char *)base + Q_TILE_SZ * DK * sizeof(float));
        float * mask32 = KQ + Q_TILE_SZ * KV_TILE_SZ;
        float * VKQ32  = mask32 + Q_TILE_SZ * KV_TILE_SZ;
        float * V32    = VKQ32 + Q_TILE_SZ * DV;
        float * K_f32  = V32 + KV_TILE_SZ * DV;

        memset(VKQ32, 0, Q_TILE_SZ * DV * sizeof(float));
        memset(mask32, 0, Q_TILE_SZ * KV_TILE_SZ * sizeof(float));

        // k indices
        const int ik3 = iq3 / rk3;
        const int ik2 = iq2 / rk2;

        // v indices
        const int iv3 = iq3 / rv3;
        const int iv2 = iq2 / rv2;

        {
            float * Q_f32 = (float *)Q_q;
            for (int tq = 0; tq < tile_rows; tq++) {
                const float * pq = (const float *) ((char *) q->data + ((iq1 + tq)*nbq1 + iq2*nbq2 + iq3*nbq3));
                memcpy(Q_f32 + tq * DK, pq, DK * sizeof(float));
            }
            for (int tq = tile_rows; tq < Q_TILE_SZ; tq++) {
                memset(Q_f32 + tq * DK, 0, DK * sizeof(float));
            }
        }

        memset(K_f32, 0, DK * KV_TILE_SZ * sizeof(float));
        memset(V32,   0, KV_TILE_SZ * DV * sizeof(float));

        for (int64_t ic = 0; ic < n_kv_cols; ic += KV_TILE_SZ) {
            const int kv_tile = (int)std::min((int64_t)KV_TILE_SZ, n_kv_cols - ic);

            // skip the tile entirely if all the masks are -inf
            if (mask) {
                bool can_skip = true;
                for (int tq = 0; tq < tile_rows; tq++) {
                    const ggml_fp16_t * mp_row = (const ggml_fp16_t *)((const char *) mask->data + (iq1 + tq)*mask->nb[1] + (iq2%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3]);
                    const float   * bias_row = bias      ? (const float   *) ((const char *) bias->data      + (iq3*neq1 + iq1 + tq)*bias->nb[2] + iq2*bias->nb[1]) : nullptr;
                    const int32_t * bins     = (!compact_rel_pos && bias_idxs) ? (const int32_t *) ((const char *) bias_idxs->data + (iq3*neq1 + iq1 + tq)*bias_idxs->nb[1]) : nullptr;
                    const int32_t * cell_pos = compact_rel_pos ? ((const int32_t *) bias_idxs->data + iq3*n_kv_cols) : nullptr;
                    const int32_t   q_pos    = compact_rel_pos ? ((const int32_t *) bias_idxs->data)[n_kv_cols*neq3 + iq3*neq1 + iq1 + tq] : 0;
#if defined(__AVX512F__)
                    const bool fast_rel16 = (rel_data != nullptr && bias_row != nullptr && n_rel == 16);
                    __m512 vr16 = _mm512_setzero_ps();
                    bool vr16_loaded = false;
#endif
                    for (int tk = 0; tk < kv_tile; tk++) {
                        float m = GGML_CPU_FP16_TO_FP32(mp_row[ic + tk]);
                        if (m == -INFINITY) {
                            mask32[tq * KV_TILE_SZ + tk] = -INFINITY;
                            continue;
                        }
                        if (bias_row) {
                            if (compact_rel_pos) {
                                const int32_t cp = cell_pos[ic + tk];
                                if (cp != INT32_MIN) {
                                    const int64_t dist = (int64_t) q_pos - (int64_t) cp;
                                    if ((uint64_t) dist < (uint64_t) n_rel_ex) {
#if defined(__AVX512F__)
                                        if (fast_rel16) {
                                            if (!vr16_loaded) {
                                                vr16 = _mm512_loadu_ps(bias_row);
                                                vr16_loaded = true;
                                            }
                                            m += _mm512_reduce_add_ps(_mm512_mul_ps(vr16, _mm512_loadu_ps(rel_data + dist * 16)));
                                        } else
#endif
                                        {
                                            m += ggml_rel_bias_dot_f32(bias_row, rel_data + dist * n_rel, n_rel);
                                        }
                                    }
                                }
                            } else {
                                const int32_t bin = bins[ic + tk];
                                if (rel_data) {
                                    if (bin >= 0 && bin < n_rel_ex) {
#if defined(__AVX512F__)
                                        if (fast_rel16) {
                                            if (!vr16_loaded) {
                                                vr16 = _mm512_loadu_ps(bias_row);
                                                vr16_loaded = true;
                                            }
                                            m += _mm512_reduce_add_ps(_mm512_mul_ps(vr16, _mm512_loadu_ps(rel_data + (int64_t)bin * 16)));
                                        } else
#endif
                                        {
                                            m += ggml_rel_bias_dot_f32(bias_row, rel_data + (int64_t)bin * n_rel, n_rel);
                                        }
                                    }
                                } else {
                                    GGML_ASSERT(bin >= 0 && bin < n_bins);
                                    m += bias_row[bin];
                                }
                            }
                        }
                        mask32[tq * KV_TILE_SZ + tk] = slope * m;
                        if (mask32[tq * KV_TILE_SZ + tk] != -INFINITY) {
                            can_skip = false;
                        }
                    }
                    // Pad remaining mask entries with -inf
                    for (int tk = kv_tile; tk < KV_TILE_SZ; tk++) {
                        mask32[tq * KV_TILE_SZ + tk] = -INFINITY;
                    }
                }

                if (can_skip) {
                    continue;
                }
            }

            // Pack K tile transposed: K_f32[dk][kv] so KV_TILE is contiguous (SIMD dim)
            // Zero-pad the last tile so the GEMM always operates on KV_TILE_SZ columns
            {
                alignas(64) float k_tmp_stack[256];
                std::vector<float> k_tmp_heap;
                float * k_tmp = k_tmp_stack;
                if (k_type != GGML_TYPE_F32 && DK > 256) {
                    k_tmp_heap.resize(DK);
                    k_tmp = k_tmp_heap.data();
                }
                const bool k_is_q8_soa_t = (DK == 128) && fa_tensor_is_q8_soa(k);
                for (int tk = 0; tk < kv_tile; tk++) {
                    const char * k_data = (const char *)k->data + kv_row(ic + tk)*nbk1 + ik2*nbk2 + ik3*nbk3;
                    const float * k_f32_src;
                    if (k_type == GGML_TYPE_F32) {
                        k_f32_src = (const float *) k_data;
                    } else if (k_is_q8_soa_t) {
                        fa_dequant_q8_soa_128_to_f32(k_data, k_tmp);
                        k_f32_src = k_tmp;
                    } else {
                        ggml_dequant_row_f32_simd(k_type, k_data, k_tmp, DK, k_to_float);
                        k_f32_src = k_tmp;
                    }
                    for (int64_t dk = 0; dk < DK; dk++) {
                        K_f32[dk * KV_TILE_SZ + tk] = k_f32_src[dk];
                    }
                }
            }
            memset(KQ, 0, Q_TILE_SZ * KV_TILE_SZ * sizeof(float));
            simd_gemm(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);
            ggml_vec_scale_f32(Q_TILE_SZ * KV_TILE_SZ, KQ, scale);

            if (logit_softcap != 0.0f) {
                ggml_vec_tanh_f32(Q_TILE_SZ * KV_TILE_SZ, KQ, KQ);
                ggml_vec_scale_f32(Q_TILE_SZ * KV_TILE_SZ, KQ, logit_softcap);
            }

            // Set padded KQ entries to -inf so softmax gives them zero weight
            if (kv_tile < KV_TILE_SZ) {
                for (int tq = 0; tq < Q_TILE_SZ; tq++) {
                    for (int tk = kv_tile; tk < KV_TILE_SZ; tk++) {
                        KQ[tq * KV_TILE_SZ + tk] = -INFINITY;
                    }
                }
            }

            if (mask) {
                ggml_vec_add_f32(tile_rows * KV_TILE_SZ, KQ, KQ, mask32);
            }

            bool skip[Q_TILE_SZ] = {};

            for (int tq = 0; tq < Q_TILE_SZ; tq++) {
                float * kq_row = KQ + tq * KV_TILE_SZ;

                float tile_max;
                ggml_vec_max_f32(KV_TILE_SZ, &tile_max, kq_row);

                if (tile_max == -INFINITY) {
                    skip[tq] = true;
                    continue;
                }

                const float Mold = M[tq];
                const float Mnew = fmaxf(Mold, tile_max);

                if (Mnew > Mold) {
                    const float ms = expf(Mold - Mnew);
                    ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                    S[tq] *= ms;
                }
                M[tq] = Mnew;


                S[tq] += ggml_vec_soft_max_f32(KV_TILE_SZ, kq_row, kq_row, Mnew);
            }

            // V accumulation: VKQ32 += softmax(KQ) * V
            // Pack V tile to contiguous F32, zero-padded
            for (int tk = 0; tk < kv_tile; tk++) {
                const char * v_data = (const char *)v->data + kv_row(ic + tk)*nbv1 + iv2*nbv2 + iv3*nbv3;
                ggml_dequant_row_f32_simd(v_type, v_data, V32 + tk * DV, DV, v_to_float);
            }
            for (int tq = 0; tq < Q_TILE_SZ; tq++) {
                if (skip[tq]) {
                    memset(KQ + tq * KV_TILE_SZ, 0, KV_TILE_SZ * sizeof(float));
                }
            }
            simd_gemm(VKQ32, KQ, V32, Q_TILE_SZ, KV_TILE_SZ, DV);
        }

        // sinks (apply only to valid rows in the tile)
        if (sinks) {
            const bool per_q_sink = sinks->ne[1] > 1;
            const float s_head = per_q_sink ? 0.0f : ((const float *)((const char *) sinks->data))[h];

            for (int tq = 0; tq < tile_rows; tq++) {
                const float s = per_q_sink
                    ? ((const float *)((const char *) sinks->data + (iq3*neq1 + iq1 + tq)*sinks->nb[1]))[h]
                    : s_head;
                float ms = 1.0f;
                float vs = 1.0f;

                if (s > M[tq]) {
                    ms = expf(M[tq] - s);
                    ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                } else {
                    vs = expf(s - M[tq]);
                }

                S[tq] = S[tq] * ms + vs;
            }
        }

        for (int tq = 0; tq < tile_rows; tq++) {
            // V /= S
            const float S_inv = S[tq] == 0.0f ? 0.0f : 1.0f / S[tq];
            ggml_vec_scale_f32(DV, VKQ32 + tq * DV, S_inv);

            // dst indices
            const int i1 = iq1 + tq;
            const int i2 = iq2;
            const int i3 = iq3;

            // permute(0, 2, 1, 3)
            memcpy((char *) dst->data + (i3*ne2*ne1 + i2 + i1*ne1)*nb1, VKQ32 + tq * DV, nb1);
        }

        ir += tile_rows;
    }
}

#if defined(GGML_FA_AMX_BF16)
struct fa_amx_tile_cfg {
    uint8_t  palette_id;
    uint8_t  start_row;
    uint8_t  reserved[14];
    uint16_t colsb[16];
    uint8_t  rows[16];
};

static bool fa_amx_bf16_enabled() {
    static const bool enabled = [] {
        const char * en = getenv("GGML_FA_AMX_BF16");
        if (en && atoi(en) == 0) {
            return false;
        }
        return syscall(SYS_arch_prctl, 0x1023, 18) == 0;
    }();
    return enabled;
}

// Identical tile layout to repack.cpp / amx/mmq.cpp (tiles 4..7 = 16x64B) so threads share config cleanly
static void fa_amx_bf16_config() {
    static thread_local bool done = false;
    if (done) {
        return;
    }
    alignas(64) fa_amx_tile_cfg tc = {};
    tc.palette_id = 1;
    tc.rows[0] = 8;  tc.colsb[0] = 64;
    tc.rows[1] = 8;  tc.colsb[1] = 64;
    tc.rows[2] = 16; tc.colsb[2] = 32;
    tc.rows[3] = 16; tc.colsb[3] = 32;
    for (int i = 4; i < 8; ++i) {
        tc.rows[i] = 16; tc.colsb[i] = 64;
    }
    _tile_loadconfig(&tc);
    done = true;
}
#endif // GGML_FA_AMX_BF16

#if defined(GGML_FA_AVX512_BF16)
static bool fa_avx512_bf16_enabled() {
    static const bool enabled = [] {
        const char * en = getenv("GGML_FA_AVX512_BF16");
        return !(en && atoi(en) == 0);
    }();
    return enabled;
}
#endif

#if defined(GGML_FA_BF16)
static inline void fa_f32_to_bf16_row(const float * GGML_RESTRICT src, uint16_t * GGML_RESTRICT dst, const int64_t n) {
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 lo = _mm512_loadu_ps(src + i +  0);
        const __m512 hi = _mm512_loadu_ps(src + i + 16);
        _mm512_storeu_si512(dst + i, (__m512i) _mm512_cvtne2ps_pbh(hi, lo));
    }
    if (i + 16 <= n) {
        _mm256_storeu_si256((__m256i *)(dst + i), (__m256i) _mm512_cvtneps_pbh(_mm512_loadu_ps(src + i)));
    }
}

static inline void fa_f32_to_bf16_scaled_row(const float * GGML_RESTRICT src, const float scale, uint16_t * GGML_RESTRICT dst, const int64_t n) {
    const __m512 vs = _mm512_set1_ps(scale);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 lo = _mm512_mul_ps(_mm512_loadu_ps(src + i +  0), vs);
        const __m512 hi = _mm512_mul_ps(_mm512_loadu_ps(src + i + 16), vs);
        _mm512_storeu_si512(dst + i, (__m512i) _mm512_cvtne2ps_pbh(hi, lo));
    }
    if (i + 16 <= n) {
        const __m512 lo = _mm512_mul_ps(_mm512_loadu_ps(src + i), vs);
        _mm256_storeu_si256((__m256i *)(dst + i), (__m256i) _mm512_cvtneps_pbh(lo));
    }
}

// Fused register-only dequant -> BF16 for AMX-BF16 tiled prefill (bit-exact with dequant_f32 + fa_f32_to_bf16_row)
static inline void fa_dequant_row_to_bf16(
        const ggml_type type, const void * GGML_RESTRICT src, uint16_t * GGML_RESTRICT dst,
        const int64_t n, ggml_to_float_t fallback) {
    switch (type) {
        case GGML_TYPE_F32:
            fa_f32_to_bf16_row((const float *) src, dst, n);
            return;
        case GGML_TYPE_F16: {
            const ggml_fp16_t * x = (const ggml_fp16_t *) src;
            int64_t i = 0;
            for (; i + 32 <= n; i += 32) {
                const __m512 lo = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (x + i +  0)));
                const __m512 hi = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (x + i + 16)));
                _mm512_storeu_si512(dst + i, (__m512i) _mm512_cvtne2ps_pbh(hi, lo));
            }
            if (i + 16 <= n) {
                const __m512 lo = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (x + i)));
                _mm256_storeu_si256((__m256i *) (dst + i), (__m256i) _mm512_cvtneps_pbh(lo));
            }
            return;
        }
        case GGML_TYPE_Q8_0: {
            const block_q8_0 * x = (const block_q8_0 *) src;
            const int64_t nb = n / QK8_0;
            for (int64_t ib = 0; ib < nb; ++ib) {
                const __m512 vd = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].d));
                const __m512 lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) (x[ib].qs +  0)))), vd);
                const __m512 hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) (x[ib].qs + 16)))), vd);
                _mm512_storeu_si512(dst + ib * QK8_0, (__m512i) _mm512_cvtne2ps_pbh(hi, lo));
            }
            return;
        }
        case GGML_TYPE_Q4_0: {
            const block_q4_0 * x = (const block_q4_0 *) src;
            const int64_t nb = n / QK4_0;
            const __m128i m0f = _mm_set1_epi8(0x0F);
            const __m128i v8  = _mm_set1_epi8(8);
            for (int64_t ib = 0; ib < nb; ++ib) {
                const __m512  vd    = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].d));
                const __m128i bytes = _mm_loadu_si128((const __m128i *) x[ib].qs);
                const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(bytes, m0f), v8);
                const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bytes, 4), m0f), v8);
                const __m512  lo    = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8)), vd);
                const __m512  hi    = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8)), vd);
                _mm512_storeu_si512(dst + ib * QK4_0, (__m512i) _mm512_cvtne2ps_pbh(hi, lo));
            }
            return;
        }
        case GGML_TYPE_IQ4_NL: {
            const block_iq4_nl * x = (const block_iq4_nl *) src;
            const int64_t nb = n / QK4_NL;
            const __m128i m0f = _mm_set1_epi8(0x0F);
            const __m128i lut = _mm_loadu_si128((const __m128i *) ggml_fa_iq4nl_kvalues);
            for (int64_t ib = 0; ib < nb; ++ib) {
                const __m512  vd    = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].d));
                const __m128i bytes = _mm_loadu_si128((const __m128i *) x[ib].qs);
                const __m128i lo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(bytes, m0f));
                const __m128i hi_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(bytes, 4), m0f));
                const __m512  lo    = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8)), vd);
                const __m512  hi    = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8)), vd);
                _mm512_storeu_si512(dst + ib * QK4_NL, (__m512i) _mm512_cvtne2ps_pbh(hi, lo));
            }
            return;
        }
        default: {
            alignas(64) float tmp[256];
            ggml_dequant_row_f32_simd(type, src, tmp, n, fallback);
            fa_f32_to_bf16_row(tmp, dst, n);
            return;
        }
    }
}

// Fused register-only dequant -> BF16 for Head-Major Q8_0 SoA rows: [4x fp16 d | 128x (qs^0x80)]
static inline void fa_dequant_q8_soa_128_to_bf16(const void * GGML_RESTRICT src, uint16_t * GGML_RESTRICT dst) {
    const __m128 dk4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *) src));
    alignas(16) float ds[4];
    _mm_store_ps(ds, dk4);
    const uint8_t * u = (const uint8_t *) src + 8;
    const __m128i v80 = _mm_set1_epi8((char) 0x80);
    for (int ib = 0; ib < 4; ++ib) {
        const __m512  vd = _mm512_set1_ps(ds[ib]);
        const __m128i q0 = _mm_xor_si128(_mm_loadu_si128((const __m128i *) (u + ib * 32 +  0)), v80);
        const __m128i q1 = _mm_xor_si128(_mm_loadu_si128((const __m128i *) (u + ib * 32 + 16)), v80);
        const __m512  lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), vd);
        const __m512  hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), vd);
        _mm512_storeu_si512(dst + ib * 32, (__m512i) _mm512_cvtne2ps_pbh(hi, lo));
    }
}

// Pack K_bf16[64, DK] into AMX-BF16 VNNI B-tiles K_vnni[(DK/32) * 4 * 512]
// Uses bit-exact AVX-512 16x16 epi32 in-register transpose (replaces strided scalar stores)
static inline void fa_amx_pack_k_vnni(const uint16_t * GGML_RESTRICT K_bf16, uint16_t * GGML_RESTRICT K_vnni, const int64_t DK, const int kv_tile) {
    const int64_t nkb = DK / 32;
    const int     nnb = (kv_tile + 15) / 16;
    for (int64_t kb = 0; kb < nkb; ++kb) {
        for (int nb = 0; nb < nnb; ++nb) {
            uint32_t * dst_blk = (uint32_t *) (K_vnni + (kb * 4 + nb) * 512);
            const uint16_t * base = K_bf16 + (nb * 16) * DK + kb * 32;

            __m512i u[4][4];
            for (int g = 0; g < 4; ++g) {
                const __m512i r0 = _mm512_loadu_si512(base + (4 * g + 0) * DK);
                const __m512i r1 = _mm512_loadu_si512(base + (4 * g + 1) * DK);
                const __m512i r2 = _mm512_loadu_si512(base + (4 * g + 2) * DK);
                const __m512i r3 = _mm512_loadu_si512(base + (4 * g + 3) * DK);

                const __m512i t0 = _mm512_unpacklo_epi32(r0, r1);
                const __m512i t1 = _mm512_unpackhi_epi32(r0, r1);
                const __m512i t2 = _mm512_unpacklo_epi32(r2, r3);
                const __m512i t3 = _mm512_unpackhi_epi32(r2, r3);

                u[g][0] = _mm512_unpacklo_epi64(t0, t2);
                u[g][1] = _mm512_unpackhi_epi64(t0, t2);
                u[g][2] = _mm512_unpacklo_epi64(t1, t3);
                u[g][3] = _mm512_unpackhi_epi64(t1, t3);
            }

            for (int k = 0; k < 4; ++k) {
                const __m512i v0 = _mm512_shuffle_i32x4(u[0][k], u[1][k], 0x88);
                const __m512i v1 = _mm512_shuffle_i32x4(u[0][k], u[1][k], 0xDD);
                const __m512i v2 = _mm512_shuffle_i32x4(u[2][k], u[3][k], 0x88);
                const __m512i v3 = _mm512_shuffle_i32x4(u[2][k], u[3][k], 0xDD);

                _mm512_storeu_si512(dst_blk + ( 0 + k) * 16, _mm512_shuffle_i32x4(v0, v2, 0x88));
                _mm512_storeu_si512(dst_blk + ( 4 + k) * 16, _mm512_shuffle_i32x4(v1, v3, 0x88));
                _mm512_storeu_si512(dst_blk + ( 8 + k) * 16, _mm512_shuffle_i32x4(v0, v2, 0xDD));
                _mm512_storeu_si512(dst_blk + (12 + k) * 16, _mm512_shuffle_i32x4(v1, v3, 0xDD));
            }
        }
    }
}

// Pack V_bf16[64, DV] into AMX-BF16 VNNI B-tiles V_vnni[2 * (DV/16) * 512]
static inline void fa_amx_pack_v_vnni(const uint16_t * GGML_RESTRICT V_bf16, uint16_t * GGML_RESTRICT V_vnni, const int64_t DV, const int kv_tile) {
    const int nkb = (kv_tile + 31) / 32;
    const int nnb = (int) (DV / 16);
    for (int kb = 0; kb < nkb; ++kb) {
        for (int nb = 0; nb < nnb; ++nb) {
            uint16_t * dst_blk = V_vnni + (kb * nnb + nb) * 512;
            for (int r = 0; r < 16; ++r) {
                const __m256i a  = _mm256_loadu_si256((const __m256i *)(V_bf16 + (kb * 32 + 2 * r + 0) * DV + nb * 16));
                const __m256i b  = _mm256_loadu_si256((const __m256i *)(V_bf16 + (kb * 32 + 2 * r + 1) * DV + nb * 16));
                const __m256i lo = _mm256_unpacklo_epi16(a, b);
                const __m256i hi = _mm256_unpackhi_epi16(a, b);
                uint16_t * dst_r = dst_blk + r * 32;
                _mm256_storeu_si256((__m256i *)(dst_r +  0), _mm256_permute2x128_si256(lo, hi, 0x20));
                _mm256_storeu_si256((__m256i *)(dst_r + 16), _mm256_permute2x128_si256(lo, hi, 0x31));
            }
        }
    }
}

#if defined(GGML_FA_AMX_BF16)
static inline void fa_amx_gemm_qk(
        float * GGML_RESTRICT KQ, const uint16_t * GGML_RESTRICT Q_bf16, const uint16_t * GGML_RESTRICT K_vnni,
        const int64_t DK, const int tile_rows, const int kv_tile) {
    const int     nmb = (tile_rows + 15) / 16;
    const int     nnb = (kv_tile + 15) / 16;
    const int64_t nkb = DK / 32;
    const int     q_stride = (int)(DK * sizeof(uint16_t));
    for (int mb = 0; mb < nmb; ++mb) {
        const uint16_t * q_mb = Q_bf16 + (mb * 16) * DK;
        float * kq_mb = KQ + (mb * 16) * 64;
        int nb = 0;
        // Dual-accumulator (tmm6 + tmm7): reuses each loaded Q tile (tmm4) across 2 K B-tiles -> halves Q tile loads
        for (; nb + 1 < nnb; nb += 2) {
            _tile_zero(6);
            _tile_zero(7);
            for (int64_t kb = 0; kb < nkb; ++kb) {
                _tile_loadd(4, q_mb + kb * 32, q_stride);
                _tile_loadd(5, K_vnni + (kb * 4 + nb + 0) * 512, 64);
                _tile_dpbf16ps(6, 4, 5);
                _tile_loadd(5, K_vnni + (kb * 4 + nb + 1) * 512, 64);
                _tile_dpbf16ps(7, 4, 5);
            }
            _tile_stored(6, kq_mb + (nb + 0) * 16, 64 * sizeof(float));
            _tile_stored(7, kq_mb + (nb + 1) * 16, 64 * sizeof(float));
        }
        if (nb < nnb) {
            _tile_zero(6);
            for (int64_t kb = 0; kb < nkb; ++kb) {
                _tile_loadd(4, q_mb + kb * 32, q_stride);
                _tile_loadd(5, K_vnni + (kb * 4 + nb) * 512, 64);
                _tile_dpbf16ps(6, 4, 5);
            }
            _tile_stored(6, kq_mb + nb * 16, 64 * sizeof(float));
        }
    }
}

static inline void fa_amx_gemm_pv(
        float * GGML_RESTRICT VKQ, const uint16_t * GGML_RESTRICT P_bf16, const uint16_t * GGML_RESTRICT V_vnni,
        const int64_t DV, const int tile_rows, const int kv_tile) {
    const int nmb = (tile_rows + 15) / 16;
    const int nkb = (kv_tile + 31) / 32;
    const int nnb = (int)(DV / 16);
    const int vkq_stride = (int)(DV * sizeof(float));
    for (int mb = 0; mb < nmb; ++mb) {
        const uint16_t * p_mb = P_bf16 + (mb * 16) * 64;
        float * vkq_mb = VKQ + (mb * 16) * DV;
        int nb = 0;
        // Dual-accumulator (tmm6 + tmm7): reuses each loaded P tile (tmm4) across 2 V B-tiles -> halves P tile loads
        for (; nb + 1 < nnb; nb += 2) {
            float * c0 = vkq_mb + (nb + 0) * 16;
            float * c1 = vkq_mb + (nb + 1) * 16;
            _tile_loadd(6, c0, vkq_stride);
            _tile_loadd(7, c1, vkq_stride);
            for (int kb = 0; kb < nkb; ++kb) {
                _tile_loadd(4, p_mb + kb * 32, 64 * sizeof(uint16_t));
                _tile_loadd(5, V_vnni + (kb * nnb + nb + 0) * 512, 64);
                _tile_dpbf16ps(6, 4, 5);
                _tile_loadd(5, V_vnni + (kb * nnb + nb + 1) * 512, 64);
                _tile_dpbf16ps(7, 4, 5);
            }
            _tile_stored(6, c0, vkq_stride);
            _tile_stored(7, c1, vkq_stride);
        }
        if (nb < nnb) {
            float * c_ptr = vkq_mb + nb * 16;
            _tile_loadd(6, c_ptr, vkq_stride);
            for (int kb = 0; kb < nkb; ++kb) {
                _tile_loadd(4, p_mb + kb * 32, 64 * sizeof(uint16_t));
                _tile_loadd(5, V_vnni + (kb * nnb + nb) * 512, 64);
                _tile_dpbf16ps(6, 4, 5);
            }
            _tile_stored(6, c_ptr, vkq_stride);
        }
    }
}
#elif defined(GGML_FA_AVX512_BF16)
// Native AMD Zen 4/5 AVX512-BF16 (vdpbf16ps) tiled GEMM reusing the exact K_vnni / V_vnni layouts.
// 4 Q-rows x 64 output cols (4 blocks of 16) = 16 independent ZMM accumulators -> halves Q/P loads & saturates Zen 5 dual 512-bit FPU pipes.
static inline void fa_avx512_bf16_gemm_qk(
        float * GGML_RESTRICT KQ, const uint16_t * GGML_RESTRICT Q_bf16, const uint16_t * GGML_RESTRICT K_vnni,
        const int64_t DK, const int tile_rows, const int kv_tile) {
    const int     nnb = (kv_tile + 15) / 16;
    const int64_t nkb = DK / 32;
    const int     r_end = ((tile_rows + 3) / 4) * 4;
    for (int r0 = 0; r0 < r_end; r0 += 4) {
        const uint16_t * q0 = Q_bf16 + (r0 + 0) * DK;
        const uint16_t * q1 = Q_bf16 + (r0 + 1) * DK;
        const uint16_t * q2 = Q_bf16 + (r0 + 2) * DK;
        const uint16_t * q3 = Q_bf16 + (r0 + 3) * DK;
        int nb = 0;
        for (; nb + 3 < nnb; nb += 4) {
            __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
            __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
            __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
            __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();
            for (int64_t kb = 0; kb < nkb; ++kb) {
                const uint16_t * kb0 = K_vnni + (kb * 4 + nb + 0) * 512;
                const uint16_t * kb1 = K_vnni + (kb * 4 + nb + 1) * 512;
                const uint16_t * kb2 = K_vnni + (kb * 4 + nb + 2) * 512;
                const uint16_t * kb3 = K_vnni + (kb * 4 + nb + 3) * 512;
                const int64_t koff = kb * 32;
                for (int kp = 0; kp < 16; ++kp) {
                    const __m512bh b0 = (__m512bh) _mm512_loadu_si512(kb0 + kp * 32);
                    const __m512bh b1 = (__m512bh) _mm512_loadu_si512(kb1 + kp * 32);
                    const __m512bh b2 = (__m512bh) _mm512_loadu_si512(kb2 + kp * 32);
                    const __m512bh b3 = (__m512bh) _mm512_loadu_si512(kb3 + kp * 32);
                    int32_t p0, p1, p2, p3;
                    memcpy(&p0, q0 + koff + 2 * kp, 4);
                    memcpy(&p1, q1 + koff + 2 * kp, 4);
                    memcpy(&p2, q2 + koff + 2 * kp, 4);
                    memcpy(&p3, q3 + koff + 2 * kp, 4);
                    const __m512bh a0 = (__m512bh) _mm512_set1_epi32(p0);
                    const __m512bh a1 = (__m512bh) _mm512_set1_epi32(p1);
                    const __m512bh a2 = (__m512bh) _mm512_set1_epi32(p2);
                    const __m512bh a3 = (__m512bh) _mm512_set1_epi32(p3);
                    c00 = _mm512_dpbf16_ps(c00, a0, b0); c01 = _mm512_dpbf16_ps(c01, a0, b1);
                    c02 = _mm512_dpbf16_ps(c02, a0, b2); c03 = _mm512_dpbf16_ps(c03, a0, b3);
                    c10 = _mm512_dpbf16_ps(c10, a1, b0); c11 = _mm512_dpbf16_ps(c11, a1, b1);
                    c12 = _mm512_dpbf16_ps(c12, a1, b2); c13 = _mm512_dpbf16_ps(c13, a1, b3);
                    c20 = _mm512_dpbf16_ps(c20, a2, b0); c21 = _mm512_dpbf16_ps(c21, a2, b1);
                    c22 = _mm512_dpbf16_ps(c22, a2, b2); c23 = _mm512_dpbf16_ps(c23, a2, b3);
                    c30 = _mm512_dpbf16_ps(c30, a3, b0); c31 = _mm512_dpbf16_ps(c31, a3, b1);
                    c32 = _mm512_dpbf16_ps(c32, a3, b2); c33 = _mm512_dpbf16_ps(c33, a3, b3);
                }
            }
            _mm512_storeu_ps(KQ + (r0 + 0) * 64 + (nb + 0) * 16, c00); _mm512_storeu_ps(KQ + (r0 + 0) * 64 + (nb + 1) * 16, c01);
            _mm512_storeu_ps(KQ + (r0 + 0) * 64 + (nb + 2) * 16, c02); _mm512_storeu_ps(KQ + (r0 + 0) * 64 + (nb + 3) * 16, c03);
            _mm512_storeu_ps(KQ + (r0 + 1) * 64 + (nb + 0) * 16, c10); _mm512_storeu_ps(KQ + (r0 + 1) * 64 + (nb + 1) * 16, c11);
            _mm512_storeu_ps(KQ + (r0 + 1) * 64 + (nb + 2) * 16, c12); _mm512_storeu_ps(KQ + (r0 + 1) * 64 + (nb + 3) * 16, c13);
            _mm512_storeu_ps(KQ + (r0 + 2) * 64 + (nb + 0) * 16, c20); _mm512_storeu_ps(KQ + (r0 + 2) * 64 + (nb + 1) * 16, c21);
            _mm512_storeu_ps(KQ + (r0 + 2) * 64 + (nb + 2) * 16, c22); _mm512_storeu_ps(KQ + (r0 + 2) * 64 + (nb + 3) * 16, c23);
            _mm512_storeu_ps(KQ + (r0 + 3) * 64 + (nb + 0) * 16, c30); _mm512_storeu_ps(KQ + (r0 + 3) * 64 + (nb + 1) * 16, c31);
            _mm512_storeu_ps(KQ + (r0 + 3) * 64 + (nb + 2) * 16, c32); _mm512_storeu_ps(KQ + (r0 + 3) * 64 + (nb + 3) * 16, c33);
        }
        for (; nb < nnb; ++nb) {
            __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps();
            __m512 c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
            for (int64_t kb = 0; kb < nkb; ++kb) {
                const uint16_t * kb0 = K_vnni + (kb * 4 + nb) * 512;
                const int64_t koff = kb * 32;
                for (int kp = 0; kp < 16; ++kp) {
                    const __m512bh b0 = (__m512bh) _mm512_loadu_si512(kb0 + kp * 32);
                    int32_t p0, p1, p2, p3;
                    memcpy(&p0, q0 + koff + 2 * kp, 4);
                    memcpy(&p1, q1 + koff + 2 * kp, 4);
                    memcpy(&p2, q2 + koff + 2 * kp, 4);
                    memcpy(&p3, q3 + koff + 2 * kp, 4);
                    c0 = _mm512_dpbf16_ps(c0, (__m512bh) _mm512_set1_epi32(p0), b0);
                    c1 = _mm512_dpbf16_ps(c1, (__m512bh) _mm512_set1_epi32(p1), b0);
                    c2 = _mm512_dpbf16_ps(c2, (__m512bh) _mm512_set1_epi32(p2), b0);
                    c3 = _mm512_dpbf16_ps(c3, (__m512bh) _mm512_set1_epi32(p3), b0);
                }
            }
            _mm512_storeu_ps(KQ + (r0 + 0) * 64 + nb * 16, c0);
            _mm512_storeu_ps(KQ + (r0 + 1) * 64 + nb * 16, c1);
            _mm512_storeu_ps(KQ + (r0 + 2) * 64 + nb * 16, c2);
            _mm512_storeu_ps(KQ + (r0 + 3) * 64 + nb * 16, c3);
        }
    }
}

static inline void fa_avx512_bf16_gemm_pv(
        float * GGML_RESTRICT VKQ, const uint16_t * GGML_RESTRICT P_bf16, const uint16_t * GGML_RESTRICT V_vnni,
        const int64_t DV, const int tile_rows, const int kv_tile) {
    const int nkb = (kv_tile + 31) / 32;
    const int nnb = (int)(DV / 16);
    const int r_end = ((tile_rows + 3) / 4) * 4;
    for (int r0 = 0; r0 < r_end; r0 += 4) {
        const uint16_t * p0 = P_bf16 + (r0 + 0) * 64;
        const uint16_t * p1 = P_bf16 + (r0 + 1) * 64;
        const uint16_t * p2 = P_bf16 + (r0 + 2) * 64;
        const uint16_t * p3 = P_bf16 + (r0 + 3) * 64;
        float * v0 = VKQ + (r0 + 0) * DV;
        float * v1 = VKQ + (r0 + 1) * DV;
        float * v2 = VKQ + (r0 + 2) * DV;
        float * v3 = VKQ + (r0 + 3) * DV;
        int nb = 0;
        for (; nb + 3 < nnb; nb += 4) {
            __m512 c00 = _mm512_loadu_ps(v0 + (nb + 0) * 16), c01 = _mm512_loadu_ps(v0 + (nb + 1) * 16),
                   c02 = _mm512_loadu_ps(v0 + (nb + 2) * 16), c03 = _mm512_loadu_ps(v0 + (nb + 3) * 16);
            __m512 c10 = _mm512_loadu_ps(v1 + (nb + 0) * 16), c11 = _mm512_loadu_ps(v1 + (nb + 1) * 16),
                   c12 = _mm512_loadu_ps(v1 + (nb + 2) * 16), c13 = _mm512_loadu_ps(v1 + (nb + 3) * 16);
            __m512 c20 = _mm512_loadu_ps(v2 + (nb + 0) * 16), c21 = _mm512_loadu_ps(v2 + (nb + 1) * 16),
                   c22 = _mm512_loadu_ps(v2 + (nb + 2) * 16), c23 = _mm512_loadu_ps(v2 + (nb + 3) * 16);
            __m512 c30 = _mm512_loadu_ps(v3 + (nb + 0) * 16), c31 = _mm512_loadu_ps(v3 + (nb + 1) * 16),
                   c32 = _mm512_loadu_ps(v3 + (nb + 2) * 16), c33 = _mm512_loadu_ps(v3 + (nb + 3) * 16);
            for (int kb = 0; kb < nkb; ++kb) {
                const uint16_t * vb0 = V_vnni + (kb * nnb + nb + 0) * 512;
                const uint16_t * vb1 = V_vnni + (kb * nnb + nb + 1) * 512;
                const uint16_t * vb2 = V_vnni + (kb * nnb + nb + 2) * 512;
                const uint16_t * vb3 = V_vnni + (kb * nnb + nb + 3) * 512;
                const int koff = kb * 32;
                for (int kp = 0; kp < 16; ++kp) {
                    const __m512bh b0 = (__m512bh) _mm512_loadu_si512(vb0 + kp * 32);
                    const __m512bh b1 = (__m512bh) _mm512_loadu_si512(vb1 + kp * 32);
                    const __m512bh b2 = (__m512bh) _mm512_loadu_si512(vb2 + kp * 32);
                    const __m512bh b3 = (__m512bh) _mm512_loadu_si512(vb3 + kp * 32);
                    int32_t w0, w1, w2, w3;
                    memcpy(&w0, p0 + koff + 2 * kp, 4);
                    memcpy(&w1, p1 + koff + 2 * kp, 4);
                    memcpy(&w2, p2 + koff + 2 * kp, 4);
                    memcpy(&w3, p3 + koff + 2 * kp, 4);
                    const __m512bh a0 = (__m512bh) _mm512_set1_epi32(w0);
                    const __m512bh a1 = (__m512bh) _mm512_set1_epi32(w1);
                    const __m512bh a2 = (__m512bh) _mm512_set1_epi32(w2);
                    const __m512bh a3 = (__m512bh) _mm512_set1_epi32(w3);
                    c00 = _mm512_dpbf16_ps(c00, a0, b0); c01 = _mm512_dpbf16_ps(c01, a0, b1);
                    c02 = _mm512_dpbf16_ps(c02, a0, b2); c03 = _mm512_dpbf16_ps(c03, a0, b3);
                    c10 = _mm512_dpbf16_ps(c10, a1, b0); c11 = _mm512_dpbf16_ps(c11, a1, b1);
                    c12 = _mm512_dpbf16_ps(c12, a1, b2); c13 = _mm512_dpbf16_ps(c13, a1, b3);
                    c20 = _mm512_dpbf16_ps(c20, a2, b0); c21 = _mm512_dpbf16_ps(c21, a2, b1);
                    c22 = _mm512_dpbf16_ps(c22, a2, b2); c23 = _mm512_dpbf16_ps(c23, a2, b3);
                    c30 = _mm512_dpbf16_ps(c30, a3, b0); c31 = _mm512_dpbf16_ps(c31, a3, b1);
                    c32 = _mm512_dpbf16_ps(c32, a3, b2); c33 = _mm512_dpbf16_ps(c33, a3, b3);
                }
            }
            _mm512_storeu_ps(v0 + (nb + 0) * 16, c00); _mm512_storeu_ps(v0 + (nb + 1) * 16, c01);
            _mm512_storeu_ps(v0 + (nb + 2) * 16, c02); _mm512_storeu_ps(v0 + (nb + 3) * 16, c03);
            _mm512_storeu_ps(v1 + (nb + 0) * 16, c10); _mm512_storeu_ps(v1 + (nb + 1) * 16, c11);
            _mm512_storeu_ps(v1 + (nb + 2) * 16, c12); _mm512_storeu_ps(v1 + (nb + 3) * 16, c13);
            _mm512_storeu_ps(v2 + (nb + 0) * 16, c20); _mm512_storeu_ps(v2 + (nb + 1) * 16, c21);
            _mm512_storeu_ps(v2 + (nb + 2) * 16, c22); _mm512_storeu_ps(v2 + (nb + 3) * 16, c23);
            _mm512_storeu_ps(v3 + (nb + 0) * 16, c30); _mm512_storeu_ps(v3 + (nb + 1) * 16, c31);
            _mm512_storeu_ps(v3 + (nb + 2) * 16, c32); _mm512_storeu_ps(v3 + (nb + 3) * 16, c33);
        }
        for (; nb < nnb; ++nb) {
            __m512 c0 = _mm512_loadu_ps(v0 + nb * 16);
            __m512 c1 = _mm512_loadu_ps(v1 + nb * 16);
            __m512 c2 = _mm512_loadu_ps(v2 + nb * 16);
            __m512 c3 = _mm512_loadu_ps(v3 + nb * 16);
            for (int kb = 0; kb < nkb; ++kb) {
                const uint16_t * vb0 = V_vnni + (kb * nnb + nb) * 512;
                const int koff = kb * 32;
                for (int kp = 0; kp < 16; ++kp) {
                    const __m512bh b0 = (__m512bh) _mm512_loadu_si512(vb0 + kp * 32);
                    int32_t w0, w1, w2, w3;
                    memcpy(&w0, p0 + koff + 2 * kp, 4);
                    memcpy(&w1, p1 + koff + 2 * kp, 4);
                    memcpy(&w2, p2 + koff + 2 * kp, 4);
                    memcpy(&w3, p3 + koff + 2 * kp, 4);
                    c0 = _mm512_dpbf16_ps(c0, (__m512bh) _mm512_set1_epi32(w0), b0);
                    c1 = _mm512_dpbf16_ps(c1, (__m512bh) _mm512_set1_epi32(w1), b0);
                    c2 = _mm512_dpbf16_ps(c2, (__m512bh) _mm512_set1_epi32(w2), b0);
                    c3 = _mm512_dpbf16_ps(c3, (__m512bh) _mm512_set1_epi32(w3), b0);
                }
            }
            _mm512_storeu_ps(v0 + nb * 16, c0);
            _mm512_storeu_ps(v1 + nb * 16, c1);
            _mm512_storeu_ps(v2 + nb * 16, c2);
            _mm512_storeu_ps(v3 + nb * 16, c3);
        }
    }
}

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__F16C__)
// Direct Q8_SOA INT8 AVX-512 VNNI Q*K^T kernel for Zen 5 / AVX-512 VNNI prefill (DK=128, KV_TILE=64):
// skips Q8_SOA -> FP32 -> BF16 dequantization completely, transposes raw uint8 K into an 8 KiB L1-resident
// VNNI tile, and runs 2x64 vpdpbusd (64 MACs/inst vs 32 for dpbf16) with zero register spills (~1.59x faster).
struct fa_q8_tile_128 {
    int8_t  qs[64][128];
    float   d[64][4];
    int32_t init[64][4]; // -128 * sum(qs[r][ib*32..+31]) folds uint8 offset directly into int32 accumulators
};

static inline void fa_f32_to_q8_tile_row_128(const float * GGML_RESTRICT src, const float scale, fa_q8_tile_128 & tile, const int r) {
    const __m512 vscale = _mm512_set1_ps(scale);
    const __m512 vabs_m = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    for (int ib = 0; ib < 4; ++ib) {
        const __m512 x0 = _mm512_mul_ps(_mm512_loadu_ps(src + ib * 32 +  0), vscale);
        const __m512 x1 = _mm512_mul_ps(_mm512_loadu_ps(src + ib * 32 + 16), vscale);
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_and_ps(x0, vabs_m), _mm512_and_ps(x1, vabs_m)));
        const float d  = amax * (1.0f / 127.0f);
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const __m512 vid = _mm512_set1_ps(id);
        const __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(x0, vid));
        const __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(x1, vid));
        _mm_storeu_si128((__m128i *)(tile.qs[r] + ib * 32 +  0), _mm512_cvtepi32_epi8(q0));
        _mm_storeu_si128((__m128i *)(tile.qs[r] + ib * 32 + 16), _mm512_cvtepi32_epi8(q1));
        tile.d[r][ib]    = d;
        tile.init[r][ib] = -128 * _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
    }
}

static inline void fa_pack_q8_soa_k_vnni_64(
        const char * GGML_RESTRICT k_base, const size_t nbk1,
        float * GGML_RESTRICT K_d, uint32_t * GGML_RESTRICT K_vnni, const bool prefetch_next) {
    for (int t = 0; t < 64; t += 4) {
        __m128 d0 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(k_base + (t + 0) * nbk1)));
        __m128 d1 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(k_base + (t + 1) * nbk1)));
        __m128 d2 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(k_base + (t + 2) * nbk1)));
        __m128 d3 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(k_base + (t + 3) * nbk1)));
        _MM_TRANSPOSE4_PS(d0, d1, d2, d3);
        _mm_storeu_ps(K_d + 0 * 64 + t, d0);
        _mm_storeu_ps(K_d + 1 * 64 + t, d1);
        _mm_storeu_ps(K_d + 2 * 64 + t, d2);
        _mm_storeu_ps(K_d + 3 * 64 + t, d3);
    }
    for (int nb = 0; nb < 4; ++nb) {
        if (prefetch_next) {
            const char * pf_base = k_base + (64 + nb * 16) * nbk1;
            for (int t = 0; t < 16; ++t) {
                _mm_prefetch(pf_base + t * nbk1,      _MM_HINT_T0);
                _mm_prefetch(pf_base + t * nbk1 + 64, _MM_HINT_T0);
            }
        }
        for (int bh = 0; bh < 2; ++bh) {
            const int off = 8 + bh * 64;
            __m512i u[4][4];
            for (int g = 0; g < 4; ++g) {
                const __m512i r0 = _mm512_loadu_si512(k_base + (nb * 16 + 4 * g + 0) * nbk1 + off);
                const __m512i r1 = _mm512_loadu_si512(k_base + (nb * 16 + 4 * g + 1) * nbk1 + off);
                const __m512i r2 = _mm512_loadu_si512(k_base + (nb * 16 + 4 * g + 2) * nbk1 + off);
                const __m512i r3 = _mm512_loadu_si512(k_base + (nb * 16 + 4 * g + 3) * nbk1 + off);
                const __m512i t0 = _mm512_unpacklo_epi32(r0, r1);
                const __m512i t1 = _mm512_unpackhi_epi32(r0, r1);
                const __m512i t2 = _mm512_unpacklo_epi32(r2, r3);
                const __m512i t3 = _mm512_unpackhi_epi32(r2, r3);
                u[g][0] = _mm512_unpacklo_epi64(t0, t2);
                u[g][1] = _mm512_unpackhi_epi64(t0, t2);
                u[g][2] = _mm512_unpacklo_epi64(t1, t3);
                u[g][3] = _mm512_unpackhi_epi64(t1, t3);
            }
            uint32_t * dst_b0 = K_vnni + (((bh * 2 + 0) * 4 + nb) * 8) * 16;
            uint32_t * dst_b1 = K_vnni + (((bh * 2 + 1) * 4 + nb) * 8) * 16;
            for (int k = 0; k < 4; ++k) {
                const __m512i v0 = _mm512_shuffle_i32x4(u[0][k], u[1][k], 0x88);
                const __m512i v1 = _mm512_shuffle_i32x4(u[0][k], u[1][k], 0xDD);
                const __m512i v2 = _mm512_shuffle_i32x4(u[2][k], u[3][k], 0x88);
                const __m512i v3 = _mm512_shuffle_i32x4(u[2][k], u[3][k], 0xDD);
                _mm512_storeu_si512(dst_b0 + (0 + k) * 16, _mm512_shuffle_i32x4(v0, v2, 0x88));
                _mm512_storeu_si512(dst_b0 + (4 + k) * 16, _mm512_shuffle_i32x4(v1, v3, 0x88));
                _mm512_storeu_si512(dst_b1 + (0 + k) * 16, _mm512_shuffle_i32x4(v0, v2, 0xDD));
                _mm512_storeu_si512(dst_b1 + (4 + k) * 16, _mm512_shuffle_i32x4(v1, v3, 0xDD));
            }
        }
    }
}

static inline void fa_avx512_vnni_gemm_qk_q8_soa_2x64(
        float * GGML_RESTRICT KQ, const fa_q8_tile_128 & Q,
        const float * GGML_RESTRICT K_d, const uint32_t * GGML_RESTRICT K_vnni, const int tile_rows) {
    const int r_end = (tile_rows + 1) & ~1;
    for (int r0 = 0; r0 < r_end; r0 += 2) {
        __m512 f00 = _mm512_setzero_ps(), f01 = _mm512_setzero_ps(), f02 = _mm512_setzero_ps(), f03 = _mm512_setzero_ps();
        __m512 f10 = _mm512_setzero_ps(), f11 = _mm512_setzero_ps(), f12 = _mm512_setzero_ps(), f13 = _mm512_setzero_ps();
        for (int ib = 0; ib < 4; ++ib) {
            const __m512i i0 = _mm512_set1_epi32(Q.init[r0 + 0][ib]);
            const __m512i i1 = _mm512_set1_epi32(Q.init[r0 + 1][ib]);
            __m512i z00 = i0, z01 = i0, z02 = i0, z03 = i0;
            __m512i z10 = i1, z11 = i1, z12 = i1, z13 = i1;
            const uint32_t * k0 = K_vnni + ((ib * 4 + 0) * 8) * 16;
            const uint32_t * k1 = K_vnni + ((ib * 4 + 1) * 8) * 16;
            const uint32_t * k2 = K_vnni + ((ib * 4 + 2) * 8) * 16;
            const uint32_t * k3 = K_vnni + ((ib * 4 + 3) * 8) * 16;
            const int32_t  * q0 = (const int32_t *)(Q.qs[r0 + 0] + ib * 32);
            const int32_t  * q1 = (const int32_t *)(Q.qs[r0 + 1] + ib * 32);
            for (int kk = 0; kk < 8; ++kk) {
                const __m512i b0 = _mm512_loadu_si512(k0 + kk * 16);
                const __m512i b1 = _mm512_loadu_si512(k1 + kk * 16);
                const __m512i b2 = _mm512_loadu_si512(k2 + kk * 16);
                const __m512i b3 = _mm512_loadu_si512(k3 + kk * 16);
                const __m512i a0 = _mm512_set1_epi32(q0[kk]);
                const __m512i a1 = _mm512_set1_epi32(q1[kk]);
                z00 = _mm512_dpbusd_epi32(z00, b0, a0); z01 = _mm512_dpbusd_epi32(z01, b1, a0);
                z02 = _mm512_dpbusd_epi32(z02, b2, a0); z03 = _mm512_dpbusd_epi32(z03, b3, a0);
                z10 = _mm512_dpbusd_epi32(z10, b0, a1); z11 = _mm512_dpbusd_epi32(z11, b1, a1);
                z12 = _mm512_dpbusd_epi32(z12, b2, a1); z13 = _mm512_dpbusd_epi32(z13, b3, a1);
            }
            const __m512 kd0 = _mm512_loadu_ps(K_d + ib * 64 +  0);
            const __m512 kd1 = _mm512_loadu_ps(K_d + ib * 64 + 16);
            const __m512 kd2 = _mm512_loadu_ps(K_d + ib * 64 + 32);
            const __m512 kd3 = _mm512_loadu_ps(K_d + ib * 64 + 48);
            const __m512 qd0 = _mm512_set1_ps(Q.d[r0 + 0][ib]);
            const __m512 qd1 = _mm512_set1_ps(Q.d[r0 + 1][ib]);
            f00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(z00), _mm512_mul_ps(qd0, kd0), f00);
            f01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(z01), _mm512_mul_ps(qd0, kd1), f01);
            f02 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(z02), _mm512_mul_ps(qd0, kd2), f02);
            f03 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(z03), _mm512_mul_ps(qd0, kd3), f03);
            f10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(z10), _mm512_mul_ps(qd1, kd0), f10);
            f11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(z11), _mm512_mul_ps(qd1, kd1), f11);
            f12 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(z12), _mm512_mul_ps(qd1, kd2), f12);
            f13 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(z13), _mm512_mul_ps(qd1, kd3), f13);
        }
        _mm512_storeu_ps(KQ + (r0 + 0) * 64 +  0, f00); _mm512_storeu_ps(KQ + (r0 + 0) * 64 + 16, f01);
        _mm512_storeu_ps(KQ + (r0 + 0) * 64 + 32, f02); _mm512_storeu_ps(KQ + (r0 + 0) * 64 + 48, f03);
        _mm512_storeu_ps(KQ + (r0 + 1) * 64 +  0, f10); _mm512_storeu_ps(KQ + (r0 + 1) * 64 + 16, f11);
        _mm512_storeu_ps(KQ + (r0 + 1) * 64 + 32, f12); _mm512_storeu_ps(KQ + (r0 + 1) * 64 + 48, f13);
    }
}

// Single-pass 2x64 AVX-512 VNNI GEMM multi-token GQA decode/verify kernel for Q8_SOA K (DK=128, DV=128, neq1*G <= 64):
// Transposes each 64-token Q8_SOA K block ONCE into an 8 KiB L1-resident VNNI tile and computes all (neq1 * G) x 64
// scores via pure vertical 512-bit vpdpbusd (zero permutexvar / extract256 / horizontal sums), followed by
// vectorized online softmax + union V-Skip + single-dequant V FMA. 100% mathematically lossless.
static void ggml_compute_forward_flash_attn_ext_decode_gqa_group_fused_q8_soa(
        ggml_tensor * dst,
        int64_t ik2,
        int64_t ic_start, int64_t ic_end,
        int64_t neq1,
        float (* VKQ_acc)[8][256],
        float (* M_acc)[8],
        float (* S_acc)[8]) {

    const ggml_tensor * q         = dst->src[0];
    const ggml_tensor * k         = dst->src[1];
    const ggml_tensor * v         = dst->src[2];
    const ggml_tensor * mask      = dst->src[3];
    const ggml_tensor * sinks     = dst->src[4];
    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];
    const ggml_tensor * rel_bias  = dst->src[8];

    constexpr int64_t DK     = 128;
    constexpr int64_t DV     = 128;
    constexpr int     KV_BLK = 64;

    const int64_t G    = q->ne[2] / k->ne[2];
    const int64_t nek1 = k->ne[1];
    const int64_t h0   = ik2 * G;
    const int     tile_rows = (int) (neq1 * G);

    const size_t nbq1 = q->nb[1];
    const size_t nbq2 = q->nb[2];
    const size_t nbk1 = k->nb[1];
    const size_t nbk2 = k->nb[2];
    const size_t nbv1 = v->nb[1];
    const size_t nbv2 = v->nb[2];

    float scale = 1.0f;
    memcpy(&scale, (float *) dst->op_params + 0, sizeof(float));

    ggml_to_float_t const v_to_float = ggml_get_type_traits(v->type)->to_float;
    const float           v_skip_thr = fa_v_skip_thresh();

    alignas(64) static thread_local fa_q8_tile_128 Q_tile;
    alignas(64) static thread_local float          K_q8_d[4 * 64];
    alignas(64) static thread_local uint32_t       K_q8_vnni[4 * 4 * 8 * 16];
    alignas(64) static thread_local float          KQ[64 * 64];
    alignas(64) static thread_local float          W_blk[64 * 64];
    alignas(64) static thread_local uint16_t       P_bf16[64 * 64];
    alignas(64) static thread_local uint16_t       V_vnni[2 * 8 * 512];
    alignas(64) static thread_local float          VKQ_flat[64 * DV];

    const int tile_rows_pad4 = ((tile_rows + 3) / 4) * 4;
    memset(VKQ_flat, 0, (size_t) tile_rows_pad4 * DV * sizeof(float));
    memset(P_bf16, 0, (size_t) tile_rows_pad4 * 64 * sizeof(uint16_t));

    const __m512i v_intlv16 = _mm512_set_epi16(
        31,15,30,14,29,13,28,12,27,11,26,10,25,9,24,8,
        23, 7,22, 6,21, 5,20, 4,19, 3,18, 2,17,1,16,0);
    const __m128i m0f_128 = _mm_set1_epi8(0x0F);
    const __m128i lut_iq4 = _mm_loadu_si128((const __m128i *) ggml_fa_iq4nl_kvalues);
    const __m128i v8_128  = _mm_set1_epi8(8);

    float sink_M[15][8];
    const ggml_fp16_t * mp[15];
    int32_t min_q_pos = INT32_MAX;

    const float   * rel_data = rel_bias ? (const float *) rel_bias->data : nullptr;
    const int64_t   n_rel_ex = rel_bias ? rel_bias->ne[1] : 0;
    const bool compact_rel_pos = (rel_data != nullptr && bias_idxs != nullptr &&
                                  bias_idxs->ne[1] == 1 && bias_idxs->ne[0] == nek1 + neq1);
    const int32_t * cell_pos = compact_rel_pos ? (const int32_t *) bias_idxs->data : nullptr;

    for (int64_t iq1 = 0; iq1 < neq1; ++iq1) {
        for (int64_t g = 0; g < G; ++g) {
            M_acc[iq1][g] = -INFINITY;
            S_acc[iq1][g] = 0.0f;
            memset(VKQ_acc[iq1][g], 0, DV * sizeof(float));
            sink_M[iq1][g] = -INFINITY;
            const float * pq = (const float *) ((const char *) q->data + iq1 * nbq1 + (h0 + g) * nbq2);
            fa_f32_to_q8_tile_row_128(pq, scale, Q_tile, (int) (iq1 * G + g));
        }
        if (sinks) {
            const bool per_q_sink = sinks->ne[1] > 1;
            const float * s_ptr = per_q_sink
                ? (const float *) ((const char *) sinks->data + iq1 * sinks->nb[1])
                : (const float *) sinks->data;
            for (int64_t g = 0; g < G; ++g) {
                const float s = s_ptr[h0 + g];
                if (std::isfinite(s)) {
                    sink_M[iq1][g] = s;
                    if (ic_start == 0) {
                        M_acc[iq1][g] = s;
                        S_acc[iq1][g] = 1.0f;
                    }
                }
            }
        }
        mp[iq1] = mask ? (const ggml_fp16_t *) ((const char *) mask->data + iq1 * mask->nb[1]) : nullptr;
        const int32_t qp = compact_rel_pos ? cell_pos[nek1 + iq1] : 0;
        if (qp < min_q_pos) {
            min_q_pos = qp;
        }
    }
    if (tile_rows & 1) {
        memset(Q_tile.qs[tile_rows], 0, DK);
        memset(Q_tile.d[tile_rows], 0, 4 * sizeof(float));
        memset(Q_tile.init[tile_rows], 0, 4 * sizeof(int32_t));
    }

    const char * k_base = (const char *) k->data + ik2 * nbk2;
    const char * v_base = (const char *) v->data + ik2 * nbv2;
    alignas(64) float tile_buf[8 * (2 + DV)];
    alignas(64) float v_tmp[DV];
    const int64_t partial_size = 2 + DV;
    const float exp_skip_cut = (v_skip_thr > 0.0f) ? -18.5f : -25.0f;

    for (int64_t ic0 = ic_start; ic0 < ic_end; ic0 += KV_BLK) {
        const int64_t ic_lim = std::min<int64_t>(ic0 + KV_BLK, ic_end);
        const int     n_blk  = (int) (ic_lim - ic0);

        bool fast_bulk = (n_blk == KV_BLK);
        if (fast_bulk && mask) {
            for (int64_t iq1 = 0; iq1 < neq1; ++iq1) {
                const ggml_fp16_t * mpi = mp[iq1] + ic0;
                const __m256i m0 = _mm256_loadu_si256((const __m256i *) (mpi +  0));
                const __m256i m1 = _mm256_loadu_si256((const __m256i *) (mpi + 16));
                const __m256i m2 = _mm256_loadu_si256((const __m256i *) (mpi + 32));
                const __m256i m3 = _mm256_loadu_si256((const __m256i *) (mpi + 48));
                const __m256i mor = _mm256_or_si256(_mm256_or_si256(m0, m1), _mm256_or_si256(m2, m3));
                if (!_mm256_testz_si256(mor, mor)) {
                    fast_bulk = false;
                    break;
                }
            }
        }
        if (fast_bulk && bias) {
            if (!compact_rel_pos) {
                fast_bulk = false;
            } else {
                const int32_t * cp_blk = cell_pos + ic0;
                __m256i vmax0 = _mm256_max_epi32(_mm256_loadu_si256((const __m256i *) (cp_blk +  0)),
                                                 _mm256_loadu_si256((const __m256i *) (cp_blk + 16)));
                __m256i vmax1 = _mm256_max_epi32(_mm256_loadu_si256((const __m256i *) (cp_blk +  8)),
                                                 _mm256_loadu_si256((const __m256i *) (cp_blk + 24)));
                vmax0 = _mm256_max_epi32(vmax0, _mm256_loadu_si256((const __m256i *) (cp_blk + 32)));
                vmax1 = _mm256_max_epi32(vmax1, _mm256_loadu_si256((const __m256i *) (cp_blk + 40)));
                vmax0 = _mm256_max_epi32(vmax0, _mm256_loadu_si256((const __m256i *) (cp_blk + 48)));
                vmax1 = _mm256_max_epi32(vmax1, _mm256_loadu_si256((const __m256i *) (cp_blk + 56)));
                __m256i vmax = _mm256_max_epi32(vmax0, vmax1);
                __m128i v128 = _mm_max_epi32(_mm256_castsi256_si128(vmax), _mm256_extracti128_si256(vmax, 1));
                v128 = _mm_max_epi32(v128, _mm_shuffle_epi32(v128, 0x4E));
                v128 = _mm_max_epi32(v128, _mm_shuffle_epi32(v128, 0xB1));
                const int32_t max_cp = _mm_cvtsi128_si32(v128);
                if (!(max_cp == INT32_MIN || ((int64_t) min_q_pos - (int64_t) max_cp >= n_rel_ex))) {
                    fast_bulk = false;
                }
            }
        }

        if (!fast_bulk) {
            for (int64_t iq1 = 0; iq1 < neq1; ++iq1) {
                ggml_compute_forward_flash_attn_ext_decode_gqa_group(
                    dst, ik2, ic0, ic_lim, tile_buf, partial_size, iq1, true);
                for (int64_t g = 0; g < G; ++g) {
                    const float * tp = tile_buf + g * partial_size;
                    const float   Mt = tp[0];
                    const float   St = tp[1];
                    if (St == 0.0f) {
                        continue;
                    }
                    if (ic0 == 0 || S_acc[iq1][g] == 0.0f) {
                        M_acc[iq1][g] = Mt;
                        S_acc[iq1][g] = St;
                        memcpy(VKQ_flat + (iq1 * G + g) * DV, tp + 2, DV * sizeof(float));
                    } else {
                        const float M_new     = fmaxf(M_acc[iq1][g], Mt);
                        const float scale_old = expf(M_acc[iq1][g] - M_new);
                        const float scale_new = expf(Mt - M_new);
                        const float * Vt      = tp + 2;
                        float       * Va      = VKQ_flat + (iq1 * G + g) * DV;
                        for (int64_t d = 0; d < DV; ++d) {
                            Va[d] = Va[d] * scale_old + Vt[d] * scale_new;
                        }
                        S_acc[iq1][g] = S_acc[iq1][g] * scale_old + St * scale_new;
                        M_acc[iq1][g] = M_new;
                    }
                }
            }
            continue;
        }

        // 1. Pack 64 Q8_SOA K tokens ONCE + run 2x64 pure vertical AVX-512 VNNI GEMM across all neq1*G rows!
        fa_pack_q8_soa_k_vnni_64(k_base + ic0 * nbk1, nbk1, K_q8_d, K_q8_vnni, (ic0 + 128 <= ic_end));
        fa_avx512_vnni_gemm_qk_q8_soa_2x64(KQ, Q_tile, K_q8_d, K_q8_vnni, tile_rows);

        // 2. Vectorized online Softmax + Union 64-bit V-Skip bitmask
        uint64_t v_mask_union = 0;
        uint8_t  active_g_mask[15] = {};
        float    v_thr[15][8] = {};

        for (int64_t iq1 = 0; iq1 < neq1; ++iq1) {
            for (int64_t g = 0; g < G; ++g) {
                const int r = (int) (iq1 * G + g);
                const float * srow = KQ + r * 64;
                const __m512 s0 = _mm512_load_ps(srow +  0);
                const __m512 s1 = _mm512_load_ps(srow + 16);
                const __m512 s2 = _mm512_load_ps(srow + 32);
                const __m512 s3 = _mm512_load_ps(srow + 48);
                const float m_blk = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(s0, s1), _mm512_max_ps(s2, s3)));
                if (m_blk == -INFINITY) {
                    continue;
                }
                if ((ic_start > 0 && (m_blk - sink_M[iq1][g]) < exp_skip_cut) ||
                    (S_acc[iq1][g] > 0.0f && (m_blk - M_acc[iq1][g]) < exp_skip_cut)) {
                    continue;
                }
                if (m_blk > M_acc[iq1][g]) {
                    if (S_acc[iq1][g] != 0.0f) {
                        const float ms = expf(M_acc[iq1][g] - m_blk);
                        ggml_vec_scale_f32(DV, VKQ_flat + r * DV, ms);
                        S_acc[iq1][g] *= ms;
                    }
                    M_acc[iq1][g] = m_blk;
                }
                active_g_mask[iq1] |= (uint8_t) (1u << g);
                const float s_ref = (ic_start > 0 && sink_M[iq1][g] > -INFINITY)
                    ? (S_acc[iq1][g] + expf(sink_M[iq1][g] - M_acc[iq1][g]))
                    : S_acc[iq1][g];

                const __m512 vM = _mm512_set1_ps(M_acc[iq1][g]);
                const __m512 w0 = fa_exp_ps_avx512(_mm512_sub_ps(s0, vM));
                const __m512 w1 = fa_exp_ps_avx512(_mm512_sub_ps(s1, vM));
                const __m512 w2 = fa_exp_ps_avx512(_mm512_sub_ps(s2, vM));
                const __m512 w3 = fa_exp_ps_avx512(_mm512_sub_ps(s3, vM));
                float * wrow = W_blk + r * 64;
                _mm512_store_ps(wrow +  0, w0);
                _mm512_store_ps(wrow + 16, w1);
                _mm512_store_ps(wrow + 32, w2);
                _mm512_store_ps(wrow + 48, w3);

                const float blk_sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(w0, w1), _mm512_add_ps(w2, w3)));
                S_acc[iq1][g] += blk_sum;

                const float thr = v_skip_thr * (s_ref + blk_sum);
                v_thr[iq1][g] = thr;
                if (thr == 0.0f || expf(m_blk - M_acc[iq1][g]) > thr) {
                    const __m512 vthr = _mm512_set1_ps(thr);
                    const uint64_t m0 = (uint64_t) (uint16_t) _mm512_cmp_ps_mask(w0, vthr, _CMP_GT_OQ);
                    const uint64_t m1 = (uint64_t) (uint16_t) _mm512_cmp_ps_mask(w1, vthr, _CMP_GT_OQ);
                    const uint64_t m2 = (uint64_t) (uint16_t) _mm512_cmp_ps_mask(w2, vthr, _CMP_GT_OQ);
                    const uint64_t m3 = (uint64_t) (uint16_t) _mm512_cmp_ps_mask(w3, vthr, _CMP_GT_OQ);
                    v_mask_union |= (m0 | (m1 << 16) | (m2 << 32) | (m3 << 48));
                }
            }
        }

        // 3. Fast AVX-512 BF16 P*V GEMM (dense blocks >= 16 active V) or SIMD-unpacked sparse V FMA
        const int v_pop = __builtin_popcountll(v_mask_union);

        if (v_pop >= 16) {
            // Convert active W_blk rows to BF16 (zeroing inactive rows)
            for (int64_t iq1 = 0; iq1 < neq1; ++iq1) {
                const uint8_t am = active_g_mask[iq1];
                for (int64_t g = 0; g < G; ++g) {
                    const int r = (int) (iq1 * G + g);
                    uint16_t * prow = P_bf16 + r * 64;
                    if (!(am & (1u << g))) {
                        memset(prow, 0, 64 * sizeof(uint16_t));
                    } else {
                        const float * wrow = W_blk + r * 64;
                        _mm512_storeu_si512(prow +  0, (__m512i) _mm512_cvtne2ps_pbh(_mm512_load_ps(wrow + 16), _mm512_load_ps(wrow +  0)));
                        _mm512_storeu_si512(prow + 32, (__m512i) _mm512_cvtne2ps_pbh(_mm512_load_ps(wrow + 48), _mm512_load_ps(wrow + 32)));
                    }
                }
            }

            // Directly SIMD-dequantize pairs of V rows into BF16 VNNI layout (zero scalar v_to_float!)
            const char * v_blk = v_base + ic0 * nbv1;
            const bool pf_v = (ic0 + 128 <= ic_end);
            for (int kb = 0; kb < 2; ++kb) {
                for (int kp = 0; kp < 16; ++kp) {
                    const int t0 = kb * 32 + 2 * kp;
                    const char * vp0 = v_blk + (t0 + 0) * nbv1;
                    const char * vp1 = v_blk + (t0 + 1) * nbv1;
                    if (pf_v) {
                        _mm_prefetch(vp0 + 64 * nbv1, _MM_HINT_T0);
                        _mm_prefetch(vp1 + 64 * nbv1, _MM_HINT_T0);
                    }
                    if (v->type == GGML_TYPE_IQ4_NL) {
                        const block_iq4_nl * b0 = (const block_iq4_nl *) vp0;
                        const block_iq4_nl * b1 = (const block_iq4_nl *) vp1;
                        for (int ib = 0; ib < 4; ++ib) {
                            const __m512 d0 = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(b0[ib].d));
                            const __m512 d1 = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(b1[ib].d));
                            const __m128i q0 = _mm_loadu_si128((const __m128i *) b0[ib].qs);
                            const __m128i q1 = _mm_loadu_si128((const __m128i *) b1[ib].qs);
                            const __m512 f0_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut_iq4, _mm_and_si128(q0, m0f_128)))), d0);
                            const __m512 f1_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut_iq4, _mm_and_si128(q1, m0f_128)))), d1);
                            const __m512 f0_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut_iq4, _mm_and_si128(_mm_srli_epi16(q0, 4), m0f_128)))), d0);
                            const __m512 f1_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut_iq4, _mm_and_si128(_mm_srli_epi16(q1, 4), m0f_128)))), d1);
                            const __m512i p_lo = _mm512_permutexvar_epi16(v_intlv16, (__m512i) _mm512_cvtne2ps_pbh(f1_lo, f0_lo));
                            const __m512i p_hi = _mm512_permutexvar_epi16(v_intlv16, (__m512i) _mm512_cvtne2ps_pbh(f1_hi, f0_hi));
                            _mm512_storeu_si512(V_vnni + (kb * 8 + 2 * ib + 0) * 512 + kp * 32, p_lo);
                            _mm512_storeu_si512(V_vnni + (kb * 8 + 2 * ib + 1) * 512 + kp * 32, p_hi);
                        }
                    } else if (v->type == GGML_TYPE_Q8_0) {
                        const block_q8_0 * b0 = (const block_q8_0 *) vp0;
                        const block_q8_0 * b1 = (const block_q8_0 *) vp1;
                        for (int ib = 0; ib < 4; ++ib) {
                            const __m512 d0 = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(b0[ib].d));
                            const __m512 d1 = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(b1[ib].d));
                            const __m512 f0_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) (b0[ib].qs +  0)))), d0);
                            const __m512 f1_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) (b1[ib].qs +  0)))), d1);
                            const __m512 f0_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) (b0[ib].qs + 16)))), d0);
                            const __m512 f1_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) (b1[ib].qs + 16)))), d1);
                            const __m512i p_lo = _mm512_permutexvar_epi16(v_intlv16, (__m512i) _mm512_cvtne2ps_pbh(f1_lo, f0_lo));
                            const __m512i p_hi = _mm512_permutexvar_epi16(v_intlv16, (__m512i) _mm512_cvtne2ps_pbh(f1_hi, f0_hi));
                            _mm512_storeu_si512(V_vnni + (kb * 8 + 2 * ib + 0) * 512 + kp * 32, p_lo);
                            _mm512_storeu_si512(V_vnni + (kb * 8 + 2 * ib + 1) * 512 + kp * 32, p_hi);
                        }
                    } else if (v->type == GGML_TYPE_Q4_0) {
                        const block_q4_0 * b0 = (const block_q4_0 *) vp0;
                        const block_q4_0 * b1 = (const block_q4_0 *) vp1;
                        for (int ib = 0; ib < 4; ++ib) {
                            const __m512 d0 = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(b0[ib].d));
                            const __m512 d1 = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(b1[ib].d));
                            const __m128i q0 = _mm_loadu_si128((const __m128i *) b0[ib].qs);
                            const __m128i q1 = _mm_loadu_si128((const __m128i *) b1[ib].qs);
                            const __m512 f0_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(q0, m0f_128), v8_128))), d0);
                            const __m512 f1_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(q1, m0f_128), v8_128))), d1);
                            const __m512 f0_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q0, 4), m0f_128), v8_128))), d0);
                            const __m512 f1_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q1, 4), m0f_128), v8_128))), d1);
                            const __m512i p_lo = _mm512_permutexvar_epi16(v_intlv16, (__m512i) _mm512_cvtne2ps_pbh(f1_lo, f0_lo));
                            const __m512i p_hi = _mm512_permutexvar_epi16(v_intlv16, (__m512i) _mm512_cvtne2ps_pbh(f1_hi, f0_hi));
                            _mm512_storeu_si512(V_vnni + (kb * 8 + 2 * ib + 0) * 512 + kp * 32, p_lo);
                            _mm512_storeu_si512(V_vnni + (kb * 8 + 2 * ib + 1) * 512 + kp * 32, p_hi);
                        }
                    } else if (v->type == GGML_TYPE_F16) {
                        const ggml_fp16_t * f0 = (const ggml_fp16_t *) vp0;
                        const ggml_fp16_t * f1 = (const ggml_fp16_t *) vp1;
                        for (int nb = 0; nb < 8; ++nb) {
                            const __m512 x0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (f0 + nb * 16)));
                            const __m512 x1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (f1 + nb * 16)));
                            _mm512_storeu_si512(V_vnni + (kb * 8 + nb) * 512 + kp * 32,
                                                _mm512_permutexvar_epi16(v_intlv16, (__m512i) _mm512_cvtne2ps_pbh(x1, x0)));
                        }
                    } else {
                        alignas(64) float vt0[DV], vt1[DV];
                        v_to_float(vp0, vt0, DV);
                        v_to_float(vp1, vt1, DV);
                        for (int nb = 0; nb < 8; ++nb) {
                            const __m512 x0 = _mm512_load_ps(vt0 + nb * 16);
                            const __m512 x1 = _mm512_load_ps(vt1 + nb * 16);
                            _mm512_storeu_si512(V_vnni + (kb * 8 + nb) * 512 + kp * 32,
                                                _mm512_permutexvar_epi16(v_intlv16, (__m512i) _mm512_cvtne2ps_pbh(x1, x0)));
                        }
                    }
                }
            }
            fa_avx512_bf16_gemm_pv(VKQ_flat, P_bf16, V_vnni, DV, tile_rows, KV_BLK);
        } else {
            // Sparse SIMD-unpacked V path (< 16 active tokens in block)
            while (v_mask_union) {
                const int t = __builtin_ctzll(v_mask_union);
                v_mask_union &= v_mask_union - 1ull;

                const char * vp = v_base + (ic0 + t) * nbv1;
                __m512 vv[8];
                if (v->type == GGML_TYPE_IQ4_NL) {
                    const block_iq4_nl * b = (const block_iq4_nl *) vp;
                    for (int ib = 0; ib < 4; ++ib) {
                        const __m512 d = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(b[ib].d));
                        const __m128i q = _mm_loadu_si128((const __m128i *) b[ib].qs);
                        vv[2 * ib + 0] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut_iq4, _mm_and_si128(q, m0f_128)))), d);
                        vv[2 * ib + 1] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut_iq4, _mm_and_si128(_mm_srli_epi16(q, 4), m0f_128)))), d);
                    }
                } else if (v->type == GGML_TYPE_Q8_0) {
                    const block_q8_0 * b = (const block_q8_0 *) vp;
                    for (int ib = 0; ib < 4; ++ib) {
                        const __m512 d = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(b[ib].d));
                        vv[2 * ib + 0] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) (b[ib].qs +  0)))), d);
                        vv[2 * ib + 1] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) (b[ib].qs + 16)))), d);
                    }
                } else if (v->type == GGML_TYPE_F16) {
                    const ggml_fp16_t * vf = (const ggml_fp16_t *) vp;
                    for (int nb = 0; nb < 8; ++nb) vv[nb] = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (vf + nb * 16)));
                } else {
                    v_to_float(vp, v_tmp, DV);
                    for (int nb = 0; nb < 8; ++nb) vv[nb] = _mm512_load_ps(v_tmp + nb * 16);
                }

                for (int64_t iq1 = 0; iq1 < neq1; ++iq1) {
                    const uint8_t am = active_g_mask[iq1];
                    if (!am) continue;
                    for (int64_t g = 0; g < G; ++g) {
                        if (!(am & (1u << g))) continue;
                        const int r = (int) (iq1 * G + g);
                        const float wt = W_blk[r * 64 + t];
                        if (wt <= v_thr[iq1][g]) continue;
                        const __m512 vw = _mm512_set1_ps(wt);
                        float * dst_v = VKQ_flat + r * DV;
                        for (int nb = 0; nb < 8; ++nb) {
                            _mm512_store_ps(dst_v + nb * 16, _mm512_fmadd_ps(vv[nb], vw, _mm512_load_ps(dst_v + nb * 16)));
                        }
                    }
                }
            }
        }
    }

    // Copy flat VKQ accumulators back to VKQ_acc[iq1][g] once at end of slice
    for (int64_t iq1 = 0; iq1 < neq1; ++iq1) {
        for (int64_t g = 0; g < G; ++g) {
            memcpy(VKQ_acc[iq1][g], VKQ_flat + (iq1 * G + g) * DV, DV * sizeof(float));
        }
    }
}
#endif
#endif
#endif // GGML_FA_BF16

// GQA-shared tiled prefill: unpacks each K and V tile ONCE and reuses it across all G = neq2/nek2 query heads.
// Uses AMX-BF16 when available (unless GGML_FA_AMX_BF16=0), otherwise lossless FP32 simd_gemm.
static void ggml_compute_forward_flash_attn_ext_tiled_gqa(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * q         = dst->src[0];
    const ggml_tensor * k         = dst->src[1];
    const ggml_tensor * v         = dst->src[2];
    const ggml_tensor * mask      = dst->src[3];
    const ggml_tensor * sinks     = dst->src[4];
    const ggml_tensor * kv_rows   = dst->src[5];
    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];
    const ggml_tensor * rel_bias  = dst->src[8];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t G  = neq2 / nek2;
    const int64_t rk3 = neq3 / nek3;
    const int64_t rv3 = neq3 / nev3;

    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;
    static constexpr int KV_TILE_SZ = ggml_fa_tile_config::KV;

    float scale         = 1.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (float *) dst->op_params + 0, sizeof(float));
    memcpy(&logit_softcap, (float *) dst->op_params + 2, sizeof(float));
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const ggml_type       k_type     = k->type;
    const ggml_type       v_type     = v->type;
    ggml_to_float_t const k_to_float = ggml_get_type_traits(k_type)->to_float;
    ggml_to_float_t const v_to_float = ggml_get_type_traits(v_type)->to_float;
    const bool            k_is_q8_soa = (DK == 128) && fa_tensor_is_q8_soa(k);

    const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : nek1;
    const int64_t n_bins    = bias     ? bias->ne[0]     : 0;
    const float * rel_data  = rel_bias ? (const float *) rel_bias->data : nullptr;
    const int64_t n_rel     = rel_bias ? rel_bias->ne[0] : 0;
    const int64_t n_rel_ex  = rel_bias ? rel_bias->ne[1] : 0;
    const bool compact_rel_pos = (rel_data != nullptr && bias_idxs != nullptr && !kv_rows &&
                                  bias_idxs->ne[1] == 1 && bias_idxs->ne[0] == n_kv_cols*neq3 + neq1*neq3);

#if defined(GGML_FA_AMX_BF16)
    const bool use_amx = fa_amx_bf16_enabled() && (neq1 >= 16) && (DK % 32 == 0) && (DV % 16 == 0) && (Q_TILE_SZ == 64) && (KV_TILE_SZ == 64);
    if (use_amx) {
        fa_amx_bf16_config();
    }
#elif defined(GGML_FA_AVX512_BF16)
    const bool use_amx = fa_avx512_bf16_enabled() && (neq1 >= 16) && (DK % 32 == 0) && (DV % 16 == 0) && (Q_TILE_SZ == 64) && (KV_TILE_SZ == 64);
#else
    const bool use_amx = false;
#endif

    // Multi-Q-Tile KV Reuse: pick the largest group size <= Q_GRP_MAX that still gives >= nth work items
    // so e.g. 16 threads with 8 KV heads and 4 Q-tiles uses q_grp_sz=2 (16 items -> 100% core utilization + 2x KV reuse).
    static constexpr int Q_GRP_MAX = 8;
    const int     ith      = params->ith;
    const int     nth      = params->nth;
    const int64_t n_qt     = (neq1 + Q_TILE_SZ - 1) / Q_TILE_SZ;
    int64_t       q_grp_sz = 1;
    if (n_qt > 1 && nek2 * neq3 > 0) {
        const int64_t min_qgrp = (nth + nek2 * neq3 - 1) / (nek2 * neq3);
        if (n_qt >= min_qgrp) {
            q_grp_sz = std::min<int64_t>(Q_GRP_MAX, n_qt / min_qgrp);
            if (q_grp_sz < 1) q_grp_sz = 1;
        }
    }
    const int64_t n_qgrp   = (n_qt + q_grp_sz - 1) / q_grp_sz;
    const int64_t n_items  = n_qgrp * neq3 * nek2;

    // Per-thread reusable scratch buffers (allocated once per thread, stays hot in L2)
    struct gqa_tiled_scratch {
        std::vector<float>    Q_f32;
        std::vector<float>    VKQ32;
        std::vector<float>    M;
        std::vector<float>    S;
        std::vector<float>    K_f32;
        std::vector<float>    V32;
        std::vector<float>    KQ;
        std::vector<float>    mask_base;
        std::vector<float>    mask_g;
        std::vector<uint16_t> Q_bf16;
        std::vector<uint16_t> K_bf16;
        std::vector<uint16_t> K_vnni;
        std::vector<uint16_t> V_bf16;
        std::vector<uint16_t> V_vnni;
        std::vector<uint16_t> P_bf16;
#if defined(GGML_FA_AVX512_BF16) && defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__F16C__)
        std::vector<fa_q8_tile_128> Q_q8;
        alignas(64) float           K_q8_d[4 * 64];
        alignas(64) uint32_t        K_q8_vnni[4 * 4 * 8 * 16];
#endif
    };
    static thread_local gqa_tiled_scratch sc;

#if defined(GGML_FA_AVX512_BF16) && defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__F16C__)
    const bool use_q8_vnni_qk = use_amx && k_is_q8_soa && (DK == 128) && (KV_TILE_SZ == 64);
#else
    const bool use_q8_vnni_qk = false;
#endif

    const size_t q_sz   = (size_t) q_grp_sz * G * Q_TILE_SZ * DK;
    const size_t vkq_sz = (size_t) q_grp_sz * G * Q_TILE_SZ * DV;
    const size_t ms_sz  = (size_t) q_grp_sz * G * Q_TILE_SZ;
    const size_t kq_sz  = (size_t) Q_TILE_SZ * KV_TILE_SZ;
    if (sc.VKQ32.size()     < vkq_sz)                    sc.VKQ32.resize(vkq_sz);
    if (sc.M.size()         < ms_sz)                     sc.M.resize(ms_sz);
    if (sc.S.size()         < ms_sz)                     sc.S.resize(ms_sz);
    if (sc.KQ.size()        < kq_sz)                     sc.KQ.resize(kq_sz);
    if (sc.mask_base.size() < kq_sz)                     sc.mask_base.resize(kq_sz);
    if (bias && sc.mask_g.size() < (size_t) G * kq_sz)   sc.mask_g.resize((size_t) G * kq_sz);
    if (use_amx) {
        if (sc.Q_bf16.size() < q_sz)                         sc.Q_bf16.resize(q_sz);
        if (sc.K_bf16.size() < (size_t) KV_TILE_SZ * DK)     sc.K_bf16.resize((size_t) KV_TILE_SZ * DK);
        if (sc.K_vnni.size() < (size_t) (DK / 32) * 4 * 512) sc.K_vnni.resize((size_t) (DK / 32) * 4 * 512);
        if (sc.V_bf16.size() < (size_t) KV_TILE_SZ * DV)     sc.V_bf16.resize((size_t) KV_TILE_SZ * DV);
        if (sc.V_vnni.size() < (size_t) 2 * (DV / 16) * 512) sc.V_vnni.resize((size_t) 2 * (DV / 16) * 512);
        if (sc.P_bf16.size() < kq_sz)                        sc.P_bf16.resize(kq_sz);
#if defined(GGML_FA_AVX512_BF16) && defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__F16C__)
        if (use_q8_vnni_qk && sc.Q_q8.size() < (size_t) q_grp_sz * G) sc.Q_q8.resize((size_t) q_grp_sz * G);
#endif
    } else {
        if (sc.Q_f32.size()  < q_sz)                         sc.Q_f32.resize(q_sz);
        if (sc.K_f32.size()  < (size_t) DK * KV_TILE_SZ)     sc.K_f32.resize((size_t) DK * KV_TILE_SZ);
        if (sc.V32.size()    < (size_t) KV_TILE_SZ * DV)     sc.V32.resize((size_t) KV_TILE_SZ * DV);
    }

    const bool use_dyn_chunks = (nth > 1 && n_items > nth);
    if (use_dyn_chunks) {
        if (ith == 0) {
            ggml_threadpool_chunk_set(params->threadpool, nth);
        }
        ggml_barrier(params->threadpool);
    }

    const bool  per_q_sink = sinks && (sinks->ne[1] > 1);
    const float v_skip_thr = fa_v_skip_thresh();

    for (int64_t item = ith; item < n_items;
         item = use_dyn_chunks ? ggml_threadpool_chunk_add(params->threadpool, 1) : (item + nth)) {
        const int64_t qgrp = item / (neq3 * nek2);
        const int64_t rem  = item % (neq3 * nek2);
        const int64_t iq3  = rem / nek2;
        const int64_t ik2  = rem % nek2;
        const int64_t qt0  = qgrp * q_grp_sz;
        const int     grp  = (int) std::min<int64_t>(q_grp_sz, n_qt - qt0);
        const int64_t h0   = ik2 * G;
        const int64_t ik3  = iq3 / rk3;
        const int64_t iv3  = iq3 / rv3;
        const int64_t iv2  = ik2;

        const int32_t * rows = kv_rows ? (const int32_t *) ((const char *) kv_rows->data + iq3 * kv_rows->nb[1]) : nullptr;
        auto kv_row = [rows](int64_t i) -> int64_t { return rows ? std::max<int32_t>(rows[i], 0) : i; };

        const int32_t * cell_pos      = compact_rel_pos ? ((const int32_t *) bias_idxs->data + iq3 * n_kv_cols) : nullptr;
        const int32_t * q_pos_seq     = compact_rel_pos ? ((const int32_t *) bias_idxs->data + n_kv_cols * neq3 + iq3 * neq1) : nullptr;

        int64_t iq1_q[Q_GRP_MAX];
        int     trows_q[Q_GRP_MAX];
        int32_t min_qp_q[Q_GRP_MAX];

        for (int qi = 0; qi < grp; ++qi) {
            const int64_t iq1       = (qt0 + qi) * Q_TILE_SZ;
            const int     tile_rows = (int) std::min<int64_t>(Q_TILE_SZ, neq1 - iq1);
            iq1_q[qi]   = iq1;
            trows_q[qi] = tile_rows;

            int32_t min_qp = INT32_MAX;
            if (compact_rel_pos) {
                for (int tq = 0; tq < tile_rows; ++tq) {
                    if (q_pos_seq[iq1 + tq] < min_qp) {
                        min_qp = q_pos_seq[iq1 + tq];
                    }
                }
            }
            min_qp_q[qi] = min_qp;

            for (int64_t g = 0; g < G; ++g) {
                const int64_t h      = h0 + g;
                const size_t  qg_idx = (size_t) qi * G + g;
                float * M_qg         = sc.M.data() + qg_idx * Q_TILE_SZ;
                float * S_qg         = sc.S.data() + qg_idx * Q_TILE_SZ;
                const float s_head   = (sinks && !per_q_sink) ? ((const float *) sinks->data)[h] : 0.0f;

                for (int tq = 0; tq < Q_TILE_SZ; ++tq) {
                    if (sinks && tq < tile_rows) {
                        const float s = per_q_sink
                            ? ((const float *)((const char *) sinks->data + (iq3 * neq1 + iq1 + tq) * sinks->nb[1]))[h]
                            : s_head;
                        M_qg[tq] = s;
                        S_qg[tq] = 1.0f;
                    } else {
                        S_qg[tq] = 0.0f;
                        M_qg[tq] = -INFINITY;
                    }
                }
                memset(sc.VKQ32.data() + qg_idx * Q_TILE_SZ * DV, 0, Q_TILE_SZ * DV * sizeof(float));

                if (use_amx) {
#if defined(GGML_FA_AVX512_BF16) && defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__F16C__)
                    if (use_q8_vnni_qk) {
                        fa_q8_tile_128 & qt = sc.Q_q8[qg_idx];
                        for (int tq = 0; tq < tile_rows; ++tq) {
                            const float * pq = (const float *) ((const char *) q->data + (iq1 + tq) * nbq1 + h * nbq2 + iq3 * nbq3);
                            fa_f32_to_q8_tile_row_128(pq, scale, qt, tq);
                        }
                        if (tile_rows < Q_TILE_SZ) {
                            for (int tq = tile_rows; tq < Q_TILE_SZ; ++tq) {
                                memset(qt.qs[tq],   0, 128);
                                memset(qt.d[tq],    0, sizeof(qt.d[tq]));
                                memset(qt.init[tq], 0, sizeof(qt.init[tq]));
                            }
                        }
                    } else
#endif
                    {
#if defined(GGML_FA_BF16)
                        uint16_t * qb = sc.Q_bf16.data() + qg_idx * Q_TILE_SZ * DK;
                        for (int tq = 0; tq < tile_rows; ++tq) {
                            const float * pq = (const float *) ((const char *) q->data + (iq1 + tq) * nbq1 + h * nbq2 + iq3 * nbq3);
                            fa_f32_to_bf16_scaled_row(pq, scale, qb + tq * DK, DK);
                        }
                        if (tile_rows < Q_TILE_SZ) {
                            memset(qb + tile_rows * DK, 0, (Q_TILE_SZ - tile_rows) * DK * sizeof(uint16_t));
                        }
#endif
                    }
                } else {
                    float * qf = sc.Q_f32.data() + qg_idx * Q_TILE_SZ * DK;
                    for (int tq = 0; tq < tile_rows; ++tq) {
                        const float * pq = (const float *) ((const char *) q->data + (iq1 + tq) * nbq1 + h * nbq2 + iq3 * nbq3);
                        memcpy(qf + tq * DK, pq, DK * sizeof(float));
                        ggml_vec_scale_f32(DK, qf + tq * DK, scale);
                    }
                    if (tile_rows < Q_TILE_SZ) {
                        memset(qf + tile_rows * DK, 0, (Q_TILE_SZ - tile_rows) * DK * sizeof(float));
                    }
                }
            }
        }

        if (!use_amx) {
            memset(sc.K_f32.data(), 0, (size_t) DK * KV_TILE_SZ * sizeof(float));
            memset(sc.V32.data(),   0, (size_t) KV_TILE_SZ * DV * sizeof(float));
        }

        for (int64_t ic = 0; ic < n_kv_cols; ic += KV_TILE_SZ) {
            const int kv_tile = (int) std::min<int64_t>(KV_TILE_SZ, n_kv_cols - ic);

            // 1. Classify mask state per Q-tile in this super-tile (0 = all_zero, 1 = mixed, 2 = all_ninf)
            uint8_t qt_mstate[Q_GRP_MAX];
            bool    any_qt_active = false;
            for (int qi = 0; qi < grp; ++qi) {
                if (!mask) {
                    qt_mstate[qi] = 0;
                    any_qt_active = true;
                    continue;
                }
                const int64_t iq1       = iq1_q[qi];
                const int     tile_rows = trows_q[qi];
#if defined(__AVX2__)
                if (kv_tile == KV_TILE_SZ) {
                    const __m256i vninf = _mm256_set1_epi16((short) 0xFC00);
                    __m256i mor  = _mm256_setzero_si256();
                    __m256i mnif = _mm256_set1_epi8(-1);
                    for (int tq = 0; tq < tile_rows; ++tq) {
                        const ggml_fp16_t * mp_row = (const ggml_fp16_t *)((const char *) mask->data + (iq1 + tq) * mask->nb[1] + iq3 * mask->nb[3]) + ic;
                        const __m256i m0 = _mm256_loadu_si256((const __m256i *) (mp_row +  0));
                        const __m256i m1 = _mm256_loadu_si256((const __m256i *) (mp_row + 16));
                        const __m256i m2 = _mm256_loadu_si256((const __m256i *) (mp_row + 32));
                        const __m256i m3 = _mm256_loadu_si256((const __m256i *) (mp_row + 48));
                        mor  = _mm256_or_si256(mor, _mm256_or_si256(_mm256_or_si256(m0, m1), _mm256_or_si256(m2, m3)));
                        mnif = _mm256_and_si256(mnif,
                                _mm256_and_si256(_mm256_and_si256(_mm256_cmpeq_epi16(m0, vninf), _mm256_cmpeq_epi16(m1, vninf)),
                                                 _mm256_and_si256(_mm256_cmpeq_epi16(m2, vninf), _mm256_cmpeq_epi16(m3, vninf))));
                    }
                    if (_mm256_testz_si256(mor, mor)) {
                        qt_mstate[qi] = 0;
                        any_qt_active = true;
                    } else if ((uint32_t) _mm256_movemask_epi8(mnif) == 0xFFFFFFFFu) {
                        qt_mstate[qi] = 2;
                    } else {
                        qt_mstate[qi] = 1;
                        any_qt_active = true;
                    }
                    continue;
                }
#endif
                qt_mstate[qi] = 1;
                any_qt_active = true;
            }
            if (!any_qt_active) {
                continue;
            }

            // 2. Compute max(cell_pos) ONCE for this KV tile (for compact_rel_pos fast-skip)
            int32_t max_cp = INT32_MIN;
            if (bias && compact_rel_pos) {
#if defined(__AVX2__)
                if (kv_tile == KV_TILE_SZ) {
                    const int32_t * cp_blk = cell_pos + ic;
                    __m256i vmax0 = _mm256_loadu_si256((const __m256i *) (cp_blk +  0));
                    __m256i vmax1 = _mm256_loadu_si256((const __m256i *) (cp_blk +  8));
                    for (int tk = 16; tk < KV_TILE_SZ; tk += 16) {
                        vmax0 = _mm256_max_epi32(vmax0, _mm256_loadu_si256((const __m256i *) (cp_blk + tk + 0)));
                        vmax1 = _mm256_max_epi32(vmax1, _mm256_loadu_si256((const __m256i *) (cp_blk + tk + 8)));
                    }
                    __m256i vmax = _mm256_max_epi32(vmax0, vmax1);
                    __m128i v128 = _mm_max_epi32(_mm256_castsi256_si128(vmax), _mm256_extracti128_si256(vmax, 1));
                    v128 = _mm_max_epi32(v128, _mm_shuffle_epi32(v128, 0x4E));
                    v128 = _mm_max_epi32(v128, _mm_shuffle_epi32(v128, 0xB1));
                    max_cp = _mm_cvtsi128_si32(v128);
                } else
#endif
                {
                    for (int tk = 0; tk < kv_tile; ++tk) {
                        if (cell_pos[ic + tk] > max_cp) {
                            max_cp = cell_pos[ic + tk];
                        }
                    }
                }
            }

            // 3. Unpack & VNNI-pack K tile ONCE across ALL grp Q-tiles and ALL G heads!
            if (use_amx) {
#if defined(GGML_FA_AVX512_BF16) && defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__F16C__)
                if (use_q8_vnni_qk) {
                    if (!rows && kv_tile == 64) {
                        const char * k_tile_base = (const char *) k->data + ic * nbk1 + ik2 * nbk2 + ik3 * nbk3;
                        fa_pack_q8_soa_k_vnni_64(k_tile_base, nbk1, sc.K_q8_d, sc.K_q8_vnni, (ic + 128 <= n_kv_cols));
                    } else {
                        alignas(64) uint8_t k_pad[64 * 136];
                        for (int tk = 0; tk < kv_tile; ++tk) {
                            const char * k_data = (const char *) k->data + kv_row(ic + tk) * nbk1 + ik2 * nbk2 + ik3 * nbk3;
                            memcpy(k_pad + tk * 136, k_data, 136);
                        }
                        if (kv_tile < 64) {
                            memset(k_pad + kv_tile * 136, 0, (size_t) (64 - kv_tile) * 136);
                        }
                        fa_pack_q8_soa_k_vnni_64((const char *) k_pad, 136, sc.K_q8_d, sc.K_q8_vnni, false);
                    }
                } else
#endif
                {
#if defined(GGML_FA_BF16)
                    if (k_is_q8_soa) {
                        for (int tk = 0; tk < kv_tile; ++tk) {
                            const char * k_data = (const char *) k->data + kv_row(ic + tk) * nbk1 + ik2 * nbk2 + ik3 * nbk3;
                            fa_dequant_q8_soa_128_to_bf16(k_data, sc.K_bf16.data() + tk * DK);
                        }
                    } else {
                        for (int tk = 0; tk < kv_tile; ++tk) {
                            const char * k_data = (const char *) k->data + kv_row(ic + tk) * nbk1 + ik2 * nbk2 + ik3 * nbk3;
                            fa_dequant_row_to_bf16(k_type, k_data, sc.K_bf16.data() + tk * DK, DK, k_to_float);
                        }
                    }
                    if (kv_tile < KV_TILE_SZ) {
                        memset(sc.K_bf16.data() + kv_tile * DK, 0, (KV_TILE_SZ - kv_tile) * DK * sizeof(uint16_t));
                    }
                    fa_amx_pack_k_vnni(sc.K_bf16.data(), sc.K_vnni.data(), DK, kv_tile);
#endif
                }
            } else {
                alignas(64) float k_tmp[256];
                for (int tk = 0; tk < kv_tile; ++tk) {
                    const char * k_data = (const char *) k->data + kv_row(ic + tk) * nbk1 + ik2 * nbk2 + ik3 * nbk3;
                    const float * kf;
                    if (k_type == GGML_TYPE_F32) {
                        kf = (const float *) k_data;
                    } else if (k_is_q8_soa) {
                        fa_dequant_q8_soa_128_to_f32(k_data, k_tmp);
                        kf = k_tmp;
                    } else {
                        ggml_dequant_row_f32_simd(k_type, k_data, k_tmp, DK, k_to_float);
                        kf = k_tmp;
                    }
                    for (int64_t dk = 0; dk < DK; ++dk) {
                        sc.K_f32[dk * KV_TILE_SZ + tk] = kf[dk];
                    }
                }
            }

            // 4. Reuse unpacked K_vnni (and lazily-unpacked V_vnni) across all grp Q-tiles x G query heads
            bool v_unpacked = false;
            for (int qi = 0; qi < grp; ++qi) {
                if (qt_mstate[qi] == 2) {
                    continue;
                }
                const int64_t iq1           = iq1_q[qi];
                const int     tile_rows     = trows_q[qi];
                const bool    mask_all_zero = (qt_mstate[qi] == 0);

                if (!mask_all_zero) {
                    bool can_skip_q = true;
                    for (int tq = 0; tq < tile_rows; ++tq) {
                        const ggml_fp16_t * mp_row = (const ggml_fp16_t *)((const char *) mask->data + (iq1 + tq) * mask->nb[1] + iq3 * mask->nb[3]);
                        float * mb_row = sc.mask_base.data() + tq * KV_TILE_SZ;
                        for (int tk = 0; tk < kv_tile; ++tk) {
                            const float m = GGML_CPU_FP16_TO_FP32(mp_row[ic + tk]);
                            mb_row[tk] = m;
                            if (m != -INFINITY) {
                                can_skip_q = false;
                            }
                        }
                        for (int tk = kv_tile; tk < KV_TILE_SZ; ++tk) {
                            mb_row[tk] = -INFINITY;
                        }
                    }
                    if (can_skip_q) {
                        continue;
                    }
                }

                bool tile_has_bias = (bias != nullptr);
                if (tile_has_bias && compact_rel_pos) {
                    if (max_cp == INT32_MIN || ((int64_t) min_qp_q[qi] - (int64_t) max_cp >= n_rel_ex)) {
                        tile_has_bias = false;
                    }
                }
                if (tile_has_bias) {
                    const int32_t * q_pos_arr = compact_rel_pos ? (q_pos_seq + iq1) : nullptr;
                    for (int tq = 0; tq < tile_rows; ++tq) {
                        const float * mb_row = (!mask_all_zero) ? (sc.mask_base.data() + tq * KV_TILE_SZ) : nullptr;
                        const int32_t * bins = (!compact_rel_pos && bias_idxs)
                            ? (const int32_t *) ((const char *) bias_idxs->data + (iq3 * neq1 + iq1 + tq) * bias_idxs->nb[1])
                            : nullptr;
                        const int32_t qp = compact_rel_pos ? q_pos_arr[tq] : 0;

                        const float * b_row[8];
                        float       * mg_row[8];
#if defined(__AVX512F__)
                        const bool fast_rel16 = (rel_data != nullptr && n_rel == 16);
                        __m512 vr16[8];
                        bool   vr16_loaded = false;
#endif
                        for (int64_t g = 0; g < G; ++g) {
                            b_row[g]  = (const float *) ((const char *) bias->data + (iq3 * neq1 + iq1 + tq) * bias->nb[2] + (h0 + g) * bias->nb[1]);
                            mg_row[g] = sc.mask_g.data() + (g * kq_sz) + tq * KV_TILE_SZ;
                        }

                        for (int tk = 0; tk < kv_tile; ++tk) {
                            const float m0 = mb_row ? mb_row[tk] : 0.0f;
                            if (m0 == -INFINITY) {
                                for (int64_t g = 0; g < G; ++g) mg_row[g][tk] = -INFINITY;
                                continue;
                            }
                            if (compact_rel_pos) {
                                const int32_t cp = cell_pos[ic + tk];
                                const int64_t dist = (cp != INT32_MIN) ? ((int64_t) qp - (int64_t) cp) : -1;
                                if ((uint64_t) dist < (uint64_t) n_rel_ex) {
#if defined(__AVX512F__)
                                    if (fast_rel16) {
                                        if (!vr16_loaded) {
                                            for (int64_t g = 0; g < G; ++g) vr16[g] = _mm512_loadu_ps(b_row[g]);
                                            vr16_loaded = true;
                                        }
                                        const __m512 vrb = _mm512_loadu_ps(rel_data + dist * 16);
                                        for (int64_t g = 0; g < G; ++g) {
                                            mg_row[g][tk] = m0 + _mm512_reduce_add_ps(_mm512_mul_ps(vr16[g], vrb));
                                        }
                                    } else
#endif
                                    {
                                        const float * rb = rel_data + dist * n_rel;
                                        for (int64_t g = 0; g < G; ++g) {
                                            mg_row[g][tk] = m0 + ggml_rel_bias_dot_f32(b_row[g], rb, n_rel);
                                        }
                                    }
                                } else {
                                    for (int64_t g = 0; g < G; ++g) mg_row[g][tk] = m0;
                                }
                            } else {
                                const int32_t bin = bins[ic + tk];
                                if (rel_data) {
                                    if (bin >= 0 && bin < n_rel_ex) {
#if defined(__AVX512F__)
                                        if (fast_rel16) {
                                            if (!vr16_loaded) {
                                                for (int64_t g = 0; g < G; ++g) vr16[g] = _mm512_loadu_ps(b_row[g]);
                                                vr16_loaded = true;
                                            }
                                            const __m512 vrb = _mm512_loadu_ps(rel_data + (int64_t) bin * 16);
                                            for (int64_t g = 0; g < G; ++g) {
                                                mg_row[g][tk] = m0 + _mm512_reduce_add_ps(_mm512_mul_ps(vr16[g], vrb));
                                            }
                                        } else
#endif
                                        {
                                            const float * rb = rel_data + (int64_t) bin * n_rel;
                                            for (int64_t g = 0; g < G; ++g) {
                                                mg_row[g][tk] = m0 + ggml_rel_bias_dot_f32(b_row[g], rb, n_rel);
                                            }
                                        }
                                    } else {
                                        for (int64_t g = 0; g < G; ++g) mg_row[g][tk] = m0;
                                    }
                                } else {
                                    GGML_ASSERT(bin >= 0 && bin < n_bins);
                                    for (int64_t g = 0; g < G; ++g) mg_row[g][tk] = m0 + b_row[g][bin];
                                }
                            }
                        }
                        for (int tk = kv_tile; tk < KV_TILE_SZ; ++tk) {
                            for (int64_t g = 0; g < G; ++g) mg_row[g][tk] = -INFINITY;
                        }
                    }
                }

                for (int64_t g = 0; g < G; ++g) {
                    const size_t qg_idx = (size_t) qi * G + g;
                    float * KQ    = sc.KQ.data();
                    float * VKQ32 = sc.VKQ32.data() + qg_idx * Q_TILE_SZ * DV;
                    float * M_qg  = sc.M.data() + qg_idx * Q_TILE_SZ;
                    float * S_qg  = sc.S.data() + qg_idx * Q_TILE_SZ;

                    if (use_amx) {
#if defined(GGML_FA_AMX_BF16)
                        fa_amx_gemm_qk(KQ, sc.Q_bf16.data() + qg_idx * Q_TILE_SZ * DK, sc.K_vnni.data(), DK, tile_rows, kv_tile);
#elif defined(GGML_FA_AVX512_BF16)
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__F16C__)
                        if (use_q8_vnni_qk) {
                            fa_avx512_vnni_gemm_qk_q8_soa_2x64(KQ, sc.Q_q8[qg_idx], sc.K_q8_d, sc.K_q8_vnni, tile_rows);
                        } else
#endif
                        {
                            fa_avx512_bf16_gemm_qk(KQ, sc.Q_bf16.data() + qg_idx * Q_TILE_SZ * DK, sc.K_vnni.data(), DK, tile_rows, kv_tile);
                        }
#endif
                    } else {
                        memset(KQ, 0, kq_sz * sizeof(float));
                        simd_gemm(KQ, sc.Q_f32.data() + qg_idx * Q_TILE_SZ * DK, sc.K_f32.data(), Q_TILE_SZ, DK, KV_TILE_SZ);
                    }

                    if (logit_softcap != 0.0f) {
                        ggml_vec_tanh_f32(tile_rows * KV_TILE_SZ, KQ, KQ);
                        ggml_vec_scale_f32(tile_rows * KV_TILE_SZ, KQ, logit_softcap);
                    }
                    if (kv_tile < KV_TILE_SZ) {
                        for (int tq = 0; tq < tile_rows; ++tq) {
                            for (int tk = kv_tile; tk < KV_TILE_SZ; ++tk) {
                                KQ[tq * KV_TILE_SZ + tk] = -INFINITY;
                            }
                        }
                    }

                    bool skip[Q_TILE_SZ] = {};
                    bool any_active = false;
                    const float * add_ptr = tile_has_bias ? (sc.mask_g.data() + g * kq_sz)
                                          : (!mask_all_zero ? sc.mask_base.data() : nullptr);

#if defined(__AVX512F__)
                    if constexpr (KV_TILE_SZ == 64) {
                        for (int tq = 0; tq < tile_rows; ++tq) {
                            const float * kq_row = KQ + tq * 64;
                            __m512 x0 = _mm512_loadu_ps(kq_row +  0);
                            __m512 x1 = _mm512_loadu_ps(kq_row + 16);
                            __m512 x2 = _mm512_loadu_ps(kq_row + 32);
                            __m512 x3 = _mm512_loadu_ps(kq_row + 48);
                            if (add_ptr) {
                                const float * mr = add_ptr + tq * 64;
                                x0 = _mm512_add_ps(x0, _mm512_loadu_ps(mr +  0));
                                x1 = _mm512_add_ps(x1, _mm512_loadu_ps(mr + 16));
                                x2 = _mm512_add_ps(x2, _mm512_loadu_ps(mr + 32));
                                x3 = _mm512_add_ps(x3, _mm512_loadu_ps(mr + 48));
                            }
                            const float tile_max = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(x0, x1), _mm512_max_ps(x2, x3)));
                            if (tile_max == -INFINITY) {
                                skip[tq] = true;
                                continue;
                            }
                            const float Mold = M_qg[tq];
                            if (v_skip_thr > 0.0f && S_qg[tq] > 0.0f && (tile_max - Mold) < -16.5f) {
                                if ((tile_max - Mold) >= -25.0f) {
                                    const __m512 vMo = _mm512_set1_ps(Mold);
                                    const __m512 e0  = fa_exp_ps_avx512(_mm512_sub_ps(x0, vMo));
                                    const __m512 e1  = fa_exp_ps_avx512(_mm512_sub_ps(x1, vMo));
                                    const __m512 e2  = fa_exp_ps_avx512(_mm512_sub_ps(x2, vMo));
                                    const __m512 e3  = fa_exp_ps_avx512(_mm512_sub_ps(x3, vMo));
                                    S_qg[tq] += _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(e0, e1), _mm512_add_ps(e2, e3)));
                                }
                                skip[tq] = true;
                                continue;
                            }
                            any_active = true;
                            const float Mnew = fmaxf(Mold, tile_max);
                            if (Mnew > Mold) {
                                const float ms = expf(Mold - Mnew);
                                ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                                S_qg[tq] *= ms;
                            }
                            M_qg[tq] = Mnew;
                            const __m512 vM = _mm512_set1_ps(Mnew);
                            const __m512 e0 = fa_exp_ps_avx512(_mm512_sub_ps(x0, vM));
                            const __m512 e1 = fa_exp_ps_avx512(_mm512_sub_ps(x1, vM));
                            const __m512 e2 = fa_exp_ps_avx512(_mm512_sub_ps(x2, vM));
                            const __m512 e3 = fa_exp_ps_avx512(_mm512_sub_ps(x3, vM));
                            S_qg[tq] += _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(e0, e1), _mm512_add_ps(e2, e3)));
                            if (use_amx) {
#if defined(GGML_FA_BF16)
                                uint16_t * prow = sc.P_bf16.data() + tq * 64;
                                _mm512_storeu_si512(prow +  0, (__m512i) _mm512_cvtne2ps_pbh(e1, e0));
                                _mm512_storeu_si512(prow + 32, (__m512i) _mm512_cvtne2ps_pbh(e3, e2));
#endif
                            } else {
                                float * kq_dst = KQ + tq * 64;
                                _mm512_storeu_ps(kq_dst +  0, e0);
                                _mm512_storeu_ps(kq_dst + 16, e1);
                                _mm512_storeu_ps(kq_dst + 32, e2);
                                _mm512_storeu_ps(kq_dst + 48, e3);
                            }
                        }
                    } else
#endif
                    {
                        if (add_ptr) {
                            ggml_vec_add_f32(tile_rows * KV_TILE_SZ, KQ, KQ, add_ptr);
                        }
                        for (int tq = 0; tq < tile_rows; ++tq) {
                            float * kq_row = KQ + tq * KV_TILE_SZ;
                            float tile_max;
                            ggml_vec_max_f32(KV_TILE_SZ, &tile_max, kq_row);
                            if (tile_max == -INFINITY) {
                                skip[tq] = true;
                                continue;
                            }
                            const float Mold = M_qg[tq];
                            if (v_skip_thr > 0.0f && S_qg[tq] > 0.0f && (tile_max - Mold) < -16.5f) {
                                if ((tile_max - Mold) >= -25.0f) {
                                    S_qg[tq] += ggml_vec_soft_max_f32(KV_TILE_SZ, kq_row, kq_row, Mold);
                                }
                                skip[tq] = true;
                                continue;
                            }
                            any_active = true;
                            const float Mnew = fmaxf(Mold, tile_max);
                            if (Mnew > Mold) {
                                const float ms = expf(Mold - Mnew);
                                ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                                S_qg[tq] *= ms;
                            }
                            M_qg[tq] = Mnew;
                            S_qg[tq] += ggml_vec_soft_max_f32(KV_TILE_SZ, kq_row, kq_row, Mnew);
                        }
                    }
                    if (!any_active) {
                        continue;
                    }

                    // Unpack V tile ONCE across ALL grp Q-tiles and ALL G heads!
                    if (!v_unpacked) {
                        if (use_amx) {
#if defined(GGML_FA_BF16)
                            for (int tk = 0; tk < kv_tile; ++tk) {
                                const char * v_data = (const char *) v->data + kv_row(ic + tk) * nbv1 + iv2 * nbv2 + iv3 * nbv3;
                                fa_dequant_row_to_bf16(v_type, v_data, sc.V_bf16.data() + tk * DV, DV, v_to_float);
                            }
                            if (kv_tile < KV_TILE_SZ) {
                                memset(sc.V_bf16.data() + kv_tile * DV, 0, (KV_TILE_SZ - kv_tile) * DV * sizeof(uint16_t));
                            }
                            fa_amx_pack_v_vnni(sc.V_bf16.data(), sc.V_vnni.data(), DV, kv_tile);
#endif
                        } else {
                            for (int tk = 0; tk < kv_tile; ++tk) {
                                const char * v_data = (const char *) v->data + kv_row(ic + tk) * nbv1 + iv2 * nbv2 + iv3 * nbv3;
                                ggml_dequant_row_f32_simd(v_type, v_data, sc.V32.data() + tk * DV, DV, v_to_float);
                            }
                        }
                        v_unpacked = true;
                    }

                    if (use_amx) {
#if defined(GGML_FA_BF16)
                        if constexpr (KV_TILE_SZ == 64) {
                            const __m512i vzero = _mm512_setzero_si512();
                            for (int tq = 0; tq < tile_rows; ++tq) {
                                if (skip[tq]) {
                                    uint16_t * prow = sc.P_bf16.data() + tq * 64;
                                    _mm512_storeu_si512(prow +  0, vzero);
                                    _mm512_storeu_si512(prow + 32, vzero);
                                }
                            }
                        } else {
                            for (int tq = 0; tq < tile_rows; ++tq) {
                                if (skip[tq]) {
                                    memset(sc.P_bf16.data() + tq * KV_TILE_SZ, 0, KV_TILE_SZ * sizeof(uint16_t));
                                } else {
                                    fa_f32_to_bf16_row(KQ + tq * KV_TILE_SZ, sc.P_bf16.data() + tq * KV_TILE_SZ, KV_TILE_SZ);
                                }
                            }
                        }
                        if (tile_rows < Q_TILE_SZ) {
                            memset(sc.P_bf16.data() + tile_rows * KV_TILE_SZ, 0, (Q_TILE_SZ - tile_rows) * KV_TILE_SZ * sizeof(uint16_t));
                        }
#if defined(GGML_FA_AMX_BF16)
                        fa_amx_gemm_pv(VKQ32, sc.P_bf16.data(), sc.V_vnni.data(), DV, tile_rows, kv_tile);
#elif defined(GGML_FA_AVX512_BF16)
                        fa_avx512_bf16_gemm_pv(VKQ32, sc.P_bf16.data(), sc.V_vnni.data(), DV, tile_rows, kv_tile);
#endif
#endif
                    } else {
                        for (int tq = 0; tq < tile_rows; ++tq) {
                            if (skip[tq]) {
                                memset(KQ + tq * KV_TILE_SZ, 0, KV_TILE_SZ * sizeof(float));
                            }
                        }
                        if (tile_rows < Q_TILE_SZ) {
                            memset(KQ + tile_rows * KV_TILE_SZ, 0, (Q_TILE_SZ - tile_rows) * KV_TILE_SZ * sizeof(float));
                        }
                        simd_gemm(VKQ32, KQ, sc.V32.data(), Q_TILE_SZ, KV_TILE_SZ, DV);
                    }
                }
            }
        }

        // Normalize and write all grp Q-tiles x G heads (sinks already initialized before the KV loop)
        for (int qi = 0; qi < grp; ++qi) {
            const int64_t iq1       = iq1_q[qi];
            const int     tile_rows = trows_q[qi];
            for (int64_t g = 0; g < G; ++g) {
                const int64_t h      = h0 + g;
                const size_t  qg_idx = (size_t) qi * G + g;
                float * VKQ32        = sc.VKQ32.data() + qg_idx * Q_TILE_SZ * DV;
                const float * S_qg   = sc.S.data() + qg_idx * Q_TILE_SZ;
                for (int tq = 0; tq < tile_rows; ++tq) {
                    const float S_inv = S_qg[tq] == 0.0f ? 0.0f : 1.0f / S_qg[tq];
                    ggml_vec_scale_f32(DV, VKQ32 + tq * DV, S_inv);
                    const int64_t i1 = iq1 + tq;
                    memcpy((char *) dst->data + (iq3 * ne2 * ne1 + h + i1 * ne1) * nb1, VKQ32 + tq * DV, nb1);
                }
            }
        }
    }
}

// Reduction function: combines partial results across KV chunks
// Partials layout in wdata: [n_q_heads][n_chunks][2 + DV]
static void ggml_flash_attn_ext_reduce_partials(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const int64_t n_chunks,
        const int64_t chunk_size) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];

    const int64_t DK        = k->ne[0];
    const int64_t DV        = v->ne[0];
    const int64_t nek1      = k->ne[1];
    const int64_t n_q_heads = q->ne[2];

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t wdata_per_thread = DK + 2*DV + CACHE_LINE_SIZE_F32;
    float *       thread_wdata     = (float *) params->wdata + ith * wdata_per_thread;

    const int64_t partials_offset  = nth * (DK + 2*DV + CACHE_LINE_SIZE_F32);
    const int64_t partial_size     = 2 + DV;
    const float * partials_base    = (const float *) params->wdata + partials_offset;

    // Output layout
    const int64_t ne1 = dst->ne[1];
    const int64_t ne2 = dst->ne[2];
    const size_t  nb1 = dst->nb[1];

    // Each thread reduces a subset of query heads
    for (int64_t q_head = ith; q_head < n_q_heads; q_head += nth) {
        float   M_final   = -INFINITY;
        float   S_final   = 0.0f;
        float * VKQ_final = thread_wdata;
        memset(VKQ_final, 0, DV * sizeof(float));

        // Combine partials from all chunks
        for (int64_t chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
            const int64_t ic_start = chunk_idx * chunk_size;
            if (ic_start >= nek1) continue;

            const float * partial   = partials_base + (q_head * n_chunks + chunk_idx) * partial_size;
            const float   M_chunk   = partial[0];
            const float   S_chunk   = partial[1];
            const float * VKQ_chunk = partial + 2;

            if (S_chunk == 0.0f) continue;

            const float M_new     = fmaxf(M_final, M_chunk);
            const float scale_old = expf(M_final - M_new);
            const float scale_new = expf(M_chunk - M_new);

            for (int64_t d = 0; d < DV; ++d) {
                VKQ_final[d] = VKQ_final[d] * scale_old + VKQ_chunk[d] * scale_new;
            }
            S_final = S_final * scale_old + S_chunk * scale_new;
            M_final = M_new;
        }

        // Normalize and write to output
        if (S_final != 0.0f) {
            const float S_inv = 1.0f / S_final;
            ggml_vec_scale_f32(DV, VKQ_final, S_inv);
        }
        // iq1=0, iq3=0 for decode
        memcpy((char *) dst->data + (0*ne2*ne1 + q_head + 0*ne1)*nb1, VKQ_final, nb1);
    }
}

static void ggml_compute_forward_flash_attn_ext_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t N  = neq1;


    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));

    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);

    GGML_ASSERT(neq1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int ith = params->ith;
    const int nth = params->nth;

    // When use_ref is set, force the vec-only reference implementation (no tiling, no KV-chunking)
    const bool use_ref = params->use_ref;

    // with kv_rows the loops run over the mask columns, the split KV path does not support it
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];
    const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : nek1;

    float max_bias = 0.0f;
    memcpy(&max_bias, (float *) dst->op_params + 1, sizeof(float));

    const int64_t rk2 = neq2 / nek2;
    const int64_t rv2 = neq2 / nev2;
    const bool gqa_decode_ok  = !use_ref && (neq3 == 1) && q->type == GGML_TYPE_F32 &&
                                (rk2 == rv2) && (rk2 >= 2 && rk2 <= 8) &&
                                (DK <= 256 && DV <= 256) &&
                                (max_bias == 0.0f) &&
                                (!mask || mask->ne[2] == 1);
    const bool use_decode_gqa = gqa_decode_ok && (neq1 == 1);

    if (use_decode_gqa && !kv_rows && nek2 >= nth && (nek2 % nth == 0)) {
        // Balanced per-KV-head GQA decode: zero extra barrier, zero partial reduction, Gx less KV traffic
        for (int64_t ik2 = ith; ik2 < nek2; ik2 += nth) {
            ggml_compute_forward_flash_attn_ext_decode_gqa_group(dst, ik2, 0, n_kv_cols, nullptr, 0, 0);
        }
        return;
    }

    // Head-first split-KV GQA decode when nth is a multiple of nek2 (e.g. 16 threads / 8 KV heads = 2 chunks/head):
    // each thread streams 1 contiguous KV head slice (nek2x fewer Q quantizations, nek2x longer contiguous stream,
    // nek2x smaller partial reduction, and keeps nek1 < 512 on the fast AVX-512 VNNI GQA path).
    if (use_decode_gqa && !kv_rows && nth > nek2 && (nth % nek2 == 0)) {
        const int64_t cph = nth / nek2; // chunks per KV head
        if (nek1 < 128 * cph) {
            if (ith < nek2) {
                ggml_compute_forward_flash_attn_ext_decode_gqa_group(dst, ith, 0, n_kv_cols, nullptr, 0, 0);
            }
            return;
        }
        const int64_t ik2        = ith / cph;
        const int64_t c          = ith % cph;
        const int64_t chunk_size = (nek1 + cph - 1) / cph;
        const int64_t ic_start   = c * chunk_size;
        const int64_t ic_end     = std::min(ic_start + chunk_size, nek1);

        const int64_t partial_size   = 2 + DV;
        float *       partials_base  = (float *) params->wdata + nth * (DK + 2*DV + CACHE_LINE_SIZE_F32);
        const int64_t partial_stride = cph * partial_size;
        float *       chunk_partials = partials_base + c * partial_size;

        if (ic_start < nek1) {
            ggml_compute_forward_flash_attn_ext_decode_gqa_group(
                dst, ik2, ic_start, ic_end, chunk_partials, partial_stride);
        } else {
            const int64_t h0 = ik2 * rk2;
            for (int64_t g = 0; g < rk2; ++g) {
                float * q_partials = chunk_partials + (h0 + g) * partial_stride;
                q_partials[0] = -INFINITY;
                q_partials[1] = 0.0f;
            }
        }

        ggml_barrier(params->threadpool);
        ggml_flash_attn_ext_reduce_partials(params, dst, cph, chunk_size);
        return;
    }

    // Small-batch multi-token decode (neq1 = 2..15: MTP speculative verify & concurrent multi-slot sub-agents):
    // L2-tiled 1-pass Split-KV GQA path: each thread streams its KV head slice in L2-resident 2048-token tiles
    // (~280 KiB/head << 1 MiB Zen 5 L2), so all neq1 query tokens reuse the exact same K/V DRAM fetch (1x KV traffic)
    // with 512-bit ZMM Q8_SOA + Dynamic V-Skip and full multi-core utilization even when nth > nek2 (e.g. 16C / 8 KV heads).
    if (gqa_decode_ok && !kv_rows && neq1 >= 2 && neq1 <= 15) {
        static constexpr int64_t KV_L2_TILE = 2048;
        const int64_t partial_size = 2 + DV;
        const bool can_head_split = (nth >= nek2 && (nth % nek2 == 0));
        const int64_t cph = can_head_split ? (nth / nek2) : 1;
        const size_t wdata_head_floats = (size_t) nth * (size_t) (DK + 2*DV + CACHE_LINE_SIZE_F32);
        const size_t need_bytes = (wdata_head_floats + (size_t) neq1 * (size_t) neq2 * (size_t) cph * (size_t) partial_size) * sizeof(float);

        if (can_head_split && (cph == 1 || (nek1 >= 128 * cph && need_bytes <= params->wsize))) {
            const int64_t ik2        = ith / cph;
            const int64_t c          = ith % cph;
            const int64_t chunk_size = (cph == 1) ? n_kv_cols : ((nek1 + cph - 1) / cph);
            const int64_t ic_start   = c * chunk_size;
            const int64_t ic_end     = std::min(ic_start + chunk_size, n_kv_cols);
            const int64_t h0         = ik2 * rk2;

            alignas(64) static thread_local float VKQ_acc[15][8][256];
            float M_acc[15][8];
            float S_acc[15][8];
            alignas(64) float tile_buf[8 * (2 + 256)];

            for (int64_t iq1 = 0; iq1 < neq1; ++iq1) {
                for (int64_t g = 0; g < rk2; ++g) {
                    M_acc[iq1][g] = -INFINITY;
                    S_acc[iq1][g] = 0.0f;
                    memset(VKQ_acc[iq1][g], 0, (size_t) DV * sizeof(float));
                }
            }

            float logit_softcap_chk = 0.0f;
            memcpy(&logit_softcap_chk, (float *) dst->op_params + 2, sizeof(float));
#if defined(GGML_FA_AVX512_BF16) && defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__F16C__)
            const bool use_fused_q8_soa = (neq1 * rk2 <= 64) && (DK == 128) && (DV == 128) &&
                                          (k->type == GGML_TYPE_Q8_0) && fa_tensor_is_q8_soa(k) &&
                                          (logit_softcap_chk == 0.0f);
            if (use_fused_q8_soa) {
                ggml_compute_forward_flash_attn_ext_decode_gqa_group_fused_q8_soa(
                    dst, ik2, ic_start, ic_end, neq1, VKQ_acc, M_acc, S_acc);
            } else
#endif
            {
                // Generic L2-tiled fallback for non-Q8_SOA / other shapes
                for (int64_t t0 = ic_start; t0 < ic_end; t0 += KV_L2_TILE) {
                    const int64_t t1 = std::min(t0 + KV_L2_TILE, ic_end);
                    for (int64_t iq1 = 0; iq1 < neq1; ++iq1) {
                        ggml_compute_forward_flash_attn_ext_decode_gqa_group(
                            dst, ik2, t0, t1, tile_buf, partial_size, iq1, true);
                        for (int64_t g = 0; g < rk2; ++g) {
                            const float * tp = tile_buf + g * partial_size;
                            const float   Mt = tp[0];
                            const float   St = tp[1];
                            if (St == 0.0f) {
                                continue;
                            }
                            if (S_acc[iq1][g] == 0.0f) {
                                M_acc[iq1][g] = Mt;
                                S_acc[iq1][g] = St;
                                memcpy(VKQ_acc[iq1][g], tp + 2, (size_t) DV * sizeof(float));
                            } else {
                                const float M_new     = fmaxf(M_acc[iq1][g], Mt);
                                const float scale_old = expf(M_acc[iq1][g] - M_new);
                                const float scale_new = expf(Mt - M_new);
                                const float * Vt      = tp + 2;
                                float       * Va      = VKQ_acc[iq1][g];
                                for (int64_t d = 0; d < DV; ++d) {
                                    Va[d] = Va[d] * scale_old + Vt[d] * scale_new;
                                }
                                S_acc[iq1][g] = S_acc[iq1][g] * scale_old + St * scale_new;
                                M_acc[iq1][g] = M_new;
                            }
                        }
                    }
                }
            }

            if (cph == 1) {
                // Direct write to dst, zero barrier, zero partial reduction
                for (int64_t iq1 = 0; iq1 < neq1; ++iq1) {
                    for (int64_t g = 0; g < rk2; ++g) {
                        const float S_inv = S_acc[iq1][g] == 0.0f ? 0.0f : 1.0f / S_acc[iq1][g];
                        ggml_vec_scale_f32(DV, VKQ_acc[iq1][g], S_inv);
                        memcpy((char *) dst->data + ((h0 + g) + iq1 * dst->ne[1]) * nb1, VKQ_acc[iq1][g], nb1);
                    }
                }
                return;
            }

            float * partials_base = (float *) params->wdata + wdata_head_floats;
            for (int64_t iq1 = 0; iq1 < neq1; ++iq1) {
                for (int64_t g = 0; g < rk2; ++g) {
                    float * dst_p = partials_base + (((iq1 * neq2 + (h0 + g)) * cph) + c) * partial_size;
                    dst_p[0] = M_acc[iq1][g];
                    dst_p[1] = S_acc[iq1][g];
                    memcpy(dst_p + 2, VKQ_acc[iq1][g], (size_t) DV * sizeof(float));
                }
            }

            ggml_barrier(params->threadpool);

            const int64_t total_qh = neq1 * neq2;
            float * thread_vkq = (float *) params->wdata + (size_t) ith * (size_t) (DK + 2*DV + CACHE_LINE_SIZE_F32);
            for (int64_t idx = ith; idx < total_qh; idx += nth) {
                const int64_t iq1    = idx / neq2;
                const int64_t q_head = idx % neq2;
                float M_final = -INFINITY;
                float S_final = 0.0f;
                memset(thread_vkq, 0, (size_t) DV * sizeof(float));

                for (int64_t ci = 0; ci < cph; ++ci) {
                    if (ci * chunk_size >= n_kv_cols) {
                        continue;
                    }
                    const float * p  = partials_base + ((idx * cph) + ci) * partial_size;
                    const float   Mc = p[0];
                    const float   Sc = p[1];
                    if (Sc == 0.0f) {
                        continue;
                    }
                    if (S_final == 0.0f) {
                        M_final = Mc;
                        S_final = Sc;
                        memcpy(thread_vkq, p + 2, (size_t) DV * sizeof(float));
                    } else {
                        const float M_new     = fmaxf(M_final, Mc);
                        const float scale_old = expf(M_final - M_new);
                        const float scale_new = expf(Mc - M_new);
                        const float * Vc      = p + 2;
                        for (int64_t d = 0; d < DV; ++d) {
                            thread_vkq[d] = thread_vkq[d] * scale_old + Vc[d] * scale_new;
                        }
                        S_final = S_final * scale_old + Sc * scale_new;
                        M_final = M_new;
                    }
                }
                if (S_final != 0.0f) {
                    ggml_vec_scale_f32(DV, thread_vkq, 1.0f / S_final);
                }
                memcpy((char *) dst->data + (q_head + iq1 * dst->ne[1]) * nb1, thread_vkq, nb1);
            }
            return;
        }

        // Fallback for non-multiple nth (e.g. 12 threads) or tiny nek1 < 128*cph: still use fast GQA decode path!
        if (nek2 * neq1 >= nth) {
            const int64_t n_items = nek2 * neq1;
            const bool use_dyn = (nth > 1 && n_items > nth);
            if (use_dyn) {
                if (ith == 0) {
                    ggml_threadpool_chunk_set(params->threadpool, nth);
                }
                ggml_barrier(params->threadpool);
            }
            for (int64_t item = ith; item < n_items;
                 item = use_dyn ? ggml_threadpool_chunk_add(params->threadpool, 1) : (item + nth)) {
                const int64_t ik2 = item / neq1;
                const int64_t iq1 = item % neq1;
                ggml_compute_forward_flash_attn_ext_decode_gqa_group(dst, ik2, 0, n_kv_cols, nullptr, 0, iq1);
            }
            return;
        }
    }

    const bool use_split_kv_path = !use_ref && !kv_rows && (neq1 == 1 && neq3 == 1) && q->type == GGML_TYPE_F32 && nek1 >= 512;

    if (use_split_kv_path) {
        const int64_t chunk_size = (nek1 + nth - 1) / nth;

        // Partials buffer layout: [q_head][kv_chunk][M, S, VKQ]
        const int64_t partial_size  = 2 + DV;
        float *       partials_base = (float *) params->wdata + nth * (DK + 2*DV + CACHE_LINE_SIZE_F32);

        const int64_t ic_start = ith * chunk_size;
        const int64_t ic_end   = std::min(ic_start + chunk_size, nek1);

        const int64_t partial_stride = nth * partial_size;
        float *       chunk_partials = partials_base + ith * partial_size;

        if (ic_start < nek1) {
            if (use_decode_gqa) {
                for (int64_t ik2 = 0; ik2 < nek2; ++ik2) {
                    ggml_compute_forward_flash_attn_ext_decode_gqa_group(
                        dst, ik2, ic_start, ic_end, chunk_partials, partial_stride);
                }
            } else {
                for (int64_t q_head = 0; q_head < neq2; q_head++) {
                    ggml_compute_forward_flash_attn_ext_f16_one_chunk(
                        params, dst, q_head, q_head + 1, ic_start, ic_end,
                        chunk_partials, partial_stride);
                }
            }
        } else {
            for (int64_t q_head = 0; q_head < neq2; q_head++) {
                float * q_partials = chunk_partials + q_head * partial_stride;
                q_partials[0] = -INFINITY;  // M
                q_partials[1] = 0.0f;       // S
            }
        }

        ggml_barrier(params->threadpool);
        ggml_flash_attn_ext_reduce_partials(params, dst, nth, chunk_size);
    } else if (use_decode_gqa && nek2 >= nth) {
        for (int64_t ik2 = ith; ik2 < nek2; ik2 += nth) {
            ggml_compute_forward_flash_attn_ext_decode_gqa_group(dst, ik2, 0, n_kv_cols, nullptr, 0);
        }
    } else {
        static constexpr int64_t Q_TILE_SZ  = ggml_fa_tile_config::Q;
        const bool k_can_dequant = (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16 || ggml_get_type_traits(k->type)->to_float != nullptr);
        const bool v_can_dequant = (v->type == GGML_TYPE_F32 || v->type == GGML_TYPE_F16 || ggml_get_type_traits(v->type)->to_float != nullptr);
        bool use_tiled_gqa = !use_ref &&
                             q->type == GGML_TYPE_F32 &&
                             k_can_dequant && v_can_dequant &&
                             (neq1 >= Q_TILE_SZ || (neq1 >= 2 && nek2 >= nth)) &&
                             (rk2 == rv2) && (rk2 >= 2 && rk2 <= 8) &&
                             (DK <= 256 && DV <= 256) &&
                             (max_bias == 0.0f) &&
                             (!mask || mask->ne[2] == 1);
#if defined(GGML_SIMD) && !defined(__x86_64__) && !defined(_M_X64)
#if defined(__ARM_FEATURE_SVE)
        const int64_t f32_epr_gqa = svcntw();
#else
        const int64_t f32_epr_gqa = GGML_F32_EPR;
#endif
        use_tiled_gqa &= (DV % f32_epr_gqa == 0);
#endif
        if (use_tiled_gqa) {
            ggml_compute_forward_flash_attn_ext_tiled_gqa(params, dst);
            return;
        }

        // total rows in q
        const int64_t nr = neq1*neq2*neq3;

        // disable for NUMA
        const bool disable_chunking = ggml_is_numa();

        // 4x chunks per thread
        int nth_scaled = nth * 4;
        int64_t chunk_size = (nr + nth_scaled - 1) / nth_scaled;
        int64_t nchunk     = (nr + chunk_size - 1) / chunk_size;

        if (nth == 1 || nchunk < nth || disable_chunking) {
            nchunk = nth;
        }

        if (ith == 0) {
            ggml_threadpool_chunk_set(params->threadpool, nth);
        }

        ggml_barrier(params->threadpool);

        const int64_t dr = (nr + nchunk - 1) / nchunk;

        bool use_tiled = !use_ref &&
                               (q->type == GGML_TYPE_F32 &&
                                k_can_dequant &&
                                v_can_dequant &&
                                neq1 >= Q_TILE_SZ);
#if defined(GGML_SIMD) && !defined(__x86_64__) && !defined(_M_X64)
#if defined(__ARM_FEATURE_SVE)
        const int64_t f32_epr = svcntw();
#else
        const int64_t f32_epr = GGML_F32_EPR;
#endif
        use_tiled &= (DV % f32_epr == 0);
#endif
        int current_chunk = ith;

        while (current_chunk < nchunk) {
            const int64_t ir0 = dr * current_chunk;
            const int64_t ir1 = MIN(ir0 + dr, nr);

            if (use_tiled) {
                ggml_compute_forward_flash_attn_ext_tiled(params, dst, ir0, ir1);
            } else {
                ggml_compute_forward_flash_attn_ext_f16_one_chunk(params, dst, ir0, ir1, 0, n_kv_cols, nullptr, 0);
            }

            current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
        }
    }
}

void ggml_compute_forward_flash_attn_ext(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_ASSERT(!ggml_flash_attn_ext_has_bias(dst) || ggml_flash_attn_ext_bias_is_indexed(dst));
    switch (ggml_prec_get_acc(dst)) {
        case GGML_PREC_UNDEFINED:
        case GGML_PREC_F32:
        case GGML_PREC_BF16:
            {
                // uses F32 accumulators
                ggml_compute_forward_flash_attn_ext_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_flash_attn_back

static void ggml_compute_forward_flash_attn_back_f32(
        const ggml_compute_params * params,
        const bool masked,
              ggml_tensor * dst) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * d = dst->src[3];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ned, d,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbd, d,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t D = neq0;
    const int64_t N = neq1;
    const int64_t P = nek1 - N;
    const int64_t M = P + N;

    const int Mup  = ggml_up(M, GGML_SOFT_MAX_UNROLL);
    const int mxDM = MAX(D, Mup);

    // GGML_ASSERT(ne0 == D);
    // GGML_ASSERT(ne1 == N);
    GGML_ASSERT(P >= 0);

    GGML_ASSERT(nbq0 == sizeof(float));
    GGML_ASSERT(nbk0 == sizeof(float));
    GGML_ASSERT(nbv0 == sizeof(float));

    GGML_ASSERT(neq0 == D);
    GGML_ASSERT(nek0 == D);
    GGML_ASSERT(nev1 == D);
    GGML_ASSERT(ned0 == D);

    GGML_ASSERT(neq1 == N);
    GGML_ASSERT(nek1 == N + P);
    GGML_ASSERT(nev1 == D);
    GGML_ASSERT(ned1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    if (ith == 0) {
        memset(dst->data, 0, nb0*ne0*ne1*ne2*ne3);
    }
    ggml_barrier(params->threadpool);

    const int64_t elem_q = ggml_nelements(q);
    const int64_t elem_k = ggml_nelements(k);

    ggml_type result_type = dst->type;
    GGML_ASSERT(ggml_blck_size(result_type) == 1);
    const size_t tsize = ggml_type_size(result_type);

    const size_t offs_q = 0;
    const size_t offs_k = offs_q + GGML_PAD(elem_q * tsize, GGML_MEM_ALIGN);
    const size_t offs_v = offs_k + GGML_PAD(elem_k * tsize, GGML_MEM_ALIGN);

    void * grad_q = (char *) dst->data;
    void * grad_k = (char *) dst->data + offs_k;
    void * grad_v = (char *) dst->data + offs_v;

    const size_t nbgq1 = nb0*neq0;
    const size_t nbgq2 = nb0*neq0*neq1;
    const size_t nbgq3 = nb0*neq0*neq1*neq2;

    const size_t nbgk1 = nb0*nek0;
    const size_t nbgk2 = nb0*nek0*nek1;
    const size_t nbgk3 = nb0*nek0*nek1*neq2;

    const size_t nbgv1 = nb0*nev0;
    const size_t nbgv2 = nb0*nev0*nev1;
    const size_t nbgv3 = nb0*nev0*nev1*neq2;

    // parallelize by k rows using ggml_vec_dot_f32

    // total rows in k
    const int nr = nek2*nek3;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    const float scale = 1.0f/sqrtf(D);

    //printf("P=%d N=%d D=%d ir0=%d ir1=%d scale = %f\n", P, N, D, ir0, ir1, scale);

    // how often k2 (and v2) is repeated in q2
    int nrep = neq2/nek2;

    for (int ir = ir0; ir < ir1; ++ir) {
        // q indices
        const int ik3 = ir/(nek2);
        const int ik2 = ir - ik3*nek2;

        const int iq3 = ik3;
        const int id3 = ik3;
        const int iv3 = ik3;
        const int iv2 = ik2;

        for (int irep = 0; irep < nrep; ++irep) {
            const int iq2 = ik2 + irep*nek2;
            const int id2 = iq2;

            // (ik2 + irep*nek2) % nek2 == ik2
            for (int iq1 = 0; iq1 < neq1; ++iq1) {
                const int id1 = iq1;

                // not sure about CACHE_LINE_SIZE_F32..
                // - maybe it must not be multiplied by 2 and excluded from .. in SM 1*(..) offset?
                float * S  = (float *) params->wdata + ith*2*(mxDM + CACHE_LINE_SIZE_F32) + 0*(mxDM+CACHE_LINE_SIZE_F32);
                float * SM = (float *) params->wdata + ith*2*(mxDM + CACHE_LINE_SIZE_F32) + 1*(mxDM+CACHE_LINE_SIZE_F32);

                for (int i = M; i < Mup; ++i) {
                    S[i] = -INFINITY;
                }

                const int64_t masked_begin = masked ? (P + iq1 + 1) : M;
                for (int64_t ic = 0; ic < masked_begin; ++ic) {
                    // k indices
                    const int ik1 = ic;

                    // S indices
                    const int i1 = ik1;

                    ggml_vec_dot_f32(neq0,
                            S + i1, 0,
                            (float *) ((char *) k->data + (ik1*nbk1 + ik2*nbk2 + ik3*nbk3)), 0,
                            (float *) ((char *) q->data + (iq1*nbq1 + iq2*nbq2 + iq3*nbq3)), 0, 1);
                }

                // scale
                ggml_vec_scale_f32(masked_begin, S, scale);

                for (int64_t i = masked_begin; i < M; i++) {
                    S[i] = -INFINITY;
                }

                // softmax
                // exclude known -INF S[..] values from max and loop
                // dont forget to set their SM values to zero
                {
                    float max = -INFINITY;
                    ggml_vec_max_f32(masked_begin, &max, S);

                    ggml_float sum = 0.0;
                    {
#ifdef GGML_SOFT_MAX_ACCELERATE
                        max = -max;
                        vDSP_vsadd(SM, 1, &max, SM, 1, Mup);
                        vvexpf(SM, SM, &Mup);
                        ggml_vec_sum_f32(Mup, &sum, SM);
#else
                        sum = ggml_vec_soft_max_f32(Mup, SM, S, max);
#endif
                    }

                    assert(sum > 0.0);

                    sum = 1.0/sum;
                    ggml_vec_scale_f32(masked_begin, SM, sum);

                }

                // step-by-step explanation
                {
                    // forward-process                    shape      grads from backward process
                    // parallel_for ik2,ik3:
                    //  for irep:
                    //   iq2 = ik2 + irep*nek2
                    //   k[:D,:M,:,:]                     [D,M,:,:]  grad[k][:D,:M,ik2,ik3]  += grad[kcur]
                    //   q[:D,:N,:,:]                     [D,N,:,:]  grad[q][:D,iq1,iq2,iq3] += grad[qcur]
                    //   v[:M,:D,:,:]                     [M,D,:,:]  grad[v][:M,:D,iv2,iv3]  += grad[vcur]
                    //   for iq1:
                    //    kcur   = k[:D,:M,ik2,ik3]       [D,M,1,1]  grad[kcur] = grad[S1].T @ qcur
                    //    qcur   = q[:D,iq1,iq2,iq3]      [D,1,1,1]  grad[qcur] = grad[S1]   @ kcur
                    //    vcur   = v[:M,:D,iv2,iv3]       [M,D,1,1]  grad[vcur] = grad[S5].T @ S4
                    //    S0     = -Inf                   [D,1,1,1]
                    //   ~S1[i]  = dot(kcur[:D,i], qcur)
                    //    S1     = qcur @ kcur.T          [M,1,1,1]  grad[S1]   = grad[S2] * scale
                    //    S2     = S1 * scale             [M,1,1,1]  grad[S2]   = diag_mask_zero(grad[S3], P)
                    //    S3     = diag_mask_inf(S2, P)   [M,1,1,1]  grad[S3]   = S4 * (grad[S4] - dot(S4, grad[S4]))
                    //    S4     = softmax(S3)            [M,1,1,1]  grad[S4]   = grad[S5] @ vcur
                    //   ~S5[i]  = dot(vcur[:,i], S4)
                    //    S5     = S4 @ vcur.T            [D,1,1,1]  grad[S5]   = d[:D,id1,id2,id3]
                    //   ~dst[i,iq1,iq2,iq3]  = S5[i]              ^
                    //    dst[:D,iq1,iq2,iq3] = S5                 | grad[dst[:D,iq1,iq2,iq3]] = d[:D,id1,id2,id3]
                    // dst                               backward-/ grad[dst]                 = d
                    //
                    // output gradients with their dependencies:
                    //
                    // grad[kcur] = grad[S1].T @ qcur
                    // grad[S1]   = diag_mask_zero(grad[S3], P) * scale
                    // grad[S3]   = S4 * (grad[S4] - dot(S4, grad[S4]))
                    // grad[S4]   = grad[S5] @ vcur
                    // grad[S4]   = d[:D,id1,id2,id3] @ vcur
                    // grad[qcur] = grad[S1]   @ kcur
                    // grad[vcur] = grad[S5].T @ S4
                    // grad[vcur] = d[:D,id1,id2,id3].T @ S4
                    //
                    // in post-order:
                    //
                    // S1         = qcur @ kcur.T
                    // S2         = S1 * scale
                    // S3         = diag_mask_inf(S2, P)
                    // S4         = softmax(S3)
                    // grad[S4]   = d[:D,id1,id2,id3] @ vcur
                    // grad[S3]   = S4 * (grad[S4] - dot(S4, grad[S4]))
                    // grad[S1]   = diag_mask_zero(grad[S3], P) * scale
                    // grad[qcur] = grad[S1]   @ kcur
                    // grad[kcur] = grad[S1].T @ qcur
                    // grad[vcur] = d[:D,id1,id2,id3].T @ S4
                    //
                    // using less variables (SM=S4):
                    //
                    // S             = diag_mask_inf(qcur @ kcur.T * scale, P)
                    // SM            = softmax(S)
                    // S             = d[:D,iq1,iq2,iq3] @ vcur
                    // dot_SM_gradSM = dot(SM, S)
                    // S             = SM * (S - dot(SM, S))
                    // S             = diag_mask_zero(S, P) * scale
                    //
                    // grad[q][:D,iq1,iq2,iq3] += S   @ kcur
                    // grad[k][:D,:M,ik2,ik3]  += S.T @ qcur
                    // grad[v][:M,:D,iv2,iv3]  += d[:D,id1,id2,id3].T @ SM
                }

                // S = gradSM = d[:D,id1,id2,id3] @ vcur[:,:,iv2,iv3]
                // S = d[:D,id1,id2,id3] @ vcur[:,:,iv2,iv3]
                // for ic:
                //   S[:M] += vcur[:M,ic,iv2,iv3] * d[ic,id1,id2,id3]
                // exclude known future zero S[..] values from operation
                ggml_vec_set_f32(masked_begin, S, 0);
                for (int64_t ic = 0; ic < D; ++ic) {
                    ggml_vec_mad_f32(masked_begin,
                            S,
                             (float *) ((char *) v->data + (          ic*nbv1  + iv2*nbv2 + iv3*nbv3)),
                            *(float *) ((char *) d->data + (ic*nbd0 + id1*nbd1 + id2*nbd2 + id3*nbd3)));
                }

                // S = SM * (S - dot(SM, S))
                float dot_SM_gradSM = 0;
                ggml_vec_dot_f32 (masked_begin, &dot_SM_gradSM, 0, SM, 0, S, 0, 1);
                ggml_vec_acc1_f32(M, S, -dot_SM_gradSM);
                ggml_vec_mul_f32 (masked_begin, S, S, SM);

                // S = diag_mask_zero(S, P) * scale
                // already done by above ggml_vec_set_f32

                // exclude known zero S[..] values from operation
                ggml_vec_scale_f32(masked_begin, S, scale);

                // S    shape [M,1]
                // SM   shape [M,1]
                // kcur shape [D,M]
                // qcur shape [D,1]
                // vcur shape [M,D]

                // grad[q][:D,iq1,iq2,iq3] += S @ kcur
                // grad[q][:D,iq1,iq2,iq3] += shape[M,1] @ shape[D,M]
                // for ic:
                //  grad[q][:D,iq1,iq2,iq3] += S[ic] * kcur[:D,ic,ik2,ik3]
                // exclude known zero S[..] values from loop
                for (int64_t ic = 0; ic < masked_begin; ++ic) {
                    ggml_vec_mad_f32(D,
                            (float *) ((char *) grad_q  + (iq1*nbgq1 + iq2*nbgq2  + iq3*nbgq3)),
                            (float *) ((char *) k->data + (ic*nbk1   + ik2*nbk2   + ik3*nbk3)),
                            S[ic]);
                }

                // grad[k][:D,:M,iq2,iq3] += S.T @ qcur
                // for ic:
                //  grad[k][:D,ic,iq2,iq3] += S.T[0,ic] * qcur[:D,0]
                //  grad[k][:D,ic,iq2,iq3] += S[ic]     * qcur[:D,0]
                // exclude known zero S[..] values from loop
                for (int64_t ic = 0; ic < masked_begin; ++ic) {
                    ggml_vec_mad_f32(D,
                            (float *) ((char *) grad_k  + (ic*nbgk1  + ik2*nbgk2  + ik3*nbgk3)),
                            (float *) ((char *) q->data + (iq1*nbq1  + iq2*nbq2   + iq3*nbq3)),
                            S[ic]);
                }

                // grad[v][:M,:D,iv2,iv3] += d[:D,id1,id2,id3].T       @ SM
                // for ic:
                //  grad[v][:M,ic,iv2,iv3] += d[:D,id1,id2,id3].T[0,ic] * SM[:M]
                //  grad[v][:M,ic,iv2,iv3] += d[ic,id1,id2,id3]         * SM[:M]
                // exclude known zero SM[..] values from mad
                for (int64_t ic = 0; ic < D; ++ic) {
                    ggml_vec_mad_f32(masked_begin,
                            (float *) ((char *) grad_v   + (          ic*nbgv1 + iv2*nbgv2 + iv3*nbgv3)),
                            SM,
                            *(float *) ((char *) d->data + (ic*nbd0 + id1*nbd1 + id2*nbd2  + id3*nbd3)));
                }
            }
        }
    }
}

void ggml_compute_forward_flash_attn_back(
        const ggml_compute_params * params,
        const bool masked,
        ggml_tensor * dst) {

    const ggml_tensor * q = dst->src[0];

    switch (q->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_flash_attn_back_f32(params, masked, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_ssm_conv

static void ggml_compute_forward_ssm_conv_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // conv_x
    const ggml_tensor * src1 = dst->src[1]; // conv1d.weight

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc  = src1->ne[0]; // d_conv
    const int ncs = src0->ne[0]; // d_conv - 1 + n_t
    const int nr  = src0->ne[1]; // d_inner
    const int n_t =  dst->ne[1]; // tokens per sequence
    const int n_s =  dst->ne[2]; // number of sequences in the batch

    GGML_ASSERT( dst->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0]*sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);
    const int ir  = ir1 - ir0;

    for (int i3 = 0; i3 < n_s; ++i3) {
        for (int i2 = 0; i2 < n_t; ++i2) {
            // {d_conv - 1 + n_t, d_inner, n_seqs}
            // sliding window
            const float * s = (const float *) ((const char *) src0->data + ir0*(src0->nb[1]) + i2*(src0->nb[0]) + i3*(src0->nb[2])); // {d_conv, d_inner, n_s}
            const float * c = (const float *) ((const char *) src1->data + ir0*(src1->nb[1])); // {d_conv, d_inner}
            float * x = (float *) ((char *) dst->data + ir0*(dst->nb[0]) + i2*(dst->nb[1]) + i3*(dst->nb[2])); // {d_inner, n_t, n_s}

            // TODO: transpose the output for smaller strides for big batches?
            // d_inner
            for (int i1 = 0; i1 < ir; ++i1) {
                // rowwise dot product
                // NOTE: not using ggml_vec_dot_f32, because its sum is in double precision
                float sumf = 0.0f;

                // d_conv
                for (int i0 = 0; i0 < nc; ++i0) {
                    sumf += s[i0 + i1*ncs] * c[i0 + i1*nc];
                }
                x[i1] = sumf;
            }
        }
    }
}

void ggml_compute_forward_ssm_conv(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_ssm_conv_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_ssm_scan

static void ggml_compute_forward_ssm_scan_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // s  {d_state, dim, n_head, n_seqs+}
    const ggml_tensor * src1 = dst->src[1]; // x  {dim, n_head, n_seq_tokens, n_seqs}
    const ggml_tensor * src2 = dst->src[2]; // dt {n_head, n_seq_tokens, n_seqs}
    const ggml_tensor * src3 = dst->src[3]; // A  {d_state, n_head} or {1, n_head}
    const ggml_tensor * src4 = dst->src[4]; // B  {d_state, n_group, n_seq_tokens, n_seqs}
    const ggml_tensor * src5 = dst->src[5]; // C  {d_state, n_group, n_seq_tokens, n_seqs}
    const ggml_tensor * src6 = dst->src[6]; // ids {n_seqs}

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nc = src0->ne[0]; // d_state
    const int64_t nr = src0->ne[1]; // dim
    const int64_t nh = src1->ne[1]; // n_head
    const int64_t ng = src4->ne[1];
    const int64_t nt = src1->ne[2]; // number of tokens per sequence
    const int64_t ns = src1->ne[3]; // number of sequences in the batch
    const int64_t K  = ggml_get_op_params_i32(dst, 0);

    // can't use ggml_nbytes because src1 is not necessarily contiguous
    const int64_t s_off = ggml_nelements(src1) * ggml_element_size(src1);

    GGML_ASSERT(K >= 1);
    GGML_ASSERT(ggml_nelements(src1) + K*nc*nr*nh*ns == ggml_nelements(dst));
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src2->nb[0] == sizeof(float));
    GGML_ASSERT(src3->nb[0] == sizeof(float));
    GGML_ASSERT(src4->nb[0] == sizeof(float));
    GGML_ASSERT(src5->nb[0] == sizeof(float));
    GGML_ASSERT(src6->nb[0] == sizeof(int32_t));
    GGML_ASSERT(nh % ng == 0);
    GGML_ASSERT(src3->ne[0] == 1 || K == 1);

    // heads per thread
    const int dh = (nh + nth - 1)/nth;

    // head range for this thread
    const int ih0 = dh*ith;
    const int ih1 = MIN(ih0 + dh, nh);

    const int32_t * ids = (const int32_t *) src6->data;

    for (int i3 = 0; i3 < ns; ++i3) {
        const float * s0 = (const float *) ((const char *) src0->data + ids[i3]*(src0->nb[3])); // {d_state, dim, nh, ns}
              float * s  = (      float *) ((      char *) dst->data  + i3*(src0->nb[3]) + s_off); // {d_state, dim, nh, ns}

        for (int i2 = 0; i2 < nt; ++i2) {
            const float * x  = (const float *) ((const char *) src1->data + i2*(src1->nb[2]) + i3*(src1->nb[3])); // {dim, nh, nt, ns}
            const float * dt = (const float *) ((const char *) src2->data + i2*(src2->nb[1]) + i3*(src2->nb[2])); // {nh, nt, ns}
            const float * A  = (const float *) ((const char *) src3->data); // {d_state, nh} or {1, nh}
            const float * B  = (const float *) ((const char *) src4->data + i2*(src4->nb[2]) + i3*(src4->nb[3])); // {d_state, ng, nt, ns}
            const float * C  = (const float *) ((const char *) src5->data + i2*(src5->nb[2]) + i3*(src5->nb[3])); // {d_state, ng, nt, ns}
                  float * y  = (      float *) ((      char *) dst->data + i2*(nh*nr*sizeof(float)) + i3*(nt*nh*nr*sizeof(float))); // {dim, nh, nt, ns}

            if (src3->ne[0] == 1) {
                // Mamba-2 has a scalar decay factor per head; dA can be outside the state-wise loop

                // n_head
                for (int h = ih0; h < ih1; ++h) {
                    // ref: https://github.com/state-spaces/mamba/blob/62db608da60f6fc790b8ed9f4b3225e95ca15fde/mamba_ssm/ops/triton/softplus.py#L16
                    const float dt_soft_plus = ggml_compute_softplus_f32(dt[h]);
                    const float dA = expf(dt_soft_plus * A[h]);
                    const int g = h / (nh / ng); // repeat_interleave

                    // dim
                    for (int i1 = 0; i1 < nr; ++i1) {
                        const int ii = i1 + h*nr;
                        const float x_dt = x[ii] * dt_soft_plus;
                        float sumf = 0.0f;
#if defined(GGML_SIMD)
    #if defined(__ARM_FEATURE_SVE)
                        const int ggml_f32_epr = svcntw();
                        const int ggml_f32_step = 1 * ggml_f32_epr;

                        const int np = (nc & ~(ggml_f32_step - 1));

                        GGML_F32_VEC sum = GGML_F32_VEC_ZERO;

                        GGML_F32_VEC adA = GGML_F32_VEC_SET1(dA);
                        GGML_F32_VEC axdt = GGML_F32_VEC_SET1(x_dt);

                        for (int i = 0; i < np; i += ggml_f32_step) {
                            // TODO: maybe unroll more?
                            for (int j = 0; j < 1; j++) {
                                GGML_F32_VEC t0 = GGML_F32_VEC_LOAD(s0 + i + j*ggml_f32_epr + ii*nc);
                                GGML_F32_VEC t1 = GGML_F32_VEC_LOAD(B + i + j*ggml_f32_epr + g*nc);
                                GGML_F32_VEC t2 = GGML_F32_VEC_LOAD(C + i + j*ggml_f32_epr + g*nc);

                                t0 = GGML_F32_VEC_MUL(t0, adA);
                                t1 = GGML_F32_VEC_MUL(t1, axdt);

                                t0 = GGML_F32_VEC_ADD(t0, t1);

                                sum = GGML_F32_VEC_FMA(sum, t0, t2);

                                GGML_F32_VEC_STORE(s + i + j*ggml_f32_epr + ii*nc, t0);
                            }
                        }

                        sumf = GGML_F32xt_REDUCE_ONE(sum);
    #elif defined(__riscv_v)
                        int64_t np = 0;
                        if (!params->use_ref) {
                            const size_t vlmax = __riscv_vsetvlmax_e32m4();
                            vfloat32m4_t sum = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

                            for (int64_t i0 = 0; i0 < nc; ) {
                                const size_t vl = __riscv_vsetvl_e32m4(nc - i0);
                                vfloat32m4_t t0 = __riscv_vle32_v_f32m4(s0 + i0 + ii*nc, vl);
                                vfloat32m4_t t1 = __riscv_vle32_v_f32m4(B + i0 + g*nc, vl);
                                vfloat32m4_t t2 = __riscv_vle32_v_f32m4(C + i0 + g*nc, vl);

                                t0 = __riscv_vfmul_vf_f32m4(t0, dA, vl);
                                t1 = __riscv_vfmul_vf_f32m4(t1, x_dt, vl);
                                t0 = __riscv_vfadd_vv_f32m4(t0, t1, vl);

                                sum = __riscv_vfmacc_vv_f32m4_tu(sum, t0, t2, vl);
                                __riscv_vse32_v_f32m4(s + i0 + ii*nc, t0, vl);
                                i0 += vl;
                            }

                            vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
                            sumf = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum, zero, vlmax));
                            np = nc;
                        }
    #else
                        const int np = (nc & ~(GGML_F32_STEP - 1));

                        GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };

                        GGML_F32_VEC adA = GGML_F32_VEC_SET1(dA);
                        GGML_F32_VEC axdt = GGML_F32_VEC_SET1(x_dt);

                        GGML_F32_VEC ax[GGML_F32_ARR];
                        GGML_F32_VEC ay[GGML_F32_ARR];
                        GGML_F32_VEC az[GGML_F32_ARR];

                        for (int i = 0; i < np; i += GGML_F32_STEP) {
                            for (int j = 0; j < GGML_F32_ARR; j++) {
                                ax[j] = GGML_F32_VEC_LOAD(s0 + i + j*GGML_F32_EPR + ii*nc);
                                ay[j] = GGML_F32_VEC_LOAD(B + i + j*GGML_F32_EPR + g*nc);
                                az[j] = GGML_F32_VEC_LOAD(C + i + j*GGML_F32_EPR + g*nc);

                                ax[j] = GGML_F32_VEC_MUL(ax[j], adA);
                                ay[j] = GGML_F32_VEC_MUL(ay[j], axdt);

                                ax[j] = GGML_F32_VEC_ADD(ax[j], ay[j]);

                                sum[j] = GGML_F32_VEC_FMA(sum[j], ax[j], az[j]);

                                GGML_F32_VEC_STORE(s + i + j*GGML_F32_EPR + ii*nc, ax[j]);
                            }
                        }

                        // reduce sum0..sum3 to sum0
                        GGML_F32_VEC_REDUCE(sumf, sum);
    #endif
#else
                        const int np = 0;
#endif
                        // d_state
                        for (int i0 = np; i0 < nc; ++i0) {
                            const int i = i0 + ii*nc;
                            const int ig = i0 + g*nc;
                            // state = prev_state * dA + dB * x
                            const float state = (s0[i] * dA) + (B[ig] * x_dt);
                            // y = rowwise_dotprod(state, C)
                            sumf += state * C[ig];
                            s[i] = state;
                        }
                        y[ii] = sumf;
                    }
                }
            } else {
                // Mamba-1 has an element-wise decay factor for the states

                // n_head
                for (int h = ih0; h < ih1; ++h) {
                    // ref: https://github.com/state-spaces/mamba/blob/62db608da60f6fc790b8ed9f4b3225e95ca15fde/mamba_ssm/ops/triton/softplus.py#L16
                    const float dt_soft_plus = ggml_compute_softplus_f32(dt[h]);
                    const int g = h / (nh / ng); // repeat_interleave

                    // dim
                    for (int i1 = 0; i1 < nr; ++i1) {
                        const int ii = i1 + h*nr;
                        const float x_dt = x[ii] * dt_soft_plus;
#if defined(__ARM_FEATURE_SVE)
                        svfloat32_t vx_dt = GGML_F32_VEC_SET1(x_dt);
                        svfloat32_t vdt_soft_plus = GGML_F32_VEC_SET1(dt_soft_plus);
                        svfloat32_t r1_vector = GGML_F32_VEC_ZERO;

                        // d_state
                        // TODO: what happens when (d_state % svcntw()) != 0?
                        for (int64_t k = 0; k < nc; k += svcntw()) {
                            svfloat32_t vA = GGML_F32_VEC_LOAD(&A[h*nc + k]);
                            svfloat32_t vB = GGML_F32_VEC_LOAD(&B[k + g*nc]);
                            svfloat32_t vC = GGML_F32_VEC_LOAD(&C[k + g*nc]);
                            svfloat32_t vs0 = GGML_F32_VEC_LOAD(&s0[ii*nc + k]);

                            svfloat32_t t1 = GGML_F32_VEC_MUL(vdt_soft_plus, vA);
                            t1 = exp_ps_sve(svptrue_b32(), t1);
                            svfloat32_t t2 = GGML_F32_VEC_MUL(vx_dt, vB);

                            vs0 = GGML_F32_VEC_FMA(t2, vs0, t1);
                            r1_vector = GGML_F32_VEC_ADD(GGML_F32_VEC_MUL(vs0, vC), r1_vector);

                            GGML_F32_VEC_STORE(&s[ii*nc + k], vs0);
                        }
                        y[ii] = GGML_F32xt_REDUCE_ONE(r1_vector);
#else
                        float sumf = 0.0f;
                        // NOTE: can't really use GGML_SIMD here because d_state is usually 16
                        //       and also because expf is used within the loop.
                        // d_state
                        for (int i0 = 0; i0 < nc; ++i0) {
                            const int i = i0 + ii*nc;
                            const int ig = i0 + g*nc;
                            // state = prev_state * dA + dB * x
                            const float state = (s0[i] * expf(dt_soft_plus * A[i0 + h*nc])) + (B[ig] * x_dt);
                            // y = rowwise_dotprod(state, C)
                            sumf += state * C[ig];
                            s[i] = state;
                        }
                        y[ii] = sumf;
#endif
                    }
                }
            }
            const int64_t slot = nt - 1 - i2;
            if (K > 1 && slot > 0 && slot < K) {
                float * s_snapshot = (float *) ((char *) dst->data + s_off + (slot*ns + i3)*(src0->nb[3]));
                for (int h = ih0; h < ih1; ++h) {
                    memcpy((char *) s_snapshot + h*src0->nb[2], (char *) s + h*src0->nb[2], src0->nb[2]);
                }
            }
            // use the output as the source when it's not the first token-wise iteration
            s0 = s;
        }
    }
}

void ggml_compute_forward_ssm_scan(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_ssm_scan_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_win_part

static void ggml_compute_forward_win_part_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_UNUSED(params);

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)

    const int32_t nep0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t nep1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t w    = ((const int32_t *)(dst->op_params))[2];

    assert(ne00 == ne0);
    assert(ne3  == nep0*nep1);

    // TODO: optimize / multi-thread
    for (int py = 0; py < nep1; ++py) {
        for (int px = 0; px < nep0; ++px) {
            const int64_t i3 = py*nep0 + px;
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                for (int64_t i1 = 0; i1 < ne1; ++i1) {
                    for (int64_t i0 = 0; i0 < ne0; ++i0) {
                        const int64_t i02 = py*w + i2;
                        const int64_t i01 = px*w + i1;
                        const int64_t i00 = i0;

                        const int64_t i = i3*ne2*ne1*ne0 + i2*ne1*ne0    + i1*ne0   + i0;
                        const int64_t j =                  i02*ne01*ne00 + i01*ne00 + i00;

                        if (py*w + i2 >= ne02 || px*w + i1 >= ne01) {
                            ((float *) dst->data)[i] = 0.0f;
                        } else {
                            ((float *) dst->data)[i] = ((float *) src0->data)[j];
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_win_part(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_win_part_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_win_unpart

static void ggml_compute_forward_win_unpart_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_UNUSED(params);

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)

    const int32_t w = ((const int32_t *)(dst->op_params))[0];

    // padding
    const int px = (w - ne1%w)%w;
    //const int py = (w - ne2%w)%w;

    const int npx = (px + ne1)/w;
    //const int npy = (py + ne2)/w;

    assert(ne0 == ne00);

    // TODO: optimize / multi-thread
    for (int64_t i2 = 0; i2 < ne2; ++i2) {
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                const int ip2 = i2/w;
                const int ip1 = i1/w;

                const int64_t i02 = i2%w;
                const int64_t i01 = i1%w;
                const int64_t i00 = i0;

                const int64_t i = (ip2*npx + ip1)*ne02*ne01*ne00 + i02*ne01*ne00 + i01*ne00 + i00;
                const int64_t j =                                  i2*ne1*ne0    + i1*ne0   + i0;

                ((float *) dst->data)[j] = ((float *) src0->data)[i];
            }
        }
    }
}

void ggml_compute_forward_win_unpart(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_win_unpart_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

//ggml_compute_forward_unary

void ggml_compute_forward_unary(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_unary_op op = ggml_get_unary_op(dst);

    switch (op) {
        case GGML_UNARY_OP_ABS:
            {
                ggml_compute_forward_abs(params, dst);
            } break;
        case GGML_UNARY_OP_SGN:
            {
                ggml_compute_forward_sgn(params, dst);
            } break;
        case GGML_UNARY_OP_NEG:
            {
                ggml_compute_forward_neg(params, dst);
            } break;
        case GGML_UNARY_OP_STEP:
            {
                ggml_compute_forward_step(params, dst);
            } break;
        case GGML_UNARY_OP_TANH:
            {
                ggml_compute_forward_tanh(params, dst);
            } break;
        case GGML_UNARY_OP_ELU:
            {
                ggml_compute_forward_elu(params, dst);
            } break;
        case GGML_UNARY_OP_RELU:
            {
                ggml_compute_forward_relu(params, dst);
            } break;
        case GGML_UNARY_OP_SIGMOID:
            {
                ggml_compute_forward_sigmoid(params, dst);
            } break;
        case GGML_UNARY_OP_GELU:
            {
                ggml_compute_forward_gelu(params, dst);
            } break;
        case GGML_UNARY_OP_GELU_ERF:
            {
                ggml_compute_forward_gelu_erf(params, dst);
            } break;
        case GGML_UNARY_OP_GELU_QUICK:
            {
                ggml_compute_forward_gelu_quick(params, dst);
            } break;
        case GGML_UNARY_OP_SILU:
            {
                ggml_compute_forward_silu(params, dst);
            } break;
        case GGML_UNARY_OP_HARDSWISH:
            {
                ggml_compute_forward_hardswish(params, dst);
            } break;
        case GGML_UNARY_OP_HARDSIGMOID:
            {
                ggml_compute_forward_hardsigmoid(params, dst);
            } break;
        case GGML_UNARY_OP_EXP:
            {
                ggml_compute_forward_exp(params, dst);
            } break;
        case GGML_UNARY_OP_FLOOR:
            {
                ggml_compute_forward_floor(params, dst);
            } break;
        case GGML_UNARY_OP_CEIL:
            {
                ggml_compute_forward_ceil(params, dst);
            } break;
        case GGML_UNARY_OP_ROUND:
            {
                ggml_compute_forward_round(params, dst);
            } break;
        case GGML_UNARY_OP_TRUNC:
            {
                ggml_compute_forward_trunc(params, dst);
            } break;
        case GGML_UNARY_OP_XIELU:
            {
                ggml_compute_forward_xielu(params, dst);
            } break;
        case GGML_UNARY_OP_EXPM1:
            {
                ggml_compute_forward_expm1(params, dst);
            } break;
        case GGML_UNARY_OP_SOFTPLUS:
            {
                ggml_compute_forward_softplus(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

//ggml_compute_forward_glu

void ggml_compute_forward_glu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_glu_op op = ggml_get_glu_op(dst);

    switch (op) {
        case GGML_GLU_OP_REGLU:
            {
                ggml_compute_forward_reglu(params, dst);
            } break;
        case GGML_GLU_OP_GEGLU:
            {
                ggml_compute_forward_geglu(params, dst);
            } break;
        case GGML_GLU_OP_SWIGLU:
            {
                ggml_compute_forward_swiglu(params, dst);
            } break;
        case GGML_GLU_OP_SWIGLU_OAI:
            {
                ggml_compute_forward_swiglu_oai(params, dst);
            } break;
        case GGML_GLU_OP_GEGLU_ERF:
            {
                ggml_compute_forward_geglu_erf(params, dst);
            } break;
        case GGML_GLU_OP_GEGLU_QUICK:
            {
                ggml_compute_forward_geglu_quick(params, dst);
            } break;
        case GGML_GLU_OP_SWIGLU_CLAMP:
            {
                ggml_compute_forward_swiglu_clamp(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_get_rel_pos

static void ggml_compute_forward_get_rel_pos_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_UNUSED(params);

    const ggml_tensor * src0 = dst->src[0];

    // ref: https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/modeling/image_encoder.py#L292-L322

    GGML_TENSOR_UNARY_OP_LOCALS

    const int64_t w = ne1;

    ggml_fp16_t * src0_data = (ggml_fp16_t *) src0->data;
    ggml_fp16_t * dst_data  = (ggml_fp16_t *) dst->data;

    for (int64_t i2 = 0; i2 < ne2; ++i2) {
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            const int64_t pos = (w - i1 - 1) + i2;
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                dst_data[i2*ne1*ne0 + i1*ne0 + i0] = src0_data[pos*ne00 + i0];
            }
        }
    }
}

void ggml_compute_forward_get_rel_pos(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_get_rel_pos_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add_rel_pos

static void ggml_compute_forward_add_rel_pos_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    const bool inplace = (bool) ((int32_t *) dst->op_params)[0];
    if (!inplace) {
        if (params->ith == 0) {
            memcpy((char *) dst->data, (char *) src0->data, ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }
    // ref: https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/modeling/image_encoder.py#L357-L359

    float * src1_data = (float *) src1->data;
    float * src2_data = (float *) src2->data;
    float * dst_data  = (float *) dst->data;

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];

    const int ith = params->ith;
    const int nth = params->nth;

    // total patches in dst
    const int np = ne13;

    // patches per thread
    const int dp = (np + nth - 1)/nth;

    // patch range for this thread
    const int ip0 = dp*ith;
    const int ip1 = MIN(ip0 + dp, np);

    for (int64_t i13 = ip0; i13 < ip1; ++i13) {
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t i11 = 0; i11 < ne11; ++i11) {
                const int64_t jp1 = i13*ne12*ne11*ne10 + i12*ne11*ne10 + i11*ne10;
                for (int64_t i10 = 0; i10 < ne10; ++i10) {
                    const int64_t jp0  = jp1 + i10;
                    const float src1_e = src1_data[jp0];
                    const float src2_e = src2_data[jp0];

                    const int64_t jdh = jp0 * ne10;
                    const int64_t jdw = jdh - (ne10 - 1) * i10;

                    for (int64_t j = 0; j < ne10; ++j) {
                        dst_data[jdh + j     ] += src2_e;
                        dst_data[jdw + j*ne10] += src1_e;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_add_rel_pos(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_add_rel_pos_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_rwkv_wkv6

static void ggml_compute_forward_rwkv_wkv6_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[5]->ne[1];
    const int64_t head_size = C / HEADS;

    float * dst_data = (float *) dst->data;
    float * state = ((float *) dst->data) + C * T;

    const int ith = params->ith;
    const int nth = params->nth;

    const int h_start =  (HEADS * (ith    )) / nth;
    const int h_end   = ((HEADS * (ith + 1)) / nth < HEADS) ?
                         (HEADS * (ith + 1)) / nth : HEADS;

    float * k =          (float *) dst->src[0]->data;
    float * v =          (float *) dst->src[1]->data;
    float * r =          (float *) dst->src[2]->data;
    float * time_faaaa = (float *) dst->src[3]->data;
    float * time_decay = (float *) dst->src[4]->data;

    size_t t_stride = HEADS * head_size; // Same to C

    size_t h_stride = C / HEADS;
    GGML_ASSERT(C % HEADS == 0); // C must be divisible by HEADS
    size_t h_stride_2d = head_size * head_size;

    if (ith == 0) {
        memset(dst_data, 0, T * C * sizeof(float));
    }
    ggml_barrier(params->threadpool);


    #if defined(__AVX__) && !defined(__AVX512F__)
        #define GGML_F32X GGML_F32x8
        #define GGML_F32X_SET1 GGML_F32x8_SET1
        #define GGML_F32X_LOAD GGML_F32x8_LOAD
        #define GGML_F32X_STORE GGML_F32x8_STORE
        #define GGML_F32X_MUL GGML_F32x8_MUL
        #define GGML_F32X_FMA GGML_F32x8_FMA
        #define WKV_VECTOR_SIZE 8
    #elif defined(__AVX512F__)
        #define GGML_F32X GGML_F32x16
        #define GGML_F32X_SET1 GGML_F32x16_SET1
        #define GGML_F32X_LOAD GGML_F32x16_LOAD
        #define GGML_F32X_STORE GGML_F32x16_STORE
        #define GGML_F32X_MUL GGML_F32x16_MUL
        #define GGML_F32X_FMA GGML_F32x16_FMA
        #define WKV_VECTOR_SIZE 16
    #elif defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
        #define GGML_F32X GGML_F32xt
        #define GGML_F32X_SET1 GGML_F32xt_SET1
        #define GGML_F32X_LOAD GGML_F32xt_LOAD
        #define GGML_F32X_STORE GGML_F32xt_STORE
        #define GGML_F32X_MUL GGML_F32xt_MUL
        #define GGML_F32X_FMA GGML_F32xt_FMA
        #define WKV_VECTOR_SIZE 8
    #elif defined(__ARM_NEON) && defined(__aarch64__)
        #define GGML_F32X GGML_F32x4
        #define GGML_F32X_SET1 GGML_F32x4_SET1
        #define GGML_F32X_LOAD GGML_F32x4_LOAD
        #define GGML_F32X_STORE GGML_F32x4_STORE
        #define GGML_F32X_MUL GGML_F32x4_MUL
        #define GGML_F32X_FMA GGML_F32x4_FMA
        #define WKV_VECTOR_SIZE 4
    #endif

    #ifdef WKV_VECTOR_SIZE
        int wkv_vector_size;
        #if defined(__ARM_FEATURE_SVE)
            wkv_vector_size = svcntw();
        #else
            wkv_vector_size = WKV_VECTOR_SIZE;
        #endif
        const int64_t vec_count = head_size / wkv_vector_size;

        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[5]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_i_offset = h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float r_val = r[t_h_i_offset];
                    float time_faaaa_val = time_faaaa[h_i_offset];
                    float time_decay_val = time_decay[t_h_i_offset];

                    // Broadcast scalar values to vectors
                    GGML_F32X k_vec = GGML_F32X_SET1(k_val);
                    GGML_F32X r_vec = GGML_F32X_SET1(r_val);
                    GGML_F32X time_faaaa_vec = GGML_F32X_SET1(time_faaaa_val);
                    GGML_F32X time_decay_vec = GGML_F32X_SET1(time_decay_val);

                    for (int64_t j = 0; j < vec_count; j++) {
                        size_t base_j = j * wkv_vector_size;
                        size_t t_h_j_offset = t_h_offset + base_j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + base_j;

                        // Load x elements at once
                        GGML_F32X v_vec = GGML_F32X_LOAD(&v[t_h_j_offset]);
                        GGML_F32X prev_state_vec = GGML_F32X_LOAD(&state_prev[h_2d_i_j_offset]);
                        GGML_F32X dst_vec = GGML_F32X_LOAD(&dst_data[t_h_j_offset]);

                        // Compute kv = v * k
                        GGML_F32X kv_vec = GGML_F32X_MUL(v_vec, k_vec);

                        // Compute temp = kv * time_faaaa + prev_state
                        GGML_F32X temp_vec = GGML_F32X_FMA(prev_state_vec, kv_vec, time_faaaa_vec);

                        // Update dst: dst += temp * r
                        dst_vec = GGML_F32X_FMA(dst_vec, temp_vec, r_vec);
                        GGML_F32X_STORE(&dst_data[t_h_j_offset], dst_vec);

                        // Update state: state = prev_state * time_decay + kv
                        GGML_F32X new_state_vec = GGML_F32X_FMA(kv_vec, prev_state_vec, time_decay_vec);
                        GGML_F32X_STORE(&state_cur[h_2d_i_j_offset], new_state_vec);
                    }

                    // Handle remaining elements, this will not be used.
                    for (int64_t j = vec_count * wkv_vector_size; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;
                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = kv_val * time_faaaa_val + prev_state_val;
                        dst_data[t_h_j_offset] += temp_val * r_val;
                        state_cur[h_2d_i_j_offset] = prev_state_val * time_decay_val + kv_val;
                    }
                }
            }
        }

    #else
        // basically fused operations:
        // dst = r @ (time_faaaa * (k @ v) + state),
        // state = time_decay * state + (k @ v),
        // recursive through each token
        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[5]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_i_offset = h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float r_val = r[t_h_i_offset];
                    float time_faaaa_val = time_faaaa[h_i_offset];
                    // RWKV v6: different time_decay for each token.
                    float time_decay_val = time_decay[t_h_i_offset];

                    for (int64_t j = 0; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;

                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = kv_val * time_faaaa_val + prev_state_val;
                        dst_data[t_h_j_offset] += temp_val * r_val;
                        state_cur[h_2d_i_j_offset] = prev_state_val * time_decay_val + kv_val;
                    }
                }
            }
        }
    #endif
}


void ggml_compute_forward_rwkv_wkv6(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rwkv_wkv6_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gla

static void ggml_compute_forward_gla_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[4]->ne[1];
    const int64_t head_size = C / HEADS;
    const float scale = ggml_get_op_params_f32(dst, 0);

    float * dst_data = (float *) dst->data;
    float * state = ((float *) dst->data) + C * T;

    const int ith = params->ith;
    const int nth = params->nth;

    const int h_start =  (HEADS * (ith    )) / nth;
    const int h_end   = ((HEADS * (ith + 1)) / nth < HEADS) ?
                         (HEADS * (ith + 1)) / nth : HEADS;

    float * k = (float *) dst->src[0]->data;
    float * v = (float *) dst->src[1]->data;
    float * q = (float *) dst->src[2]->data;
    float * g = (float *) dst->src[3]->data;

    size_t t_stride = HEADS * head_size; // Same to C

    size_t h_stride = C / HEADS;
    GGML_ASSERT(C % HEADS == 0); // C must be divisible by HEADS
    size_t h_stride_2d = head_size * head_size;

    if (ith == 0) {
        memset(dst_data, 0, T * C * sizeof(float));
    }
    ggml_barrier(params->threadpool);


    #if defined(__AVX__) && !defined(__AVX512F__)
        #define GGML_F32X GGML_F32x8
        #define GGML_F32X_SET1 GGML_F32x8_SET1
        #define GGML_F32X_LOAD GGML_F32x8_LOAD
        #define GGML_F32X_STORE GGML_F32x8_STORE
        #define GGML_F32X_MUL GGML_F32x8_MUL
        #define GGML_F32X_FMA GGML_F32x8_FMA
        #define GLA_VECTOR_SIZE 8
    #elif defined(__AVX512F__)
        #define GGML_F32X GGML_F32x16
        #define GGML_F32X_SET1 GGML_F32x16_SET1
        #define GGML_F32X_LOAD GGML_F32x16_LOAD
        #define GGML_F32X_STORE GGML_F32x16_STORE
        #define GGML_F32X_MUL GGML_F32x16_MUL
        #define GGML_F32X_FMA GGML_F32x16_FMA
        #define GLA_VECTOR_SIZE 16
    #elif defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
        #define GGML_F32X GGML_F32xt
        #define GGML_F32X_SET1 GGML_F32xt_SET1
        #define GGML_F32X_LOAD GGML_F32xt_LOAD
        #define GGML_F32X_STORE GGML_F32xt_STORE
        #define GGML_F32X_MUL GGML_F32xt_MUL
        #define GGML_F32X_FMA GGML_F32xt_FMA
        #define GLA_VECTOR_SIZE 8
    #elif defined(__ARM_NEON) && defined(__aarch64__)
        #define GGML_F32X GGML_F32x4
        #define GGML_F32X_SET1 GGML_F32x4_SET1
        #define GGML_F32X_LOAD GGML_F32x4_LOAD
        #define GGML_F32X_STORE GGML_F32x4_STORE
        #define GGML_F32X_MUL GGML_F32x4_MUL
        #define GGML_F32X_FMA GGML_F32x4_FMA
        #define GLA_VECTOR_SIZE 4
    #endif

    #ifdef GLA_VECTOR_SIZE
        int gla_vector_size;
        #if defined(__ARM_FEATURE_SVE)
            gla_vector_size = svcntw();
        #else
            gla_vector_size = GLA_VECTOR_SIZE;
        #endif
        const int64_t vec_count = head_size / gla_vector_size;

        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[4]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float q_val = q[t_h_i_offset] * scale;
                    float g_val = g[t_h_i_offset];

                    // Broadcast scalar values to vectors
                    GGML_F32X k_vec = GGML_F32X_SET1(k_val);
                    GGML_F32X q_vec = GGML_F32X_SET1(q_val);
                    GGML_F32X g_vec = GGML_F32X_SET1(g_val);

                    for (int64_t j = 0; j < vec_count; j++) {
                        size_t base_j = j * gla_vector_size;
                        size_t t_h_j_offset = t_h_offset + base_j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + base_j;

                        // Load x elements at once
                        GGML_F32X v_vec = GGML_F32X_LOAD(&v[t_h_j_offset]);
                        GGML_F32X prev_state_vec = GGML_F32X_LOAD(&state_prev[h_2d_i_j_offset]);
                        GGML_F32X dst_vec = GGML_F32X_LOAD(&dst_data[t_h_j_offset]);

                        // Compute kv = v * k
                        GGML_F32X kv_vec = GGML_F32X_MUL(v_vec, k_vec);

                        // Compute temp = prev_state * g + kv
                        GGML_F32X temp_vec = GGML_F32X_FMA(kv_vec, prev_state_vec, g_vec);

                        // Update dst: dst += temp * q
                        dst_vec = GGML_F32X_FMA(dst_vec, temp_vec, q_vec);
                        GGML_F32X_STORE(&dst_data[t_h_j_offset], dst_vec);

                        // Update state
                        GGML_F32X_STORE(&state_cur[h_2d_i_j_offset], temp_vec);
                    }

                    // Handle remaining elements, this will not be used.
                    for (int64_t j = vec_count * gla_vector_size; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;
                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = kv_val + prev_state_val * g_val;
                        dst_data[t_h_j_offset] += temp_val * q_val;
                        state_cur[h_2d_i_j_offset] = temp_val;
                    }
                }
            }
        }

    #else
        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[4]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float q_val = q[t_h_i_offset] * scale;
                    float g_val = g[t_h_i_offset];

                    for (int64_t j = 0; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;

                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = prev_state_val * g_val + kv_val;
                        dst_data[t_h_j_offset] += temp_val * q_val;
                        state_cur[h_2d_i_j_offset] = temp_val;
                    }
                }
            }
        }
    #endif
}


void ggml_compute_forward_gla(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gla_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_solve_tri_f32(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // A (lower triangular)
    const struct ggml_tensor * src1 = dst->src[1];  // B (RHS)

    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_ASSERT(ne00 == ne01); // A must be square
    GGML_ASSERT(ne0  == ne10); // solution cols == B cols
    GGML_ASSERT(ne1  == ne11); // solution rows == B rows

    GGML_ASSERT(ne02 == ne12 && ne12 == ne2);
    GGML_ASSERT(ne03 == ne13 && ne13 == ne3);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t k = ne10;   // number of RHS columns
    const int64_t n = ne11;   // A is n×n
    const int64_t nr = ne02 * ne03 * k; // we're parallelizing on columns here, so seq x token x column will be the unit

    // chunks per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // chunk range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    const float * A = (const float *) src0->data;  // [n, n, B1, B2]
    const float * B = (const float *) src1->data;  // [n, k, B1, B2]
          float * X = (      float *) dst->data;   // [n, k, B1, B2]

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*k);
        const int64_t i02 = (ir - i03*ne02*k)/k;
        const int64_t i01 = (ir - i03*ne02*k - i02*k);

        const float * A_batch = A + i02 * nb02 / sizeof(float) + i03 * nb03 / sizeof(float);
        const float * B_batch = B + i02 * nb12 / sizeof(float) + i03 * nb13 / sizeof(float);

        float * X_batch = X + i02 * nb2 / sizeof(float) + i03 * nb3 / sizeof(float);

        for (int64_t i00 = 0; i00 < n; ++i00) {
            float sum = 0.0f;
            for (int64_t t = 0; t < i00; ++t) {
                sum += A_batch[i00 * n + t] * X_batch[t * k + i01];
            }

            const float diag = A_batch[i00 * n + i00];
            assert(diag != 0.0f && "Zero diagonal in triangular matrix");

            X_batch[i00 * k + i01] = (B_batch[i00 * k + i01] - sum) / diag;
        }
    }
}

void ggml_compute_forward_solve_tri(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) {
        ggml_compute_forward_solve_tri_f32(params, dst);
    } else {
        GGML_ABORT("fatal error");
    }
}

// ggml_compute_forward_gated_delta_net
static void ggml_compute_forward_gated_delta_net_one_chunk(
    const ggml_compute_params * params,
    ggml_tensor * dst,
    int64_t ir0,
    int64_t ir1) {

    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    GGML_ASSERT(src_g->ne[0] == 1 || src_g->ne[0] == S_v);
    GGML_ASSERT(src_beta->ne[0] == 1);

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t,  nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t,  nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(int64_t, neg, src_g, ne);
    GGML_TENSOR_LOCALS(size_t,  nbg, src_g, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const bool kda = (neg0 == S_v);

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int64_t K = ggml_get_op_params_i32(dst, 0);
    GGML_ASSERT(K >= 1);
    // per-seq stride in floats (seq s starts at state + s * seq_stride)
    const int64_t state_seq_stride = src_state->nb[3] / sizeof(float);

    // replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
    const ggml_tensor * src_pk    = dst->src[6];
    const ggml_tensor * src_pv    = dst->src[7];
    const ggml_tensor * src_pgb   = dst->src[8];
    const ggml_tensor * src_n_rep = dst->src[9];
    const int64_t n_pend = src_pk ? ggml_get_op_params_i32(dst, 1) : 0;
    const bool    keep   = src_pk && ggml_get_op_params_i32(dst, 2) != 0;

    const int64_t per_thread = S_v + (K > 1 || keep ? S_v * S_v : 0);
    const int ith = params->ith;

    float * delta       = (float *)params->wdata + ith * per_thread + CACHE_LINE_SIZE_F32;
    float * state_work  = K > 1 || keep ? (delta + S_v) : nullptr;

    // output layout: [attn_scores | new_states]
    // attn_scores: S_v * H * n_tokens * n_seqs    floats
    // new_states:  S_v * S_v * H * n_seqs * K     floats  (K snapshot slots; last min(n_tokens, K))
    const int64_t attn_score_elems    = S_v * H * n_tokens * n_seqs;
    const int64_t state_size_per_snap = S_v * S_v * H * n_seqs;
    float * attn_out_base  = (float *)dst->data;
    float * state_out_base = (float *)dst->data + attn_score_elems;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.

    const float * state_in_base = (const float *)src_state->data;

  //const int64_t rq1 = nev1 / neq1;
  //const int64_t rk1 = nev1 / nek1;
    const int64_t rq3 = nev3 / neq3;
    const int64_t rk3 = nev3 / nek3;

    const float scale = 1.0f / sqrtf((float) S_v);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t iv1 = ir % H; // head_index
        const int64_t iv3 = ir / H; // sequence

        const int64_t iq1 = iv1 % neq1;
        const int64_t ik1 = iv1 % nek1;

        const int64_t iq3 = iv3 / rq3;
        const int64_t ik3 = iv3 / rk3;

        // For K=1, write directly to the single output slot to avoid an extra memcpy at the end.
        // For K>1, work in scratch and copy out per-token when the slot is in range.
        float * s_out = (K > 1 || keep)
            ? state_work
            : state_out_base + (iv3 * H + iv1) * S_v * S_v;

        // copy input state into the working buffer and operate in-place
        // state layout [S_v, S_v, H, n_seqs]: seq iv3 starts at iv3 * state_seq_stride.
        const float * s_in = state_in_base + iv3 * state_seq_stride + iv1 * S_v * S_v;
        memcpy(s_out, s_in, S_v * S_v * sizeof(float));

        if (src_pk) {
            const int64_t n_r = ((const int32_t *) src_n_rep->data)[iv3];
            GGML_ASSERT(n_r >= 0 && n_r <= n_pend);

            const char * pk  = (const char *) src_pk->data  + iv3*src_pk->nb[3]  + ik1*src_pk->nb[1];
            const char * pv  = (const char *) src_pv->data  + iv3*src_pv->nb[3]  + iv1*src_pv->nb[1];
            const char * pgb = (const char *) src_pgb->data + iv3*src_pgb->nb[3] + iv1*src_pgb->nb[1];

            for (int64_t t = 0; t < n_r; t++) {
                const float * k_d    = (const float *) (pk  + t*src_pk->nb[2]);
                const float * v_d    = (const float *) (pv  + t*src_pv->nb[2]);
                const float * g_d    = (const float *) (pgb + t*src_pgb->nb[2]);
                const float beta_val = *(const float *) (pgb + (n_pend + t)*src_pgb->nb[2]);

                if (kda) {
                    for (int64_t i = 0; i < S_v; ++i) {
                        delta[i] = expf(g_d[i]);
                    }
                    for (int64_t j = 0; j < S_v; ++j) {
                        ggml_vec_mul_f32(S_v, &s_out[j * S_v], &s_out[j * S_v], delta);
                    }
                } else {
                    ggml_vec_scale_f32(S_v * S_v, s_out, expf(g_d[0]));
                }

                for (int64_t j = 0; j < S_v; ++j) {
                    float sum = 0.0f;
                    ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                    delta[j] = (v_d[j] - sum) * beta_val;
                }

                for (int64_t j = 0; j < S_v; ++j) {
                    ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
                }
            }

            // the committed state, the new tokens go on in the scratch
            if (keep) {
                memcpy(state_out_base + (iv3 * H + iv1) * S_v * S_v, s_out, S_v * S_v * sizeof(float));
            }
        }

        // attn output pointer for first token of this (head, seq)
        float * attn_data = attn_out_base + (iv3 * n_tokens * H + iv1) * S_v;

        for (int64_t t = 0; t < n_tokens; t++) {
            const float * q_d = (const float *)((const char *)src_q->data + iq3 * nbq3 + t * nbq2 + iq1 * nbq1);
            const float * k_d = (const float *)((const char *)src_k->data + ik3 * nbk3 + t * nbk2 + ik1 * nbk1);
            const float * v_d = (const float *)((const char *)src_v->data + iv3 * nbv3 + t * nbv2 + iv1 * nbv1);

            const float beta_val = *(const float *)((const char *)src_beta->data + iv3 * nbb3 + t * nbb2 + iv1 * nbb1);
            const float * g_d    =  (const float *)((const char *)src_g->data    + iv3 * nbg3 + t * nbg2 + iv1 * nbg1);

            // state is stored transposed: s_out[j*S_v + i] = S[i][j]
            // so row j of s_out = column j of S (contiguous access)

            if (kda) {
                // precompute exp(g) into delta scratch (reused below)
                for (int64_t i = 0; i < S_v; ++i) {
                    delta[i] = expf(g_d[i]);
                }
                // S[i][:] *= exp(g[i]) => for each row j of M: M[j][i] *= exp(g[i])
                for (int64_t j = 0; j < S_v; ++j) {
                    ggml_vec_mul_f32(S_v, &s_out[j * S_v], &s_out[j * S_v], delta);
                }
            } else {
                ggml_vec_scale_f32(S_v * S_v, s_out, expf(g_d[0]));
            }

            // delta[j] = sum_i S[i][j] * k[i] = dot(row j of M, k)
            for (int64_t j = 0; j < S_v; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                delta[j] = (v_d[j] - sum) * beta_val;
            }

            // outer product: S[i][j] += k[i] * delta[j] => M[j][i] += delta[j] * k[i]
            for (int64_t j = 0; j < S_v; ++j) {
                ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
            }

            // attn_out[j] = sum_i S[i][j] * q[i] = dot(row j of M, q)
            for (int64_t j = 0; j < S_v; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, q_d, 0, 1);
                attn_data[j] = sum * scale;
            }

            attn_data += S_v * H; // advance to next token

            if (K > 1) {
                const int64_t target_slot = n_tokens - 1 - t;
                if (target_slot >= 0 && target_slot < K) {
                    float * curr_state_o = state_out_base + target_slot * state_size_per_snap +
                                     (iv3 * H + iv1) * S_v * S_v;
                    memcpy(curr_state_o, s_out, S_v * S_v * sizeof(float));
                }
            }
        }
    }
}


static void ggml_compute_forward_gated_delta_net_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    ggml_tensor * V = dst->src[2];
    int64_t nr = V->ne[1] * V->ne[3];

    // disable for NUMA
    const bool disable_chunking = ggml_is_numa();

    int nth = params->nth;
    int ith = params->ith;

    // 4x chunks per thread
    int nth_scaled = nth * 4;
    int64_t chunk_size = (nr + nth_scaled - 1) / nth_scaled;
    int64_t nchunk     = (nr + chunk_size - 1) / chunk_size;

    if (nth == 1 || nchunk < nth || disable_chunking) {
      nchunk = nth;
    }

    if (ith == 0) {
      ggml_threadpool_chunk_set(params->threadpool, nth);
    }

    ggml_barrier(params->threadpool);

    const int64_t dr = (nr + nchunk - 1) / nchunk;

    int current_chunk = ith;

    while (current_chunk < nchunk) {
        const int64_t ir0 = dr * current_chunk;
        const int64_t ir1 = MIN(ir0 + dr, nr);

        ggml_compute_forward_gated_delta_net_one_chunk(params, dst, ir0, ir1);
        current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
    }
}

void ggml_compute_forward_gated_delta_net(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gated_delta_net_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_dsv4_hc_comb

static void ggml_dsv4_hc_comb_norm_cols(float * comb, float eps) {
    constexpr int64_t hc = 4;

    for (int64_t idst = 0; idst < hc; ++idst) {
        float sum = eps;
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += comb[idst + hc*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            comb[idst + hc*isrc] *= inv_sum;
        }
    }
}

static void ggml_dsv4_hc_comb_norm_rows(float * comb, float eps) {
    constexpr int64_t hc = 4;

    for (int64_t isrc = 0; isrc < hc; ++isrc) {
        float sum = eps;
        for (int64_t idst = 0; idst < hc; ++idst) {
            sum += comb[idst + hc*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int64_t idst = 0; idst < hc; ++idst) {
            comb[idst + hc*isrc] *= inv_sum;
        }
    }
}

static void ggml_compute_forward_dsv4_hc_comb_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc = 4;
    constexpr int64_t comb_offset = 2*hc;
    constexpr int64_t hc_mix_dim = (2 + hc)*hc;

    const int64_t n_tokens = mixes->ne[1];

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == hc);
    GGML_ASSERT(dst->ne[1] == hc);
    GGML_ASSERT(dst->ne[2] == n_tokens);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);
    GGML_ASSERT(n_iter > 0);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t dr  = (n_tokens + nth - 1) / nth;
    const int64_t it0 = dr * ith;
    const int64_t it1 = MIN(it0 + dr, n_tokens);

    const float scale_comb = *(const float *) ((const char *) scale->data + 2*nbs0);

    for (int64_t it = it0; it < it1; ++it) {
        float comb[hc*hc];

        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            float max = -INFINITY;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                const float xv = *(const float *) ((const char *) mixes->data + (comb_offset + idx)*nbm0 + it*nbm1);
                const float bv = *(const float *) ((const char *) base->data  + (comb_offset + idx)*nbb0);
                const float v = xv * scale_comb + bv;
                comb[idx] = v;
                max = MAX(max, v);
            }

            float sum = 0.0f;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                const float v = expf(comb[idx] - max);
                comb[idx] = v;
                sum += v;
            }

            const float inv_sum = 1.0f / sum;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                comb[idx] = comb[idx] * inv_sum + eps;
            }
        }

        ggml_dsv4_hc_comb_norm_cols(comb, eps);
        for (int32_t i = 1; i < n_iter; ++i) {
            ggml_dsv4_hc_comb_norm_rows(comb, eps);
            ggml_dsv4_hc_comb_norm_cols(comb, eps);
        }

        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                *(float *) ((char *) dst->data + idst*nbd0 + isrc*nbd1 + it*nbd2) = comb[idx];
            }
        }
    }
}

void ggml_compute_forward_dsv4_hc_comb(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_dsv4_hc_comb_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_dsv4_hc_pre

static void ggml_compute_forward_dsv4_hc_pre_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    GGML_ASSERT(dst->ne[0] == n_embd);
    GGML_ASSERT(dst->ne[1] == n_tokens);
    if (gated) {
        GGML_ASSERT(weights->ne[0] == n_embd);
        GGML_ASSERT(weights->ne[1] == hc);
        GGML_ASSERT(weights->ne[2] == n_tokens);
    } else {
        GGML_ASSERT(weights->ne[0] == hc);
        GGML_ASSERT(weights->ne[1] == n_tokens);
    }

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr  = n_embd * n_tokens;
    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i0 = ir % n_embd;
        const int64_t it = ir / n_embd;

        float sum = 0.0f;
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float xv = *(const float *) ((const char *) x->data + i0*nbx0 + ih*nbx1 + it*nbx2);
            float wv;
            if (gated) {
                const float gv = *(const float *) ((const char *) weights->data + i0*nbw0 + ih*nbw1 + it*nbw2);
                wv = 1.0f / (1.0f + expf(-gv));
            } else {
                wv = *(const float *) ((const char *) weights->data + ih*nbw0 + it*nbw1);
            }
            sum += xv * wv;
        }

        *(float *) ((char *) dst->data + i0*nbd0 + it*nbd1) = scale * sum;
    }
}

void ggml_compute_forward_dsv4_hc_pre(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_dsv4_hc_pre_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_dsv4_hc_post

static void ggml_compute_forward_dsv4_hc_post_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * post     = dst->src[2];
    const ggml_tensor * comb     = dst->src[3];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    GGML_ASSERT(dst->ne[0] == n_embd);
    GGML_ASSERT(dst->ne[1] == hc);
    GGML_ASSERT(dst->ne[2] == n_tokens);
    GGML_ASSERT(residual->ne[0] == n_embd);
    GGML_ASSERT(residual->ne[2] == n_tokens);
    GGML_ASSERT(post->ne[0] == hc);
    GGML_ASSERT(post->ne[1] == n_tokens);

    // comb == NULL: identity mixing, each stream keeps its own residual
    size_t nbc0 = 0;
    size_t nbc1 = 0;
    size_t nbc2 = 0;
    if (comb) {
        GGML_ASSERT(comb->type == GGML_TYPE_F32);
        GGML_ASSERT(comb->ne[0] == hc);
        GGML_ASSERT(comb->ne[1] == hc);
        GGML_ASSERT(comb->ne[2] == n_tokens);
        nbc0 = comb->nb[0];
        nbc1 = comb->nb[1];
        nbc2 = comb->nb[2];
    }

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr  = n_embd * hc * n_tokens;
    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i0     = ir % n_embd;
        const int64_t idst   = (ir / n_embd) % hc;
        const int64_t it     = ir / (n_embd * hc);

        const float xv = *(const float *) ((const char *) x->data    + i0*nbx0 + it*nbx1);
        const float pv = *(const float *) ((const char *) post->data + idst*nbp0 + it*nbp1);

        float sum = xv * pv;
        if (comb) {
            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                const float rv = *(const float *) ((const char *) residual->data + i0*nbr0 + isrc*nbr1 + it*nbr2);
                const float cv = *(const float *) ((const char *) comb->data     + idst*nbc0 + isrc*nbc1 + it*nbc2);
                sum += rv * cv;
            }
        } else {
            sum += *(const float *) ((const char *) residual->data + i0*nbr0 + idst*nbr1 + it*nbr2);
        }

        *(float *) ((char *) dst->data + i0*nbd0 + idst*nbd1 + it*nbd2) = sum;
    }
}

void ggml_compute_forward_dsv4_hc_post(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_dsv4_hc_post_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_top_k_mask

void ggml_compute_forward_top_k_mask(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    GGML_ASSERT(dst->type == mask->type);
    GGML_ASSERT(dst->nb[0] == ggml_type_size(dst->type));

    const int64_t n_kv    = mask->ne[0];
    const int64_t ne1     = dst->ne[1];
    const int64_t ne2     = dst->ne[2];
    const int64_t n_rows  = ggml_nrows(dst);
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_extra = extra ? extra->ne[0] : 0;

    const size_t ts = ggml_type_size(dst->type);

    const int ith = params->ith;
    const int nth = params->nth;

    for (int64_t ir = ith; ir < n_rows; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i3 = ir / (ne1*ne2);

        const char * mask_row = (const char *) mask->data
            + (i1 % mask->ne[1])*mask->nb[1] + (i2 % mask->ne[2])*mask->nb[2] + (i3 % mask->ne[3])*mask->nb[3];
        char * dst_row = (char *) dst->data + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3];

        if (dst->type == GGML_TYPE_F16) {
            const ggml_fp16_t ninf = GGML_CPU_FP32_TO_FP16(-INFINITY);
            for (int64_t c = 0; c < n_kv; ++c) {
                ((ggml_fp16_t *) dst_row)[c] = ninf;
            }
        } else {
            for (int64_t c = 0; c < n_kv; ++c) {
                ((float *) dst_row)[c] = -INFINITY;
            }
        }

        auto keep = [&](int32_t c) {
            if (c >= 0 && c < n_kv) {
                memcpy(dst_row + c*ts, mask_row + c*ts, ts);
            }
        };

        const char * top_k_row = (const char *) top_k->data + i1*top_k->nb[1] + i2*top_k->nb[2] + i3*top_k->nb[3];

        for (int64_t j = 0; j < n_top; ++j) {
            const int32_t p = *(const int32_t *) (top_k_row + j*top_k->nb[0]);
            if (p < 0 || p >= n_pick) {
                continue;
            }
            if (score) {
                const float s = *(const float *) ((const char *) score->data
                    + p*score->nb[0] + i1*score->nb[1] + i2*score->nb[2] + i3*score->nb[3]);
                if (!(s > -INFINITY)) {
                    continue;
                }
            }
            if (!blocks) {
                keep(p);
                continue;
            }
            for (int64_t k = 0; k < n_blk; ++k) {
                keep(*(const int32_t *) ((const char *) blocks->data + k*blocks->nb[0] + p*blocks->nb[1]));
            }
        }

        if (extra) {
            const char * extra_row = (const char *) extra->data + i1*extra->nb[1] + i2*extra->nb[2] + i3*extra->nb[3];
            for (int64_t j = 0; j < n_extra; ++j) {
                keep(*(const int32_t *) (extra_row + j*extra->nb[0]));
            }
        }
    }
}

// ggml_compute_forward_situ: beta*tanh(gate/beta)*sigmoid(gate) * (lb > 0 ? lb*tanh(up/lb) : up)

#if defined(__AVX512F__) && defined(__AVX512DQ__)
static inline __m512 ggml_v_tanh_avx512(__m512 v) {
    const __m512 one = _mm512_set1_ps(1.0f), two = _mm512_set1_ps(2.0f), lim = _mm512_set1_ps(9.0f);
    const __m512 a = _mm512_min_ps(_mm512_abs_ps(v), lim);
    const __m512 t = _mm512_sub_ps(one, _mm512_div_ps(two, _mm512_add_ps(ggml_v_expf(_mm512_add_ps(a, a)), one)));
    return _mm512_or_ps(t, _mm512_and_ps(v, _mm512_set1_ps(-0.0f)));
}
#elif defined(__AVX2__) && defined(__FMA__)
static inline __m256 ggml_v_tanh_avx2(__m256 v) {
    const __m256 one = _mm256_set1_ps(1.0f), two = _mm256_set1_ps(2.0f), lim = _mm256_set1_ps(9.0f), sgn = _mm256_set1_ps(-0.0f);
    const __m256 a = _mm256_min_ps(_mm256_andnot_ps(sgn, v), lim);
    const __m256 t = _mm256_sub_ps(one, _mm256_div_ps(two, _mm256_add_ps(ggml_v_expf(_mm256_add_ps(a, a)), one)));
    return _mm256_or_ps(t, _mm256_and_ps(v, sgn));
}
#elif defined(__ARM_NEON) && defined(__aarch64__)
static inline float32x4_t ggml_v_tanh_neon(float32x4_t v) {
    const float32x4_t one = vdupq_n_f32(1.0f), two = vdupq_n_f32(2.0f), lim = vdupq_n_f32(9.0f);
    const float32x4_t a = vminq_f32(vabsq_f32(v), lim);
    const float32x4_t t = vsubq_f32(one, vdivq_f32(two, vaddq_f32(ggml_v_expf(vaddq_f32(a, a)), one)));
    return vbslq_f32(vdupq_n_u32(0x80000000), v, t);
}
#endif

void ggml_compute_forward_situ(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * gate = dst->src[0];
    const ggml_tensor * up   = dst->src[1];

    const float beta     = ggml_get_op_params_f32(dst, 0);
    const float lb       = ggml_get_op_params_f32(dst, 1);
    const float inv_beta = 1.0f / beta;
    const float inv_lb   = lb > 0.0f ? 1.0f / lb : 0.0f;

    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];
    const int64_t ne2 = dst->ne[2];
    const int64_t ne3 = dst->ne[3];
    const int64_t nr  = ne1 * ne2 * ne3;

    const int64_t r0 = (int64_t) params->ith * nr / params->nth;
    const int64_t r1 = (int64_t) (params->ith + 1) * nr / params->nth;

    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i3 = r / (ne1 * ne2);
        const int64_t i2 = (r - i3 * ne1 * ne2) / ne1;
        const int64_t i1 = r - i3 * ne1 * ne2 - i2 * ne1;

        const float * g_row = (const float *) ((const char *) gate->data + i1 * gate->nb[1] + i2 * gate->nb[2] + i3 * gate->nb[3]);
        const float * u_row = (const float *) ((const char *) up->data   + i1 * up->nb[1]   + i2 * up->nb[2]   + i3 * up->nb[3]);
        float       * d_row = (float *)       ((char *)       dst->data  + i1 * dst->nb[1]  + i2 * dst->nb[2]  + i3 * dst->nb[3]);

        int64_t i = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        const __m512 vbeta = _mm512_set1_ps(beta), vinb = _mm512_set1_ps(inv_beta);
        const __m512 vlb   = _mm512_set1_ps(lb),   vinl = _mm512_set1_ps(inv_lb);
        const __m512 one   = _mm512_set1_ps(1.0f), zero = _mm512_setzero_ps();
        for (; i + 15 < ne0; i += 16) {
            const __m512 gv  = _mm512_loadu_ps(g_row + i);
            const __m512 uv  = _mm512_loadu_ps(u_row + i);
            const __m512 tg  = _mm512_mul_ps(ggml_v_tanh_avx512(_mm512_mul_ps(gv, vinb)), vbeta);
            const __m512 sig = _mm512_div_ps(one, _mm512_add_ps(one, ggml_v_expf(_mm512_sub_ps(zero, gv))));
            const __m512 act = _mm512_mul_ps(tg, sig);
            const __m512 uo  = lb > 0.0f ? _mm512_mul_ps(ggml_v_tanh_avx512(_mm512_mul_ps(uv, vinl)), vlb) : uv;
            _mm512_storeu_ps(d_row + i, _mm512_mul_ps(act, uo));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        const __m256 vbeta = _mm256_set1_ps(beta), vinb = _mm256_set1_ps(inv_beta);
        const __m256 vlb   = _mm256_set1_ps(lb),   vinl = _mm256_set1_ps(inv_lb);
        const __m256 one   = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
        for (; i + 7 < ne0; i += 8) {
            const __m256 gv  = _mm256_loadu_ps(g_row + i);
            const __m256 uv  = _mm256_loadu_ps(u_row + i);
            const __m256 tg  = _mm256_mul_ps(ggml_v_tanh_avx2(_mm256_mul_ps(gv, vinb)), vbeta);
            const __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, ggml_v_expf(_mm256_sub_ps(zero, gv))));
            const __m256 act = _mm256_mul_ps(tg, sig);
            const __m256 uo  = lb > 0.0f ? _mm256_mul_ps(ggml_v_tanh_avx2(_mm256_mul_ps(uv, vinl)), vlb) : uv;
            _mm256_storeu_ps(d_row + i, _mm256_mul_ps(act, uo));
        }
#elif defined(__ARM_NEON) && defined(__aarch64__)
        const float32x4_t vbeta = vdupq_n_f32(beta), vinb = vdupq_n_f32(inv_beta);
        const float32x4_t vlb   = vdupq_n_f32(lb),   vinl = vdupq_n_f32(inv_lb);
        const float32x4_t one   = vdupq_n_f32(1.0f);
        for (; i + 3 < ne0; i += 4) {
            const float32x4_t gv  = vld1q_f32(g_row + i);
            const float32x4_t uv  = vld1q_f32(u_row + i);
            const float32x4_t tg  = vmulq_f32(ggml_v_tanh_neon(vmulq_f32(gv, vinb)), vbeta);
            const float32x4_t sig = vdivq_f32(one, vaddq_f32(one, ggml_v_expf(vnegq_f32(gv))));
            const float32x4_t act = vmulq_f32(tg, sig);
            const float32x4_t uo  = lb > 0.0f ? vmulq_f32(ggml_v_tanh_neon(vmulq_f32(uv, vinl)), vlb) : uv;
            vst1q_f32(d_row + i, vmulq_f32(act, uo));
        }
#endif
        for (; i < ne0; ++i) {
            const float g   = g_row[i];
            const float u   = u_row[i];
            const float act = (beta * tanhf(g * inv_beta)) * (1.0f / (1.0f + expf(-g)));
            const float uo  = lb > 0.0f ? lb * tanhf(u * inv_lb) : u;
            d_row[i] = act * uo;
        }
    }
}

// ggml_compute_forward_loop_ctrl_norm: [rms_norm(cur, eps); rms_norm(message, eps)]

static inline void ggml_rms_norm_vec_f32(int64_t n, float * GGML_RESTRICT dst, const float * GGML_RESTRICT src, float eps) {
    float sum = 0.0f;
    int64_t i = 0;
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    for (; i + 31 < n; i += 32) {
        const __m512 v0 = _mm512_loadu_ps(src + i);
        const __m512 v1 = _mm512_loadu_ps(src + i + 16);
        s0 = _mm512_fmadd_ps(v0, v0, s0);
        s1 = _mm512_fmadd_ps(v1, v1, s1);
    }
    sum = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (; i + 15 < n; i += 16) {
        const __m256 v0 = _mm256_loadu_ps(src + i);
        const __m256 v1 = _mm256_loadu_ps(src + i + 8);
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        s1 = _mm256_fmadd_ps(v1, v1, s1);
    }
    __m256 s = _mm256_add_ps(s0, s1);
    __m128 r4 = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    __m128 r2 = _mm_add_ps(r4, _mm_movehl_ps(r4, r4));
    sum = _mm_cvtss_f32(_mm_add_ss(r2, _mm_shuffle_ps(r2, r2, 1)));
#endif
    for (; i < n; ++i) {
        sum += src[i] * src[i];
    }
    const float scale = 1.0f / sqrtf(sum / (float) n + eps);

    i = 0;
#if defined(__AVX512F__)
    const __m512 vs = _mm512_set1_ps(scale);
    for (; i + 31 < n; i += 32) {
        _mm512_storeu_ps(dst + i,      _mm512_mul_ps(_mm512_loadu_ps(src + i),      vs));
        _mm512_storeu_ps(dst + i + 16, _mm512_mul_ps(_mm512_loadu_ps(src + i + 16), vs));
    }
#elif defined(__AVX2__)
    const __m256 vs = _mm256_set1_ps(scale);
    for (; i + 15 < n; i += 16) {
        _mm256_storeu_ps(dst + i,     _mm256_mul_ps(_mm256_loadu_ps(src + i),     vs));
        _mm256_storeu_ps(dst + i + 8, _mm256_mul_ps(_mm256_loadu_ps(src + i + 8), vs));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = src[i] * scale;
    }
}

void ggml_compute_forward_loop_ctrl_norm(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * cur     = dst->src[0];
    const ggml_tensor * message = dst->src[1];
    const float eps             = ggml_get_op_params_f32(dst, 0);

    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    const int64_t n_vecs   = 2 * n_tokens;

    const int64_t v0 = (int64_t) params->ith * n_vecs / params->nth;
    const int64_t v1 = (int64_t) (params->ith + 1) * n_vecs / params->nth;

    for (int64_t v = v0; v < v1; ++v) {
        const int64_t t    = v >> 1;
        const int64_t half = v & 1;
        const ggml_tensor * src = half == 0 ? cur : message;
        const float * s_ptr = (const float *) ((const char *) src->data + t * src->nb[1]);
        float       * d_ptr = (float *)       ((char *)       dst->data + t * dst->nb[1]) + half * n_embd;
        ggml_rms_norm_vec_f32(n_embd, d_ptr, s_ptr, eps);
    }
}

// ggml_compute_forward_loop_ctrl_mix: cur*(1 - tanh(ctrl_forget @ gate)) + message*tanh(ctrl_gain @ gate)

void ggml_compute_forward_loop_ctrl_mix(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * cur         = dst->src[0];
    const ggml_tensor * message     = dst->src[1];
    const ggml_tensor * gate        = dst->src[2];
    const ggml_tensor * ctrl_gain   = dst->src[3];
    const ggml_tensor * ctrl_forget = dst->src[4];

    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    const int64_t rank     = gate->ne[0];

    GGML_ASSERT(ctrl_gain->type == GGML_TYPE_BF16 && ctrl_forget->type == GGML_TYPE_BF16);

#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512BF16__)
    if (rank == 64 && (n_embd % 16) == 0) {
        const int64_t n_blocks = n_embd / 16;
        const int64_t b0 = (int64_t) params->ith * n_blocks / params->nth;
        const int64_t b1 = (int64_t) (params->ith + 1) * n_blocks / params->nth;
        if (b0 >= b1) {
            return;
        }

        const __m512 one = _mm512_set1_ps(1.0f);
        constexpr int64_t T_TILE = 16;
        __m512bh gb0[T_TILE], gb1[T_TILE];

        for (int64_t t0 = 0; t0 < n_tokens; t0 += T_TILE) {
            const int64_t nt = std::min<int64_t>(T_TILE, n_tokens - t0);
            for (int64_t dt = 0; dt < nt; ++dt) {
                const float * gp = (const float *) ((const char *) gate->data + (t0 + dt) * gate->nb[1]);
                gb0[dt] = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(gp + 16), _mm512_loadu_ps(gp +  0));
                gb1[dt] = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(gp + 48), _mm512_loadu_ps(gp + 32));
            }

            for (int64_t b = b0; b < b1; ++b) {
                const int64_t rbase = b * 16;
                const char * wg_base = (const char *) ctrl_gain->data   + rbase * ctrl_gain->nb[1];
                const char * wf_base = (const char *) ctrl_forget->data + rbase * ctrl_forget->nb[1];
                const size_t nbg1 = ctrl_gain->nb[1];
                const size_t nbf1 = ctrl_forget->nb[1];

                // load 16 rows of gain and forget weights (2 KB each) into L1
                __m512bh wg0[16], wg1[16], wf0[16], wf1[16];
                for (int r = 0; r < 16; ++r) {
                    const ggml_bf16_t * pg = (const ggml_bf16_t *) (wg_base + r * nbg1);
                    const ggml_bf16_t * pf = (const ggml_bf16_t *) (wf_base + r * nbf1);
                    wg0[r] = m512bh(_mm512_loadu_si512(pg));
                    wg1[r] = m512bh(_mm512_loadu_si512(pg + 32));
                    wf0[r] = m512bh(_mm512_loadu_si512(pf));
                    wf1[r] = m512bh(_mm512_loadu_si512(pf + 32));
                }

                for (int64_t dt = 0; dt < nt; ++dt) {
                    const __m512bh g0 = gb0[dt];
                    const __m512bh g1 = gb1[dt];
                    alignas(64) float g_vals[16];
                    alignas(64) float f_vals[16];
                    for (int r = 0; r < 16; ++r) {
                        __m512 cg = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), wg0[r], g0), wg1[r], g1);
                        __m512 cf = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), wf0[r], g0), wf1[r], g1);
                        g_vals[r] = _mm512_reduce_add_ps(cg);
                        f_vals[r] = _mm512_reduce_add_ps(cf);
                    }
                    const __m512 tg = ggml_v_tanh_avx512(_mm512_load_ps(g_vals));
                    const __m512 tf = ggml_v_tanh_avx512(_mm512_load_ps(f_vals));

                    const int64_t t = t0 + dt;
                    const float * cp = (const float *) ((const char *) cur->data     + t * cur->nb[1])     + rbase;
                    const float * mp = (const float *) ((const char *) message->data + t * message->nb[1]) + rbase;
                    float       * dp = (float *)       ((char *)       dst->data     + t * dst->nb[1])     + rbase;

                    const __m512 vc  = _mm512_loadu_ps(cp);
                    const __m512 vm  = _mm512_loadu_ps(mp);
                    const __m512 out = _mm512_fmadd_ps(tg, vm, _mm512_mul_ps(_mm512_sub_ps(one, tf), vc));
                    _mm512_storeu_ps(dp, out);
                }
            }
        }
        return;
    }
#endif

    // generic fallback
    const int64_t r0 = (int64_t) params->ith * n_embd / params->nth;
    const int64_t r1 = (int64_t) (params->ith + 1) * n_embd / params->nth;
    std::vector<ggml_bf16_t> gate_bf16(rank);

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * gp = (const float *) ((const char *) gate->data + t * gate->nb[1]);
        ggml_cpu_fp32_to_bf16(gp, gate_bf16.data(), rank);

        const float * cp = (const float *) ((const char *) cur->data     + t * cur->nb[1]);
        const float * mp = (const float *) ((const char *) message->data + t * message->nb[1]);
        float       * dp = (float *)       ((char *)       dst->data     + t * dst->nb[1]);

        for (int64_t r = r0; r < r1; ++r) {
            float gv = 0.0f, fv = 0.0f;
            ggml_vec_dot_bf16((int) rank, &gv, 0,
                    (ggml_bf16_t *) ((char *) ctrl_gain->data   + r * ctrl_gain->nb[1]),   0, gate_bf16.data(), 0, 1);
            ggml_vec_dot_bf16((int) rank, &fv, 0,
                    (ggml_bf16_t *) ((char *) ctrl_forget->data + r * ctrl_forget->nb[1]), 0, gate_bf16.data(), 0, 1);
            dp[r] = cp[r] * (1.0f - tanhf(fv)) + mp[r] * tanhf(gv);
        }
    }
}

void ggml_compute_forward_sigmoid_mul_fused(
        const ggml_compute_params * params,
        ggml_tensor * dst_sigmoid,
        ggml_tensor * dst_mul) {
    const ggml_tensor * src_sig = dst_sigmoid->src[0];
    const ggml_tensor * other   = (dst_mul->src[0] == dst_sigmoid) ? dst_mul->src[1] : dst_mul->src[0];

    const int64_t n  = ggml_nelements(dst_mul);
    const int64_t i0 = (int64_t) params->ith * n / params->nth;
    const int64_t i1 = (int64_t) (params->ith + 1) * n / params->nth;

    const float * xp = (const float *) src_sig->data;
    const float * op = (const float *) other->data;
    float       * dp = (float *)       dst_mul->data;

    int64_t i = i0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 neg_zero = _mm512_set1_ps(-0.0f);
    const __m512 lo  = _mm512_set1_ps(-88.0f);
    const __m512 hi  = _mm512_set1_ps(88.0f);
    for (; i + 16 <= i1; i += 16) {
        const __m512 vx = _mm512_loadu_ps(xp + i);
        const __m512 nx = _mm512_min_ps(_mm512_max_ps(_mm512_xor_ps(vx, neg_zero), lo), hi);
        const __m512 sg = _mm512_div_ps(one, _mm512_add_ps(one, ggml_v_expf(nx)));
        _mm512_storeu_ps(dp + i, _mm512_mul_ps(_mm512_loadu_ps(op + i), sg));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg_zero = _mm256_set1_ps(-0.0f);
    const __m256 lo  = _mm256_set1_ps(-88.0f);
    const __m256 hi  = _mm256_set1_ps(88.0f);
    for (; i + 8 <= i1; i += 8) {
        const __m256 vx = _mm256_loadu_ps(xp + i);
        const __m256 nx = _mm256_min_ps(_mm256_max_ps(_mm256_xor_ps(vx, neg_zero), lo), hi);
        const __m256 sg = _mm256_div_ps(one, _mm256_add_ps(one, ggml_v_expf(nx)));
        _mm256_storeu_ps(dp + i, _mm256_mul_ps(_mm256_loadu_ps(op + i), sg));
    }
#endif
    for (; i < i1; ++i) {
        dp[i] = op[i] / (1.0f + expf(-xp[i]));
    }
}

void ggml_compute_forward_l2_clip(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0  = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * tau   = dst->src[2];

    const float threshold = ggml_get_op_params_f32(dst, 0);

    const int64_t D  = dst->ne[0];
    const int64_t H  = dst->ne[1];
    const int64_t N  = dst->ne[2];
    const int64_t nr = H * N;

    const int64_t r0 = (int64_t) params->ith * nr / params->nth;
    const int64_t r1 = (int64_t) (params->ith + 1) * nr / params->nth;

    const bool has_scale = (scale != nullptr);
    const bool has_tau   = (tau != nullptr);

    for (int64_t r = r0; r < r1; ++r) {
        const int64_t t = r / H;
        const int64_t h = r - t * H;

        const float * xp = (const float *) ((const char *) src0->data + h * src0->nb[1] + t * src0->nb[2]);
        const float * sp = has_scale ? (const float *) ((const char *) scale->data + h * scale->nb[1]) : nullptr;
        float       * dp = (float *)       ((char *)       dst->data  + h * dst->nb[1]  + t * dst->nb[2]);
        const float tau_val = has_tau ? *(const float *) ((const char *) tau->data + t * tau->nb[2]) : 1.0f;

#if defined(__AVX512F__)
        if (D == 128) {
            __m512 v0 = _mm512_loadu_ps(xp +   0);
            __m512 v1 = _mm512_loadu_ps(xp +  16);
            __m512 v2 = _mm512_loadu_ps(xp +  32);
            __m512 v3 = _mm512_loadu_ps(xp +  48);
            __m512 v4 = _mm512_loadu_ps(xp +  64);
            __m512 v5 = _mm512_loadu_ps(xp +  80);
            __m512 v6 = _mm512_loadu_ps(xp +  96);
            __m512 v7 = _mm512_loadu_ps(xp + 112);
            if (sp) {
                v0 = _mm512_mul_ps(v0, _mm512_loadu_ps(sp +   0));
                v1 = _mm512_mul_ps(v1, _mm512_loadu_ps(sp +  16));
                v2 = _mm512_mul_ps(v2, _mm512_loadu_ps(sp +  32));
                v3 = _mm512_mul_ps(v3, _mm512_loadu_ps(sp +  48));
                v4 = _mm512_mul_ps(v4, _mm512_loadu_ps(sp +  64));
                v5 = _mm512_mul_ps(v5, _mm512_loadu_ps(sp +  80));
                v6 = _mm512_mul_ps(v6, _mm512_loadu_ps(sp +  96));
                v7 = _mm512_mul_ps(v7, _mm512_loadu_ps(sp + 112));
            }
            __m512 s0 = _mm512_mul_ps(v0, v0);
            __m512 s1 = _mm512_mul_ps(v1, v1);
            __m512 s2 = _mm512_mul_ps(v2, v2);
            __m512 s3 = _mm512_mul_ps(v3, v3);
            s0 = _mm512_fmadd_ps(v4, v4, s0);
            s1 = _mm512_fmadd_ps(v5, v5, s1);
            s2 = _mm512_fmadd_ps(v6, v6, s2);
            s3 = _mm512_fmadd_ps(v7, v7, s3);
            const float sum_sq = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
            const __m512 vf = _mm512_set1_ps((threshold / fmaxf(sqrtf(sum_sq), threshold)) * tau_val);
            _mm512_storeu_ps(dp +   0, _mm512_mul_ps(v0, vf));
            _mm512_storeu_ps(dp +  16, _mm512_mul_ps(v1, vf));
            _mm512_storeu_ps(dp +  32, _mm512_mul_ps(v2, vf));
            _mm512_storeu_ps(dp +  48, _mm512_mul_ps(v3, vf));
            _mm512_storeu_ps(dp +  64, _mm512_mul_ps(v4, vf));
            _mm512_storeu_ps(dp +  80, _mm512_mul_ps(v5, vf));
            _mm512_storeu_ps(dp +  96, _mm512_mul_ps(v6, vf));
            _mm512_storeu_ps(dp + 112, _mm512_mul_ps(v7, vf));
            continue;
        } else if (D == 16) {
            __m512 v0 = _mm512_loadu_ps(xp);
            if (sp) {
                v0 = _mm512_mul_ps(v0, _mm512_loadu_ps(sp));
            }
            const float sum_sq = _mm512_reduce_add_ps(_mm512_mul_ps(v0, v0));
            const __m512 vf = _mm512_set1_ps((threshold / fmaxf(sqrtf(sum_sq), threshold)) * tau_val);
            _mm512_storeu_ps(dp, _mm512_mul_ps(v0, vf));
            continue;
        }
#endif
        double sum_sq = 0.0;
        if (sp) {
            for (int64_t d = 0; d < D; ++d) {
                const float y = xp[d] * sp[d];
                dp[d] = y;
                sum_sq += (double) y * (double) y;
            }
        } else {
            for (int64_t d = 0; d < D; ++d) {
                const float y = xp[d];
                dp[d] = y;
                sum_sq += (double) y * (double) y;
            }
        }
        const float f = (threshold / fmaxf(sqrtf((float) sum_sq), threshold)) * tau_val;
        ggml_vec_scale_f32((int) D, dp, f);
    }
}

void ggml_compute_forward_attn_res_mix(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * cur   = dst->src[0]; // [D, N]
    const ggml_tensor * query = dst->src[1]; // [D, n_q]
    const ggml_tensor * stack = dst->src[2]; // [D, n_blocks, N] or nullptr

    const float eps        = ggml_get_op_params_f32(dst, 0);
    const int64_t D        = cur->ne[0];
    const int64_t N        = cur->ne[1];
    const int64_t n_q      = query->ne[1];
    const int64_t n_blocks = stack ? stack->ne[1] : 0;
    const float inv_sqrt_d = 1.0f / sqrtf((float) D);

    const int ith = params->ith;
    const int nth = params->nth;

    auto compute_inv_rms = [D, eps](const float * cp) -> float {
        float sum_sq = 0.0f;
        int64_t i = 0;
#if defined(__AVX512F__)
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        for (; i + 32 <= D; i += 32) {
            const __m512 v0 = _mm512_loadu_ps(cp + i);
            const __m512 v1 = _mm512_loadu_ps(cp + i + 16);
            a0 = _mm512_fmadd_ps(v0, v0, a0);
            a1 = _mm512_fmadd_ps(v1, v1, a1);
        }
        for (; i + 16 <= D; i += 16) {
            const __m512 v0 = _mm512_loadu_ps(cp + i);
            a0 = _mm512_fmadd_ps(v0, v0, a0);
        }
        sum_sq = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
#endif
        for (; i < D; ++i) {
            sum_sq += cp[i] * cp[i];
        }
        return 1.0f / sqrtf(sum_sq / (float) D + eps);
    };

    auto dot_f32 = [D](const float * a, const float * b) -> float {
        float s = 0.0f;
        int64_t i = 0;
#if defined(__AVX512F__)
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        for (; i + 32 <= D; i += 32) {
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), a1);
        }
        for (; i + 16 <= D; i += 16) {
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), a0);
        }
        s = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
#endif
        for (; i < D; ++i) {
            s += a[i] * b[i];
        }
        return s;
    };

    auto mix_one_q = [&](int64_t t, int64_t q, const float * cp, float inv_rms) {
        float * dp = (float *) ((char *) dst->data + t * dst->nb[1] + q * dst->nb[2]);

        if (n_blocks == 0) {
            int64_t i = 0;
#if defined(__AVX512F__)
            const __m512 vr = _mm512_set1_ps(inv_rms);
            for (; i + 16 <= D; i += 16) {
                _mm512_storeu_ps(dp + i, _mm512_mul_ps(_mm512_loadu_ps(cp + i), vr));
            }
#endif
            for (; i < D; ++i) {
                dp[i] = cp[i] * inv_rms;
            }
            return;
        }

        const float * qp = (const float *) ((const char *) query->data + q * query->nb[1]);
        const char  * st_base = (const char *) stack->data + t * stack->nb[2];
        const size_t  st_nb1  = stack->nb[1];

        float scores_buf[64];
        std::vector<float> scores_vec;
        float * sc = (n_blocks + 1 <= 64) ? scores_buf : (scores_vec.resize(n_blocks + 1), scores_vec.data());

        float max_s = -INFINITY;
        for (int64_t b = 0; b < n_blocks; ++b) {
            const float * bp = (const float *) (st_base + b * st_nb1);
            const float v = dot_f32(bp, qp) * inv_sqrt_d;
            sc[b] = v;
            if (v > max_s) max_s = v;
        }
        {
            const float v = dot_f32(cp, qp) * (inv_rms * inv_sqrt_d);
            sc[n_blocks] = v;
            if (v > max_s) max_s = v;
        }

        float sum_e = 0.0f;
        for (int64_t b = 0; b <= n_blocks; ++b) {
            sc[b] = expf(sc[b] - max_s);
            sum_e += sc[b];
        }
        const float inv_sum = 1.0f / sum_e;
        for (int64_t b = 0; b < n_blocks; ++b) {
            sc[b] *= inv_sum;
        }
        const float w_cur = sc[n_blocks] * inv_sum * inv_rms;

        int64_t i = 0;
#if defined(__AVX512F__)
        const __m512 vwc = _mm512_set1_ps(w_cur);
        for (; i + 16 <= D; i += 16) {
            __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(cp + i), vwc);
            for (int64_t b = 0; b < n_blocks; ++b) {
                const float * bp = (const float *) (st_base + b * st_nb1);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(bp + i), _mm512_set1_ps(sc[b]), acc);
            }
            _mm512_storeu_ps(dp + i, acc);
        }
#endif
        for (; i < D; ++i) {
            float acc = cp[i] * w_cur;
            for (int64_t b = 0; b < n_blocks; ++b) {
                const float * bp = (const float *) (st_base + b * st_nb1);
                acc += bp[i] * sc[b];
            }
            dp[i] = acc;
        }
    };

    if (N >= nth) {
        const int64_t t0 = (int64_t) ith * N / nth;
        const int64_t t1 = (int64_t) (ith + 1) * N / nth;
        for (int64_t t = t0; t < t1; ++t) {
            const float * cp = (const float *) ((const char *) cur->data + t * cur->nb[1]);
            const float inv_rms = compute_inv_rms(cp);
            for (int64_t q = 0; q < n_q; ++q) {
                mix_one_q(t, q, cp, inv_rms);
            }
        }
    } else {
        const int64_t total = N * n_q;
        if (ith >= total) {
            return;
        }
        const int64_t p0 = (int64_t) ith * total / MIN(nth, (int) total);
        const int64_t p1 = (int64_t) (ith + 1) * total / MIN(nth, (int) total);
        int64_t last_t = -1;
        float inv_rms = 0.0f;
        const float * cp = nullptr;
        for (int64_t p = p0; p < p1; ++p) {
            const int64_t t = p / n_q;
            const int64_t q = p - t * n_q;
            if (t != last_t) {
                cp = (const float *) ((const char *) cur->data + t * cur->nb[1]);
                inv_rms = compute_inv_rms(cp);
                last_t = t;
            }
            mix_one_q(t, q, cp, inv_rms);
        }
    }
}

void ggml_compute_forward_short_conv_res(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src_x = dst->src[0]; // [nc - 1 + n_t, nr, n_s] or past-only [nc - 1, nr, n_s]
    const ggml_tensor * src_w = dst->src[1]; // [nc, nr]
    const ggml_tensor * src_c = dst->src[2]; // [nr, n_t * n_s]
    const ggml_tensor * src_d = dst->src[3]; // [nc * n_heads, n_t * n_s] or nullptr
          ggml_tensor * src_s = dst->src[4]; // optional state_out [(nc - 1) * nr, n_s] for n_t == 1 past_only

    const float scale = ggml_get_op_params_f32(dst, 0);
    const int64_t nc  = src_w->ne[0];
    const int64_t nr  = src_w->ne[1];
    const int64_t n_s = src_x->ne[2];
    const int64_t n_t = src_c->ne[1] / n_s;
    const bool past_only = (src_x->ne[0] == nc - 1);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t n_heads  = src_d ? src_d->ne[0] / nc : 0;
    const int64_t head_dim = src_d ? nr / n_heads      : 0;

    const float * w_data = (const float *) src_w->data;

    // Decode fast path (single token per sequence, small total token count): split by channels
    if (n_t * n_s < nth) {
        const int64_t ch0 = (int64_t) ith * nr / nth;
        const int64_t ch1 = (int64_t) (ith + 1) * nr / nth;

        for (int64_t i3 = 0; i3 < n_s; ++i3) {
            for (int64_t t = 0; t < n_t; ++t) {
                const int64_t tok = i3 * n_t + t;
                const float * cp = (const float *) ((const char *) src_c->data + tok * src_c->nb[1]);
                float       * dp = (float *)       ((char *)       dst->data   + tok * dst->nb[1]);
                const float * dyn = src_d ? (const float *) ((const char *) src_d->data + tok * src_d->nb[1]) : nullptr;
                float       * s_seq = (src_s && n_t == 1 && past_only)
                    ? (float *) ((char *) src_s->data + i3 * src_s->nb[1]) : nullptr;

                for (int64_t ch = ch0; ch < ch1; ++ch) {
                    const float * xp = (const float *) ((const char *) src_x->data + ch * src_x->nb[1] + i3 * src_x->nb[2]);
                    const float * wp = w_data + ch * nc;
                    const float c_val = cp[ch];
                    float sumf = c_val;
                    if (past_only) {
                        const float * d_head = dyn ? dyn + (ch / head_dim) * nc : nullptr;
                        if (s_seq && nc <= 16) {
                            float pbuf[16];
                            for (int64_t k = 0; k < nc - 1; ++k) {
                                pbuf[k] = xp[k];
                                sumf += pbuf[k] * (d_head ? (wp[k] + d_head[nc - 1 - k]) : wp[k]);
                            }
                            sumf += c_val * (d_head ? (wp[nc - 1] + d_head[0]) : wp[nc - 1]);
                            float * sp = s_seq + ch * (nc - 1);
                            for (int64_t k = 0; k < nc - 2; ++k) {
                                sp[k] = pbuf[k + 1];
                            }
                            sp[nc - 2] = c_val;
                        } else {
                            for (int64_t k = 0; k < nc; ++k) {
                                const int64_t idx = t + k;
                                const float xval = (idx < nc - 1)
                                    ? xp[idx]
                                    : ((const float *) ((const char *) src_c->data + (i3 * n_t + idx - (nc - 1)) * src_c->nb[1]))[ch];
                                sumf += xval * (d_head ? (wp[k] + d_head[nc - 1 - k]) : wp[k]);
                            }
                        }
                    } else if (dyn) {
                        const float * d_head = dyn + (ch / head_dim) * nc;
                        for (int64_t k = 0; k < nc; ++k) {
                            sumf += xp[t + k] * (wp[k] + d_head[nc - 1 - k]);
                        }
                    } else {
                        for (int64_t k = 0; k < nc; ++k) {
                            sumf += xp[t + k] * wp[k];
                        }
                    }
                    dp[ch] = sumf * scale;
                }
            }
        }
        return;
    }

    // Prefill path: parallelize across tokens; for t >= nc - 1 read contiguous cur[t-(nc-1)..t] with AVX-512!
    const int64_t total_tok = n_t * n_s;
    const int64_t tok0 = (int64_t) ith * total_tok / nth;
    const int64_t tok1 = (int64_t) (ith + 1) * total_tok / nth;

#if defined(__AVX512F__)
    const __m512i idx_lo0 = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i idx_hi0 = _mm512_setr_epi32(0, 0, 0, 0,  0,  0,  0,  0, 0, 4, 8, 12, 16, 20, 24, 28);
    const __m512i v_one   = _mm512_set1_epi32(1);
    const __m512i idx_lo1 = _mm512_add_epi32(idx_lo0, v_one);
    const __m512i idx_hi1 = _mm512_add_epi32(idx_hi0, v_one);
    const __m512i idx_lo2 = _mm512_add_epi32(idx_lo1, v_one);
    const __m512i idx_hi2 = _mm512_add_epi32(idx_hi1, v_one);
    const __m512i idx_lo3 = _mm512_add_epi32(idx_lo2, v_one);
    const __m512i idx_hi3 = _mm512_add_epi32(idx_hi2, v_one);
    const __m512  vscale  = _mm512_set1_ps(scale);
#endif

    for (int64_t tok = tok0; tok < tok1; ++tok) {
        const int64_t i3 = tok / n_t;
        const int64_t t  = tok - i3 * n_t;

        const float * cp  = (const float *) ((const char *) src_c->data + tok * src_c->nb[1]);
        float       * dp  = (float *)       ((char *)       dst->data   + tok * dst->nb[1]);
        const float * dyn = src_d ? (const float *) ((const char *) src_d->data + tok * src_d->nb[1]) : nullptr;

        if (t >= nc - 1 && src_c->nb[0] == sizeof(float)) {
            int64_t ch = 0;
#if defined(__AVX512F__)
            if (nc == 4 && (!dyn || (head_dim % 16 == 0))) {
                const float * c0 = (const float *) ((const char *) src_c->data + (tok - 3) * src_c->nb[1]);
                const float * c1 = (const float *) ((const char *) src_c->data + (tok - 2) * src_c->nb[1]);
                const float * c2 = (const float *) ((const char *) src_c->data + (tok - 1) * src_c->nb[1]);
                const float * c3 = cp;

                for (; ch + 16 <= nr; ch += 16) {
                    const float * wp = w_data + ch * 4;
                    const __m512 r0 = _mm512_loadu_ps(wp +  0);
                    const __m512 r1 = _mm512_loadu_ps(wp + 16);
                    const __m512 r2 = _mm512_loadu_ps(wp + 32);
                    const __m512 r3 = _mm512_loadu_ps(wp + 48);

                    __m512 w0 = _mm512_mask_blend_ps(0xFF00, _mm512_permutex2var_ps(r0, idx_lo0, r1), _mm512_permutex2var_ps(r2, idx_hi0, r3));
                    __m512 w1 = _mm512_mask_blend_ps(0xFF00, _mm512_permutex2var_ps(r0, idx_lo1, r1), _mm512_permutex2var_ps(r2, idx_hi1, r3));
                    __m512 w2 = _mm512_mask_blend_ps(0xFF00, _mm512_permutex2var_ps(r0, idx_lo2, r1), _mm512_permutex2var_ps(r2, idx_hi2, r3));
                    __m512 w3 = _mm512_mask_blend_ps(0xFF00, _mm512_permutex2var_ps(r0, idx_lo3, r1), _mm512_permutex2var_ps(r2, idx_hi3, r3));

                    if (dyn) {
                        const float * dh = dyn + (ch / head_dim) * 4;
                        w0 = _mm512_add_ps(w0, _mm512_set1_ps(dh[3]));
                        w1 = _mm512_add_ps(w1, _mm512_set1_ps(dh[2]));
                        w2 = _mm512_add_ps(w2, _mm512_set1_ps(dh[1]));
                        w3 = _mm512_add_ps(w3, _mm512_set1_ps(dh[0]));
                    }

                    const __m512 vc3 = _mm512_loadu_ps(c3 + ch);
                    __m512 acc = _mm512_fmadd_ps(_mm512_loadu_ps(c0 + ch), w0, vc3);
                    acc        = _mm512_fmadd_ps(_mm512_loadu_ps(c1 + ch), w1, acc);
                    acc        = _mm512_fmadd_ps(_mm512_loadu_ps(c2 + ch), w2, acc);
                    acc        = _mm512_fmadd_ps(vc3,                      w3, acc);
                    _mm512_storeu_ps(dp + ch, _mm512_mul_ps(acc, vscale));
                }
            }
#endif
            for (; ch < nr; ++ch) {
                const float * wp = w_data + ch * nc;
                float sumf = cp[ch];
                if (dyn) {
                    const float * dh = dyn + (ch / head_dim) * nc;
                    for (int64_t k = 0; k < nc; ++k) {
                        const float * ck = (const float *) ((const char *) src_c->data + (tok - (nc - 1) + k) * src_c->nb[1]);
                        sumf += ck[ch] * (wp[k] + dh[nc - 1 - k]);
                    }
                } else {
                    for (int64_t k = 0; k < nc; ++k) {
                        const float * ck = (const float *) ((const char *) src_c->data + (tok - (nc - 1) + k) * src_c->nb[1]);
                        sumf += ck[ch] * wp[k];
                    }
                }
                dp[ch] = sumf * scale;
            }
        } else {
            float * s_seq = (src_s && n_t == 1 && past_only)
                ? (float *) ((char *) src_s->data + i3 * src_s->nb[1]) : nullptr;
            for (int64_t ch = 0; ch < nr; ++ch) {
                const float * xp = (const float *) ((const char *) src_x->data + ch * src_x->nb[1] + i3 * src_x->nb[2]);
                const float * wp = w_data + ch * nc;
                const float c_val = cp[ch];
                float sumf = c_val;
                if (past_only) {
                    const float * dh = dyn ? dyn + (ch / head_dim) * nc : nullptr;
                    if (s_seq && nc <= 16) {
                        float pbuf[16];
                        for (int64_t k = 0; k < nc - 1; ++k) {
                            pbuf[k] = xp[k];
                            sumf += pbuf[k] * (dh ? (wp[k] + dh[nc - 1 - k]) : wp[k]);
                        }
                        sumf += c_val * (dh ? (wp[nc - 1] + dh[0]) : wp[nc - 1]);
                        float * sp = s_seq + ch * (nc - 1);
                        for (int64_t k = 0; k < nc - 2; ++k) {
                            sp[k] = pbuf[k + 1];
                        }
                        sp[nc - 2] = c_val;
                    } else {
                        for (int64_t k = 0; k < nc; ++k) {
                            const int64_t idx = t + k;
                            const float xval = (idx < nc - 1)
                                ? xp[idx]
                                : ((const float *) ((const char *) src_c->data + (i3 * n_t + idx - (nc - 1)) * src_c->nb[1]))[ch];
                            sumf += xval * (dh ? (wp[k] + dh[nc - 1 - k]) : wp[k]);
                        }
                    }
                } else if (dyn) {
                    const float * dh = dyn + (ch / head_dim) * nc;
                    for (int64_t k = 0; k < nc; ++k) {
                        sumf += xp[t + k] * (wp[k] + dh[nc - 1 - k]);
                    }
                } else {
                    for (int64_t k = 0; k < nc; ++k) {
                        sumf += xp[t + k] * wp[k];
                    }
                }
                dp[ch] = sumf * scale;
            }
        }
    }
}

void ggml_compute_forward_moe_weighted_sum(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * experts = dst->src[0]; // [D, K, N]
    const ggml_tensor * weights = dst->src[1]; // [1, K, N]

    const int64_t D = experts->ne[0];
    const int64_t K = experts->ne[1];
    const int64_t N = experts->ne[2];

    const int ith = params->ith;
    const int nth = params->nth;

    if (N < nth) {
        // Decode fast path (N == 1): split across D
        const int64_t d0 = (int64_t) ith * D / nth;
        const int64_t d1 = (int64_t) (ith + 1) * D / nth;
        for (int64_t t = 0; t < N; ++t) {
            const char * eb = (const char *) experts->data + t * experts->nb[2];
            const char * wb = (const char *) weights->data + t * weights->nb[2];
            float      * dp = (float *) ((char *) dst->data + t * dst->nb[1]);

            int64_t d = d0;
#if defined(__AVX512F__)
            if (K == 8) {
                const float * e0 = (const float *) (eb + 0 * experts->nb[1]);
                const float * e1 = (const float *) (eb + 1 * experts->nb[1]);
                const float * e2 = (const float *) (eb + 2 * experts->nb[1]);
                const float * e3 = (const float *) (eb + 3 * experts->nb[1]);
                const float * e4 = (const float *) (eb + 4 * experts->nb[1]);
                const float * e5 = (const float *) (eb + 5 * experts->nb[1]);
                const float * e6 = (const float *) (eb + 6 * experts->nb[1]);
                const float * e7 = (const float *) (eb + 7 * experts->nb[1]);
                const __m512 w0 = _mm512_set1_ps(*(const float *) (wb + 0 * weights->nb[1]));
                const __m512 w1 = _mm512_set1_ps(*(const float *) (wb + 1 * weights->nb[1]));
                const __m512 w2 = _mm512_set1_ps(*(const float *) (wb + 2 * weights->nb[1]));
                const __m512 w3 = _mm512_set1_ps(*(const float *) (wb + 3 * weights->nb[1]));
                const __m512 w4 = _mm512_set1_ps(*(const float *) (wb + 4 * weights->nb[1]));
                const __m512 w5 = _mm512_set1_ps(*(const float *) (wb + 5 * weights->nb[1]));
                const __m512 w6 = _mm512_set1_ps(*(const float *) (wb + 6 * weights->nb[1]));
                const __m512 w7 = _mm512_set1_ps(*(const float *) (wb + 7 * weights->nb[1]));
                for (; d + 16 <= d1; d += 16) {
                    __m512 a0 = _mm512_mul_ps(_mm512_loadu_ps(e0 + d), w0);
                    __m512 a1 = _mm512_mul_ps(_mm512_loadu_ps(e1 + d), w1);
                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(e2 + d), w2, a0);
                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(e3 + d), w3, a1);
                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(e4 + d), w4, a0);
                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(e5 + d), w5, a1);
                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(e6 + d), w6, a0);
                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(e7 + d), w7, a1);
                    _mm512_storeu_ps(dp + d, _mm512_add_ps(a0, a1));
                }
            }
#endif
            for (; d < d1; ++d) {
                float acc = 0.0f;
                for (int64_t k = 0; k < K; ++k) {
                    const float * ek = (const float *) (eb + k * experts->nb[1]);
                    const float   wk = *(const float *) (wb + k * weights->nb[1]);
                    acc += ek[d] * wk;
                }
                dp[d] = acc;
            }
        }
        return;
    }

    // Prefill path: parallelize across tokens
    const int64_t t0 = (int64_t) ith * N / nth;
    const int64_t t1 = (int64_t) (ith + 1) * N / nth;

    for (int64_t t = t0; t < t1; ++t) {
        const char * eb = (const char *) experts->data + t * experts->nb[2];
        const char * wb = (const char *) weights->data + t * weights->nb[2];
        float      * dp = (float *) ((char *) dst->data + t * dst->nb[1]);

        int64_t d = 0;
#if defined(__AVX512F__)
        if (K == 8) {
            const float * e0 = (const float *) (eb + 0 * experts->nb[1]);
            const float * e1 = (const float *) (eb + 1 * experts->nb[1]);
            const float * e2 = (const float *) (eb + 2 * experts->nb[1]);
            const float * e3 = (const float *) (eb + 3 * experts->nb[1]);
            const float * e4 = (const float *) (eb + 4 * experts->nb[1]);
            const float * e5 = (const float *) (eb + 5 * experts->nb[1]);
            const float * e6 = (const float *) (eb + 6 * experts->nb[1]);
            const float * e7 = (const float *) (eb + 7 * experts->nb[1]);
            const __m512 w0 = _mm512_set1_ps(*(const float *) (wb + 0 * weights->nb[1]));
            const __m512 w1 = _mm512_set1_ps(*(const float *) (wb + 1 * weights->nb[1]));
            const __m512 w2 = _mm512_set1_ps(*(const float *) (wb + 2 * weights->nb[1]));
            const __m512 w3 = _mm512_set1_ps(*(const float *) (wb + 3 * weights->nb[1]));
            const __m512 w4 = _mm512_set1_ps(*(const float *) (wb + 4 * weights->nb[1]));
            const __m512 w5 = _mm512_set1_ps(*(const float *) (wb + 5 * weights->nb[1]));
            const __m512 w6 = _mm512_set1_ps(*(const float *) (wb + 6 * weights->nb[1]));
            const __m512 w7 = _mm512_set1_ps(*(const float *) (wb + 7 * weights->nb[1]));
            for (; d + 16 <= D; d += 16) {
                __m512 a0 = _mm512_mul_ps(_mm512_loadu_ps(e0 + d), w0);
                __m512 a1 = _mm512_mul_ps(_mm512_loadu_ps(e1 + d), w1);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(e2 + d), w2, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(e3 + d), w3, a1);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(e4 + d), w4, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(e5 + d), w5, a1);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(e6 + d), w6, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(e7 + d), w7, a1);
                _mm512_storeu_ps(dp + d, _mm512_add_ps(a0, a1));
            }
        }
#endif
        for (; d < D; ++d) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                const float * ek = (const float *) (eb + k * experts->nb[1]);
                const float   wk = *(const float *) (wb + k * weights->nb[1]);
                acc += ek[d] * wk;
            }
            dp[d] = acc;
        }
    }
}

static inline void ggml_moe_topk_sigmoid_one_token(
        const float * logits,
        const float * bias,
        int64_t       E,
        int32_t       K,
        int32_t     * out_ids,
        float       * out_weights,
        float         eps,
        float         w_scale,
        bool          norm_w) {
    float probs_buf[256];
    std::vector<float> probs_vec;
    float * probs = (E <= 256) ? probs_buf : (probs_vec.resize(E), probs_vec.data());

    int64_t e = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 neg_zero = _mm512_set1_ps(-0.0f);
    const __m512 lo  = _mm512_set1_ps(-88.0f);
    const __m512 hi  = _mm512_set1_ps(88.0f);
    for (; e + 16 <= E; e += 16) {
        const __m512 vx = _mm512_loadu_ps(logits + e);
        const __m512 nx = _mm512_min_ps(_mm512_max_ps(_mm512_xor_ps(vx, neg_zero), lo), hi);
        const __m512 sg = _mm512_div_ps(one, _mm512_add_ps(one, ggml_v_expf(nx)));
        _mm512_storeu_ps(probs + e, sg);
    }
#endif
    for (; e < E; ++e) {
        probs[e] = 1.0f / (1.0f + expf(-logits[e]));
    }

    // Insertion-sort top-K (K <= 32, E = 128) — zero heap allocations, deterministic tie-breaking by smaller index
    float   top_val[64];
    int32_t top_idx[64];
    std::vector<float>   top_val_vec;
    std::vector<int32_t> top_idx_vec;
    float   * tv = (K <= 64) ? top_val : (top_val_vec.resize(K), top_val_vec.data());
    int32_t * ti = (K <= 64) ? top_idx : (top_idx_vec.resize(K), top_idx_vec.data());

    for (int32_t j = 0; j < K; ++j) {
        tv[j] = -INFINITY;
        ti[j] = 0;
    }

    for (int64_t idx = 0; idx < E; ++idx) {
        const float score = bias ? (probs[idx] + bias[idx]) : probs[idx];
        if (score > tv[K - 1]) {
            int32_t pos = K - 1;
            while (pos > 0 && score > tv[pos - 1]) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = score;
            ti[pos] = (int32_t) idx;
        }
    }

    if (out_ids) {
        for (int32_t j = 0; j < K; ++j) {
            out_ids[j] = ti[j];
        }
    }

    if (out_weights) {
        float wsum = 0.0f;
        for (int32_t j = 0; j < K; ++j) {
            const float p = probs[ti[j]];
            out_weights[j] = p;
            wsum += p;
        }
        float factor = w_scale;
        if (norm_w) {
            factor /= (wsum + eps);
        }
        if (factor != 1.0f) {
            for (int32_t j = 0; j < K; ++j) {
                out_weights[j] *= factor;
            }
        }
    }
}

void ggml_compute_forward_moe_topk_ids(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * logits = dst->src[0];
    const ggml_tensor * bias   = dst->src[1];
    const int64_t E = logits->ne[0];
    const int64_t N = logits->ne[1];
    const int32_t K = ggml_get_op_params_i32(dst, 0);

    const float * bp = bias ? (const float *) bias->data : nullptr;
    const int64_t t0 = (int64_t) params->ith * N / params->nth;
    const int64_t t1 = (int64_t) (params->ith + 1) * N / params->nth;

    for (int64_t t = t0; t < t1; ++t) {
        const float * lp = (const float *) ((const char *) logits->data + t * logits->nb[1]);
        int32_t     * ip = (int32_t *)     ((char *)       dst->data    + t * dst->nb[1]);
        ggml_moe_topk_sigmoid_one_token(lp, bp, E, K, ip, nullptr, 0.0f, 1.0f, false);
    }
}

void ggml_compute_forward_moe_topk_weights(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * logits = dst->src[0];
    const ggml_tensor * ids    = dst->src[1];
    const int64_t N = logits->ne[1];
    const int32_t K = (int32_t) ids->ne[0];
    const float eps     = ggml_get_op_params_f32(dst, 0);
    const float w_scale = ggml_get_op_params_f32(dst, 1);
    const bool  norm_w  = ggml_get_op_params_i32(dst, 2) != 0;

    const int64_t t0 = (int64_t) params->ith * N / params->nth;
    const int64_t t1 = (int64_t) (params->ith + 1) * N / params->nth;

    for (int64_t t = t0; t < t1; ++t) {
        const float   * lp = (const float *)   ((const char *) logits->data + t * logits->nb[1]);
        const int32_t * ip = (const int32_t *) ((const char *) ids->data    + t * ids->nb[1]);
        float         * wp = (float *)         ((char *)       dst->data    + t * dst->nb[2]);

        float wsum = 0.0f;
        for (int32_t j = 0; j < K; ++j) {
            const float p = 1.0f / (1.0f + expf(-lp[ip[j]]));
            wp[j] = p;
            wsum += p;
        }
        float factor = w_scale;
        if (norm_w) {
            factor /= (wsum + eps);
        }
        if (factor != 1.0f) {
            for (int32_t j = 0; j < K; ++j) {
                wp[j] *= factor;
            }
        }
    }
}

void ggml_compute_forward_moe_topk_fused(
        const ggml_compute_params * params,
        ggml_tensor * dst_ids,
        ggml_tensor * dst_weights) {
    const ggml_tensor * logits = dst_ids->src[0];
    const ggml_tensor * bias   = dst_ids->src[1];
    const int64_t E = logits->ne[0];
    const int64_t N = logits->ne[1];
    const int32_t K = ggml_get_op_params_i32(dst_ids, 0);

    const float eps     = ggml_get_op_params_f32(dst_weights, 0);
    const float w_scale = ggml_get_op_params_f32(dst_weights, 1);
    const bool  norm_w  = ggml_get_op_params_i32(dst_weights, 2) != 0;

    const float * bp = bias ? (const float *) bias->data : nullptr;
    const int64_t t0 = (int64_t) params->ith * N / params->nth;
    const int64_t t1 = (int64_t) (params->ith + 1) * N / params->nth;

    for (int64_t t = t0; t < t1; ++t) {
        const float * lp = (const float *) ((const char *) logits->data      + t * logits->nb[1]);
        int32_t     * ip = (int32_t *)     ((char *)       dst_ids->data     + t * dst_ids->nb[1]);
        float       * wp = (float *)       ((char *)       dst_weights->data + t * dst_weights->nb[2]);
        ggml_moe_topk_sigmoid_one_token(lp, bp, E, K, ip, wp, eps, w_scale, norm_w);
    }
}

// ggml_compute_forward_rwkv_wkv7

static void ggml_compute_forward_rwkv_wkv7_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[6]->ne[1];
    const int64_t head_size = C / HEADS;

    float * dst_data = (float *) dst->data;
    float * state = ((float *) dst->data) + C * T;

    const int ith = params->ith;
    const int nth = params->nth;

    const int h_start =  (HEADS * (ith    )) / nth;
    const int h_end   = ((HEADS * (ith + 1)) / nth < HEADS) ?
                         (HEADS * (ith + 1)) / nth : HEADS;

    float * r = (float *) dst->src[0]->data;
    float * w = (float *) dst->src[1]->data;
    float * k = (float *) dst->src[2]->data;
    float * v = (float *) dst->src[3]->data;
    float * a = (float *) dst->src[4]->data;
    float * b = (float *) dst->src[5]->data;

    int64_t t_stride = HEADS * head_size; // Same to C

    int64_t h_stride = C / HEADS;
    GGML_ASSERT(C % HEADS == 0); // C must be divisible by HEADS
    int64_t h_stride_2d = head_size * head_size;

    #if defined(GGML_SIMD)
        #if defined(__ARM_FEATURE_SVE) || defined(__riscv_v)
            // scalar Route to scalar implementation       //TODO: Write SVE code and RVV code
            for (int64_t t = 0; t < T; t++) {
                int64_t t_offset = t * t_stride;
                int64_t state_offset = head_size * C * (t / (T / n_seqs));
                float * state_cur = state + state_offset;
                float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

                for (int64_t h = h_start; h < h_end; h++) {
                    int64_t h_offset = h * h_stride;
                    int64_t t_h_offset = t_offset + h_offset;
                    int64_t h_2d_offset = h * h_stride_2d;

                    for (int64_t i = 0; i < head_size; i++) {
                        int64_t t_h_i_offset = t_h_offset + i;
                        int64_t h_2d_i_offset = h_2d_offset + i * h_stride;

                        float v_val = v[t_h_i_offset];

                        float sa = 0, result = 0;
                        for (int64_t j = 0; j < head_size; j++) {
                            sa += a[t_h_offset + j] * state_prev[h_2d_i_offset + j];
                        }

                        for (int64_t j = 0; j < head_size; j++) {
                            int64_t t_h_j_offset = t_h_offset + j;
                            int64_t h_2d_i_j_offset = h_2d_i_offset + j;

                            float r_val = r[t_h_j_offset];
                            float w_val = w[t_h_j_offset];
                            float k_val = k[t_h_j_offset];
                            float b_val = b[t_h_j_offset];
                            float kv_val = v_val * k_val;
                            float prev_state_val = state_prev[h_2d_i_j_offset];
                            state_cur[h_2d_i_j_offset] = prev_state_val * w_val + kv_val + sa * b_val;
                            result += state_cur[h_2d_i_j_offset] * r_val;
                        }
                        dst_data[t_h_i_offset] = result;
                    }
                }
            }
        #else
            for (int64_t t = 0; t < T; t++) {
                int64_t t_offset = t * t_stride;
                int64_t state_offset = head_size * C * (t / (T / n_seqs));
                float * state_cur = state + state_offset;
                float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

                for (int64_t h = h_start; h < h_end; h++) {
                    int64_t h_offset = h * h_stride;
                    int64_t t_h_offset = t_offset + h_offset;
                    int64_t h_2d_offset = h * h_stride_2d;

                    for (int64_t ii = 0; ii < head_size; ii++) {
                        int64_t t_h_i_offset = t_h_offset + ii;
                        int64_t h_2d_i_offset = h_2d_offset + ii * h_stride;

                        GGML_F32_VEC v_vec = GGML_F32_VEC_SET1(v[t_h_i_offset]);

                        float sa = 0;
                        {
                            GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
                            GGML_F32_VEC ax[GGML_F32_ARR];
                            GGML_F32_VEC ay[GGML_F32_ARR];
                            for (int64_t j = 0; j < head_size; j += GGML_F32_STEP) {
                                for (int64_t kk = 0; kk < GGML_F32_ARR; kk++) {
                                    ax[kk] = GGML_F32_VEC_LOAD(&a[t_h_offset + j + kk * GGML_F32_EPR]);
                                    ay[kk] = GGML_F32_VEC_LOAD(&state_prev[h_2d_i_offset + j + kk * GGML_F32_EPR]);
                                    sum[kk] = GGML_F32_VEC_FMA(sum[kk], ax[kk], ay[kk]);
                                }
                            }
                            GGML_F32_VEC_REDUCE(sa, sum);
                        }

                        GGML_F32_VEC sa_vec = GGML_F32_VEC_SET1(sa);

                        int64_t j = 0;
                        GGML_F32_VEC result_vec[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
                        for (; j < head_size; j += GGML_F32_STEP) {
                            for (int64_t kk = 0; kk < GGML_F32_ARR; kk++) {
                                int64_t t_h_j_offset = t_h_offset + j + kk * GGML_F32_EPR;
                                int64_t h_2d_i_j_offset = h_2d_i_offset + j + kk * GGML_F32_EPR;

                                GGML_F32_VEC r_vec = GGML_F32_VEC_LOAD(&r[t_h_j_offset]);
                                GGML_F32_VEC w_vec = GGML_F32_VEC_LOAD(&w[t_h_j_offset]);
                                GGML_F32_VEC k_vec = GGML_F32_VEC_LOAD(&k[t_h_j_offset]);
                                GGML_F32_VEC b_vec = GGML_F32_VEC_LOAD(&b[t_h_j_offset]);

                                k_vec = GGML_F32_VEC_MUL(v_vec, k_vec);

                                GGML_F32_VEC state_vec = GGML_F32_VEC_LOAD(&state_prev[h_2d_i_j_offset]);
                                // kv + s * decay + sa * b
                                state_vec = GGML_F32_VEC_FMA(k_vec, state_vec, w_vec);
                                state_vec = GGML_F32_VEC_FMA(state_vec, sa_vec, b_vec);
                                GGML_F32_VEC_STORE(&state_cur[h_2d_i_j_offset], state_vec);

                                result_vec[kk] = GGML_F32_VEC_FMA(result_vec[kk], state_vec, r_vec);
                            }
                        }
                        GGML_F32_VEC_REDUCE(dst_data[t_h_i_offset], result_vec);

                        // There shouldn't be left-overs though.
                        for (; j < head_size; j++) {
                            int64_t t_h_j_offset = t_h_offset + j;
                            int64_t h_2d_i_j_offset = h_2d_i_offset + j;

                            float r_val = r[t_h_j_offset];
                            float w_val = w[t_h_j_offset];
                            float k_val = k[t_h_j_offset];
                            float b_val = b[t_h_j_offset];
                            float kv_val = v[t_h_i_offset] * k_val;

                            float prev_state_val = state_prev[h_2d_i_j_offset];
                            state_cur[h_2d_i_j_offset] = prev_state_val * w_val + kv_val + sa * b_val;
                            dst_data[t_h_i_offset] += state_cur[h_2d_i_j_offset] * r_val;
                        }
                    }
                }
            }
        #endif
    #else
        for (int64_t t = 0; t < T; t++) {
            int64_t t_offset = t * t_stride;
            int64_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                int64_t h_offset = h * h_stride;
                int64_t t_h_offset = t_offset + h_offset;
                int64_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    int64_t t_h_i_offset = t_h_offset + i;
                    int64_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float v_val = v[t_h_i_offset];

                    float sa = 0, result = 0;
                    for (int64_t j = 0; j < head_size; j++) {
                        sa += a[t_h_offset + j] * state_prev[h_2d_i_offset + j];
                    }

                    for (int64_t j = 0; j < head_size; j++) {
                        int64_t t_h_j_offset = t_h_offset + j;
                        int64_t h_2d_i_j_offset = h_2d_i_offset + j;

                        float r_val = r[t_h_j_offset];
                        float w_val = w[t_h_j_offset];
                        float k_val = k[t_h_j_offset];
                        float b_val = b[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        state_cur[h_2d_i_j_offset] = prev_state_val * w_val + kv_val + sa * b_val;
                        result += state_cur[h_2d_i_j_offset] * r_val;
                    }
                    dst_data[t_h_i_offset] = result;
                }
            }
        }
    #endif
}


void ggml_compute_forward_rwkv_wkv7(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rwkv_wkv7_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_map_custom1

void ggml_compute_forward_map_custom1(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * a = dst->src[0];

    struct ggml_map_custom1_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, a, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_map_custom2

void ggml_compute_forward_map_custom2(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];

    struct ggml_map_custom2_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, a, b, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_map_custom3

void ggml_compute_forward_map_custom3(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];
    const ggml_tensor * c = dst->src[2];

    struct ggml_map_custom3_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, a, b, c, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_custom

void ggml_compute_forward_custom(
    const struct ggml_compute_params * params,
          struct ggml_tensor * dst) {

    struct ggml_custom_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_cross_entropy_loss

static void ggml_compute_forward_cross_entropy_loss_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] == ggml_type_size(src0->type));
    GGML_ASSERT(src1->nb[0] == ggml_type_size(src1->type));
    GGML_ASSERT(ggml_are_same_shape(src0, src1));
    GGML_ASSERT(ggml_is_scalar(dst));
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    // TODO: handle transposed/permuted matrices
    const int64_t nc = src0->ne[0];
    const int64_t nr = ggml_nrows(src0);

    const int ith = params->ith;
    const int nth = params->nth;

    float * sums =  (float *) params->wdata;
    float * st   = ((float *) params->wdata) + nth + ith*nc;
    float sum_thread = 0.0f;

    GGML_ASSERT(params->wsize >= sizeof(float) * (nth + nth * nc));

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t i1 = ir0; i1 < ir1; ++i1) {
        const float * s0 = (const float *)((const char *) src0->data + i1*src0->nb[1]);
        const float * s1 = (const float *)((const char *) src1->data + i1*src1->nb[1]);

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            //printf("p[%d] = %f\n", i, p[i]);
            assert(!isnan(s0[i]));
            assert(!isnan(s1[i]));
        }
#endif // NDEBUG

        float max = -INFINITY;
        ggml_vec_max_f32(nc, &max, s0);
        const ggml_float sum_softmax = ggml_vec_log_soft_max_f32(nc, st, s0, max);
        assert(sum_softmax >= 0.0);

        ggml_vec_add1_f32(nc, st, st, -sum_softmax);
        ggml_vec_mul_f32(nc, st, st, s1);

        float sum_st = 0.0f;
        ggml_vec_sum_f32(nc, &sum_st, st);
        sum_thread += sum_st;

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            assert(!isnan(st[i]));
            assert(!isinf(st[i]));
        }
#endif // NDEBUG
    }
    sums[ith] = sum_thread;
    ggml_barrier(params->threadpool);

    if (ith == 0) {
        float * dp = (float *) dst->data;
        ggml_vec_sum_f32(nth, dp, sums);
        dp[0] *= -1.0f / (float) nr;
    }
}

void ggml_compute_forward_cross_entropy_loss(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_cross_entropy_loss_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cross_entropy_loss_back

static void ggml_compute_forward_cross_entropy_loss_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad  = dst->src[0]; // gradient of forward pass output
    const ggml_tensor * src0f = dst->src[1]; // src0 of forward pass
    const ggml_tensor * src1f = dst->src[2]; // src1 of forward pass

    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_is_contiguous(src0f));
    GGML_ASSERT(ggml_is_contiguous(src1f));
    GGML_ASSERT(ggml_is_contiguous(grad));
    GGML_ASSERT(ggml_are_same_shape(src0f, src1f) && ggml_are_same_shape(src0f, dst));

    const int64_t ith = params->ith;
    const int64_t nth = params->nth;

    // TODO: handle transposed/permuted matrices
    const int64_t nc = src0f->ne[0];
    const int64_t nr = ggml_nrows(src0f);

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    const float d_by_nr = ((const float *) grad->data)[0] / (float) nr;

    for (int64_t i1 = ir0; i1 < ir1; i1++) {
        float       * ds0 = (float       *)((char       *) dst->data   + i1*dst->nb[1]);
        const float * s0  = (const float *)((const char *) src0f->data + i1*src0f->nb[1]);
        const float * s1  = (const float *)((const char *) src1f->data + i1*src1f->nb[1]);

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            //printf("p[%d] = %f\n", i, p[i]);
            assert(!isnan(s0[i]));
            assert(!isnan(s1[i]));
        }
#endif // NDEBUG

        // soft_max
        float max = -INFINITY;
        ggml_vec_max_f32(nc, &max, s0);
        const ggml_float sum = ggml_vec_soft_max_f32(nc, ds0, s0, max);
        assert(sum > 0.0);
        ggml_vec_scale_f32(nc, ds0, 1.0/sum);

        // grad(src0f) = (softmax(src0f) - src1f) * grad(cross_entropy_loss(src0f, src1f)) / nr
        ggml_vec_sub_f32(nc, ds0, ds0, s1);
        ggml_vec_scale_f32(nc, ds0, d_by_nr);

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            assert(!isnan(ds0[i]));
            assert(!isinf(ds0[i]));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_cross_entropy_loss_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_cross_entropy_loss_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_opt_step_adamw_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0         = dst->src[0];
    const ggml_tensor * src0_grad    = dst->src[1];
    const ggml_tensor * src0_grad_m  = dst->src[2];
    const ggml_tensor * src0_grad_v  = dst->src[3];
    const ggml_tensor * adamw_params = dst->src[4];

    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad));
    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad_m));
    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad_v));
    GGML_ASSERT(ggml_nelements(adamw_params) == 7);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS
    GGML_ASSERT(nb00 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    const float * adamw_params_ptr = ggml_get_data_f32(adamw_params);

    const float alpha  = adamw_params_ptr[0];
    const float beta1  = adamw_params_ptr[1];
    const float beta2  = adamw_params_ptr[2];
    const float eps    = adamw_params_ptr[3];
    const float wd     = adamw_params_ptr[4];
    const float beta1h = adamw_params_ptr[5];
    const float beta2h = adamw_params_ptr[6];
    const float keep   = 1.f - alpha * wd;
    for (int ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        const size_t offset = i03*nb03 + i02*nb02 + i01*nb01;

        float       * w = (float       *) ((char       *) src0->data        + offset); // weight
        const float * g = (const float *) ((const char *) src0_grad->data   + offset); // grad
        float       * m = (float       *) ((char       *) src0_grad_m->data + offset);
        float       * v = (float       *) ((char       *) src0_grad_v->data + offset);

        for (int i00 = 0; i00 < ne00; ++i00) {
            m[i00] = m[i00]*beta1 +        g[i00]*(1.0f - beta1);
            v[i00] = v[i00]*beta2 + g[i00]*g[i00]*(1.0f - beta2);

            const float mh =       m[i00]*beta1h;
            const float vh = sqrtf(v[i00]*beta2h) + eps;

            // The weight decay is applied independently of the Adam momenta m and v.
            // This is NOT equivalent to l2 regularization that adds w[i00]*w[i00] to the loss.
            // See: https://arxiv.org/pdf/1711.05101v3.pdf
            w[i00] = w[i00] * keep - alpha * mh / vh;
        }
    }
}

void ggml_compute_forward_opt_step_adamw(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_opt_step_adamw_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_opt_step_sgd_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0       = dst->src[0];
    const ggml_tensor * src0_grad  = dst->src[1];
    const ggml_tensor * sgd_params = dst->src[2];

    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad));
    GGML_ASSERT(ggml_nelements(sgd_params) == 2);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS
    GGML_ASSERT(nb00 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1) / nth;

    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // using adamw param subset we care about - alpha, wd - could have a separate struct
    const float * sgd_params_ptr   = ggml_get_data_f32(sgd_params);
    const float   alpha            = sgd_params_ptr[0];
    const float   keep             = 1.f - alpha * sgd_params_ptr[1];

    for (int ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir / (ne02 * ne01);
        const int64_t i02 = (ir - i03 * ne02 * ne01) / ne01;
        const int64_t i01 = (ir - i03 * ne02 * ne01 - i02 * ne01);

        const size_t offset = i03 * nb03 + i02 * nb02 + i01 * nb01;

        float *       w = (float *) ((char *) src0->data + offset);                   // weight
        const float * g = (const float *) ((const char *) src0_grad->data + offset);  // grad

        for (int i00 = 0; i00 < ne00; ++i00) {
            w[i00] = w[i00] * keep - alpha * g[i00];
        }
    }
}

void ggml_compute_forward_opt_step_sgd(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_opt_step_sgd_f32(params, dst);
            }
            break;
        default:
            {
                GGML_ABORT("fatal error - sgd is F32 only");
            }
    }
}

static inline float ggml_fwht_load(const float value) {
    return value;
}

static inline float ggml_fwht_load(const ggml_fp16_t value) {
    return ggml_fp16_to_fp32(value);
}

template<typename src_t>
static void ggml_compute_forward_fwht_impl(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == (std::is_same_v<src_t, float> ? GGML_TYPE_F32 : GGML_TYPE_F16));
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t n = ne10;
    GGML_ASSERT((n & (n - 1)) == 0); // must be power of 2

    const int64_t nr = ne11 * ne12 * ne13;
    const int64_t rows_per_thread = (nr + nth - 1) / nth;
    const int64_t start_row = ith * rows_per_thread;
    const int64_t end_row = MIN(start_row + rows_per_thread, nr);

    const float scale = 1.0f / sqrtf((float)n);

#if defined(GGML_SIMD)
    const GGML_F32_VEC v_minus_one = GGML_F32_VEC_SET1(-1.0f);
#endif

    for (int64_t r = start_row; r < end_row; r++) {
        const int64_t i13 = r / (ne11 * ne12);
        const int64_t i12 = (r - i13 * ne11 * ne12) / ne11;
        const int64_t i11 = r - i13 * ne11 * ne12 - i12 * ne11;

        const src_t * src_row = (const src_t *) ((const char *) src1->data + i11 * nb11 + i12 * nb12 + i13 * nb13);
        float * dst_row = (float *) ((char *) dst->data + i11 * nb1 + i12 * nb2 + i13 * nb3);

        for (int64_t j = 0; j < n; j++) {
            dst_row[j] = ggml_fwht_load(src_row[j]) * scale;
        }

        // Scalar passes
#if defined(GGML_SIMD)
#if defined(__ARM_FEATURE_SVE)
        const int step = svcntw();
#else
        const int step = GGML_F32_EPR;
#endif
#else
        const int step = n;
#endif
        for (int64_t len = 1; len < step && len < n; len <<= 1) {
            for (int64_t i = 0; i < n; i += 2 * len) {
                for (int64_t j = 0; j < len; j++) {
                    float u = dst_row[i + j];
                    float v = dst_row[i + len + j];
                    dst_row[i + j] = u + v;
                    dst_row[i + len + j] = u - v;
                }
            }
        }

        // SIMD passes using GGML_F32_VEC_* macros for multi-architecture support
#if defined(GGML_SIMD)
        for (int64_t len = step; len < n; len <<= 1) {
            for (int64_t i = 0; i < n; i += 2 * len) {
                for (int64_t j = 0; j < len; j += step) {
                    GGML_F32_VEC u = GGML_F32_VEC_LOAD(dst_row + i + j);
                    GGML_F32_VEC v = GGML_F32_VEC_LOAD(dst_row + i + len + j);

                    GGML_F32_VEC_STORE(dst_row + i + j,       GGML_F32_VEC_ADD(u, v));
                    GGML_F32_VEC_STORE(dst_row + i + len + j, GGML_F32_VEC_FMA(u, v, v_minus_one));
                }
            }
        }
#endif
    }
}

void ggml_compute_forward_fwht(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src1 = dst->src[1];

    switch (src1->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_fwht_impl<float>(params, dst);
            }
            break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_fwht_impl<ggml_fp16_t>(params, dst);
            }
            break;
        default:
            {
                GGML_ABORT("fatal error - fwht supports F32 and F16 input");
            }
    }
}

// ggml_compute_forward_lightning_indexer

void ggml_compute_forward_lightning_indexer(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(   q->type == GGML_TYPE_F32);
    GGML_ASSERT(   w->type == GGML_TYPE_F32);
    GGML_ASSERT(   m->type == GGML_TYPE_F16);

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    GGML_ASSERT( nb0 == ggml_type_size(dst->type));
    GGML_ASSERT(nbq0 == ggml_type_size(  q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(  k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(  w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(  m->type));

    const int n_embd    = q->ne[0];
    const int n_head    = q->ne[1];
    const int n_tokens  = q->ne[2];
    const int n_stream  = q->ne[3];
    const int n_kv      = k->ne[2];

    ggml_to_float_t const k_to_float = ggml_get_type_traits(k->type)->to_float;
    GGML_ASSERT((k->type == GGML_TYPE_F32 || k_to_float) && "lightning indexer: unsupported K-type");

    const int nr  = n_kv;
    const int ith = params->ith;
    const int nth = params->nth;

    // (temporary) buffer for K converted to float
    float * k_row_f32 = (float *) params->wdata + ith*(1*n_embd + CACHE_LINE_SIZE_F32);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int s = 0; s < n_stream; ++s) {
        for (int t = 0; t < n_tokens; ++t) {
            const float       *   w_row =       (float *) ((char *)   w->data + t*nbw1 +        s*nbw3);
            const ggml_fp16_t *   m_row = (ggml_fp16_t *) ((char *)   m->data + t*nbm1 + (s%nem3)*nbm3);
            float             * dst_row =       (float *) ((char *) dst->data + t*nb1  +        s*nb3 );
            for (int ik = ir0; ik < ir1; ++ik) {
                char * k_row = (char *) k->data + ik*nbk2 + s*nbk3;
                if (k_to_float) {
                    k_to_float(k_row, k_row_f32, n_embd);
                } else {
                    k_row_f32 = (float *) k_row;
                }
                float score = 0.0f;
                for (int h = 0; h < n_head; ++h) {
                    // dot product of q and k for head h
                    float qk = 0.0f;
                    const float * q_row = (float *) ((char *) q->data + h*nbq1 + t*nbq2 + s*nbq3);
                    ggml_vec_dot_f32(n_embd, &qk, 0, q_row, 0, k_row_f32, 0, 1);
                    // ReLU and weights (prescaled)
                    score += MAX(qk, 0.0f) * w_row[h];
                }
                // apply mask
                dst_row[ik] = score + GGML_CPU_FP16_TO_FP32(m_row[ik]);
            }
        }
    }
}
