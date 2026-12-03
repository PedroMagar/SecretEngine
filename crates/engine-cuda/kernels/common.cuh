#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define WARP_SIZE 32

struct SeqStepDesc {
    int32_t token_id;
    int32_t pos;
    int32_t seq_slot;     // Índice da page_table da sequência
    int32_t gdn_slot;     // Slot de estado recorrente GDN da sequência
    float rope_scale;     // 1.0 (256k), 2.0 (512k), até 4.0 (1M)
    int32_t seq_step;
};

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ void unpack_u4x8_to_f32(
    uint32_t packed,
    float scale,
    float zero,
    float out[8]
) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t q = (packed >> (i * 4)) & 0x0Fu;
        out[i] = (static_cast<float>(q) - zero) * scale;
    }
}