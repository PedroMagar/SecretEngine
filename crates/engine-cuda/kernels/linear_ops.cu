#include "common.cuh"

// Copia o embedding do token atual na VRAM lendo step->token_id (compatível com CUDA Graph)
__global__ void embed_lookup_bf16_kernel(
    const StepParams* __restrict__ step,
    const __nv_bfloat16* __restrict__ embed_table,
    __nv_bfloat16* __restrict__ out_hidden,
    int hidden_size,
    int vocab_size
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int token_id = step->token_id;
    if (token_id < 0 || token_id >= vocab_size) {
        if (tid < hidden_size) out_hidden[tid] = __float2bfloat16(0.0f);
        return;
    }

    const __nv_bfloat16* src = embed_table + static_cast<size_t>(token_id) * hidden_size;
    int vec_elems = hidden_size >> 3; // 8 bf16 por uint4 (128 bits)
    if (tid < vec_elems) {
        reinterpret_cast<uint4*>(out_hidden)[tid] = reinterpret_cast<const uint4*>(src)[tid];
    }
}

// GEMV BF16 vetorizado (1 warp por linha de saída; 128-bit loads)
__global__ void gemv_bf16_warp_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int out_features,
    int in_features,
    bool add_residual
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= out_features) return;

    const uint4* x_vec = reinterpret_cast<const uint4*>(x);
    const uint4* w_vec = reinterpret_cast<const uint4*>(
        weight + static_cast<size_t>(warp_id) * in_features
    );

    int num_vec = in_features >> 3;
    float acc = 0.0f;

    for (int i = lane; i < num_vec; i += WARP_SIZE) {
        uint4 xv = x_vec[i];
        uint4 wv = w_vec[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            acc = fmaf(xf.x, wf.x, acc);
            acc = fmaf(xf.y, wf.y, acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        float final_val = add_residual ? (__bfloat162float(out[warp_id]) + acc) : acc;
        out[warp_id] = __float2bfloat16(final_val);
    }
}

// GEMV W4A16 para projeções lineares quantizadas (AWQ/Marlin group-wise)
__global__ void gemv_w4a16_warp_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ qweight,
    const __half* __restrict__ scales,
    const __half* __restrict__ qzeros,
    __nv_bfloat16* __restrict__ out,
    int out_features,
    int in_features,
    int group_size,
    bool add_residual
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= out_features) return;

    int packed_cols = in_features >> 3;
    int num_groups = in_features / group_size;

    const uint32_t* qw_row = qweight + static_cast<size_t>(warp_id) * packed_cols;
    const __half* sc_row = scales + static_cast<size_t>(warp_id) * num_groups;
    const __half* zr_row = qzeros + static_cast<size_t>(warp_id) * num_groups;

    float acc = 0.0f;
    for (int p = lane; p < packed_cols; p += WARP_SIZE) {
        int col_base = p << 3;
        int g = col_base / group_size;
        float s = __half2float(sc_row[g]);
        float z = __half2float(zr_row[g]);

        float w[8];
        unpack_u4x8_to_f32(qw_row[p], s, z, w);

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            acc = fmaf(__bfloat162float(x[col_base + b]), w[b], acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        float final_val = add_residual ? (__bfloat162float(out[warp_id]) + acc) : acc;
        out[warp_id] = __float2bfloat16(final_val);
    }
}

// LM Head BF16 na GPU: gera todos os logits em FP32 direto na VRAM
__global__ void lm_head_bf16_warp_kernel(
    const __nv_bfloat16* __restrict__ norm_x,
    const __nv_bfloat16* __restrict__ lm_head_w,
    float* __restrict__ logits_out,
    int vocab_size,
    int hidden_size
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= vocab_size) return;

    const uint4* x_vec = reinterpret_cast<const uint4*>(norm_x);
    const uint4* w_vec = reinterpret_cast<const uint4*>(
        lm_head_w + static_cast<size_t>(warp_id) * hidden_size
    );

    int num_vec = hidden_size >> 3;
    float acc = 0.0f;

    for (int i = lane; i < num_vec; i += WARP_SIZE) {
        uint4 xv = x_vec[i];
        uint4 wv = w_vec[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            acc = fmaf(xf.x, wf.x, acc);
            acc = fmaf(xf.y, wf.y, acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        logits_out[warp_id] = acc;
    }
}

extern "C" {
    cudaError_t launch_embed_lookup_bf16(
        const StepParams* step,
        const __nv_bfloat16* embed_table,
        __nv_bfloat16* out_hidden,
        int hidden_size,
        int vocab_size,
        cudaStream_t stream
    ) {
        int vec_elems = hidden_size >> 3;
        int blocks = (vec_elems + 255) / 256;
        embed_lookup_bf16_kernel<<<blocks, 256, 0, stream>>>(
            step, embed_table, out_hidden, hidden_size, vocab_size
        );
        return cudaGetLastError();
    }

    cudaError_t launch_gemv_bf16(
        const __nv_bfloat16* x,
        const __nv_bfloat16* weight,
        __nv_bfloat16* out,
        int out_features,
        int in_features,
        bool add_residual,
        cudaStream_t stream
    ) {
        int warps_per_block = 8;
        int threads = warps_per_block * WARP_SIZE;
        int blocks = (out_features + warps_per_block - 1) / warps_per_block;
        gemv_bf16_warp_kernel<<<blocks, threads, 0, stream>>>(
            x, weight, out, out_features, in_features, add_residual
        );
        return cudaGetLastError();
    }

    cudaError_t launch_gemv_w4a16(
        const __nv_bfloat16* x,
        const uint32_t* qweight,
        const __half* scales,
        const __half* qzeros,
        __nv_bfloat16* out,
        int out_features,
        int in_features,
        int group_size,
        bool add_residual,
        cudaStream_t stream
    ) {
        int warps_per_block = 8;
        int threads = warps_per_block * WARP_SIZE;
        int blocks = (out_features + warps_per_block - 1) / warps_per_block;
        gemv_w4a16_warp_kernel<<<blocks, threads, 0, stream>>>(
            x, qweight, scales, qzeros, out, out_features, in_features, group_size, add_residual
        );
        return cudaGetLastError();
    }

    cudaError_t launch_lm_head_bf16(
        const __nv_bfloat16* norm_x,
        const __nv_bfloat16* lm_head_w,
        float* logits_out,
        int vocab_size,
        int hidden_size,
        cudaStream_t stream
    ) {
        int warps_per_block = 8;
        int threads = warps_per_block * WARP_SIZE;
        int blocks = (vocab_size + warps_per_block - 1) / warps_per_block;
        lm_head_bf16_warp_kernel<<<blocks, threads, 0, stream>>>(
            norm_x, lm_head_w, logits_out, vocab_size, hidden_size
        );
        return cudaGetLastError();
    }
}