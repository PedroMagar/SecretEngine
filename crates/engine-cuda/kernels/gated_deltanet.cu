#include "common.cuh"

__global__ void gdn_recurrent_batch_kernel(
    const SeqStepDesc* __restrict__ seqs,
    const __nv_bfloat16* __restrict__ qkv_batch,   // [batch_size, 3 * num_heads * head_dim]
    const __nv_bfloat16* __restrict__ decay_batch, // [batch_size, num_heads]
    const __nv_bfloat16* __restrict__ beta_batch,  // [batch_size, num_heads]
    float* __restrict__ state_pool,                // [max_slots, num_heads, head_dim, head_dim]
    __nv_bfloat16* __restrict__ out_batch,         // [batch_size, num_heads * head_dim]
    int num_heads,
    int head_dim
) {
    int b = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;

    int gdn_slot = seqs[b].gdn_slot;
    int stride = num_heads * head_dim;

    const __nv_bfloat16* qkv = qkv_batch + static_cast<size_t>(b) * 3 * stride;
    const __nv_bfloat16* q_vec = qkv + head * head_dim;
    const __nv_bfloat16* k_vec = qkv + stride + head * head_dim;
    const __nv_bfloat16* v_vec = qkv + 2 * stride + head * head_dim;

    float alpha = __expf(-fabsf(__bfloat162float(decay_batch[b * num_heads + head])));
    float beta = 1.0f / (1.0f + __expf(-__bfloat162float(beta_batch[b * num_heads + head])));

    size_t slot_offset = (static_cast<size_t>(gdn_slot) * num_heads + head) * head_dim * head_dim;
    float* S = state_pool + slot_offset;
    __nv_bfloat16* out_vec = out_batch + static_cast<size_t>(b) * stride + head * head_dim;

    for (int row = tid; row < head_dim; row += blockDim.x) {
        float sk = 0.0f;
        for (int col = 0; col < head_dim; ++col) {
            sk = fmaf(S[row * head_dim + col], __bfloat162float(k_vec[col]), sk);
        }
        float v_err = beta * (__bfloat162float(v_vec[row]) - sk);

        float o_val = 0.0f;
        for (int col = 0; col < head_dim; ++col) {
            float k_c = __bfloat162float(k_vec[col]);
            float s_new = alpha * S[row * head_dim + col] + v_err * k_c;
            S[row * head_dim + col] = s_new;
            o_val = fmaf(s_new, __bfloat162float(q_vec[col]), o_val);
        }
        out_vec[row] = __float2bfloat16(o_val);
    }
}

extern "C" {
    cudaError_t launch_gdn_recurrent_batch(
        const SeqStepDesc* seqs,
        const __nv_bfloat16* qkv_batch,
        const __nv_bfloat16* decay_batch,
        const __nv_bfloat16* beta_batch,
        float* state_pool,
        __nv_bfloat16* out_batch,
        int batch_size,
        int num_heads,
        int head_dim,
        cudaStream_t stream
    ) {
        dim3 grid(batch_size, num_heads);
        gdn_recurrent_batch_kernel<<<grid, 128, 0, stream>>>(
            seqs, qkv_batch, decay_batch, beta_batch, state_pool, out_batch, num_heads, head_dim
        );
        return cudaGetLastError();
    }
}