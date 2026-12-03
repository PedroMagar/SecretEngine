#include "common.cuh"
#include <math.h>

__device__ __forceinline__ float yarn_ramp(float low, float high, float idx) {
    float t = (idx - low) / fmaxf(high - low, 1e-6f);
    return fminf(fmaxf(t, 0.0f), 1.0f);
}

// Aplica RoPE com interpolação YaRN (1x a 4x) e escala de temperatura de atenção em Q e K
__global__ void rope_yarn_batch_kernel(
    const SeqStepDesc* __restrict__ seqs,
    __nv_bfloat16* __restrict__ q_batch, // [batch_size, num_q_heads, head_dim]
    __nv_bfloat16* __restrict__ k_batch, // [batch_size, num_kv_heads, head_dim]
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int native_max_pos,
    float rope_theta
) {
    int b = blockIdx.x;
    int head = blockIdx.y;
    int pair = threadIdx.x; // 0 .. head_dim/2 - 1
    int half_dim = head_dim >> 1;
    if (pair >= half_dim) return;

    SeqStepDesc desc = seqs[b];
    float scale = fmaxf(desc.rope_scale, 1.0f);
    float pos = static_cast<float>(desc.pos);

    float freq_exp = (2.0f * static_cast<float>(pair)) / static_cast<float>(head_dim);
    float inv_freq = 1.0f / powf(rope_theta, freq_exp);

    float attn_scale = 1.0f;
    if (scale > 1.0001f) {
        const float beta_fast = 32.0f;
        const float beta_slow = 1.0f;
        float low = (static_cast<float>(head_dim) * logf(static_cast<float>(native_max_pos) / (beta_fast * 2.0f * 3.14159265f)))
                    / (2.0f * logf(rope_theta));
        float high = (static_cast<float>(head_dim) * logf(static_cast<float>(native_max_pos) / (beta_slow * 2.0f * 3.14159265f)))
                     / (2.0f * logf(rope_theta));

        float smooth = 1.0f - yarn_ramp(low, high, static_cast<float>(pair));
        inv_freq = (1.0f - smooth) * (inv_freq / scale) + smooth * inv_freq;
        attn_scale = 1.0f + 0.1f * logf(scale);
    }

    float angle = pos * inv_freq;
    float s, c;
    __sincosf(angle, &s, &c);

    if (head < num_q_heads) {
        __nv_bfloat16* qh = q_batch + (static_cast<size_t>(b) * num_q_heads + head) * head_dim;
        float q0 = __bfloat162float(qh[pair]) * attn_scale;
        float q1 = __bfloat162float(qh[pair + half_dim]) * attn_scale;
        qh[pair] = __float2bfloat16(q0 * c - q1 * s);
        qh[pair + half_dim] = __float2bfloat16(q0 * s + q1 * c);
    }

    if (head < num_kv_heads) {
        __nv_bfloat16* kh = k_batch + (static_cast<size_t>(b) * num_kv_heads + head) * head_dim;
        float k0 = __bfloat162float(kh[pair]);
        float k1 = __bfloat162float(kh[pair + half_dim]);
        kh[pair] = __float2bfloat16(k0 * c - k1 * s);
        kh[pair + half_dim] = __float2bfloat16(k0 * s + k1 * c);
    }
}

extern "C" {
    cudaError_t launch_rope_yarn_batch(
        const SeqStepDesc* seqs,
        __nv_bfloat16* q_batch,
        __nv_bfloat16* k_batch,
        int batch_size,
        int num_q_heads,
        int num_kv_heads,
        int head_dim,
        int native_max_pos,
        float rope_theta,
        cudaStream_t stream
    ) {
        int max_heads = (num_q_heads > num_kv_heads) ? num_q_heads : num_kv_heads;
        dim3 grid(batch_size, max_heads);
        int threads = head_dim >> 1;
        rope_yarn_batch_kernel<<<grid, threads, 0, stream>>>(
            seqs, q_batch, k_batch, num_q_heads, num_kv_heads, head_dim, native_max_pos, rope_theta
        );
        return cudaGetLastError();
    }
}