#include "common.cuh"
#include <float.h>

__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    float eps
) {
    __shared__ float shared_ss[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float v = __bfloat162float(x[i]);
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) shared_ss[warp_id] = sum_sq;
    __syncthreads();

    if (warp_id == 0) {
        float total = (lane < (blockDim.x >> 5)) ? shared_ss[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) shared_ss[0] = rsqrtf(total / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    float inv_rms = shared_ss[0];
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float v = __bfloat162float(x[i]) * inv_rms * __bfloat162float(weight[i]);
        out[i] = __float2bfloat16(v);
    }
}

// Roteador MoE Top-10 com norm_topk_prob=true (compatível com 288, 320 ou 512 experts)
__global__ void moe_router_topk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_weight,
    int* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    int num_experts,
    int hidden_size,
    int top_k
) {
    extern __shared__ float logits[];
    int tid = threadIdx.x;

    for (int e = tid; e < num_experts; e += blockDim.x) {
        const __nv_bfloat16* w_row = gate_weight + static_cast<size_t>(e) * hidden_size;
        float acc = 0.0f;
        for (int k = 0; k < hidden_size; ++k) {
            acc += __bfloat162float(x[k]) * __bfloat162float(w_row[k]);
        }
        logits[e] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        float max_logit = -FLT_MAX;
        for (int e = 0; e < num_experts; ++e) {
            max_logit = fmaxf(max_logit, logits[e]);
        }

        float exp_sum = 0.0f;
        for (int e = 0; e < num_experts; ++e) {
            logits[e] = __expf(logits[e] - max_logit);
            exp_sum += logits[e];
        }

        float inv_sum = 1.0f / exp_sum;
        for (int e = 0; e < num_experts; ++e) {
            logits[e] *= inv_sum;
        }

        float selected_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_e = 0;
            float best_p = -1.0f;
            for (int e = 0; e < num_experts; ++e) {
                if (logits[e] > best_p) {
                    best_p = logits[e];
                    best_e = e;
                }
            }
            topk_indices[k] = best_e;
            topk_weights[k] = best_p;
            selected_sum += best_p;
            logits[best_e] = -1.0f;
        }

        float norm_factor = 1.0f / fmaxf(selected_sum, 1e-12f);
        for (int k = 0; k < top_k; ++k) {
            topk_weights[k] *= norm_factor;
        }
    }
}

// Execução fundida W4A16 dos Top-K experts: gate_up_proj [E, 2*I, H/8] + SwiGLU + down_proj [E, H, I/8]
__global__ void moe_w4a16_decode_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ gate_up_qweight,
    const __half* __restrict__ gate_up_scales,
    const __half* __restrict__ gate_up_zeros,
    const uint32_t* __restrict__ down_qweight,
    const __half* __restrict__ down_scales,
    const __half* __restrict__ down_zeros,
    const int* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    float* __restrict__ accum_out,
    int hidden_size,
    int inter_size,
    int group_size
) {
    int slot = blockIdx.x;
    int expert_id = topk_indices[slot];
    float route_w = topk_weights[slot];

    extern __shared__ float inter_act[];
    int tid = threadIdx.x;
    int num_groups_h = hidden_size / group_size;
    int packed_h = hidden_size / 8;

    size_t gu_expert_stride = static_cast<size_t>(2 * inter_size) * packed_h;
    size_t gu_scale_stride = static_cast<size_t>(2 * inter_size) * num_groups_h;
    const uint32_t* gu_qw = gate_up_qweight + expert_id * gu_expert_stride;
    const __half* gu_sc = gate_up_scales + expert_id * gu_scale_stride;
    const __half* gu_zr = gate_up_zeros + expert_id * gu_scale_stride;

    // 1. Gate & Up projections + SwiGLU em Shared Memory
    for (int i = tid; i < inter_size; i += blockDim.x) {
        float gate_acc = 0.0f;
        float up_acc = 0.0f;

        const uint32_t* g_row = gu_qw + static_cast<size_t>(i) * packed_h;
        const uint32_t* u_row = gu_qw + static_cast<size_t>(i + inter_size) * packed_h;

        for (int g = 0; g < num_groups_h; ++g) {
            float g_s = __half2float(gu_sc[i * num_groups_h + g]);
            float g_z = __half2float(gu_zr[i * num_groups_h + g]);
            float u_s = __half2float(gu_sc[(i + inter_size) * num_groups_h + g]);
            float u_z = __half2float(gu_zr[(i + inter_size) * num_groups_h + g]);

            int p_start = (g * group_size) / 8;
            int p_end = ((g + 1) * group_size) / 8;

            for (int p = p_start; p < p_end; ++p) {
                float gw[8], uw[8];
                unpack_u4x8_to_f32(g_row[p], g_s, g_z, gw);
                unpack_u4x8_to_f32(u_row[p], u_s, u_z, uw);

                int base_h = p * 8;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    float xv = __bfloat162float(x[base_h + b]);
                    gate_acc += xv * gw[b];
                    up_acc += xv * uw[b];
                }
            }
        }
        inter_act[i] = silu_f32(gate_acc) * up_acc;
    }
    __syncthreads();

    // 2. Down projection e acúmulo atômico ponderado
    int num_groups_i = inter_size / group_size;
    int packed_i = inter_size / 8;
    size_t dn_expert_stride = static_cast<size_t>(hidden_size) * packed_i;
    size_t dn_scale_stride = static_cast<size_t>(hidden_size) * num_groups_i;

    const uint32_t* dn_qw = down_qweight + expert_id * dn_expert_stride;
    const __half* dn_sc = down_scales + expert_id * dn_scale_stride;
    const __half* dn_zr = down_zeros + expert_id * dn_scale_stride;

    for (int h = tid; h < hidden_size; h += blockDim.x) {
        float down_acc = 0.0f;
        const uint32_t* d_row = dn_qw + static_cast<size_t>(h) * packed_i;

        for (int g = 0; g < num_groups_i; ++g) {
            float d_s = __half2float(dn_sc[h * num_groups_i + g]);
            float d_z = __half2float(dn_zr[h * num_groups_i + g]);

            int p_start = (g * group_size) / 8;
            int p_end = ((g + 1) * group_size) / 8;

            for (int p = p_start; p < p_end; ++p) {
                float dw[8];
                unpack_u4x8_to_f32(d_row[p], d_s, d_z, dw);

                int base_i = p * 8;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    down_acc += inter_act[base_i + b] * dw[b];
                }
            }
        }
        atomicAdd(&accum_out[h], down_acc * route_w);
    }
}

// Shared expert (BF16) modulado por sigmoid(shared_expert_gate(x)) + residual
__global__ void shared_expert_bf16_add_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shared_gate_w,
    const __nv_bfloat16* __restrict__ shared_gu_w,
    const __nv_bfloat16* __restrict__ shared_down_w,
    const float* __restrict__ moe_accum,
    __nv_bfloat16* __restrict__ residual_io,
    int hidden_size,
    int shared_inter_size
) {
    extern __shared__ float sh_buf[];
    float* gate_scalar = &sh_buf[0];
    float* sh_act = &sh_buf[1];
    int tid = threadIdx.x;

    // Calcula sigmoid(shared_expert_gate(x))
    float local_dot = 0.0f;
    for (int h = tid; h < hidden_size; h += blockDim.x) {
        local_dot += __bfloat162float(x[h]) * __bfloat162float(shared_gate_w[h]);
    }
    local_dot = warp_reduce_sum(local_dot);
    __shared__ float warp_tmp[32];
    if ((tid & 31) == 0) warp_tmp[tid >> 5] = local_dot;
    __syncthreads();

    if (tid == 0) {
        float sum = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) sum += warp_tmp[w];
        *gate_scalar = 1.0f / (1.0f + __expf(-sum));
    }
    __syncthreads();

    for (int i = tid; i < shared_inter_size; i += blockDim.x) {
        const __nv_bfloat16* g_row = shared_gu_w + static_cast<size_t>(i) * hidden_size;
        const __nv_bfloat16* u_row = shared_gu_w + static_cast<size_t>(i + shared_inter_size) * hidden_size;
        float g_acc = 0.0f;
        float u_acc = 0.0f;
        for (int h = 0; h < hidden_size; ++h) {
            float xv = __bfloat162float(x[h]);
            g_acc += xv * __bfloat162float(g_row[h]);
            u_acc += xv * __bfloat162float(u_row[h]);
        }
        sh_act[i] = silu_f32(g_acc) * u_acc;
    }
    __syncthreads();

    float g_scale = *gate_scalar;
    for (int h = tid; h < hidden_size; h += blockDim.x) {
        const __nv_bfloat16* d_row = shared_down_w + static_cast<size_t>(h) * shared_inter_size;
        float d_acc = 0.0f;
        for (int i = 0; i < shared_inter_size; ++i) {
            d_acc += sh_act[i] * __bfloat162float(d_row[i]);
        }
        float total = __bfloat162float(residual_io[h]) + moe_accum[h] + (d_acc * g_scale);
        residual_io[h] = __float2bfloat16(total);
    }
}

extern "C" {
    cudaError_t launch_rmsnorm_bf16(
        const __nv_bfloat16* x,
        const __nv_bfloat16* weight,
        __nv_bfloat16* out,
        int hidden_size,
        float eps,
        cudaStream_t stream
    ) {
        rmsnorm_bf16_kernel<<<1, 256, 0, stream>>>(x, weight, out, hidden_size, eps);
        return cudaGetLastError();
    }

    cudaError_t launch_moe_layer_w4a16(
        const __nv_bfloat16* norm_x,
        const __nv_bfloat16* router_gate_w,
        const uint32_t* gate_up_qw,
        const __half* gate_up_sc,
        const __half* gate_up_zr,
        const uint32_t* down_qw,
        const __half* down_sc,
        const __half* down_zr,
        const __nv_bfloat16* shared_gate_w,
        const __nv_bfloat16* shared_gu_w,
        const __nv_bfloat16* shared_down_w,
        int* d_topk_idx,
        float* d_topk_w,
        float* d_moe_accum,
        __nv_bfloat16* residual_io,
        int num_experts,
        int hidden_size,
        int inter_size,
        int shared_inter_size,
        int top_k,
        int group_size,
        cudaStream_t stream
    ) {
        cudaMemsetAsync(d_moe_accum, 0, hidden_size * sizeof(float), stream);

        moe_router_topk_kernel<<<1, 256, num_experts * sizeof(float), stream>>>(
            norm_x, router_gate_w, d_topk_idx, d_topk_w, num_experts, hidden_size, top_k
        );

        moe_w4a16_decode_kernel<<<top_k, 256, inter_size * sizeof(float), stream>>>(
            norm_x, gate_up_qw, gate_up_sc, gate_up_zr,
            down_qw, down_sc, down_zr,
            d_topk_idx, d_topk_w, d_moe_accum,
            hidden_size, inter_size, group_size
        );

        size_t sh_mem = (shared_inter_size + 1) * sizeof(float);
        shared_expert_bf16_add_kernel<<<1, 256, sh_mem, stream>>>(
            norm_x, shared_gate_w, shared_gu_w, shared_down_w,
            d_moe_accum, residual_io, hidden_size, shared_inter_size
        );

        return cudaGetLastError();
    }
}

extern "C" __global__ void marlin_moe_local_dispatch_kernel(
    const half* __restrict__ hidden_states,       // [num_tokens, hidden_dim]
    const int32_t* __restrict__ topk_ids,         // [num_tokens, top_k]
    const float* __restrict__ topk_weights,       // [num_tokens, top_k]
    const int32_t* __restrict__ expert_to_slot,   // [num_experts] -> slot local (>=0) ou -1 se remoto
    const int32_t* __restrict__ gate_up_qweight,  // [local_slots, ...]
    const half* __restrict__ gate_up_scales,
    const int32_t* __restrict__ down_qweight,     // [local_slots, ...]
    const half* __restrict__ down_scales,
    float* __restrict__ partial_out,              // [num_tokens, hidden_dim] zerado antes do launch
    int num_tokens,
    int top_k,
    int hidden_dim,
    int inter_dim
) {
    int token_idx = blockIdx.x;
    int k_idx = blockIdx.y;
    if (token_idx >= num_tokens || k_idx >= top_k) return;

    int global_expert = topk_ids[token_idx * top_k + k_idx];
    int local_slot = expert_to_slot[global_expert];

    // Expert reside em outra GPU: esta placa não processa e não gera tráfego
    if (local_slot < 0) return;

    float weight = topk_weights[token_idx * top_k + k_idx];
    // Executa multiplicação Marlin W4A16 usando o slot local e acumula com atomicAdd em partial_out[token_idx]
    marlin_w4a16_expert_accum(
        hidden_states + token_idx * hidden_dim,
        gate_up_qweight,
        gate_up_scales,
        down_qweight,
        down_scales,
        local_slot,
        weight,
        partial_out + token_idx * hidden_dim,
        hidden_dim,
        inter_dim
    );
}