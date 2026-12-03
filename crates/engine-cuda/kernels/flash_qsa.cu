#include "common.cuh"
#include <float.h>

// Grava K/V no micro-bloco físico apontado pela page_table da sequência
__global__ void kv_paged_quantize_append_kernel(
    const SeqStepDesc* __restrict__ seqs,
    const int32_t* __restrict__ page_tables, // [max_seqs, max_blocks_per_seq]
    const __nv_bfloat16* __restrict__ new_k, // [batch_size, num_kv_heads, head_dim]
    const __nv_bfloat16* __restrict__ new_v,
    const __nv_bfloat16* __restrict__ idx_q, // [batch_size, idx_dim]
    __nv_bfloat16* __restrict__ block_keys,  // [total_phys_blocks, idx_dim]
    int8_t* __restrict__ k_cache,            // [total_phys_blocks, 4, num_kv_heads, head_dim]
    int8_t* __restrict__ v_cache,
    __half* __restrict__ k_scales,           // [total_phys_blocks, num_kv_heads]
    __half* __restrict__ v_scales,
    int max_blocks_per_seq,
    int num_kv_heads,
    int head_dim,
    int idx_dim
) {
    int b = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;

    SeqStepDesc desc = seqs[b];
    int logical_block = desc.pos >> 2;
    int slot_in_block = desc.pos & 3;
    int phys_block = page_tables[static_cast<size_t>(desc.seq_slot) * max_blocks_per_seq + logical_block];

    if (head == 0 && slot_in_block == 0) {
        const __nv_bfloat16* iq = idx_q + static_cast<size_t>(b) * idx_dim;
        __nv_bfloat16* bk_dst = block_keys + static_cast<size_t>(phys_block) * idx_dim;
        for (int d = tid; d < idx_dim; d += blockDim.x) {
            bk_dst[d] = iq[d];
        }
    }

    size_t in_off = (static_cast<size_t>(b) * num_kv_heads + head) * head_dim;
    const __nv_bfloat16* kh = new_k + in_off;
    const __nv_bfloat16* vh = new_v + in_off;

    float k_max = 1e-6f;
    float v_max = 1e-6f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        k_max = fmaxf(k_max, fabsf(__bfloat162float(kh[d])));
        v_max = fmaxf(v_max, fabsf(__bfloat162float(vh[d])));
    }
    k_max = warp_reduce_max(k_max);
    v_max = warp_reduce_max(v_max);

    float k_scale = k_max / 127.0f;
    float v_scale = v_max / 127.0f;

    size_t s_off = static_cast<size_t>(phys_block) * num_kv_heads + head;
    if (tid == 0) {
        float prev_ks = (slot_in_block == 0) ? 0.0f : __half2float(k_scales[s_off]);
        float prev_vs = (slot_in_block == 0) ? 0.0f : __half2float(v_scales[s_off]);
        k_scales[s_off] = __float2half(fmaxf(k_scale, prev_ks));
        v_scales[s_off] = __float2half(fmaxf(v_scale, prev_vs));
    }
    __syncthreads();

    float final_ks = __half2float(k_scales[s_off]);
    float final_vs = __half2float(v_scales[s_off]);

    size_t base_off = ((static_cast<size_t>(phys_block) * 4 + slot_in_block) * num_kv_heads + head) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        int qk = __float2int_rn(__bfloat162float(kh[d]) / final_ks);
        int qv = __float2int_rn(__bfloat162float(vh[d]) / final_vs);
        k_cache[base_off + d] = static_cast<int8_t>(max(-127, min(127, qk)));
        v_cache[base_off + d] = static_cast<int8_t>(max(-127, min(127, qv)));
    }
}

// Estágio 1 do Lightning Indexer por sequência no lote (até 262.144 blocos = 1M tokens)
__global__ void qsa_paged_indexer_score_kernel(
    const SeqStepDesc* __restrict__ seqs,
    const int32_t* __restrict__ page_tables,
    const __nv_bfloat16* __restrict__ idx_q,
    const __nv_bfloat16* __restrict__ block_keys,
    float* __restrict__ scores_batch, // [batch_size, max_blocks_per_seq]
    int max_blocks_per_seq,
    int idx_dim
) {
    int b = blockIdx.y;
    int logical_b = blockIdx.x * blockDim.x + threadIdx.x;

    SeqStepDesc desc = seqs[b];
    int num_blocks = (desc.pos >> 2) + 1;
    if (logical_b >= num_blocks) return;

    int phys_b = page_tables[static_cast<size_t>(desc.seq_slot) * max_blocks_per_seq + logical_b];
    const __nv_bfloat16* iq = idx_q + static_cast<size_t>(b) * idx_dim;
    const __nv_bfloat16* bk = block_keys + static_cast<size_t>(phys_b) * idx_dim;

    float dot = 0.0f;
    for (int d = 0; d < idx_dim; ++d) {
        dot = fmaf(__bfloat162float(iq[d]), __bfloat162float(bk[d]), dot);
    }
    scores_batch[static_cast<size_t>(b) * max_blocks_per_seq + logical_b] = dot;
}

// Estágio 2: extrai Top-512 blocos lógicos e já traduz para IDs físicos na saída
__global__ void qsa_paged_select_top512_kernel(
    const SeqStepDesc* __restrict__ seqs,
    const int32_t* __restrict__ page_tables,
    float* __restrict__ scores_batch,
    int32_t* __restrict__ selected_phys_blocks, // [batch_size, top_k_blocks]
    int max_blocks_per_seq,
    int top_k_blocks
) {
    __shared__ float warp_max_val[8];
    __shared__ int warp_max_idx[8];

    int b = blockIdx.x;
    SeqStepDesc desc = seqs[b];
    int num_blocks = (desc.pos >> 2) + 1;
    int active_k = min(num_blocks, top_k_blocks);
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;

    const int32_t* pt = page_tables + static_cast<size_t>(desc.seq_slot) * max_blocks_per_seq;
    float* scores = scores_batch + static_cast<size_t>(b) * max_blocks_per_seq;
    int32_t* out_phys = selected_phys_blocks + static_cast<size_t>(b) * top_k_blocks;

    if (tid == 0) {
        int last_logical = num_blocks - 1;
        out_phys[0] = pt[last_logical];
        scores[last_logical] = -FLT_MAX;
    }
    __syncthreads();

    for (int k = 1; k < active_k; ++k) {
        float local_best = -FLT_MAX;
        int local_idx = 0;
        for (int lb = tid; lb < num_blocks; lb += blockDim.x) {
            float s = scores[lb];
            if (s > local_best) {
                local_best = s;
                local_idx = lb;
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other_v = __shfl_xor_sync(0xffffffff, local_best, offset);
            int other_i = __shfl_xor_sync(0xffffffff, local_idx, offset);
            if (other_v > local_best) {
                local_best = other_v;
                local_idx = other_i;
            }
        }

        if (lane == 0) {
            warp_max_val[warp_id] = local_best;
            warp_max_idx[warp_id] = local_idx;
        }
        __syncthreads();

        if (tid == 0) {
            float best_v = -FLT_MAX;
            int best_i = 0;
            for (int w = 0; w < 8; ++w) {
                if (warp_max_val[w] > best_v) {
                    best_v = warp_max_val[w];
                    best_i = warp_max_idx[w];
                }
            }
            out_phys[k] = pt[best_i];
            scores[best_i] = -FLT_MAX;
        }
        __syncthreads();
    }
}

// FlashQSA Paged Sparse Decode: lê apenas os 512 blocos físicos selecionados por sequência
__global__ void qsa_paged_sparse_decode_kernel(
    const SeqStepDesc* __restrict__ seqs,
    const __nv_bfloat16* __restrict__ q_batch, // [batch_size, num_q_heads, head_dim]
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    const int32_t* __restrict__ selected_phys_blocks,
    __nv_bfloat16* __restrict__ out_batch,
    int top_k_blocks,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float sm_scale
) {
    int b = blockIdx.x;
    int q_head = blockIdx.y;
    int tid = threadIdx.x;

    SeqStepDesc desc = seqs[b];
    int valid_tokens = desc.pos + 1;
    int num_blocks = (desc.pos >> 2) + 1;
    int active_blocks = min(num_blocks, top_k_blocks);

    int kv_group = num_q_heads / num_kv_heads;
    int kv_head = q_head / kv_group;

    size_t q_off = (static_cast<size_t>(b) * num_q_heads + q_head) * head_dim;
    const __nv_bfloat16* qh = q_batch + q_off;
    const int32_t* phys_list = selected_phys_blocks + static_cast<size_t>(b) * top_k_blocks;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc_o[8] = {0.0f};

    for (int bi = 0; bi < active_blocks; ++bi) {
        int phys_block = phys_list[bi];
        size_t s_off = static_cast<size_t>(phys_block) * num_kv_heads + kv_head;
        float ks = __half2float(k_scales[s_off]);
        float vs = __half2float(v_scales[s_off]);

        int valid_slots = (bi == 0 && (valid_tokens & 3) != 0) ? (valid_tokens & 3) : 4;
        for (int slot = 0; slot < valid_slots; ++slot) {
            size_t kv_off = ((static_cast<size_t>(phys_block) * 4 + slot) * num_kv_heads + kv_head) * head_dim;
            float qk = 0.0f;

            for (int d = tid; d < head_dim; d += blockDim.x) {
                float k_val = static_cast<float>(k_cache[kv_off + d]) * ks;
                qk = fmaf(__bfloat162float(qh[d]), k_val, qk);
            }
            qk = warp_reduce_sum(qk) * sm_scale;

            float m_new = fmaxf(m_max, qk);
            float alpha = __expf(m_max - m_new);
            float p = __expf(qk - m_new);
            l_sum = l_sum * alpha + p;

            int reg_idx = 0;
            for (int d = tid; d < head_dim; d += blockDim.x) {
                float v_val = static_cast<float>(v_cache[kv_off + d]) * vs;
                acc_o[reg_idx] = acc_o[reg_idx] * alpha + p * v_val;
                reg_idx++;
            }
            m_max = m_new;
        }
    }

    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    int reg_idx = 0;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        out_batch[q_off + d] = __float2bfloat16(acc_o[reg_idx] * inv_l);
        reg_idx++;
    }
}

extern "C" {
    cudaError_t launch_qsa_paged_batch_step(
        const SeqStepDesc* seqs,
        const int32_t* page_tables,
        const __nv_bfloat16* q_batch,
        const __nv_bfloat16* new_k_batch,
        const __nv_bfloat16* new_v_batch,
        const __nv_bfloat16* idx_q_batch,
        __nv_bfloat16* block_keys,
        int8_t* k_cache,
        int8_t* v_cache,
        __half* k_scales,
        __half* v_scales,
        float* d_indexer_scores,
        int32_t* d_selected_phys_blocks,
        __nv_bfloat16* attn_out_batch,
        int batch_size,
        int max_blocks_per_seq,
        int num_q_heads,
        int num_kv_heads,
        int head_dim,
        int idx_dim,
        int top_k_blocks,
        cudaStream_t stream
    ) {
        dim3 append_grid(batch_size, num_kv_heads);
        kv_paged_quantize_append_kernel<<<append_grid, 32, 0, stream>>>(
            seqs, page_tables, new_k_batch, new_v_batch, idx_q_batch, block_keys,
            k_cache, v_cache, k_scales, v_scales, max_blocks_per_seq, num_kv_heads, head_dim, idx_dim
        );

        dim3 score_grid((max_blocks_per_seq + 255) / 256, batch_size);
        qsa_paged_indexer_score_kernel<<<score_grid, 256, 0, stream>>>(
            seqs, page_tables, idx_q_batch, block_keys, d_indexer_scores, max_blocks_per_seq, idx_dim
        );

        qsa_paged_select_top512_kernel<<<batch_size, 256, 0, stream>>>(
            seqs, page_tables, d_indexer_scores, d_selected_phys_blocks, max_blocks_per_seq, top_k_blocks
        );

        dim3 decode_grid(batch_size, num_q_heads);
        float sm_scale = rsqrtf(static_cast<float>(head_dim));
        qsa_paged_sparse_decode_kernel<<<decode_grid, 32, 0, stream>>>(
            seqs, q_batch, k_cache, v_cache, k_scales, v_scales, d_selected_phys_blocks,
            attn_out_batch, top_k_blocks, num_q_heads, num_kv_heads, head_dim, sm_scale
        );

        return cudaGetLastError();
    }
}