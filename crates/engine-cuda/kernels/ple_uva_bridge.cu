#include "common.cuh"

__global__ void ple_uva_bridge_kernel(
    const StepParams* __restrict__ step,
    volatile int32_t* host_mailbox_ctrl,
    const __nv_bfloat16* host_ple_embed_out,
    __nv_bfloat16* __restrict__ hidden_io,
    int hidden_size
) {
    int tid = threadIdx.x;

    if (tid == 0) {
        int32_t seq_step = step->seq_step;
        host_mailbox_ctrl[1] = step->token_id;
        __threadfence_system();
        host_mailbox_ctrl[0] = seq_step;
        __threadfence_system();

        while (host_mailbox_ctrl[2] != seq_step) {
            // Aguarda sinal da thread fixada no Xeon sem interromper o CUDA Graph
        }
        __threadfence_system();
    }
    __syncthreads();

    for (int h = tid; h < hidden_size; h += blockDim.x) {
        float acc = __bfloat162float(hidden_io[h]) + __bfloat162float(host_ple_embed_out[h]);
        hidden_io[h] = __float2bfloat16(acc);
    }
}

extern "C" {
    cudaError_t launch_ple_uva_bridge(
        const StepParams* step,
        int32_t* host_mailbox_ctrl,
        const __nv_bfloat16* host_ple_embed_out,
        __nv_bfloat16* hidden_io,
        int hidden_size,
        cudaStream_t stream
    ) {
        ple_uva_bridge_kernel<<<1, 256, 0, stream>>>(
            step, host_mailbox_ctrl, host_ple_embed_out, hidden_io, hidden_size
        );
        return cudaGetLastError();
    }
}