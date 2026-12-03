use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use half::{bf16, f16};
use std::ffi::c_void;
use std::ptr;


#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct StepParams {
    pub token_id: i32,
    pub pos: i32,
    pub seq_step: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SeqStepDesc {
    pub token_id: i32,
    pub pos: i32,
    pub seq_slot: i32,
    pub gdn_slot: i32,
    pub rope_scale: f32,
    pub seq_step: i32,
}

unsafe extern "C" {
    fn launch_rope_yarn_batch(
        seqs: *const SeqStepDesc,
        q_batch: *mut bf16,
        k_batch: *mut bf16,
        batch_size: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        native_max_pos: i32,
        rope_theta: f32,
        stream: CudaStream,
    ) -> i32;

    fn launch_gdn_recurrent_batch(
        seqs: *const SeqStepDesc,
        qkv_batch: *const bf16,
        decay_batch: *const bf16,
        beta_batch: *const bf16,
        state_pool: *mut f32,
        out_batch: *mut bf16,
        batch_size: i32,
        num_heads: i32,
        head_dim: i32,
        stream: CudaStream,
    ) -> i32;

    fn launch_qsa_paged_batch_step(
        seqs: *const SeqStepDesc,
        page_tables: *const i32,
        q_batch: *const bf16,
        new_k_batch: *const bf16,
        new_v_batch: *const bf16,
        idx_q_batch: *const bf16,
        block_keys: *mut bf16,
        k_cache: *mut i8,
        v_cache: *mut i8,
        k_scales: *mut f16,
        v_scales: *mut f16,
        d_indexer_scores: *mut f32,
        d_selected_phys_blocks: *mut i32,
        attn_out_batch: *mut bf16,
        batch_size: i32,
        max_blocks_per_seq: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        idx_dim: i32,
        top_k_blocks: i32,
        stream: CudaStream,
    ) -> i32;

    fn cudaDeviceCanAccessPeer(can_access: *mut i32, device: i32, peer_device: i32) -> i32;
    fn cudaDeviceEnablePeerAccess(peer_device: i32, flags: u32) -> i32;
    fn cudaDeviceGetP2PAttribute(
        value: *mut i32,
        attr: i32,
        src_device: i32,
        dst_device: i32,
    ) -> i32;
    fn cudaStreamCreateWithPriority(
        stream: *mut *mut c_void,
        flags: u32,
        priority: i32,
    ) -> i32;
    fn cudaMemcpyPeerAsync(
        dst: *mut c_void,
        dst_device: i32,
        src: *const c_void,
        src_device: i32,
        count: usize,
        stream: *mut c_void,
    ) -> i32;
}

#[repr(C)]
pub struct CudaStreamOpaque {
    _private: [u8; 0],
}
pub type CudaStream = *mut CudaStreamOpaque;

#[repr(C)]
pub struct CudaGraphOpaque {
    _private: [u8; 0],
}
pub type CudaGraph = *mut CudaGraphOpaque;

#[repr(C)]
pub struct CudaGraphExecOpaque {
    _private: [u8; 0],
}
pub type CudaGraphExec = *mut CudaGraphExecOpaque;

const CUDA_SUCCESS: i32 = 0;
const CUDA_MEMCPY_HOST_TO_DEVICE: i32 = 1;
const CUDA_MEMCPY_DEVICE_TO_HOST: i32 = 2;
const CUDA_HOST_ALLOC_MAPPED: u32 = 0x02;
const CUDA_STREAM_CAPTURE_MODE_GLOBAL: i32 = 0;

unsafe extern "C" {
    fn cudaSetDevice(device: i32) -> i32;
    fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
    fn cudaFree(dev_ptr: *mut c_void) -> i32;
    fn cudaHostAlloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> i32;
    fn cudaFreeHost(ptr: *mut c_void) -> i32;
    fn cudaHostGetDevicePointer(p_device: *mut *mut c_void, p_host: *mut c_void, flags: u32) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
    fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: i32,
        stream: CudaStream,
    ) -> i32;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    fn cudaStreamCreate(p_stream: *mut CudaStream) -> i32;
    fn cudaStreamDestroy(stream: CudaStream) -> i32;
    fn cudaStreamSynchronize(stream: CudaStream) -> i32;
    fn cudaStreamBeginCapture(stream: CudaStream, mode: i32) -> i32;
    fn cudaStreamEndCapture(stream: CudaStream, p_graph: *mut CudaGraph) -> i32;
    fn cudaGraphInstantiateWithFlags(
        p_graph_exec: *mut CudaGraphExec,
        graph: CudaGraph,
        flags: u64,
    ) -> i32;
    fn cudaGraphLaunch(graph_exec: CudaGraphExec, stream: CudaStream) -> i32;
    fn cudaGraphDestroy(graph: CudaGraph) -> i32;
    fn cudaGraphExecDestroy(graph_exec: CudaGraphExec) -> i32;

    fn launch_embed_lookup_bf16(
        step: *const StepParams,
        embed_table: *const bf16,
        out_hidden: *mut bf16,
        hidden_size: i32,
        vocab_size: i32,
        stream: CudaStream,
    ) -> i32;

    fn launch_gemv_bf16(
        x: *const bf16,
        weight: *const bf16,
        out: *mut bf16,
        out_features: i32,
        in_features: i32,
        add_residual: bool,
        stream: CudaStream,
    ) -> i32;

    fn launch_gemv_w4a16(
        x: *const bf16,
        qweight: *const u32,
        scales: *const f16,
        qzeros: *const f16,
        out: *mut bf16,
        out_features: i32,
        in_features: i32,
        group_size: i32,
        add_residual: bool,
        stream: CudaStream,
    ) -> i32;

    fn launch_lm_head_bf16(
        norm_x: *const bf16,
        lm_head_w: *const bf16,
        logits_out: *mut f32,
        vocab_size: i32,
        hidden_size: i32,
        stream: CudaStream,
    ) -> i32;

    fn launch_rmsnorm_bf16(
        x: *const bf16,
        weight: *const bf16,
        out: *mut bf16,
        hidden_size: i32,
        eps: f32,
        stream: CudaStream,
    ) -> i32;

    fn launch_moe_layer_w4a16(
        norm_x: *const bf16,
        router_gate_w: *const bf16,
        gate_up_qw: *const u32,
        gate_up_sc: *const f16,
        gate_up_zr: *const f16,
        down_qw: *const u32,
        down_sc: *const f16,
        down_zr: *const f16,
        shared_gate_w: *const bf16,
        shared_gu_w: *const bf16,
        shared_down_w: *const bf16,
        d_topk_idx: *mut i32,
        d_topk_w: *mut f32,
        d_moe_accum: *mut f32,
        residual_io: *mut bf16,
        num_experts: i32,
        hidden_size: i32,
        inter_size: i32,
        shared_inter_size: i32,
        top_k: i32,
        group_size: i32,
        stream: CudaStream,
    ) -> i32;

    fn launch_gdn_recurrent_step(
        qkv_proj_out: *const bf16,
        decay_alpha: *const bf16,
        beta_gate: *const bf16,
        state_matrix: *mut f32,
        attn_out: *mut bf16,
        num_heads: i32,
        head_dim: i32,
        stream: CudaStream,
    ) -> i32;

    fn launch_qsa_sparse_step(
        step: *const StepParams,
        q: *const bf16,
        new_k: *const bf16,
        new_v: *const bf16,
        idx_q: *const bf16,
        block_keys: *mut bf16,
        k_cache: *mut i8,
        v_cache: *mut i8,
        k_scales: *mut f16,
        v_scales: *mut f16,
        d_indexer_scores: *mut f32,
        d_selected_blocks: *mut i32,
        attn_out: *mut bf16,
        max_blocks: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        idx_dim: i32,
        top_k_blocks: i32,
        stream: CudaStream,
    ) -> i32;

    fn launch_ple_uva_bridge(
        step: *const StepParams,
        host_mailbox_ctrl: *mut i32,
        host_ple_embed_out: *const bf16,
        hidden_io: *mut bf16,
        hidden_size: i32,
        stream: CudaStream,
    ) -> i32;
}

#[inline]
fn check_cuda(code: i32, ctx: &str) -> Result<()> {
    if code != CUDA_SUCCESS {
        bail!("CUDA error ({}) at {}", code, ctx);
    }
    Ok(())
}

pub fn set_device(device_id: i32) -> Result<()> {
    check_cuda(unsafe { cudaSetDevice(device_id) }, "cudaSetDevice")
}

pub fn vram_info() -> Result<(usize, usize)> {
    let mut free = 0usize;
    let mut total = 0usize;
    check_cuda(unsafe { cudaMemGetInfo(&mut free, &mut total) }, "cudaMemGetInfo")?;
    Ok((free, total))
}

pub struct DeviceBuffer {
    ptr: *mut c_void,
    bytes: usize,
}

unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let mut ptr = ptr::null_mut();
        check_cuda(unsafe { cudaMalloc(&mut ptr, bytes.max(16)) }, "cudaMalloc")?;
        Ok(Self { ptr, bytes })
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let buf = Self::alloc(data.len())?;
        buf.copy_from_host(data)?;
        Ok(buf)
    }

    pub fn copy_from_host(&self, data: &[u8]) -> Result<()> {
        if data.len() > self.bytes {
            bail!("Host slice ({}) exceeds DeviceBuffer ({})", data.len(), self.bytes);
        }
        check_cuda(
            unsafe {
                cudaMemcpy(
                    self.ptr,
                    data.as_ptr() as *const c_void,
                    data.len(),
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                )
            },
            "cudaMemcpy H2D",
        )
    }

    pub fn copy_from_host_async(&self, data: &[u8], stream: &ComputeStream) -> Result<()> {
        if data.len() > self.bytes {
            bail!("Host slice ({}) exceeds DeviceBuffer ({})", data.len(), self.bytes);
        }
        check_cuda(
            unsafe {
                cudaMemcpyAsync(
                    self.ptr,
                    data.as_ptr() as *const c_void,
                    data.len(),
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream.raw(),
                )
            },
            "cudaMemcpyAsync H2D",
        )
    }

    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<()> {
        if dst.len() > self.bytes {
            bail!("Host dst ({}) exceeds DeviceBuffer ({})", dst.len(), self.bytes);
        }
        check_cuda(
            unsafe {
                cudaMemcpy(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr,
                    dst.len(),
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "cudaMemcpy D2H",
        )
    }

    pub fn as_ptr<T>(&self) -> *const T {
        self.ptr as *const T
    }

    pub fn as_mut_ptr<T>(&self) -> *mut T {
        self.ptr as *mut T
    }

    pub fn len_bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = cudaFree(self.ptr);
            }
        }
    }
}

pub struct UvaPleMailbox {
    host_ctrl: *mut i32,
    dev_ctrl: *mut i32,
    host_embed: *mut bf16,
    dev_embed: *const bf16,
    hidden_size: usize,
}

unsafe impl Send for UvaPleMailbox {}
unsafe impl Sync for UvaPleMailbox {}

impl UvaPleMailbox {
    pub fn new(hidden_size: usize) -> Result<Self> {
        let mut h_ctrl = ptr::null_mut();
        let mut d_ctrl = ptr::null_mut();
        check_cuda(
            unsafe {
                cudaHostAlloc(&mut h_ctrl, 3 * std::mem::size_of::<i32>(), CUDA_HOST_ALLOC_MAPPED)
            },
            "cudaHostAlloc ctrl",
        )?;
        check_cuda(
            unsafe { cudaHostGetDevicePointer(&mut d_ctrl, h_ctrl, 0) },
            "cudaHostGetDevicePointer ctrl",
        )?;

        let mut h_emb = ptr::null_mut();
        let mut d_emb = ptr::null_mut();
        check_cuda(
            unsafe {
                cudaHostAlloc(
                    &mut h_emb,
                    hidden_size * std::mem::size_of::<bf16>(),
                    CUDA_HOST_ALLOC_MAPPED,
                )
            },
            "cudaHostAlloc embed",
        )?;
        check_cuda(
            unsafe { cudaHostGetDevicePointer(&mut d_emb, h_emb, 0) },
            "cudaHostGetDevicePointer embed",
        )?;

        unsafe {
            let ctrl_slice = std::slice::from_raw_parts_mut(h_ctrl as *mut i32, 3);
            ctrl_slice.fill(0);
        }

        Ok(Self {
            host_ctrl: h_ctrl as *mut i32,
            dev_ctrl: d_ctrl as *mut i32,
            host_embed: h_emb as *mut bf16,
            dev_embed: d_emb as *const bf16,
            hidden_size,
        })
    }

    #[inline]
    pub fn poll_once(&self, ple_table: &[bf16]) -> bool {
        unsafe {
            let req_seq = std::ptr::read_volatile(self.host_ctrl);
            let ack_seq = std::ptr::read_volatile(self.host_ctrl.add(2));
            if req_seq > ack_seq {
                let token_id = std::ptr::read_volatile(self.host_ctrl.add(1)) as usize;
                let offset = token_id.saturating_mul(self.hidden_size);
                let dst = std::slice::from_raw_parts_mut(self.host_embed, self.hidden_size);
                if offset + self.hidden_size <= ple_table.len() {
                    dst.copy_from_slice(&ple_table[offset..offset + self.hidden_size]);
                } else {
                    dst.fill(bf16::ZERO);
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                std::ptr::write_volatile(self.host_ctrl.add(2), req_seq);
                return true;
            }
        }
        false
    }

    pub fn device_ptrs(&self) -> (*mut i32, *const bf16) {
        (self.dev_ctrl, self.dev_embed)
    }
}

impl Drop for UvaPleMailbox {
    fn drop(&mut self) {
        unsafe {
            let _ = cudaFreeHost(self.host_ctrl as *mut c_void);
            let _ = cudaFreeHost(self.host_embed as *mut c_void);
        }
    }
}

pub struct ComputeStream {
    raw: CudaStream,
    graph_exec: Option<CudaGraphExec>,
}

unsafe impl Send for ComputeStream {}
unsafe impl Sync for ComputeStream {}

impl ComputeStream {
    pub fn new() -> Result<Self> {
        let mut raw = ptr::null_mut();
        check_cuda(unsafe { cudaStreamCreate(&mut raw) }, "cudaStreamCreate")?;
        Ok(Self {
            raw,
            graph_exec: None,
        })
    }

    pub fn raw(&self) -> CudaStream {
        self.raw
    }

    pub fn sync(&self) -> Result<()> {
        check_cuda(unsafe { cudaStreamSynchronize(self.raw) }, "cudaStreamSynchronize")
    }

    pub fn begin_capture(&self) -> Result<()> {
        check_cuda(
            unsafe { cudaStreamBeginCapture(self.raw, CUDA_STREAM_CAPTURE_MODE_GLOBAL) },
            "cudaStreamBeginCapture",
        )
    }

    pub fn end_capture(&mut self) -> Result<()> {
        let mut graph = ptr::null_mut();
        check_cuda(unsafe { cudaStreamEndCapture(self.raw, &mut graph) }, "cudaStreamEndCapture")?;
        let mut exec = ptr::null_mut();
        check_cuda(
            unsafe { cudaGraphInstantiateWithFlags(&mut exec, graph, 0) },
            "cudaGraphInstantiateWithFlags",
        )?;
        unsafe {
            let _ = cudaGraphDestroy(graph);
        }
        if let Some(old) = self.graph_exec.replace(exec) {
            unsafe {
                let _ = cudaGraphExecDestroy(old);
            }
        }
        Ok(())
    }

    pub fn has_captured_graph(&self) -> bool {
        self.graph_exec.is_some()
    }

    pub fn launch_captured(&self) -> Result<bool> {
        if let Some(exec) = self.graph_exec {
            check_cuda(unsafe { cudaGraphLaunch(exec, self.raw) }, "cudaGraphLaunch")?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn embed_lookup_bf16(
        &self,
        step: &DeviceBuffer,
        embed_table: &DeviceBuffer,
        out_hidden: &DeviceBuffer,
        hidden_size: usize,
        vocab_size: usize,
    ) -> Result<()> {
        check_cuda(
            unsafe {
                launch_embed_lookup_bf16(
                    step.as_ptr(),
                    embed_table.as_ptr(),
                    out_hidden.as_mut_ptr(),
                    hidden_size as i32,
                    vocab_size as i32,
                    self.raw,
                )
            },
            "launch_embed_lookup_bf16",
        )
    }

    pub fn gemv_bf16(
        &self,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        out: &DeviceBuffer,
        out_features: usize,
        in_features: usize,
        add_residual: bool,
    ) -> Result<()> {
        check_cuda(
            unsafe {
                launch_gemv_bf16(
                    x.as_ptr(),
                    weight.as_ptr(),
                    out.as_mut_ptr(),
                    out_features as i32,
                    in_features as i32,
                    add_residual,
                    self.raw,
                )
            },
            "launch_gemv_bf16",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_w4a16(
        &self,
        x: &DeviceBuffer,
        qweight: &DeviceBuffer,
        scales: &DeviceBuffer,
        qzeros: &DeviceBuffer,
        out: &DeviceBuffer,
        out_features: usize,
        in_features: usize,
        group_size: usize,
        add_residual: bool,
    ) -> Result<()> {
        check_cuda(
            unsafe {
                launch_gemv_w4a16(
                    x.as_ptr(),
                    qweight.as_ptr(),
                    scales.as_ptr(),
                    qzeros.as_ptr(),
                    out.as_mut_ptr(),
                    out_features as i32,
                    in_features as i32,
                    group_size as i32,
                    add_residual,
                    self.raw,
                )
            },
            "launch_gemv_w4a16",
        )
    }

    pub fn lm_head_bf16(
        &self,
        norm_x: &DeviceBuffer,
        lm_head_w: &DeviceBuffer,
        logits_out: &DeviceBuffer,
        vocab_size: usize,
        hidden_size: usize,
    ) -> Result<()> {
        check_cuda(
            unsafe {
                launch_lm_head_bf16(
                    norm_x.as_ptr(),
                    lm_head_w.as_ptr(),
                    logits_out.as_mut_ptr(),
                    vocab_size as i32,
                    hidden_size as i32,
                    self.raw,
                )
            },
            "launch_lm_head_bf16",
        )
    }

    pub fn rmsnorm(
        &self,
        x: &DeviceBuffer,
        weight: &DeviceBuffer,
        out: &DeviceBuffer,
        hidden_size: usize,
        eps: f32,
    ) -> Result<()> {
        check_cuda(
            unsafe {
                launch_rmsnorm_bf16(
                    x.as_ptr(),
                    weight.as_ptr(),
                    out.as_mut_ptr(),
                    hidden_size as i32,
                    eps,
                    self.raw,
                )
            },
            "launch_rmsnorm_bf16",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_layer_w4a16(
        &self,
        norm_x: &DeviceBuffer,
        router_gate_w: &DeviceBuffer,
        gate_up_qw: &DeviceBuffer,
        gate_up_sc: &DeviceBuffer,
        gate_up_zr: &DeviceBuffer,
        down_qw: &DeviceBuffer,
        down_sc: &DeviceBuffer,
        down_zr: &DeviceBuffer,
        shared_gate_w: &DeviceBuffer,
        shared_gu_w: &DeviceBuffer,
        shared_down_w: &DeviceBuffer,
        d_topk_idx: &DeviceBuffer,
        d_topk_w: &DeviceBuffer,
        d_moe_accum: &DeviceBuffer,
        residual_io: &DeviceBuffer,
        num_experts: usize,
        hidden_size: usize,
        inter_size: usize,
        shared_inter_size: usize,
        top_k: usize,
        group_size: usize,
    ) -> Result<()> {
        check_cuda(
            unsafe {
                launch_moe_layer_w4a16(
                    norm_x.as_ptr(),
                    router_gate_w.as_ptr(),
                    gate_up_qw.as_ptr(),
                    gate_up_sc.as_ptr(),
                    gate_up_zr.as_ptr(),
                    down_qw.as_ptr(),
                    down_sc.as_ptr(),
                    down_zr.as_ptr(),
                    shared_gate_w.as_ptr(),
                    shared_gu_w.as_ptr(),
                    shared_down_w.as_ptr(),
                    d_topk_idx.as_mut_ptr(),
                    d_topk_w.as_mut_ptr(),
                    d_moe_accum.as_mut_ptr(),
                    residual_io.as_mut_ptr(),
                    num_experts as i32,
                    hidden_size as i32,
                    inter_size as i32,
                    shared_inter_size as i32,
                    top_k as i32,
                    group_size as i32,
                    self.raw,
                )
            },
            "launch_moe_layer_w4a16",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_recurrent_step(
        &self,
        qkv_proj_out: &DeviceBuffer,
        decay_alpha: &DeviceBuffer,
        beta_gate: &DeviceBuffer,
        state_matrix: &DeviceBuffer,
        attn_out: &DeviceBuffer,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        check_cuda(
            unsafe {
                launch_gdn_recurrent_step(
                    qkv_proj_out.as_ptr(),
                    decay_alpha.as_ptr(),
                    beta_gate.as_ptr(),
                    state_matrix.as_mut_ptr(),
                    attn_out.as_mut_ptr(),
                    num_heads as i32,
                    head_dim as i32,
                    self.raw,
                )
            },
            "launch_gdn_recurrent_step",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qsa_sparse_step(
        &self,
        step: &DeviceBuffer,
        q: &DeviceBuffer,
        new_k: &DeviceBuffer,
        new_v: &DeviceBuffer,
        idx_q: &DeviceBuffer,
        block_keys: &DeviceBuffer,
        k_cache: &DeviceBuffer,
        v_cache: &DeviceBuffer,
        k_scales: &DeviceBuffer,
        v_scales: &DeviceBuffer,
        d_indexer_scores: &DeviceBuffer,
        d_selected_blocks: &DeviceBuffer,
        attn_out: &DeviceBuffer,
        max_blocks: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        idx_dim: usize,
        top_k_blocks: usize,
    ) -> Result<()> {
        check_cuda(
            unsafe {
                launch_qsa_sparse_step(
                    step.as_ptr(),
                    q.as_ptr(),
                    new_k.as_ptr(),
                    new_v.as_ptr(),
                    idx_q.as_ptr(),
                    block_keys.as_mut_ptr(),
                    k_cache.as_mut_ptr(),
                    v_cache.as_mut_ptr(),
                    k_scales.as_mut_ptr(),
                    v_scales.as_mut_ptr(),
                    d_indexer_scores.as_mut_ptr(),
                    d_selected_blocks.as_mut_ptr(),
                    attn_out.as_mut_ptr(),
                    max_blocks as i32,
                    num_q_heads as i32,
                    num_kv_heads as i32,
                    head_dim as i32,
                    idx_dim as i32,
                    top_k_blocks as i32,
                    self.raw,
                )
            },
            "launch_qsa_sparse_step",
        )
    }

    pub fn ple_uva_bridge(
        &self,
        step: &DeviceBuffer,
        mailbox: &UvaPleMailbox,
        hidden_io: &DeviceBuffer,
        hidden_size: usize,
    ) -> Result<()> {
        let (dev_ctrl, dev_embed) = mailbox.device_ptrs();
        check_cuda(
            unsafe {
                launch_ple_uva_bridge(
                    step.as_ptr(),
                    dev_ctrl,
                    dev_embed,
                    hidden_io.as_mut_ptr(),
                    hidden_size as i32,
                    self.raw,
                )
            },
            "launch_ple_uva_bridge",
        )
    }
}

impl Drop for ComputeStream {
    fn drop(&mut self) {
        unsafe {
            if let Some(exec) = self.graph_exec {
                let _ = cudaGraphExecDestroy(exec);
            }
            let _ = cudaStreamDestroy(self.raw);
        }
    }
}

#[repr(C)]
pub struct DeviceContext {
    pub device_id: i32,
    pub compute_stream: *mut c_void,
    pub p2p_stream: *mut c_void,
    pub rebalance_stream: *mut c_void,
    /// Buffer de staging pré-alocado para 1 expert Marlin (gate_up + down + scales)
    pub staging_expert_ptr: *mut c_void,
    pub expert_byte_size: usize,
    /// Buffer de ativações enviadas/recebidas por P2P (batch_max * hidden_dim * sizeof(half))
    pub p2p_act_buffer: *mut c_void,
}

pub struct MultiGpuContext {
    pub devices: Vec<DeviceContext>,
    /// Matriz [num_gpus][num_gpus] indicando acesso P2P direto (NVLink ou PCIe P2P sem bounce na CPU)
    pub p2p_matrix: Vec<Vec<bool>>,
    /// Indica se o par (i, j) está unido por NVLink (alta largura de banda / ~2us)
    pub nvlink_matrix: Vec<Vec<bool>>,
}

const CUDA_STREAM_NON_BLOCKING: u32 = 0x01;
const CUDA_DEV_P2P_ATTR_NATIVE_ATOMIC_SUPPORTED: i32 = 0x03;

#[repr(C)]
pub struct DeviceContext {
    pub device_id: i32,
    pub compute_stream: *mut c_void,
    pub p2p_stream: *mut c_void,
    pub rebalance_stream: *mut c_void,
    /// Buffer de staging pré-alocado para 1 expert Marlin (gate_up + down + scales)
    pub staging_expert_ptr: *mut c_void,
    pub expert_byte_size: usize,
    /// Buffer de ativações enviadas/recebidas por P2P (batch_max * hidden_dim * sizeof(half))
    pub p2p_act_buffer: *mut c_void,
}

unsafe impl Send for DeviceContext {}
unsafe impl Sync for DeviceContext {}

pub struct MultiGpuContext {
    pub devices: Vec<DeviceContext>,
    /// Matriz [num_gpus][num_gpus] indicando acesso P2P direto (NVLink ou PCIe P2P)
    pub p2p_matrix: Vec<Vec<bool>>,
    /// Indica se o par (i, j) está unido por NVLink (~2us de latência)
    pub nvlink_matrix: Vec<Vec<bool>>,
}

impl MultiGpuContext {
    pub fn new(
        device_ids: &[i32],
        expert_byte_size: usize,
        p2p_buffer_bytes: usize,
        enable_p2p: bool,
    ) -> Result<Self, String> {
        let n = device_ids.len();
        let mut devices = Vec::with_capacity(n);
        let mut p2p_matrix = vec![vec![false; n]; n];
        let mut nvlink_matrix = vec![vec![false; n]; n];

        for &dev in device_ids {
            let mut compute_stream = ptr::null_mut();
            let mut p2p_stream = ptr::null_mut();
            let mut rebalance_stream = ptr::null_mut();
            let mut staging_expert_ptr = ptr::null_mut();
            let mut p2p_act_buffer = ptr::null_mut();

            unsafe {
                let err = cudaSetDevice(dev);
                if err != 0 {
                    return Err(format!("cudaSetDevice({dev}) falhou com código {err}"));
                }

                // Prioridade alta (-1) para compute/P2P e baixa (0) para migração de experts
                if cudaStreamCreateWithPriority(&mut compute_stream, CUDA_STREAM_NON_BLOCKING, -1) != 0
                    || cudaStreamCreateWithPriority(&mut p2p_stream, CUDA_STREAM_NON_BLOCKING, -1) != 0
                    || cudaStreamCreateWithPriority(&mut rebalance_stream, CUDA_STREAM_NON_BLOCKING, 0) != 0
                {
                    return Err(format!("Falha ao criar streams CUDA na GPU {dev}"));
                }

                if cudaMalloc(&mut staging_expert_ptr, expert_byte_size) != 0
                    || cudaMalloc(&mut p2p_act_buffer, p2p_buffer_bytes) != 0
                {
                    return Err(format!("Falha ao alocar buffers multi-GPU na GPU {dev}"));
                }
            }

            devices.push(DeviceContext {
                device_id: dev,
                compute_stream,
                p2p_stream,
                rebalance_stream,
                staging_expert_ptr,
                expert_byte_size,
                p2p_act_buffer,
            });
        }

        if enable_p2p && n > 1 {
            for i in 0..n {
                unsafe {
                    if cudaSetDevice(device_ids[i]) != 0 {
                        continue;
                    }
                }
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let mut can_access = 0;
                    let mut native_atomic = 0;
                    unsafe {
                        cudaDeviceCanAccessPeer(&mut can_access, device_ids[i], device_ids[j]);
                        if can_access == 1 {
                            let _ = cudaDeviceEnablePeerAccess(device_ids[j], 0);
                            p2p_matrix[i][j] = true;

                            cudaDeviceGetP2PAttribute(
                                &mut native_atomic,
                                CUDA_DEV_P2P_ATTR_NATIVE_ATOMIC_SUPPORTED,
                                device_ids[i],
                                device_ids[j],
                            );
                            // Atômicos P2P nativos identificam o link NVLink entre as RTX 3090
                            nvlink_matrix[i][j] = native_atomic == 1;
                        }
                    }
                }
            }
        }

        Ok(Self {
            devices,
            p2p_matrix,
            nvlink_matrix,
        })
    }

    /// Executa a troca física 1:1 de um expert quente por um frio via DMA assíncrono.
    ///
    /// # Safety
    /// `slot_a_ptr` e `slot_b_ptr` devem ser ponteiros válidos alocados nas GPUs `gpu_a` e `gpu_b`
    /// com tamanho mínimo de `expert_byte_size` bytes.
    pub unsafe fn execute_expert_swap(
        &self,
        gpu_a: usize,
        slot_a_ptr: *mut c_void,
        gpu_b: usize,
        slot_b_ptr: *mut c_void,
    ) -> Result<(), String> {
        let dev_a = &self.devices[gpu_a];
        let dev_b = &self.devices[gpu_b];
        let bytes = dev_a.expert_byte_size;

        unsafe {
            // 1. Salva expert B no staging da GPU A
            let e1 = cudaMemcpyPeerAsync(
                dev_a.staging_expert_ptr,
                dev_a.device_id,
                slot_b_ptr,
                dev_b.device_id,
                bytes,
                dev_a.rebalance_stream,
            );
            // 2. Copia expert A diretamente para o slot de B
            let e2 = cudaMemcpyPeerAsync(
                slot_b_ptr,
                dev_b.device_id,
                slot_a_ptr,
                dev_a.device_id,
                bytes,
                dev_b.rebalance_stream,
            );
            if e1 != 0 || e2 != 0 {
                return Err(format!("Falha no cudaMemcpyPeerAsync (e1={e1}, e2={e2})"));
            }

            cudaStreamSynchronize(dev_a.rebalance_stream);
            cudaStreamSynchronize(dev_b.rebalance_stream);

            // 3. Copia staging (antigo B) para o slot de A
            let e3 = cudaMemcpyPeerAsync(
                slot_a_ptr,
                dev_a.device_id,
                dev_a.staging_expert_ptr,
                dev_a.device_id,
                bytes,
                dev_a.rebalance_stream,
            );
            if e3 != 0 {
                return Err(format!("Falha ao concluir swap no staging (e3={e3})"));
            }

            cudaStreamSynchronize(dev_a.rebalance_stream);
        }

        Ok(())
    }
}