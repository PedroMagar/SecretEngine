use crate::config::{EngineFileConfig, ModelManifest};
use crate::kv_cache::{GdnLayerState, QsaLayerKv};
use crate::sampler::{SamplingParams, sample_next_token};
use anyhow::{Context, Result};
use engine_cuda::{ComputeStream, DeviceBuffer, StepParams, UvaPleMailbox, set_device};
use half::bf16;
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tokenizers::Tokenizer;
use tracing::info;

pub enum LinearWeight {
    Bf16(DeviceBuffer),
    W4A16 {
        qweight: DeviceBuffer,
        scales: DeviceBuffer,
        qzeros: DeviceBuffer,
        group_size: usize,
    },
}

impl LinearWeight {
    pub fn forward(
        &self,
        stream: &ComputeStream,
        x: &DeviceBuffer,
        out: &DeviceBuffer,
        out_features: usize,
        in_features: usize,
        add_residual: bool,
    ) -> Result<()> {
        match self {
            LinearWeight::Bf16(w) => {
                stream.gemv_bf16(x, w, out, out_features, in_features, add_residual)
            }
            LinearWeight::W4A16 {
                qweight,
                scales,
                qzeros,
                group_size,
            } => stream.gemv_w4a16(
                x,
                qweight,
                scales,
                qzeros,
                out,
                out_features,
                in_features,
                *group_size,
                add_residual,
            ),
        }
    }
}

pub enum AttentionBranch {
    Gdn {
        in_proj_qkv: LinearWeight,
        alpha_proj: LinearWeight,
        beta_proj: LinearWeight,
        out_proj: LinearWeight,
        state: GdnLayerState,
    },
    Qsa {
        q_proj: LinearWeight,
        k_proj: LinearWeight,
        v_proj: LinearWeight,
        idx_proj: LinearWeight,
        o_proj: LinearWeight,
        kv: QsaLayerKv,
    },
}

pub struct LayerWeights {
    pub input_norm: DeviceBuffer,
    pub post_attn_norm: DeviceBuffer,
    pub attn: AttentionBranch,
    pub router_gate: DeviceBuffer,
    pub gate_up_qw: DeviceBuffer,
    pub gate_up_sc: DeviceBuffer,
    pub gate_up_zr: DeviceBuffer,
    pub down_qw: DeviceBuffer,
    pub down_sc: DeviceBuffer,
    pub down_zr: DeviceBuffer,
    pub shared_gate: DeviceBuffer,
    pub shared_gu: DeviceBuffer,
    pub shared_down: DeviceBuffer,
}

pub struct SecretEngineRuntime {
    pub manifest: ModelManifest,
    pub cfg: EngineFileConfig,
    pub tokenizer: Tokenizer,
    embed_tokens_gpu: DeviceBuffer,
    final_norm_gpu: DeviceBuffer,
    lm_head_gpu: DeviceBuffer,
    layers: Vec<LayerWeights>,
    stream: ComputeStream,
    step_params_buf: DeviceBuffer,
    hidden_buf: DeviceBuffer,
    norm_buf: DeviceBuffer,
    q_buf: DeviceBuffer,
    k_buf: DeviceBuffer,
    v_buf: DeviceBuffer,
    attn_qkv_buf: DeviceBuffer,
    attn_out_buf: DeviceBuffer,
    decay_buf: DeviceBuffer,
    beta_buf: DeviceBuffer,
    idx_q_buf: DeviceBuffer,
    topk_idx_buf: DeviceBuffer,
    topk_w_buf: DeviceBuffer,
    moe_accum_buf: DeviceBuffer,
    indexer_scores_buf: DeviceBuffer,
    selected_blocks_buf: DeviceBuffer,
    logits_gpu_buf: DeviceBuffer,
    logits_host_bytes: Vec<u8>,
    max_qsa_blocks: usize,
    ple_mailbox: Option<Arc<UvaPleMailbox>>,
    ple_stop_flag: Arc<AtomicBool>,
}

impl SecretEngineRuntime {
    pub fn load(cfg: EngineFileConfig) -> Result<Self> {
        set_device(cfg.hardware.device_id)?;

        let manifest_raw = std::fs::read_to_string(cfg.model.path.join("manifest.json"))?;
        let manifest: ModelManifest = serde_json::from_str(&manifest_raw)?;
        let tokenizer = Tokenizer::from_file(cfg.model.path.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("Erro ao carregar tokenizer: {}", e))?;

        let backbone_file = File::open(cfg.model.path.join("backbone.sengine"))?;
        let backbone_mmap = unsafe { Mmap::map(&backbone_file)? };

        let upload = |name: &str, fallback_bytes: usize| -> Result<DeviceBuffer> {
            if let Some(span) = manifest.tensors.get(name) {
                let start = span.offset as usize;
                let end = start + span.bytes as usize;
                DeviceBuffer::from_bytes(&backbone_mmap[start..end])
            } else {
                DeviceBuffer::alloc(fallback_bytes)
            }
        };

        let load_linear = |base_name: &str, out_dim: usize, in_dim: usize| -> Result<LinearWeight> {
            let qw_key = format!("{}.qweight", base_name);
            if manifest.tensors.contains_key(&qw_key) {
                let gs = manifest.group_size;
                Ok(LinearWeight::W4A16 {
                    qweight: upload(&qw_key, out_dim * (in_dim / 8) * 4)?,
                    scales: upload(
                        &format!("{}.scales", base_name),
                        out_dim * (in_dim / gs) * 2,
                    )?,
                    qzeros: upload(
                        &format!("{}.qzeros", base_name),
                        out_dim * (in_dim / gs) * 2,
                    )?,
                    group_size: gs,
                })
            } else {
                Ok(LinearWeight::Bf16(upload(
                    &format!("{}.weight", base_name),
                    out_dim * in_dim * 2,
                )?))
            }
        };

        let h = manifest.hidden_size;
        let e = manifest.num_experts;
        let inter = manifest.moe_intermediate_size;
        let sh_inter = manifest.shared_intermediate_size;
        let gs = manifest.group_size;
        let q_dim = manifest.num_attention_heads * manifest.head_dim;
        let kv_dim = manifest.num_key_value_heads * manifest.head_dim;
        let idx_dim = 64usize;

        let embed_tokens_gpu = upload("embed_tokens.weight", manifest.vocab_size * h * 2)?;
        let final_norm_gpu = upload("norm.weight", h * 2)?;
        let lm_head_gpu = if manifest.tensors.contains_key("lm_head.weight") {
            upload("lm_head.weight", manifest.vocab_size * h * 2)?
        } else {
            upload("embed_tokens.weight", manifest.vocab_size * h * 2)?
        };

        let mut layers = Vec::with_capacity(manifest.num_layers);
        for l in 0..manifest.num_layers {
            let prefix = format!("layers.{}", l);
            let is_qsa = manifest
                .layer_types
                .get(l)
                .map(|s| s == "full_attention")
                .unwrap_or(false);

            let attn = if is_qsa {
                AttentionBranch::Qsa {
                    q_proj: load_linear(&format!("{}.self_attn.q_proj", prefix), q_dim, h)?,
                    k_proj: load_linear(&format!("{}.self_attn.k_proj", prefix), kv_dim, h)?,
                    v_proj: load_linear(&format!("{}.self_attn.v_proj", prefix), kv_dim, h)?,
                    idx_proj: load_linear(&format!("{}.self_attn.indexer_proj", prefix), idx_dim, h)?,
                    o_proj: load_linear(&format!("{}.self_attn.o_proj", prefix), h, q_dim)?,
                    kv: QsaLayerKv::allocate(
                        cfg.model.max_context_len,
                        manifest.num_key_value_heads,
                        manifest.head_dim,
                        idx_dim,
                    )?,
                }
            } else {
                AttentionBranch::Gdn {
                    in_proj_qkv: load_linear(
                        &format!("{}.linear_attn.in_proj_qkv", prefix),
                        3 * q_dim,
                        h,
                    )?,
                    alpha_proj: load_linear(
                        &format!("{}.linear_attn.a_proj", prefix),
                        manifest.num_attention_heads,
                        h,
                    )?,
                    beta_proj: load_linear(
                        &format!("{}.linear_attn.b_proj", prefix),
                        manifest.num_attention_heads,
                        h,
                    )?,
                    out_proj: load_linear(&format!("{}.linear_attn.out_proj", prefix), h, q_dim)?,
                    state: GdnLayerState::allocate(
                        manifest.num_attention_heads,
                        manifest.head_dim,
                    )?,
                }
            };

            layers.push(LayerWeights {
                input_norm: upload(&format!("{}.input_layernorm.weight", prefix), h * 2)?,
                post_attn_norm: upload(&format!("{}.post_attention_layernorm.weight", prefix), h * 2)?,
                attn,
                router_gate: upload(&format!("{}.mlp.gate.weight", prefix), e * h * 2)?,
                gate_up_qw: upload(
                    &format!("{}.mlp.experts.gate_up_proj.qweight", prefix),
                    e * 2 * inter * (h / 8) * 4,
                )?,
                gate_up_sc: upload(
                    &format!("{}.mlp.experts.gate_up_proj.scales", prefix),
                    e * 2 * inter * (h / gs) * 2,
                )?,
                gate_up_zr: upload(
                    &format!("{}.mlp.experts.gate_up_proj.qzeros", prefix),
                    e * 2 * inter * (h / gs) * 2,
                )?,
                down_qw: upload(
                    &format!("{}.mlp.experts.down_proj.qweight", prefix),
                    e * h * (inter / 8) * 4,
                )?,
                down_sc: upload(
                    &format!("{}.mlp.experts.down_proj.scales", prefix),
                    e * h * (inter / gs) * 2,
                )?,
                down_zr: upload(
                    &format!("{}.mlp.experts.down_proj.qzeros", prefix),
                    e * h * (inter / gs) * 2,
                )?,
                shared_gate: upload(&format!("{}.mlp.shared_expert_gate.weight", prefix), h * 2)?,
                shared_gu: upload(
                    &format!("{}.mlp.shared_expert.gate_up_proj.weight", prefix),
                    2 * sh_inter * h * 2,
                )?,
                shared_down: upload(
                    &format!("{}.mlp.shared_expert.down_proj.weight", prefix),
                    h * sh_inter * 2,
                )?,
            });
        }

        let ple_stop_flag = Arc::new(AtomicBool::new(false));
        let ple_mailbox = if let Some(ple_path) = &cfg.model.ple_path {
            if ple_path.exists() {
                let mailbox = Arc::new(UvaPleMailbox::new(h)?);
                let ple_file = File::open(ple_path)?;
                let ple_mmap = unsafe { Mmap::map(&ple_file)? };
                let mb_clone = Arc::clone(&mailbox);
                let stop_clone = Arc::clone(&ple_stop_flag);
                let pin_core = cfg.hardware.uva_poll_cpu_core;

                std::thread::spawn(move || {
                    if let Some(core_idx) = pin_core
                        && let Some(cores) = core_affinity::get_core_ids()
                        && let Some(core) = cores.get(core_idx)
                    {
                        core_affinity::set_for_current(*core);
                    }
                    let ple_slice: &[bf16] = bytemuck::cast_slice(&ple_mmap);
                    while !stop_clone.load(Ordering::Relaxed) {
                        if !mb_clone.poll_once(ple_slice) {
                            std::hint::spin_loop();
                        }
                    }
                });
                info!("Ponte UVA Zero-Break ativa para PLE em {:?}", ple_path);
                Some(mailbox)
            } else {
                None
            }
        } else {
            None
        };

        let max_qsa_blocks = (cfg.model.max_context_len + 3) / 4;
        let vocab_bytes = manifest.vocab_size * std::mem::size_of::<f32>();

        Ok(Self {
            step_params_buf: DeviceBuffer::alloc(std::mem::size_of::<StepParams>())?,
            hidden_buf: DeviceBuffer::alloc(h * 2)?,
            norm_buf: DeviceBuffer::alloc(h * 2)?,
            q_buf: DeviceBuffer::alloc(q_dim * 2)?,
            k_buf: DeviceBuffer::alloc(kv_dim * 2)?,
            v_buf: DeviceBuffer::alloc(kv_dim * 2)?,
            attn_qkv_buf: DeviceBuffer::alloc(3 * q_dim * 2)?,
            attn_out_buf: DeviceBuffer::alloc(q_dim * 2)?,
            decay_buf: DeviceBuffer::alloc(manifest.num_attention_heads * 2)?,
            beta_buf: DeviceBuffer::alloc(manifest.num_attention_heads * 2)?,
            idx_q_buf: DeviceBuffer::alloc(idx_dim * 2)?,
            topk_idx_buf: DeviceBuffer::alloc(manifest.num_experts_per_tok * 4)?,
            topk_w_buf: DeviceBuffer::alloc(manifest.num_experts_per_tok * 4)?,
            moe_accum_buf: DeviceBuffer::alloc(h * 4)?,
            indexer_scores_buf: DeviceBuffer::alloc(max_qsa_blocks * 4)?,
            selected_blocks_buf: DeviceBuffer::alloc(cfg.kv_cache.qsa_top_k_blocks * 4)?,
            logits_gpu_buf: DeviceBuffer::alloc(vocab_bytes)?,
            logits_host_bytes: vec![0u8; vocab_bytes],
            max_qsa_blocks,
            embed_tokens_gpu,
            final_norm_gpu,
            lm_head_gpu,
            manifest,
            cfg,
            tokenizer,
            layers,
            stream: ComputeStream::new()?,
            ple_mailbox,
            ple_stop_flag,
        })
    }

    fn enqueue_forward_graph(&self) -> Result<()> {
        let h = self.manifest.hidden_size;
        let eps = self.manifest.rms_norm_eps;
        let q_dim = self.manifest.num_attention_heads * self.manifest.head_dim;
        let kv_dim = self.manifest.num_key_value_heads * self.manifest.head_dim;

        self.stream.embed_lookup_bf16(
            &self.step_params_buf,
            &self.embed_tokens_gpu,
            &self.hidden_buf,
            h,
            self.manifest.vocab_size,
        )?;

        if let Some(ref mailbox) = self.ple_mailbox {
            self.stream
                .ple_uva_bridge(&self.step_params_buf, mailbox, &self.hidden_buf, h)?;
        }

        for layer in &self.layers {
            self.stream
                .rmsnorm(&self.hidden_buf, &layer.input_norm, &self.norm_buf, h, eps)?;

            match &layer.attn {
                AttentionBranch::Gdn {
                    in_proj_qkv,
                    alpha_proj,
                    beta_proj,
                    out_proj,
                    state,
                } => {
                    in_proj_qkv.forward(
                        &self.stream,
                        &self.norm_buf,
                        &self.attn_qkv_buf,
                        3 * q_dim,
                        h,
                        false,
                    )?;
                    alpha_proj.forward(
                        &self.stream,
                        &self.norm_buf,
                        &self.decay_buf,
                        self.manifest.num_attention_heads,
                        h,
                        false,
                    )?;
                    beta_proj.forward(
                        &self.stream,
                        &self.norm_buf,
                        &self.beta_buf,
                        self.manifest.num_attention_heads,
                        h,
                        false,
                    )?;
                    self.stream.gdn_recurrent_step(
                        &self.attn_qkv_buf,
                        &self.decay_buf,
                        &self.beta_buf,
                        &state.state_matrix,
                        &self.attn_out_buf,
                        self.manifest.num_attention_heads,
                        self.manifest.head_dim,
                    )?;
                    out_proj.forward(&self.stream, &self.attn_out_buf, &self.hidden_buf, h, q_dim, true)?;
                }
                AttentionBranch::Qsa {
                    q_proj,
                    k_proj,
                    v_proj,
                    idx_proj,
                    o_proj,
                    kv,
                } => {
                    q_proj.forward(&self.stream, &self.norm_buf, &self.q_buf, q_dim, h, false)?;
                    k_proj.forward(&self.stream, &self.norm_buf, &self.k_buf, kv_dim, h, false)?;
                    v_proj.forward(&self.stream, &self.norm_buf, &self.v_buf, kv_dim, h, false)?;
                    idx_proj.forward(&self.stream, &self.norm_buf, &self.idx_q_buf, 64, h, false)?;

                    self.stream.qsa_sparse_step(
                        &self.step_params_buf,
                        &self.q_buf,
                        &self.k_buf,
                        &self.v_buf,
                        &self.idx_q_buf,
                        &kv.block_keys,
                        &kv.k_cache,
                        &kv.v_cache,
                        &kv.k_scales,
                        &kv.v_scales,
                        &self.indexer_scores_buf,
                        &self.selected_blocks_buf,
                        &self.attn_out_buf,
                        self.max_qsa_blocks,
                        self.manifest.num_attention_heads,
                        self.manifest.num_key_value_heads,
                        self.manifest.head_dim,
                        64,
                        self.cfg.kv_cache.qsa_top_k_blocks,
                    )?;
                    o_proj.forward(&self.stream, &self.attn_out_buf, &self.hidden_buf, h, q_dim, true)?;
                }
            }

            self.stream
                .rmsnorm(&self.hidden_buf, &layer.post_attn_norm, &self.norm_buf, h, eps)?;

            self.stream.moe_layer_w4a16(
                &self.norm_buf,
                &layer.router_gate,
                &layer.gate_up_qw,
                &layer.gate_up_sc,
                &layer.gate_up_zr,
                &layer.down_qw,
                &layer.down_sc,
                &layer.down_zr,
                &layer.shared_gate,
                &layer.shared_gu,
                &layer.shared_down,
                &self.topk_idx_buf,
                &self.topk_w_buf,
                &self.moe_accum_buf,
                &self.hidden_buf,
                self.manifest.num_experts,
                h,
                self.manifest.moe_intermediate_size,
                self.manifest.shared_intermediate_size,
                self.manifest.num_experts_per_tok,
                self.manifest.group_size,
            )?;
        }

        self.stream
            .rmsnorm(&self.hidden_buf, &self.final_norm_gpu, &self.norm_buf, h, eps)?;
        self.stream.lm_head_bf16(
            &self.norm_buf,
            &self.lm_head_gpu,
            &self.logits_gpu_buf,
            self.manifest.vocab_size,
            h,
        )
    }

    pub fn forward_token(&mut self, token_id: u32, pos: usize, use_graph: bool) -> Result<&mut [f32]> {
        let params = StepParams {
            token_id: token_id as i32,
            pos: pos as i32,
            seq_step: (pos + 1) as i32,
            _pad: 0,
        };
        self.step_params_buf
            .copy_from_host_async(bytemuck::bytes_of(&params), &self.stream)?;

        if use_graph && self.cfg.hardware.enable_cuda_graphs {
            if !self.stream.has_captured_graph() {
                self.stream.begin_capture()?;
                self.enqueue_forward_graph()?;
                self.stream.end_capture()?;
            }
            self.stream.launch_captured()?;
        } else {
            self.enqueue_forward_graph()?;
        }

        self.stream.sync()?;
        self.logits_gpu_buf.copy_to_host(&mut self.logits_host_bytes)?;
        Ok(bytemuck::cast_slice_mut(&mut self.logits_host_bytes))
    }

    pub fn generate_sync<F>(
        &mut self,
        prompt: &str,
        params: &SamplingParams,
        mut on_token: F,
    ) -> Result<(usize, f64)>
    where
        F: FnMut(String) -> bool,
    {
        let encoding = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| anyhow::anyhow!("Erro de tokenização: {}", e))?;
        let prompt_ids: Vec<u32> = encoding.get_ids().to_vec();

        let mut pos = 0usize;
        for (idx, &tid) in prompt_ids.iter().enumerate() {
            let is_last = idx + 1 == prompt_ids.len();
            let _ = self.forward_token(tid, pos, is_last)?;
            pos += 1;
        }

        let eos_id = self
            .tokenizer
            .token_to_id("<|im_end|>")
            .or_else(|| self.tokenizer.token_to_id("<|endoftext|>"))
            .unwrap_or(151645);

        let t0 = Instant::now();
        let mut generated = 0usize;

        for _ in 0..params.max_tokens {
            if pos >= self.cfg.model.max_context_len {
                break;
            }
            let logits: &mut [f32] = bytemuck::cast_slice_mut(&mut self.logits_host_bytes);
            let next_id = sample_next_token(logits, params);
            if next_id == eos_id {
                break;
            }
            generated += 1;

            let piece = self
                .tokenizer
                .decode(&[next_id], false)
                .context("Falha ao decodificar token")?;

            if !on_token(piece) {
                break;
            }

            let _ = self.forward_token(next_id, pos, true)?;
            pos += 1;
        }

        let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
        Ok((generated, generated as f64 / elapsed))
    }
}

impl Drop for SecretEngineRuntime {
    fn drop(&mut self) {
        self.ple_stop_flag.store(true, Ordering::Relaxed);
    }
}

pub fn build_chat_prompt(messages: &[(String, String)]) -> String {
    let mut out = String::new();
    for (role, content) in messages {
        out.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", role, content));
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

pub fn telemetry_snapshot(decode_tps: f64, ctx_tokens: usize) -> HashMap<&'static str, f64> {
    let (free_vram, total_vram) = engine_cuda::vram_info().unwrap_or((0, 0));
    let mut m = HashMap::new();
    m.insert("secret_engine_decode_tps", decode_tps);
    m.insert("secret_engine_context_tokens", ctx_tokens as f64);
    m.insert(
        "secret_engine_vram_used_bytes",
        (total_vram.saturating_sub(free_vram)) as f64,
    );
    m
}

pub struct SpeculativeStepResult {
    pub accepted_tokens: Vec<u32>,
    pub next_hidden_state: DeviceTensor,
}

impl SecretModel {
    pub unsafe fn step_decode_with_mtp(
        &mut self,
        last_token: u32,
        last_hidden: &DeviceTensor,
        pos_offset: usize,
    ) -> Result<SpeculativeStepResult, String> {
        // 1. Se MTP estiver desativado, executa passo padrão (batch = 1)
        if !self.config.mtp.enabled || self.mtp_head.is_none() {
            let (logits, hidden) = self.forward_backbone(&[last_token], pos_offset)?;
            let next_tok = self.sampler.sample(&logits[0]);
            self.maybe_rebalance_experts(1);
            return Ok(SpeculativeStepResult {
                accepted_tokens: vec![next_tok],
                next_hidden_state: hidden,
            });
        }

        let draft_steps = self.config.mtp.draft_steps;

        // 2. Salva checkpoint do KV Cache (16 camadas QSA) e dos estados recorrentes (48 camadas Gated DeltaNet)
        let kv_checkpoint = self.kv_cache.len();
        let deltanet_snapshot = self.deltanet_states.clone_device_buffers();

        // 3. Gera K tokens de rascunho localmente na GPU 0 (CMP 170HX)
        let draft_tokens = self
            .mtp_head
            .as_mut()
            .unwrap()
            .propose_drafts(last_token, last_hidden, pos_offset, draft_steps)?;

        let mut verify_tokens = Vec::with_capacity(draft_tokens.len() + 1);
        verify_tokens.push(last_token);
        verify_tokens.extend_from_slice(&draft_tokens);

        // 4. Verifica todos os (K + 1) tokens em 1 única passada batched (amortiza latência PCIe/NVLink)
        let (batch_logits, batch_hiddens) = self.forward_backbone(&verify_tokens, pos_offset)?;

        let mut accepted = Vec::with_capacity(verify_tokens.len());
        let mut accepted_count = 0;

        for i in 0..draft_tokens.len() {
            let target_tok = self.sampler.sample(&batch_logits[i]);
            accepted.push(target_tok);
            accepted_count += 1;

            if target_tok != draft_tokens[i] {
                // Divergência: descarta rascunhos seguintes
                break;
            }
        }

        // Se todos os K rascunhos foram aceitos, aproveita também o (K+1)-ésimo token bônus do backbone
        if accepted_count == draft_tokens.len() {
            let bonus_tok = self.sampler.sample(&batch_logits[draft_tokens.len()]);
            accepted.push(bonus_tok);
            accepted_count += 1;
        }

        // 5. Rollback determinístico do KV Cache e do estado recorrente do Gated DeltaNet
        let final_seq_len = kv_checkpoint + accepted_count;
        self.kv_cache.truncate(final_seq_len);
        self.deltanet_states
            .restore_and_advance(&deltanet_snapshot, &verify_tokens[..accepted_count])?;

        // 6. Executa eventual swap 1:1 de experts fora da janela crítica de verificação
        self.maybe_rebalance_experts(accepted_count);

        let last_valid_hidden = batch_hiddens.slice_token(accepted_count - 1);
        Ok(SpeculativeStepResult {
            accepted_tokens: accepted,
            next_hidden_state: last_valid_hidden,
        })
    }
}