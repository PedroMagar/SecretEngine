use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SplitMode {
    /// Divide camadas sequenciais inteiras entre GPUs (1 salto PCIe por fronteira)
    Layer,
    /// Divide experts proporcionalmente dentro de cada camada MoE (Expert Parallel assimétrico)
    Expert,
    /// Divide matrizes ao longo da dimensão oculta (AllReduce por camada)
    Tensor,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareConfig {
    pub device_ids: Vec<i32>,
    pub split_mode: SplitMode,
    /// Proporção de VRAM/capacidade por GPU (normalizada automaticamente para soma = 1.0)
    pub gpu_ratios: Vec<f32>,
    pub enable_p2p: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertRebalanceConfig {
    pub enabled: bool,
    pub ema_decay: f32,
    pub check_interval_tokens: usize,
    pub imbalance_threshold: f32,
    pub max_swaps_per_check: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MtpConfig {
    pub enabled: bool,
    pub draft_model_path: Option<String>,
    pub draft_steps: usize,
    pub mtp_device: i32,
}

#[derive(Debug, Deserialize, Clone)]
pub struct EngineFileConfig {
    pub model: ModelSection,
    pub hardware: HardwareSection,
    pub kv_cache: KvCacheSection,
    pub server: ServerSection,
}

#[derive(Debug, Deserialize, Clone)]
pub struct ModelSection {
    pub path: PathBuf,
    pub ple_path: Option<PathBuf>,
    pub max_context_len: usize,
}

#[derive(Debug, Deserialize, Clone)]
pub struct HardwareSection {
    pub device_id: i32,
    pub ple_placement: String,
    pub enable_cuda_graphs: bool,
    pub uva_poll_cpu_core: Option<usize>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct KvCacheSection {
    pub block_size: usize,
    pub qsa_top_k_blocks: usize,
}

#[derive(Debug, Deserialize, Clone)]
pub struct ServerSection {
    pub host: String,
    pub port: u16,
    pub model_alias: String,
}

impl EngineFileConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)?;
        Ok(toml::from_str(&raw)?)
    }
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct TensorSpan {
    pub offset: u64,
    pub bytes: u64,
    pub shape: Vec<usize>,
    pub dtype: String,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ModelManifest {
    pub architecture: String,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub group_size: usize,
    pub layer_types: Vec<String>,
    pub tensors: HashMap<String, TensorSpan>,
}