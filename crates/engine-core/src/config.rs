use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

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