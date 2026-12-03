use anyhow::{bail, Context, Result};
use clap::Parser;
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

#[derive(Parser, Debug)]
#[command(name = "secret-convert", about = "Converte checkpoints REAP/REAM W4A16 ou BF16 para .sengine")]
struct Args {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 128)]
    group_size: usize,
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

fn extract_usize(cfg: &Value, keys: &[&str], default: usize) -> usize {
    let text_cfg = cfg.get("text_config").unwrap_or(cfg);
    for k in keys {
        if let Some(v) = text_cfg.get(*k).and_then(|v| v.as_u64()) {
            return v as usize;
        }
        if let Some(v) = cfg.get(*k).and_then(|v| v.as_u64()) {
            return v as usize;
        }
    }
    default
}

fn quantize_bf16_to_w4a16_rowwise(
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let src: &[bf16] = bytemuck::cast_slice(bf16_bytes);
    let packed_cols = cols / 8;
    let num_groups = cols / group_size;

    let mut qweight = vec![0u32; rows * packed_cols];
    let mut scales = vec![f16::ZERO; rows * num_groups];
    let mut zeros = vec![f16::ZERO; rows * num_groups];

    for r in 0..rows {
        let row_slice = &src[r * cols..(r + 1) * cols];
        for g in 0..num_groups {
            let g_slice = &row_slice[g * group_size..(g + 1) * group_size];
            let mut min_v = f32::MAX;
            let mut max_v = f32::MIN;
            for &v in g_slice {
                let fv = v.to_f32();
                min_v = min_v.min(fv);
                max_v = max_v.max(fv);
            }
            let scale = ((max_v - min_v) / 15.0).max(1e-7);
            let zero = (-min_v / scale).round().clamp(0.0, 15.0);

            scales[r * num_groups + g] = f16::from_f32(scale);
            zeros[r * num_groups + g] = f16::from_f32(zero);

            for i in 0..group_size {
                let c = g * group_size + i;
                let fv = row_slice[c].to_f32();
                let q = ((fv / scale) + zero).round().clamp(0.0, 15.0) as u32;
                let word_idx = r * packed_cols + (c / 8);
                let bit_shift = (c % 8) * 4;
                qweight[word_idx] |= q << bit_shift;
            }
        }
    }

    (
        bytemuck::cast_slice(&qweight).to_vec(),
        bytemuck::cast_slice(&scales).to_vec(),
        bytemuck::cast_slice(&zeros).to_vec(),
    )
}

fn align_up(offset: u64, align: u64) -> u64 {
    (offset + align - 1) & !(align - 1)
}

fn main() -> Result<()> {
    let args = Args::parse();
    fs::create_dir_all(&args.output)?;

    let config_raw = fs::read_to_string(args.input.join("config.json"))
        .context("config.json não encontrado no diretório de entrada")?;
    let cfg: Value = serde_json::from_str(&config_raw)?;

    let hidden_size = extract_usize(&cfg, &["hidden_size"], 2560);
    let num_layers = extract_usize(&cfg, &["num_hidden_layers"], 48);
    let num_experts = extract_usize(&cfg, &["num_experts", "num_routed_experts"], 288);
    let num_experts_per_tok = extract_usize(&cfg, &["num_experts_per_tok"], 10);
    let moe_intermediate_size = extract_usize(&cfg, &["moe_intermediate_size"], 640);
    let shared_intermediate_size = extract_usize(&cfg, &["shared_expert_intermediate_size"], 2560);
    let num_attention_heads = extract_usize(&cfg, &["num_attention_heads"], 16);
    let num_key_value_heads = extract_usize(&cfg, &["num_key_value_heads"], 4);
    let head_dim = extract_usize(&cfg, &["head_dim"], 256);
    let vocab_size = extract_usize(&cfg, &["vocab_size"], 151936);

    let text_cfg = cfg.get("text_config").unwrap_or(&cfg);
    let layer_types: Vec<String> = text_cfg
        .get("layer_types")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .map(|x| x.as_str().unwrap_or("linear_attention").to_string())
                .collect()
        })
        .unwrap_or_else(|| {
            (0..num_layers)
                .map(|i| {
                    if (i + 1) % 4 == 0 {
                        "full_attention".to_string()
                    } else {
                        "linear_attention".to_string()
                    }
                })
                .collect()
        });

    let mut shard_paths: Vec<PathBuf> = fs::read_dir(&args.input)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    shard_paths.sort();

    if shard_paths.is_empty() {
        bail!("Nenhum arquivo .safetensors encontrado em {:?}", args.input);
    }

    let backbone_path = args.output.join("backbone.sengine");
    let mut writer = BufWriter::new(File::create(&backbone_path)?);
    let mut cursor: u64 = 0;
    let mut spans = HashMap::new();

    let mut write_aligned = |name: String, shape: Vec<usize>, dtype: &str, data: &[u8]| -> Result<()> {
        let aligned = align_up(cursor, 128);
        if aligned > cursor {
            let pad = vec![0u8; (aligned - cursor) as usize];
            writer.write_all(&pad)?;
            cursor = aligned;
        }
        writer.write_all(data)?;
        spans.insert(
            name,
            TensorSpan {
                offset: cursor,
                bytes: data.len() as u64,
                shape,
                dtype: dtype.to_string(),
            },
        );
        cursor += data.len() as u64;
        Ok(())
    };

    for shard in &shard_paths {
        println!("Processando shard {:?}...", shard.file_name().unwrap());
        let file = File::open(shard)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&mmap)?;

        for (name, view) in st.tensors() {
            let clean_name = name
                .strip_prefix("model.language_model.")
                .or_else(|| name.strip_prefix("model."))
                .unwrap_or(&name)
                .to_string();

            let shape = view.shape().to_vec();
            let raw = view.data();

            // Se o tensor for expert BF16 não-quantizado, converte para W4A16 empacotado
            let is_unquantized_expert = (clean_name.ends_with("mlp.experts.gate_up_proj")
                || clean_name.ends_with("mlp.experts.down_proj"))
                && shape.len() == 3;

            if is_unquantized_expert {
                let experts = shape[0];
                let rows = experts * shape[1];
                let cols = shape[2];
                let (qw, sc, zr) = quantize_bf16_to_w4a16_rowwise(raw, rows, cols, args.group_size);
                write_aligned(
                    format!("{}.qweight", clean_name),
                    vec![experts, shape[1], cols / 8],
                    "U32",
                    &qw,
                )?;
                write_aligned(
                    format!("{}.scales", clean_name),
                    vec![experts, shape[1], cols / args.group_size],
                    "F16",
                    &sc,
                )?;
                write_aligned(
                    format!("{}.qzeros", clean_name),
                    vec![experts, shape[1], cols / args.group_size],
                    "F16",
                    &zr,
                )?;
            } else {
                let dtype_str = format!("{:?}", view.dtype());
                write_aligned(clean_name, shape, &dtype_str, raw)?;
            }
        }
    }
    writer.flush()?;

    // Copia tokenizer.json se existir
    let tok_src = args.input.join("tokenizer.json");
    if tok_src.exists() {
        fs::copy(&tok_src, args.output.join("tokenizer.json"))?;
    }

    let manifest = ModelManifest {
        architecture: "qwen3.8-flash-next-ream".to_string(),
        hidden_size,
        num_layers,
        num_experts,
        num_experts_per_tok,
        moe_intermediate_size,
        shared_intermediate_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        vocab_size,
        rms_norm_eps: 1e-6,
        group_size: args.group_size,
        layer_types,
        tensors: spans,
    };

    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    fs::write(args.output.join("manifest.json"), manifest_json)?;

    println!(
        "Conversão concluída: {} experts, {} camadas -> {:?} ({:.2} GB)",
        num_experts,
        num_layers,
        backbone_path,
        cursor as f64 / 1e9
    );
    Ok(())
}