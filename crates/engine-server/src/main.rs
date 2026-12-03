use anyhow::Result;
use async_stream::stream;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use engine_core::{
    build_chat_prompt, telemetry_snapshot, EngineFileConfig, SamplingParams, SecretEngineRuntime,
};
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tracing::info;

#[derive(Parser, Debug)]
#[command(name = "secret-engine", about = "Secret Engine — Inferência Rust + CUDA Ampere")]
struct Cli {
    #[arg(long, default_value = "engine.toml")]
    config: PathBuf,
}

struct AppState {
    runtime: Mutex<SecretEngineRuntime>,
    model_alias: String,
    last_tps_bits: AtomicU64,
}

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct ChatCompletionRequest {
    messages: Vec<ChatMessage>,
    #[serde(default)]
    stream: bool,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    max_tokens: Option<usize>,
    // Extensões Secret Engine para agentes vs. sub-agentes
    context_multiplier: Option<f32>,   // Ex.: 2.0 -> 512k | 4.0 -> 1M
    max_context_tokens: Option<usize>, // Ex.: 131072 para sub-agentes
}

#[derive(Serialize)]
struct ChatChoice {
    index: usize,
    message: AssistantMessage,
    finish_reason: String,
}

#[derive(Serialize)]
struct AssistantMessage {
    role: String,
    content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
}

#[derive(Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
}

fn split_think_tags(raw: &str) -> (Option<String>, String) {
    if let Some(start) = raw.find("<think>") {
        if let Some(end) = raw.find("</think>") {
            let reasoning = raw[start + 7..end].trim().to_string();
            let content = raw[end + 8..].trim().to_string();
            return (Some(reasoning), content);
        }
    }
    (None, raw.to_string())
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

async fn health() -> &'static str {
    "ok"
}

async fn list_models(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": state.model_alias,
            "object": "model",
            "created": unix_now(),
            "owned_by": "secret-agency"
        }]
    }))
}

async fn metrics(State(state): State<Arc<AppState>>) -> String {
    let tps = f64::from_bits(state.last_tps_bits.load(Ordering::Relaxed));
    let snap = telemetry_snapshot(tps, 0);
    let mut out = String::new();
    for (k, v) in snap {
        out.push_str(&format!("{} {}\n", k, v));
    }
    out
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let pairs: Vec<(String, String)> = req
        .messages
        .into_iter()
        .map(|m| (m.role, m.content))
        .collect();
    let prompt = build_chat_prompt(&pairs);

    let params = SamplingParams {
        temperature: req.temperature.unwrap_or(0.7),
        top_p: req.top_p.unwrap_or(0.95),
        top_k: req.top_k.unwrap_or(20),
        min_p: req.min_p.unwrap_or(0.0),
        max_tokens: req.max_tokens.unwrap_or(2048),
    };

    let req_id = format!("chatcmpl-{}", unix_now());
    let model_name = state.model_alias.clone();

    if req.stream {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let state_bg = Arc::clone(&state);

        tokio::task::spawn_blocking(move || {
            if let Ok(mut rt) = state_bg.runtime.lock() {
                if let Ok((_, tps)) = rt.generate_sync(&prompt, &params, |tok| tx.send(tok).is_ok()) {
                    state_bg.last_tps_bits.store(tps.to_bits(), Ordering::Relaxed);
                }
            }
        });

        let sse_stream = stream! {
            while let Some(tok) = rx.recv().await {
                let payload = serde_json::json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": unix_now(),
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": { "content": tok },
                        "finish_reason": serde_json::Value::Null
                    }]
                });
                yield Ok::<Event, Infallible>(Event::default().data(payload.to_string()));
            }
            let stop_payload = serde_json::json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": unix_now(),
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop"
                }]
            });
            yield Ok(Event::default().data(stop_payload.to_string()));
            yield Ok(Event::default().data("[DONE]"));
        };

        return Sse::new(sse_stream).into_response();
    }

    let state_bg = Arc::clone(&state);
    let result = tokio::task::spawn_blocking(move || -> Result<String> {
        let mut rt = state_bg
            .runtime
            .lock()
            .map_err(|_| anyhow::anyhow!("Runtime lock poisoned"))?;
        let mut full_text = String::new();
        let (_, tps) = rt.generate_sync(&prompt, &params, |tok| {
            full_text.push_str(&tok);
            true
        })?;
        state_bg.last_tps_bits.store(tps.to_bits(), Ordering::Relaxed);
        Ok(full_text)
    })
    .await;

    match result {
        Ok(Ok(raw_text)) => {
            let (reasoning_content, content) = split_think_tags(&raw_text);
            let resp = ChatCompletionResponse {
                id: req_id,
                object: "chat.completion",
                created: unix_now(),
                model: model_name,
                choices: vec![ChatChoice {
                    index: 0,
                    message: AssistantMessage {
                        role: "assistant".to_string(),
                        content,
                        reasoning_content,
                    },
                    finish_reason: "stop".to_string(),
                }],
            };
            Json(resp).into_response()
        }
        _ => (StatusCode::INTERNAL_SERVER_ERROR, "Falha na inferência").into_response(),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt::init();
    let cli = Cli::parse();
    let cfg = EngineFileConfig::from_file(&cli.config)?;

    let bind_addr = format!("{}:{}", cfg.server.host, cfg.server.port);
    let model_alias = cfg.server.model_alias.clone();

    info!("Carregando Secret Engine a partir de {:?}...", cfg.model.path);
    let runtime = SecretEngineRuntime::load(cfg)?;

    let state = Arc::new(AppState {
        runtime: Mutex::new(runtime),
        model_alias,
        last_tps_bits: AtomicU64::new(0),
    });

    let app = Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(&bind_addr).await?;
    info!("Secret Engine escutando em http://{}", bind_addr);
    axum::serve(listener, app).await?;
    Ok(())
}