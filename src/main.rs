mod ollama;
mod prompts;
mod protocol;

use anyhow::Result;
use ollama::{OllamaClient, OllamaConfig, CancellationToken};
use prompts::{
    build_chat_prompt, build_command_prompt, chat_system_prompt, estimate_tokens,
    system_prompt, INPUT_TOKEN_BUDGET,
};
use protocol::{Request, Response, RpcEnvelope, SettingsParams};
use serde_json::Value;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::Instant,
};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tracing::{debug, error, info, warn};

// ──────────────────────────────────────────────────────────────────────────────
// Engine state
// ──────────────────────────────────────────────────────────────────────────────

#[derive(Clone)]
struct Engine {
    client: OllamaClient,
    config: Arc<Mutex<OllamaConfig>>,
    /// Map of in-flight request_id → CancellationToken
    active: Arc<Mutex<HashMap<u64, CancellationToken>>>,
}

impl Engine {
    fn new() -> Result<Self> {
        Ok(Self {
            client: OllamaClient::new()?,
            config: Arc::new(Mutex::new(OllamaConfig::default())),
            active: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    fn apply_settings(&self, params: &SettingsParams) {
        let mut cfg = self.config.lock().unwrap();
        if let Some(url) = &params.ollama_url {
            cfg.base_url = url.clone();
        }
        if let Some(model) = &params.model {
            cfg.model = model.clone();
        }
        if let Some(temp) = params.temperature {
            cfg.temperature = temp.clamp(0.0, 1.0);
        }
    }

    fn get_config(&self) -> OllamaConfig {
        self.config.lock().unwrap().clone()
    }

    fn register(&self, id: u64) -> CancellationToken {
        let token = CancellationToken::new();
        self.active.lock().unwrap().insert(id, token.clone());
        token
    }

    fn cancel(&self, id: u64) {
        if let Some(token) = self.active.lock().unwrap().remove(&id) {
            token.cancel();
        }
    }

    fn finish(&self, id: u64) {
        self.active.lock().unwrap().remove(&id);
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// RPC helpers
// ──────────────────────────────────────────────────────────────────────────────

async fn send(writer: &Arc<Mutex<tokio::io::Stdout>>, resp: Response) {
    match serde_json::to_string(&resp) {
        Ok(mut line) => {
            line.push('\n');
            let mut w = writer.lock().unwrap();
            // We drop the write error — if stdout is closed, we're shutting down.
            let _ = w.write_all(line.as_bytes()).await;
            let _ = w.flush().await;
        }
        Err(e) => error!("failed to serialise response: {e}"),
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Request handlers
// ──────────────────────────────────────────────────────────────────────────────

async fn handle_run_command(
    id: u64,
    params: protocol::RunCommandParams,
    engine: Engine,
    writer: Arc<Mutex<tokio::io::Stdout>>,
) {
    let cancel = engine.register(id);
    let cfg = engine.get_config();

    let system = system_prompt(params.command);
    let prompt = build_command_prompt(&params);

    let token_estimate = estimate_tokens(&prompt);
    if token_estimate > INPUT_TOKEN_BUDGET {
        warn!(
            "request {id}: estimated {token_estimate} tokens exceeds budget {INPUT_TOKEN_BUDGET}"
        );
        send(
            &writer,
            Response::Error {
                id,
                message: format!(
                    "Selection is too large (~{token_estimate} tokens). \
                     Please select a smaller snippet (budget: {INPUT_TOKEN_BUDGET} tokens)."
                ),
                code: "input_too_large",
            },
        )
        .await;
        engine.finish(id);
        return;
    }

    stream_response(id, &cfg, system, &prompt, cancel, engine, writer).await;
}

async fn handle_chat(
    id: u64,
    params: protocol::ChatParams,
    engine: Engine,
    writer: Arc<Mutex<tokio::io::Stdout>>,
) {
    let cancel = engine.register(id);
    let cfg = engine.get_config();

    let system = chat_system_prompt();
    let prompt = build_chat_prompt(&params);

    stream_response(id, &cfg, system, &prompt, cancel, engine, writer).await;
}

async fn handle_health(
    id: u64,
    engine: Engine,
    writer: Arc<Mutex<tokio::io::Stdout>>,
) {
    let cfg = engine.get_config();
    let (reachable, models) = engine.client.health_check(&cfg.base_url).await;
    send(
        &writer,
        Response::Health {
            id,
            ollama_reachable: reachable,
            available_models: models,
            current_model: cfg.model.clone(),
            current_url: cfg.base_url.clone(),
        },
    )
    .await;
}

// ──────────────────────────────────────────────────────────────────────────────
// Core streaming helper
// ──────────────────────────────────────────────────────────────────────────────

async fn stream_response(
    id: u64,
    cfg: &OllamaConfig,
    system: &str,
    prompt: &str,
    cancel: CancellationToken,
    engine: Engine,
    writer: Arc<Mutex<tokio::io::Stdout>>,
) {
    let start = Instant::now();

    let stream = engine
        .client
        .stream_generate(cfg, system, prompt, cancel.clone())
        .await;

    let stream = match stream {
        Ok(s) => s,
        Err(e) => {
            let code = if e.to_string().contains("connect") {
                "ollama_unreachable"
            } else if e.to_string().contains("404") {
                "model_not_found"
            } else {
                "internal"
            };
            send(
                &writer,
                Response::Error {
                    id,
                    message: e.to_string(),
                    code,
                },
            )
            .await;
            engine.finish(id);
            return;
        }
    };

    tokio::pin!(stream);
    let mut total_tokens: Option<u32> = None;

    use futures_util::StreamExt;
    while let Some(result) = stream.next().await {
        if cancel.is_cancelled() {
            send(
                &writer,
                Response::Error {
                    id,
                    message: "Generation cancelled".into(),
                    code: "cancelled",
                },
            )
            .await;
            engine.finish(id);
            return;
        }

        match result {
            Ok(chunk) => {
                if !chunk.response.is_empty() {
                    send(&writer, Response::Chunk { id, text: chunk.response }).await;
                }
                if chunk.done {
                    total_tokens = chunk.eval_count;
                    break;
                }
            }
            Err(e) => {
                error!("stream error on request {id}: {e}");
                send(
                    &writer,
                    Response::Error {
                        id,
                        message: e.to_string(),
                        code: "internal",
                    },
                )
                .await;
                engine.finish(id);
                return;
            }
        }
    }

    send(
        &writer,
        Response::Done {
            id,
            tokens: total_tokens,
            elapsed_ms: start.elapsed().as_millis() as u64,
        },
    )
    .await;
    engine.finish(id);
}

// ──────────────────────────────────────────────────────────────────────────────
// Main — stdin/stdout RPC loop
// ──────────────────────────────────────────────────────────────────────────────

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("viscose_engine=info".parse()?),
        )
        .with_writer(std::io::stderr) // logs go to stderr, RPC on stdout
        .init();

    info!("viscose-engine starting");

    let engine = Engine::new()?;
    let stdin  = tokio::io::stdin();
    let stdout = Arc::new(Mutex::new(tokio::io::stdout()));
    let mut lines = BufReader::new(stdin).lines();

    while let Ok(Some(line)) = lines.next_line().await {
        let line = line.trim().to_owned();
        if line.is_empty() {
            continue;
        }

        debug!("recv: {line}");

        // Parse envelope: { "id": u64, "method": "...", "params": {...} }
        let envelope: RpcEnvelope = match serde_json::from_str(&line) {
            Ok(e) => e,
            Err(e) => {
                warn!("failed to parse RPC envelope: {e} — line: {line}");
                // Best-effort error: try to extract id from raw JSON
                let raw: Value = serde_json::from_str(&line).unwrap_or(Value::Null);
                let id = raw.get("id").and_then(|v| v.as_u64()).unwrap_or(0);
                send(
                    &stdout,
                    Response::Error {
                        id,
                        message: format!("parse error: {e}"),
                        code: "parse_error",
                    },
                )
                .await;
                continue;
            }
        };

        let id = envelope.id;
        let eng = engine.clone();
        let wrt = Arc::clone(&stdout);

        // Dispatch each request onto its own task so the RPC loop never blocks.
        tokio::spawn(async move {
            match envelope.request {
                Request::RunCommand(params) => {
                    handle_run_command(id, params, eng, wrt).await;
                }
                Request::Chat(params) => {
                    handle_chat(id, params, eng, wrt).await;
                }
                Request::Cancel(params) => {
                    eng.cancel(params.request_id);
                }
                Request::HealthCheck(_) => {
                    handle_health(id, eng, wrt).await;
                }
                Request::UpdateSettings(params) => {
                    eng.apply_settings(&params);
                    send(&wrt, Response::SettingsAck { id }).await;
                }
            }
        });
    }

    info!("viscose-engine shutting down");
    Ok(())
}
