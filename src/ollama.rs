use anyhow::{Context, Result};
use futures_util::{Stream, StreamExt};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::{
    pin::Pin,
    sync::{Arc, atomic::{AtomicBool, Ordering}},
    time::Duration,
};
use tracing::warn;

// ── Cancellation token ────────────────────────────────────────────────────────

#[derive(Clone, Default)]
pub struct CancellationToken(Arc<AtomicBool>);

impl CancellationToken {
    pub fn new() -> Self { Self::default() }
    pub fn cancel(&self) { self.0.store(true, Ordering::Release); }
    pub fn is_cancelled(&self) -> bool { self.0.load(Ordering::Acquire) }
}

// ── Wire types ────────────────────────────────────────────────────────────────

#[derive(Serialize)]
struct GenerateRequest<'a> {
    model:   &'a str,
    prompt:  &'a str,
    system:  &'a str,
    stream:  bool,
    options: GenerateOptions,
}

#[derive(Serialize)]
struct GenerateOptions {
    temperature: f32,
    top_p:       f32,
    num_predict: i32,
}

#[derive(Deserialize, Debug)]
pub struct GenerateChunk {
    pub response:    String,
    pub done:        bool,
    pub eval_count:  Option<u32>,
}

#[derive(Deserialize, Debug)]
struct TagsResponse {
    models: Vec<ModelEntry>,
}

#[derive(Deserialize, Debug)]
struct ModelEntry {
    name: String,
}

// ── Config ────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct OllamaConfig {
    pub base_url:    String,
    pub model:       String,
    pub temperature: f32,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            base_url:    "http://localhost:11434".into(),
            model:       "qwen2.5:1.5b".into(),
            temperature: 0.2,
        }
    }
}

// ── Client ────────────────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct OllamaClient {
    http: Client,
}

impl OllamaClient {
    pub fn new() -> Result<Self> {
        let http = Client::builder()
            .timeout(Duration::from_secs(120))
            .connect_timeout(Duration::from_secs(5))
            .build()
            .context("failed to build HTTP client")?;
        Ok(Self { http })
    }

    pub async fn health_check(&self, base_url: &str) -> (bool, Vec<String>) {
        let url = format!("{base_url}/api/tags");
        match self.http.get(&url).send().await {
            Ok(resp) if resp.status().is_success() => {
                match resp.json::<TagsResponse>().await {
                    Ok(tags) => (true, tags.models.into_iter().map(|m| m.name).collect()),
                    Err(_)   => (true, vec![]),
                }
            }
            _ => (false, vec![]),
        }
    }

    /// Returns a `Stream` of `GenerateChunk`.  
    /// Drops out early and yields nothing further if `cancel` is set.
    pub async fn stream_generate(
        &self,
        cfg:    &OllamaConfig,
        system: &str,
        prompt: &str,
        cancel: CancellationToken,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<GenerateChunk>> + Send>>> {
        let url = format!("{}/api/generate", cfg.base_url);

        let body = GenerateRequest {
            model:   &cfg.model,
            prompt,
            system,
            stream:  true,
            options: GenerateOptions {
                temperature: cfg.temperature,
                top_p:       0.9,
                num_predict: 2048,
            },
        };

        let resp = self
            .http
            .post(&url)
            .json(&body)
            .send()
            .await
            .context("failed to connect to Ollama")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body   = resp.text().await.unwrap_or_default();
            anyhow::bail!("Ollama returned {status}: {body}");
        }

        let byte_stream = resp.bytes_stream();
        let cancel      = cancel.clone();

        // Convert the raw byte stream into parsed GenerateChunk items.
        // We buffer across packet boundaries using a String accumulator.
        let stream = futures_util::stream::unfold(
            (byte_stream, String::new(), false, cancel),
            |(mut bytes, mut buf, done, cancel)| async move {
                if done || cancel.is_cancelled() {
                    return None;
                }
                loop {
                    // Drain any complete NDJSON lines already in the buffer.
                    if let Some(pos) = buf.find('\n') {
                        let line = buf.drain(..=pos).collect::<String>();
                        let line = line.trim();
                        if line.is_empty() {
                            continue;
                        }
                        match serde_json::from_str::<GenerateChunk>(line) {
                            Ok(chunk) => {
                                let chunk_done = chunk.done;
                                return Some((Ok(chunk), (bytes, buf, chunk_done, cancel)));
                            }
                            Err(e) => {
                                warn!("parse error: {e} on line: {line}");
                                continue;
                            }
                        }
                    }
                    // Need more bytes.
                    match bytes.next().await {
                        None => return None,
                        Some(Err(e)) => {
                            return Some((
                                Err(anyhow::anyhow!("stream error: {e}")),
                                (bytes, buf, true, cancel),
                            ))
                        }
                        Some(Ok(b)) => {
                            buf.push_str(&String::from_utf8_lossy(&b));
                        }
                    }
                }
            },
        );

        Ok(Box::pin(stream))
    }
}
