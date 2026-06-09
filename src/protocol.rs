use serde::{Deserialize, Serialize};

// ── Inbound (VS Code → Engine) ────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
#[serde(tag = "method", content = "params", rename_all = "camelCase")]
pub enum Request {
    /// Run a named command against selected code
    RunCommand(RunCommandParams),
    /// Free-form chat message
    Chat(ChatParams),
    /// Cancel an in-flight request
    Cancel(CancelParams),
    /// Check Ollama health + list available models
    HealthCheck(HealthCheckParams),
    /// Update runtime settings (no restart needed)
    UpdateSettings(SettingsParams),
}

#[derive(Debug, Deserialize)]
pub struct RpcEnvelope {
    pub id: u64,
    #[serde(flatten)]
    pub request: Request,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct RunCommandParams {
    pub command: CommandKind,
    pub code: String,
    pub language: String,
    pub filename: String,
    pub surrounding_context: Option<String>,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct ChatParams {
    pub message: String,
    /// Optional code snippet attached to the chat message
    pub code_context: Option<String>,
    pub language: Option<String>,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct CancelParams {
    pub request_id: u64,
}

#[derive(Debug, Deserialize, Clone)]
pub struct HealthCheckParams {}

#[derive(Debug, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SettingsParams {
    pub ollama_url: Option<String>,
    pub model: Option<String>,
    pub temperature: Option<f32>,
    pub context_lines: Option<u32>,
}

#[derive(Debug, Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum CommandKind {
    Review,
    Refactor,
    Explain,
    Bugs,
}

// ── Outbound (Engine → VS Code) ───────────────────────────────────────────────

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum Response {
    /// A single streaming token
    Chunk {
        id: u64,
        text: String,
    },
    /// Generation finished cleanly
    Done {
        id: u64,
        /// Total tokens generated (if Ollama reports it)
        tokens: Option<u32>,
        /// Wall-clock ms for the full generation
        elapsed_ms: u64,
    },
    /// Non-fatal error (generation aborted)
    Error {
        id: u64,
        message: String,
        /// "ollama_unreachable" | "model_not_found" | "cancelled" | "internal"
        code: &'static str,
    },
    /// Reply to HealthCheck
    Health {
        id: u64,
        ollama_reachable: bool,
        available_models: Vec<String>,
        current_model: String,
        current_url: String,
    },
    /// Reply to UpdateSettings (acknowledgement)
    SettingsAck {
        id: u64,
    },
}
