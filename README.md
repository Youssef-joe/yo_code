# viscose-engine

The Rust inference engine for the Viscose VS Code extension.
Communicates with the extension host over **JSON-RPC on stdin/stdout**.

## Build

```bash
cargo build --release
# binary at: target/release/viscose-engine
```

For the extension, copy the binary to `../viscose/bin/viscose-engine` (or `.exe` on Windows).

```bash
mkdir -p ../viscose/bin
cp target/release/viscose-engine ../viscose/bin/
```

## Protocol

All messages are newline-delimited JSON (NDJSON).

### Inbound (VS Code → engine)

```jsonc
// Run a named command
{ "id": 1, "method": "runCommand", "params": {
    "command": "review",           // review | refactor | explain | bugs
    "code": "fn main() { ... }",
    "language": "rust",
    "filename": "main.rs",
    "surroundingContext": "..."    // optional
}}

// Chat message
{ "id": 2, "method": "chat", "params": {
    "message": "why is this slow?",
    "codeContext": "...",          // optional
    "language": "rust"            // optional
}}

// Cancel in-flight request
{ "id": 3, "method": "cancel", "params": { "requestId": 1 }}

// Health + model list
{ "id": 4, "method": "healthCheck", "params": {} }

// Update settings (no restart needed)
{ "id": 5, "method": "updateSettings", "params": {
    "ollamaUrl": "http://localhost:11434",
    "model": "qwen2.5:3b",
    "temperature": 0.2
}}
```

### Outbound (engine → VS Code)

```jsonc
{ "type": "chunk",      "id": 1, "text": "Here is " }
{ "type": "chunk",      "id": 1, "text": "my review" }
{ "type": "done",       "id": 1, "tokens": 312, "elapsedMs": 4821 }
{ "type": "error",      "id": 1, "message": "...", "code": "ollama_unreachable" }
{ "type": "health",     "id": 4, "ollamaReachable": true, "availableModels": [...], ... }
{ "type": "settingsAck","id": 5 }
```

## Design notes

- All requests are dispatched onto their own Tokio task — the RPC loop never blocks.
- Cancellation is cooperative: a `CancellationToken` flag is checked between stream chunks.
- Logs go to **stderr** so they never corrupt the stdout RPC channel. Set `RUST_LOG=viscose_engine=debug` to see them.
- The input token budget guard (~8k tokens) fires before the HTTP call, giving a user-friendly error instead of a silently truncated response.


## shortcut to run it
cd viscose-engine
cargo build --release

mkdir -p ../viscose/bin
cp target/release/viscose-engine ../viscose/bin/
