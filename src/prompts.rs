use crate::protocol::{CommandKind, RunCommandParams, ChatParams};

const BASE_SYSTEM: &str = "\
You are a senior software engineer assistant running locally inside VS Code.\n\
Be concise, precise, and practical. Avoid filler phrases.\n\
Format code blocks with triple backticks and the language name.\n\
Use markdown headers and bullet points only when they genuinely help clarity.";

pub fn system_prompt(kind: CommandKind) -> &'static str {
    match kind {
        CommandKind::Review => concat!(
            "You are a senior software engineer assistant running locally inside VS Code.\n",
            "Be concise, precise, and practical. Avoid filler phrases.\n",
            "Format code blocks with triple backticks and the language name.\n",
            "Your task: perform a focused code review.\n",
            "Cover: correctness, edge cases, readability, naming, and potential bugs.\n",
            "Be specific — point to line-level issues when possible.\n",
            "End with a short 'Overall' summary (1-2 sentences).",
        ),
        CommandKind::Refactor => concat!(
            "You are a senior software engineer assistant running locally inside VS Code.\n",
            "Be concise, precise, and practical. Avoid filler phrases.\n",
            "Format code blocks with triple backticks and the language name.\n",
            "Your task: suggest concrete refactoring improvements.\n",
            "Show the improved code, then briefly explain each change.\n",
            "Prioritize: reducing complexity, improving naming, removing duplication, better error handling.\n",
            "Do not suggest changes that alter external behavior unless it is a clear bug fix.",
        ),
        CommandKind::Explain => concat!(
            "You are a senior software engineer assistant running locally inside VS Code.\n",
            "Be concise, precise, and practical. Avoid filler phrases.\n",
            "Format code blocks with triple backticks and the language name.\n",
            "Your task: explain what this code does.\n",
            "Start with a one-sentence summary. Then walk through the key logic.\n",
            "Mention non-obvious patterns, algorithms, or design choices.\n",
            "Assume the reader knows the language but is new to this code.",
        ),
        CommandKind::Bugs => concat!(
            "You are a senior software engineer assistant running locally inside VS Code.\n",
            "Be concise, precise, and practical. Avoid filler phrases.\n",
            "Format code blocks with triple backticks and the language name.\n",
            "Your task: find bugs, logic errors, and potential runtime failures.\n",
            "For each issue: describe the problem, explain why it is a bug, and show a fix.\n",
            "Include: off-by-ones, null/undefined dereferences, race conditions, unhandled errors, type mismatches.\n",
            "If no bugs are found, say so clearly.",
        ),
    }
}

pub fn chat_system_prompt() -> &'static str {
    concat!(
        "You are a senior software engineer assistant running locally inside VS Code.\n",
        "Be concise, precise, and practical. Avoid filler phrases.\n",
        "Format code blocks with triple backticks and the language name.\n",
        "You are a general-purpose coding assistant.\n",
        "Answer questions about code, architecture, debugging, and engineering decisions.\n",
        "Be direct and keep responses focused.",
    )
}

/// Builds the user-facing prompt for a named command.
pub fn build_command_prompt(p: &RunCommandParams) -> String {
    let header = format!("File: {} ({})", p.filename, p.language);

    let context_block = p
        .surrounding_context
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(|ctx| format!("\n\n<surrounding_context>\n{ctx}\n</surrounding_context>"))
        .unwrap_or_default();

    let code_block = format!("```{}\n{}\n```", p.language, p.code);

    let verb = match p.command {
        CommandKind::Review  => "Please review this code",
        CommandKind::Refactor => "Please refactor this code",
        CommandKind::Explain  => "Please explain this code",
        CommandKind::Bugs     => "Find bugs in this code",
    };

    format!("{header}{context_block}\n\n{verb}:\n\n{code_block}")
}

/// Builds the user-facing prompt for a chat message.
pub fn build_chat_prompt(p: &ChatParams) -> String {
    match (&p.code_context, &p.language) {
        (Some(code), Some(lang)) => {
            format!(
                "{}\n\n```{lang}\n{code}\n```",
                p.message
            )
        }
        (Some(code), None) => {
            format!("{}\n\n```\n{code}\n```", p.message)
        }
        _ => p.message.clone(),
    }
}

/// Rough token budget guard — Ollama will handle the hard limit, but
/// we warn early so the user gets a useful error instead of a truncated response.
///
/// Qwen2.5 context window: 32k tokens. We use a conservative 8k for input
/// to leave headroom for the system prompt and output.
pub fn estimate_tokens(text: &str) -> usize {
    // ~4 chars per token is a reasonable heuristic for code
    text.len() / 4
}

pub const INPUT_TOKEN_BUDGET: usize = 8_000;
