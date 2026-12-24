//! Keep OpenCode's default model in step with the chosen backend.
//! Edits only the "model" key (and makes sure the ollama provider lists the
//! derived `glimmer` model) in ~/.config/opencode/opencode.json.

use crate::paths::opencode_config;
use crate::Backend;
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::fs;

pub fn model_ref(backend: Backend) -> String {
    match backend {
        Backend::Muse => format!("muse-inference/{}#high", crate::muse::MODEL_ID),
        Backend::Ollama => format!("ollama/{}", crate::ollama::MODEL),
    }
}

pub fn set_default(backend: Backend, context: u32) -> Result<String> {
    let path = opencode_config()?;
    let text = fs::read_to_string(&path)
        .with_context(|| format!("reading {} (is OpenCode configured?)", path.display()))?;
    let mut cfg: Value = serde_json::from_str(&text)
        .with_context(|| format!("{} is not valid JSON", path.display()))?;

    let model = model_ref(backend);
    cfg["model"] = Value::String(model.clone());

    // Make sure the ollama provider knows about the derived model.
    let ollama = &mut cfg["providers"]["ollama"];
    if ollama.is_null() {
        *ollama = json!({
            "name": "Ollama",
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": { "baseURL": format!("{}/v1", crate::ollama::DEFAULT_URL) },
            "models": {}
        });
    }
    let models = &mut ollama["models"];
    if models.is_null() {
        *models = json!({});
    }
    if models[crate::ollama::MODEL].is_null() {
        models[crate::ollama::MODEL] = json!({
            "name": "Muse Glimmer 1.5 (Ollama)",
            "limit": { "context": context, "output": 16384 },
            "capabilities": { "input": ["text"], "output": ["text"], "tools": true }
        });
    }

    let out = serde_json::to_string_pretty(&cfg)? + "\n";
    fs::write(&path, out).with_context(|| format!("writing {}", path.display()))?;
    Ok(model)
}

pub fn current_default() -> Option<String> {
    let path = opencode_config().ok()?;
    let cfg: Value = serde_json::from_str(&fs::read_to_string(path).ok()?).ok()?;
    cfg["model"].as_str().map(str::to_string)
}
