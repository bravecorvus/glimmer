//! Keep OpenCode's default model in step with the chosen backend.
//! Edits the "model" key, keeps the muse-inference model entry's limits in step
//! with the served context, and makes sure the ollama provider lists the derived
//! `glimmer` model, all in ~/.config/opencode/opencode.json.

use crate::paths::opencode_config;
use crate::Backend;
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::fs;

/// Per-reply token cap recorded in OpenCode; see `set_default`.
pub const OUTPUT_LIMIT: u32 = 8192;

pub fn model_ref(backend: Backend) -> String {
    match backend {
        Backend::Muse => format!("muse-inference/{}#medium", crate::muse::MODEL_ID),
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

    // OpenCode compacts at limit.context - limit.output, so the context must match
    // what the server allows and the output cap stays modest (a reply never needs
    // 16K; every token taken off it is working room before compaction).
    let muse_model = &mut cfg["providers"]["muse-inference"]["models"][crate::muse::MODEL_ID];
    if muse_model.is_object() {
        muse_model["limit"] = json!({ "context": context, "output": OUTPUT_LIMIT });
    }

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
    let ollama_limit = json!({ "context": context.min(crate::ollama::MAX_CONTEXT), "output": OUTPUT_LIMIT });
    if models[crate::ollama::MODEL].is_null() {
        models[crate::ollama::MODEL] = json!({
            "name": "Muse Glimmer 1.5 (Ollama)",
            "limit": ollama_limit,
            "capabilities": { "input": ["text"], "output": ["text"], "tools": true }
        });
    } else {
        models[crate::ollama::MODEL]["limit"] = ollama_limit;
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
