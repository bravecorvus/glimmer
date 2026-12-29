//! The Ollama backend. Ollama already runs as a service (Homebrew launchd or the
//! Ollama app), so glimmer never starts or stops the server. "serve" means: make
//! sure a `glimmer` model exists with the right context length, then load it and
//! pin it in memory. "stop" unloads it.

use anyhow::{bail, Context, Result};
use clap::Args;
use serde_json::{json, Value};
use std::process::ExitCode;
use std::time::{Duration, Instant};

pub const DEFAULT_URL: &str = "http://127.0.0.1:11434";
/// The derived model OpenCode talks to: the upstream tag plus our num_ctx.
pub const MODEL: &str = "glimmer";
pub const DEFAULT_FROM: &str = "muse-glimmer-1.5:30b";

#[derive(Args, Clone)]
pub struct OllamaArgs {
    /// Ollama: server URL.
    #[arg(long, default_value = DEFAULT_URL)]
    pub ollama_url: String,

    /// Ollama: upstream tag the `glimmer` model is built from
    /// (e.g. muse-glimmer-1.5:30b for the GGUF build, muse-glimmer-1.5:30b-nvfp4 for MLX).
    #[arg(long, default_value = DEFAULT_FROM)]
    pub from: String,

    /// Ollama: rebuild the `glimmer` model even if it exists (after changing --from or --context).
    #[arg(long)]
    pub recreate: bool,
}

fn post(url: &str, body: Value, timeout: Duration) -> Result<Value> {
    let resp = ureq::post(url).timeout(timeout).send_json(body);
    match resp {
        Ok(r) => Ok(r.into_json().context("decoding Ollama response")?),
        Err(ureq::Error::Status(code, r)) => {
            let text = r.into_string().unwrap_or_default();
            bail!("Ollama returned HTTP {code}: {text}")
        }
        Err(e) => Err(e).context("talking to Ollama"),
    }
}

pub fn version(base: &str) -> Option<String> {
    let v: Value = ureq::get(&format!("{base}/api/version"))
        .timeout(Duration::from_secs(3))
        .call()
        .ok()?
        .into_json()
        .ok()?;
    v["version"].as_str().map(str::to_string)
}

/// Does this model exist locally?
pub fn exists(base: &str, model: &str) -> Result<bool> {
    match ureq::post(&format!("{base}/api/show"))
        .timeout(Duration::from_secs(10))
        .send_json(json!({ "model": model }))
    {
        Ok(_) => Ok(true),
        Err(ureq::Error::Status(404, _)) => Ok(false),
        Err(ureq::Error::Status(code, r)) => {
            bail!("Ollama /api/show returned HTTP {code}: {}", r.into_string().unwrap_or_default())
        }
        Err(e) => Err(e).context("talking to Ollama"),
    }
}

/// `ollama pull muse-glimmer-1.5` lands as the :latest tag and `ollama pull
/// muse-glimmer-1.5:30b` as :30b; they are the same build. Accept whichever exists.
pub fn resolve_from(base: &str, from: &str) -> Result<String> {
    if exists(base, from)? {
        return Ok(from.to_string());
    }
    if from == DEFAULT_FROM {
        for alt in ["muse-glimmer-1.5:latest", "muse-glimmer-1.5"] {
            if exists(base, alt)? {
                return Ok(alt.to_string());
            }
        }
    }
    bail!("Ollama does not have {from}. Pull it first:  ollama pull {from}")
}

/// Ollama keeps its KV cache unquantized on Mac; 64K is as far as 32 GB goes.
pub const MAX_CONTEXT: u32 = 65536;

/// Create (or replace) the derived model with a fixed context length (capped at `MAX_CONTEXT`).
pub fn create_derived(base: &str, from: &str, context: u32) -> Result<()> {
    let context = context.min(MAX_CONTEXT);
    let from = &resolve_from(base, from)?;
    let v = post(
        &format!("{base}/api/create"),
        json!({
            "model": MODEL,
            "from": from,
            "parameters": { "num_ctx": context },
            "stream": false,
        }),
        Duration::from_secs(600),
    )?;
    if v["status"].as_str() != Some("success") {
        bail!("unexpected /api/create reply: {v}");
    }
    Ok(())
}

/// Load the model and keep it resident. `keep_alive` is a Go duration string such
/// as "5m" or "24h"; `None` pins it forever (Ollama takes the number -1 for that).
/// Returns the server-reported load duration.
pub fn load(base: &str, model: &str, keep_alive: Option<&str>) -> Result<Duration> {
    let keep: Value = match keep_alive {
        Some(d) => json!(d),
        None => json!(-1),
    };
    let v = post(
        &format!("{base}/api/generate"),
        json!({ "model": model, "keep_alive": keep, "stream": false }),
        Duration::from_secs(600),
    )?;
    let ns = v["load_duration"].as_u64().unwrap_or(0);
    Ok(Duration::from_nanos(ns))
}

pub fn unload(base: &str, model: &str) -> Result<()> {
    post(
        &format!("{base}/api/generate"),
        json!({ "model": model, "keep_alive": 0, "stream": false }),
        Duration::from_secs(60),
    )?;
    Ok(())
}

#[derive(Debug)]
pub struct Loaded {
    pub name: String,
    pub size_gb: f64,
    pub context: Option<u64>,
}

pub fn ps(base: &str) -> Result<Vec<Loaded>> {
    let v: Value = ureq::get(&format!("{base}/api/ps"))
        .timeout(Duration::from_secs(5))
        .call()
        .context("talking to Ollama")?
        .into_json()?;
    Ok(v["models"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|m| Loaded {
                    name: m["name"].as_str().unwrap_or("?").to_string(),
                    size_gb: m["size"].as_f64().unwrap_or(0.0) / 1e9,
                    context: m["context_length"].as_u64(),
                })
                .collect()
        })
        .unwrap_or_default())
}

pub fn serve(a: &OllamaArgs, context: u32) -> Result<ExitCode> {
    let base = a.ollama_url.trim_end_matches('/');
    let Some(ver) = version(base) else {
        bail!(
            "Ollama is not answering at {base}. Start it (brew services start ollama, \
             or open the Ollama app) and retry."
        );
    };
    println!("glimmer: Ollama {ver} at {base}");

    if a.recreate || !exists(base, MODEL)? {
        println!("glimmer: creating model `{MODEL}` from {} with num_ctx {context} ...", a.from);
        create_derived(base, &a.from, context)?;
    }

    print!("glimmer: loading `{MODEL}` into memory ... ");
    use std::io::Write;
    std::io::stdout().flush()?;
    let t = Instant::now();
    let load_dur = load(base, MODEL, None)?;
    println!(
        "ready in {:.1}s (server load {:.1}s). Pinned until `glimmer stop`.",
        t.elapsed().as_secs_f64(),
        load_dur.as_secs_f64()
    );
    println!("glimmer: OpenCode can use ollama/{MODEL}.");
    Ok(ExitCode::SUCCESS)
}

pub fn stop(base: &str) -> Result<ExitCode> {
    let base = base.trim_end_matches('/');
    if version(base).is_none() {
        println!("glimmer: Ollama is not running; nothing to unload.");
        return Ok(ExitCode::SUCCESS);
    }
    let loaded = ps(base)?;
    let mut any = false;
    for m in loaded {
        let n = m.name.as_str();
        if n == MODEL || n.starts_with(&format!("{MODEL}:")) || n.starts_with("muse-glimmer") {
            unload(base, n)?;
            println!("glimmer: unloaded {n} ({:.1} GB)", m.size_gb);
            any = true;
        }
    }
    if !any {
        println!("glimmer: no Glimmer model was loaded in Ollama.");
    }
    Ok(ExitCode::SUCCESS)
}

/// Print the Ollama section of `glimmer status`. Returns true when a Glimmer model is loaded.
pub fn status(base: &str) -> Result<bool> {
    let base = base.trim_end_matches('/');
    println!("[ollama]");
    let Some(ver) = version(base) else {
        println!("  server:  not running at {base}");
        return Ok(false);
    };
    println!("  server:  Ollama {ver} at {base}");
    let has_model = exists(base, MODEL).unwrap_or(false);
    println!(
        "  model:   `{MODEL}` {}",
        if has_model { "exists" } else { "not created yet (run `glimmer serve --backend ollama`)" }
    );
    let loaded = ps(base)?;
    if loaded.is_empty() {
        println!("  loaded:  nothing");
        return Ok(false);
    }
    let mut glimmer_loaded = false;
    for m in &loaded {
        let ctx = m.context.map(|c| format!(", ctx {c}")).unwrap_or_default();
        println!("  loaded:  {} ({:.1} GB{ctx})", m.name, m.size_gb);
        if m.name.starts_with(MODEL) || m.name.starts_with("muse-glimmer") {
            glimmer_loaded = true;
        }
    }
    Ok(glimmer_loaded)
}
