//! `glimmer bench`: the same workload against either backend, with client-side
//! timing and server-reported token counts, so the two can be compared fairly.
//!
//! One backend per run (both models do not fit in 32 GB at once). Results are
//! saved as JSON; `glimmer bench --report` prints the latest of each side by side.

use crate::paths::bench_dir;
use crate::Backend;
use anyhow::{bail, Context, Result};
use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader};
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Args)]
pub struct BenchArgs {
    /// Which backend to measure (defaults to the one chosen with `glimmer use`).
    #[arg(long, value_enum)]
    pub backend: Option<Backend>,

    /// Print the latest saved result of each backend side by side, measure nothing.
    #[arg(long)]
    pub report: bool,

    /// Repetitions of the short-generation test (median is reported).
    #[arg(long, default_value_t = 3)]
    pub runs: u32,

    /// Tokens to generate in the short test.
    #[arg(long, default_value_t = 256)]
    pub max_tokens: u32,

    /// Reasoning effort sent with every request: low, medium, high, xhigh.
    #[arg(long, default_value = "low")]
    pub effort: String,

    /// Approximate size of the long prompt, in tokens.
    #[arg(long, default_value_t = 6000)]
    pub long_tokens: u32,

    /// Skip the long-prompt (prefill) tests.
    #[arg(long)]
    pub skip_long: bool,

    /// Skip the tool-calling test.
    #[arg(long)]
    pub skip_tools: bool,

    /// muse-inference base URL.
    #[arg(long, default_value_t = crate::muse::base_url("127.0.0.1", crate::muse::DEFAULT_PORT))]
    pub muse_url: String,

    /// Ollama base URL.
    #[arg(long, default_value = crate::ollama::DEFAULT_URL)]
    pub ollama_url: String,

    /// Ollama model to measure (any local tag; the derived `glimmer` model by default).
    #[arg(long, default_value = crate::ollama::MODEL)]
    pub ollama_model: String,

    /// Context length requested per Ollama call (should match what you serve with).
    #[arg(long, default_value_t = 65536)]
    pub context: u32,

    /// Ollama: leave the model loaded afterwards (default unloads it to free memory).
    #[arg(long)]
    pub keep_loaded: bool,

    /// Free-text label stored with the result (e.g. "nvfp4", "after reboot").
    #[arg(long)]
    pub label: Option<String>,
}

// ---------- one request ----------

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct Sample {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    /// Client-measured: request sent -> first streamed token.
    pub ttft_s: f64,
    /// Client-measured: request sent -> stream finished.
    pub total_s: f64,
    /// Server-reported prefill and decode rates, when the server gives timings (Ollama).
    pub server_prefill_tps: Option<f64>,
    pub server_decode_tps: Option<f64>,
    pub text_chars: usize,
    /// First 200 characters of the visible answer (not the reasoning).
    pub text_head: String,
    pub tool_calls: Vec<ToolCall>,
    pub finish: String,
    pub note: Option<String>,
}

impl Sample {
    pub fn decode_tps(&self) -> f64 {
        let gen = (self.total_s - self.ttft_s).max(1e-6);
        self.completion_tokens as f64 / gen
    }
    pub fn prefill_tps(&self) -> f64 {
        self.prompt_tokens as f64 / self.ttft_s.max(1e-6)
    }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
    pub arguments_valid_json: bool,
}

fn tools_spec() -> Value {
    json!([
        {"type":"function","function":{"name":"list_directory","description":"List the files in a directory of the project.",
            "parameters":{"type":"object","properties":{"path":{"type":"string","description":"Directory path relative to the project root"}},"required":["path"]}}},
        {"type":"function","function":{"name":"read_file","description":"Read a file from the project.",
            "parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},
        {"type":"function","function":{"name":"run_command","description":"Run a shell command in the project root.",
            "parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}
    ])
}

/// muse-inference: OpenAI-compatible /v1/chat/completions, streamed, with usage.
fn chat_muse(base: &str, messages: &Value, max_tokens: u32, effort: &str, tools: Option<Value>) -> Result<Sample> {
    let mut body = json!({
        "model": crate::muse::MODEL_ID,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": true,
        "stream_options": { "include_usage": true },
        "reasoning_effort": effort,
    });
    if let Some(t) = tools {
        body["tools"] = t;
    }
    let t0 = Instant::now();
    let resp = match ureq::post(&format!("{}/chat/completions", base.trim_end_matches('/')))
        .timeout(Duration::from_secs(1800))
        .send_json(body)
    {
        Ok(r) => r,
        Err(ureq::Error::Status(code, r)) => bail!("muse-inference HTTP {code}: {}", r.into_string().unwrap_or_default()),
        Err(e) => return Err(e).context("talking to muse-inference"),
    };

    let mut s = Sample::default();
    let mut first: Option<Instant> = None;
    let mut text_chars = 0usize;
    let mut text_head = String::new();
    let mut calls: BTreeMap<u64, (String, String)> = BTreeMap::new();
    for line in BufReader::new(resp.into_reader()).lines() {
        let line = line?;
        let Some(data) = line.strip_prefix("data: ") else { continue };
        if data.trim() == "[DONE]" {
            break;
        }
        let v: Value = match serde_json::from_str(data) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
            s.prompt_tokens = u["prompt_tokens"].as_u64().unwrap_or(0);
            s.completion_tokens = u["completion_tokens"].as_u64().unwrap_or(0);
            s.reasoning_tokens = u["completion_tokens_details"]["reasoning_tokens"].as_u64();
            s.cached_tokens = u["prompt_tokens_details"]["cached_tokens"].as_u64();
        }
        let Some(choice) = v["choices"].get(0) else { continue };
        let delta = &choice["delta"];
        let mut got = false;
        if let Some(c) = delta["content"].as_str() {
            if !c.is_empty() {
                text_chars += c.chars().count();
                if text_head.chars().count() < 200 {
                    text_head.push_str(c);
                }
                got = true;
            }
        }
        if let Some(r) = delta["reasoning_content"].as_str() {
            if !r.is_empty() {
                got = true;
            }
        }
        if let Some(tcs) = delta["tool_calls"].as_array() {
            for tc in tcs {
                got = true;
                let idx = tc["index"].as_u64().unwrap_or(0);
                let e = calls.entry(idx).or_default();
                if let Some(n) = tc["function"]["name"].as_str() {
                    e.0.push_str(n);
                }
                if let Some(a) = tc["function"]["arguments"].as_str() {
                    e.1.push_str(a);
                }
            }
        }
        if got && first.is_none() {
            first = Some(Instant::now());
        }
        if let Some(f) = choice["finish_reason"].as_str() {
            s.finish = f.to_string();
        }
    }
    let end = Instant::now();
    s.ttft_s = first.unwrap_or(end).duration_since(t0).as_secs_f64();
    s.total_s = end.duration_since(t0).as_secs_f64();
    s.text_chars = text_chars;
    s.text_head = text_head.chars().take(200).collect();
    s.tool_calls = calls
        .into_values()
        .map(|(name, args)| {
            let parsed = serde_json::from_str::<Value>(&args);
            ToolCall {
                name,
                arguments_valid_json: parsed.is_ok(),
                arguments: parsed.unwrap_or(Value::String(args)),
            }
        })
        .collect();
    if s.completion_tokens == 0 {
        s.note = Some("server sent no usage; token counts unavailable".into());
    }
    Ok(s)
}

/// Ollama: native /api/chat, streamed NDJSON, with server timings in the final line.
fn chat_ollama(base: &str, model: &str, messages: &Value, max_tokens: u32, effort: &str, tools: Option<Value>, num_ctx: u32) -> Result<Sample> {
    let make_body = |think: Option<Value>| {
        let mut body = json!({
            "model": model,
            "messages": messages,
            "stream": true,
            "keep_alive": -1,
            "options": { "num_predict": max_tokens, "temperature": 0, "num_ctx": num_ctx },
        });
        if let Some(t) = think {
            body["think"] = t;
        }
        if let Some(t) = &tools {
            body["tools"] = t.clone();
        }
        body
    };
    let url = format!("{}/api/chat", base.trim_end_matches('/'));
    let mut note = None;
    let t0 = Instant::now();
    let resp = match ureq::post(&url).timeout(Duration::from_secs(1800)).send_json(make_body(Some(json!(effort)))) {
        Ok(r) => r,
        Err(ureq::Error::Status(400, _)) => {
            // This Ollama build does not take a think level for this model: fall back to its default.
            note = Some(format!("Ollama rejected think={effort}; ran with the model default"));
            match ureq::post(&url).timeout(Duration::from_secs(1800)).send_json(make_body(None)) {
                Ok(r) => r,
                Err(ureq::Error::Status(code, r)) => bail!("Ollama HTTP {code}: {}", r.into_string().unwrap_or_default()),
                Err(e) => return Err(e).context("talking to Ollama"),
            }
        }
        Err(ureq::Error::Status(code, r)) => bail!("Ollama HTTP {code}: {}", r.into_string().unwrap_or_default()),
        Err(e) => return Err(e).context("talking to Ollama"),
    };
    let t0 = if note.is_some() { Instant::now() } else { t0 };

    let mut s = Sample { note, ..Default::default() };
    let mut first: Option<Instant> = None;
    let mut text_chars = 0usize;
    let mut text_head = String::new();
    for line in BufReader::new(resp.into_reader()).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if let Some(err) = v["error"].as_str() {
            bail!("Ollama error: {err}");
        }
        let msg = &v["message"];
        let mut got = false;
        if let Some(c) = msg["content"].as_str() {
            if !c.is_empty() {
                text_chars += c.chars().count();
                if text_head.chars().count() < 200 {
                    text_head.push_str(c);
                }
                got = true;
            }
        }
        if let Some(t) = msg["thinking"].as_str() {
            if !t.is_empty() {
                got = true;
            }
        }
        if let Some(tcs) = msg["tool_calls"].as_array() {
            for tc in tcs {
                got = true;
                let args = tc["function"]["arguments"].clone();
                let (valid, args) = match &args {
                    Value::String(raw) => match serde_json::from_str::<Value>(raw) {
                        Ok(p) => (true, p),
                        Err(_) => (false, args.clone()),
                    },
                    Value::Object(_) => (true, args),
                    _ => (false, args),
                };
                s.tool_calls.push(ToolCall {
                    name: tc["function"]["name"].as_str().unwrap_or("").to_string(),
                    arguments: args,
                    arguments_valid_json: valid,
                });
            }
        }
        if got && first.is_none() {
            first = Some(Instant::now());
        }
        if v["done"].as_bool() == Some(true) {
            s.finish = v["done_reason"].as_str().unwrap_or("").to_string();
            s.prompt_tokens = v["prompt_eval_count"].as_u64().unwrap_or(0);
            s.completion_tokens = v["eval_count"].as_u64().unwrap_or(0);
            let pe = v["prompt_eval_duration"].as_f64().unwrap_or(0.0) / 1e9;
            let ev = v["eval_duration"].as_f64().unwrap_or(0.0) / 1e9;
            if pe > 0.0 {
                s.server_prefill_tps = Some(s.prompt_tokens as f64 / pe);
            }
            if ev > 0.0 {
                s.server_decode_tps = Some(s.completion_tokens as f64 / ev);
            }
        }
    }
    let end = Instant::now();
    s.ttft_s = first.unwrap_or(end).duration_since(t0).as_secs_f64();
    s.total_s = end.duration_since(t0).as_secs_f64();
    s.text_chars = text_chars;
    s.text_head = text_head.chars().take(200).collect();
    Ok(s)
}

// ---------- the suite ----------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub backend: String,
    pub label: Option<String>,
    pub model: String,
    pub effort: String,
    pub timestamp: u64,
    pub machine: String,
    pub runs: u32,
    pub max_tokens: u32,
    pub load_s: Option<f64>,
    pub mem_before: MemSnap,
    pub mem_after: MemSnap,
    pub warm: Option<Sample>,
    pub short: Vec<Sample>,
    pub long_cold: Option<Sample>,
    pub long_cached: Option<Sample>,
    pub tools: Option<Sample>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemSnap {
    pub free_pct: Option<u64>,
    pub swap_used_mb: Option<f64>,
    pub model_rss_gb: Option<f64>,
}

fn mem_snapshot() -> MemSnap {
    let out = |cmd: &str, args: &[&str]| -> Option<String> {
        Command::new(cmd).args(args).output().ok().and_then(|o| String::from_utf8(o.stdout).ok())
    };
    let free_pct = out("memory_pressure", &[])
        .and_then(|s| s.lines().find_map(|l| l.strip_prefix("System-wide memory free percentage: ")?.trim_end_matches('%').parse().ok()));
    let swap_used_mb = out("sysctl", &["-n", "vm.swapusage"]).and_then(|s| {
        let i = s.find("used = ")?;
        s[i + 7..].split('M').next()?.trim().parse().ok()
    });
    let model_rss_gb = out("ps", &["-axo", "rss,comm"]).map(|s| {
        s.lines()
            .filter(|l| l.contains("muse_glimmer_batching_worker") || l.contains("ollama") || l.contains("runner"))
            .filter_map(|l| l.split_whitespace().next()?.parse::<f64>().ok())
            .sum::<f64>()
            / 1024.0
            / 1024.0
    });
    MemSnap { free_pct, swap_used_mb, model_rss_gb }
}

fn machine() -> String {
    let chip = Command::new("sysctl").args(["-n", "machdep.cpu.brand_string"]).output().ok()
        .and_then(|o| String::from_utf8(o.stdout).ok()).map(|s| s.trim().to_string()).unwrap_or_default();
    let mem = Command::new("sysctl").args(["-n", "hw.memsize"]).output().ok()
        .and_then(|o| String::from_utf8(o.stdout).ok()).and_then(|s| s.trim().parse::<u64>().ok())
        .map(|b| format!("{} GB", b / (1 << 30))).unwrap_or_default();
    format!("{chip}, {mem}")
}

fn nonce() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0)
}

const SYSTEM: &str = "You are a precise senior software engineer. Answer directly, without preamble.";

fn short_messages(nonce: u64) -> Value {
    json!([
        {"role":"system","content":SYSTEM},
        {"role":"user","content":format!("Ticket {nonce}. Write a Rust function `parse_duration(s: &str) -> Option<std::time::Duration>` that accepts strings like \"90s\", \"15m\", \"2h\", \"1h30m\" and \"250ms\". Include three unit tests. Return only the code.")}
    ])
}

/// A synthetic codebase listing of roughly `tokens` tokens, plus a question that
/// requires reading it. The nonce defeats prefix caching across runs.
fn long_messages(tokens: u32, nonce: u64) -> (Value, String) {
    let per_fn = 60; // measured: each generated handler is about 60 tokens
    let n = (tokens / per_fn).max(20) as usize;
    let mut code = format!("// listing {nonce}\n// Route handlers for the service. Each handler owns exactly one route.\n\n");
    for i in 0..n {
        let route = format!("/api/v1/resource_{}", (i * 7919) % 100_003);
        code.push_str(&format!(
            "pub fn handler_{i}(req: &Request) -> Response {{\n    // route: {route}\n    let id = req.param(\"id\").unwrap_or_default();\n    Response::json(json!({{ \"handler\": {i}, \"id\": id }}))\n}}\n\n"
        ));
    }
    let pick = n / 2 + 3;
    let want = format!("/api/v1/resource_{}", (pick * 7919) % 100_003);
    let expect = format!("handler_{pick}");
    let msgs = json!([
        {"role":"system","content":SYSTEM},
        {"role":"user","content":format!("{code}\nWhich function handles the route {want}? Reply with the function name only.")}
    ]);
    (msgs, expect)
}

fn tools_messages() -> Value {
    json!([
        {"role":"system","content":"You are a coding agent working in a Rust project. Use the tools to inspect the project before answering. Call a tool now; do not describe what you would do."},
        {"role":"user","content":"What does src/main.rs in this project do? Start by listing the src directory."}
    ])
}

fn median(mut xs: Vec<f64>) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    xs[xs.len() / 2]
}

struct Driver<'a> {
    backend: Backend,
    a: &'a BenchArgs,
}

impl Driver<'_> {
    fn chat(&self, messages: &Value, max_tokens: u32, tools: Option<Value>) -> Result<Sample> {
        match self.backend {
            Backend::Muse => chat_muse(&self.a.muse_url, messages, max_tokens, &self.a.effort, tools),
            Backend::Ollama => chat_ollama(&self.a.ollama_url, &self.a.ollama_model, messages, max_tokens, &self.a.effort, tools, self.a.context),
        }
    }
}

pub fn run(a: BenchArgs, default_backend: Backend) -> Result<ExitCode> {
    if a.report {
        return report();
    }
    let backend = a.backend.unwrap_or(default_backend);
    let d = Driver { backend, a: &a };
    let model = match backend {
        Backend::Muse => crate::muse::MODEL_ID.to_string(),
        Backend::Ollama => a.ollama_model.clone(),
    };
    println!("glimmer bench: backend={} model={model} effort={} runs={} max_tokens={}", backend.name(), a.effort, a.runs, a.max_tokens);
    println!("machine: {}", machine());

    // Preflight.
    let mut load_s = None;
    match backend {
        Backend::Muse => {
            if !a.muse_url.contains("://") || ureq::get(&format!("{}/models", a.muse_url.trim_end_matches('/'))).timeout(Duration::from_secs(5)).call().is_err() {
                bail!("muse-inference is not answering at {}. Start it with `glimmer serve -d`.", a.muse_url);
            }
            println!("note: muse-inference was already running; its load time is not measured (see `glimmer serve -d` output).");
        }
        Backend::Ollama => {
            if crate::ollama::version(&a.ollama_url).is_none() {
                bail!("Ollama is not answering at {}.", a.ollama_url);
            }
            if !crate::ollama::exists(&a.ollama_url, &a.ollama_model)? {
                bail!("Ollama has no model `{}`. Run `glimmer serve --backend ollama` or `ollama pull ...` first.", a.ollama_model);
            }
            let already = crate::ollama::ps(&a.ollama_url)?.iter().any(|m| m.name.starts_with(&a.ollama_model));
            if already {
                println!("note: `{}` was already loaded in Ollama; load time is not measured.", a.ollama_model);
            } else {
                print!("loading `{}` ... ", a.ollama_model);
                let t = Instant::now();
                crate::ollama::load(&a.ollama_url, &a.ollama_model, None)?;
                let secs = t.elapsed().as_secs_f64();
                println!("{secs:.1}s");
                load_s = Some(secs);
            }
        }
    }
    let mem_before = mem_snapshot();

    // Warm-up: one tiny request so the first measured run is not paying for kernel compilation etc.
    print!("warm-up ... ");
    let warm = d.chat(&json!([{"role":"user","content":"Reply with the single word: ready"}]), 8, None)?;
    println!("{:.2}s", warm.total_s);

    // Short generation, N runs.
    let mut short = Vec::new();
    for i in 1..=a.runs {
        let s = d.chat(&short_messages(nonce()), a.max_tokens, None)?;
        println!(
            "short run {i}: ttft {:.2}s, {} tokens in {:.1}s -> {:.1} tok/s decode, {:.0} tok/s prefill{}",
            s.ttft_s, s.completion_tokens, s.total_s, s.decode_tps(), s.prefill_tps(),
            s.server_decode_tps.map(|t| format!(" (server: {t:.1} tok/s)")).unwrap_or_default()
        );
        short.push(s);
    }

    // Long prompt: cold (unique prefix) then identical (prefix-cache hit).
    let (mut long_cold, mut long_cached) = (None, None);
    if !a.skip_long {
        let (msgs, expect) = long_messages(a.long_tokens, nonce());
        let mut s1 = d.chat(&msgs, 64, None)?;
        let correct = s1.text_head.contains(&expect);
        if !correct {
            s1.note = Some(format!("long-prompt answer was {:?}, expected {expect}", s1.text_head.trim()));
        }
        println!(
            "long cold:   {} prompt tokens, ttft {:.2}s -> {:.0} tok/s prefill{}; answer correct: {correct}",
            s1.prompt_tokens, s1.ttft_s, s1.prefill_tps(),
            s1.server_prefill_tps.map(|t| format!(" (server: {t:.0})")).unwrap_or_default()
        );
        let s2 = d.chat(&msgs, 64, None)?;
        println!(
            "long cached: ttft {:.2}s{}",
            s2.ttft_s,
            s2.cached_tokens.map(|c| format!(" ({c} tokens served from cache)")).unwrap_or_default()
        );
        long_cold = Some(s1);
        long_cached = Some(s2);
    }

    // Tool calling.
    let mut tools = None;
    if !a.skip_tools {
        let s = d.chat(&tools_messages(), 512, Some(tools_spec()))?;
        let ok = !s.tool_calls.is_empty() && s.tool_calls.iter().all(|t| t.arguments_valid_json && ["list_directory", "read_file", "run_command"].contains(&t.name.as_str()));
        println!(
            "tools:       {} call(s) in {:.1}s, valid: {}{}",
            s.tool_calls.len(), s.total_s, ok,
            s.tool_calls.first().map(|t| format!(" -> {}({})", t.name, t.arguments)).unwrap_or_default()
        );
        tools = Some(s);
    }

    let mem_after = mem_snapshot();
    if backend == Backend::Ollama && !a.keep_loaded {
        crate::ollama::unload(&a.ollama_url, &a.ollama_model)?;
        println!("unloaded `{}` from Ollama (pass --keep-loaded to keep it).", a.ollama_model);
    }

    let rep = Report {
        backend: backend.name().to_string(),
        label: a.label.clone(),
        model,
        effort: a.effort.clone(),
        timestamp: SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
        machine: machine(),
        runs: a.runs,
        max_tokens: a.max_tokens,
        load_s,
        mem_before,
        mem_after,
        warm: Some(warm),
        short,
        long_cold,
        long_cached,
        tools,
    };
    let path = bench_dir()?.join(format!("{}-{}.json", backend.name(), rep.timestamp));
    fs::write(&path, serde_json::to_string_pretty(&rep)?)?;
    println!("\nsaved {}", path.display());
    print_summary(&[rep]);
    Ok(ExitCode::SUCCESS)
}

/// The newest saved report for every (backend, label) pair, muse first.
fn load_latest_each() -> Result<Vec<Report>> {
    let dir = bench_dir()?;
    let mut best: BTreeMap<(String, String), Report> = BTreeMap::new();
    for entry in fs::read_dir(&dir)? {
        let p = entry?.path();
        if p.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        if let Ok(r) = serde_json::from_str::<Report>(&fs::read_to_string(&p)?) {
            let key = (r.backend.clone(), r.label.clone().unwrap_or_default());
            if best.get(&key).map(|old| r.timestamp > old.timestamp).unwrap_or(true) {
                best.insert(key, r);
            }
        }
    }
    let mut reps: Vec<Report> = best.into_values().collect();
    reps.sort_by_key(|r| (r.backend != "muse", r.label.clone().unwrap_or_default()));
    Ok(reps)
}

pub fn report() -> Result<ExitCode> {
    let reps = load_latest_each()?;
    if reps.is_empty() {
        bail!("no saved results in {}. Run `glimmer bench --backend muse` and `--backend ollama` first.", bench_dir()?.display());
    }
    print_summary(&reps);
    Ok(ExitCode::SUCCESS)
}

fn print_summary(reps: &[Report]) {
    let col = reps.iter().map(|r| r.backend.len() + r.label.as_ref().map(|l| l.len() + 3).unwrap_or(0)).max().unwrap_or(0).max(16) + 2;
    let row = |name: &str, vals: Vec<String>| {
        print!("{name:<30}");
        for v in vals {
            print!("{v:>col$}");
        }
        println!();
    };
    println!();
    row("", reps.iter().map(|r| r.backend.clone() + r.label.as_ref().map(|l| format!(" ({l})")).unwrap_or_default().as_str()).collect());
    row("model", reps.iter().map(|r| { let m = &r.model; if m.len() > col - 2 { format!("..{}", &m[m.len() - (col - 4)..]) } else { m.clone() } }).collect());
    row("effort", reps.iter().map(|r| r.effort.clone()).collect());
    row("load time (s)", reps.iter().map(|r| r.load_s.map(|v| format!("{v:.1}")).unwrap_or("n/a".into())).collect());
    row("short: decode tok/s (median)", reps.iter().map(|r| format!("{:.1}", median(r.short.iter().map(Sample::decode_tps).collect()))).collect());
    row("short: ttft s (median)", reps.iter().map(|r| format!("{:.2}", median(r.short.iter().map(|s| s.ttft_s).collect()))).collect());
    row("short: prompt tokens", reps.iter().map(|r| r.short.first().map(|s| s.prompt_tokens.to_string()).unwrap_or_default()).collect());
    row("short: reasoning tokens", reps.iter().map(|r| r.short.first().and_then(|s| s.reasoning_tokens).map(|v| v.to_string()).unwrap_or("n/a".into())).collect());
    row("long: prompt tokens", reps.iter().map(|r| r.long_cold.as_ref().map(|s| s.prompt_tokens.to_string()).unwrap_or("skipped".into())).collect());
    row("long: prefill tok/s (cold)", reps.iter().map(|r| r.long_cold.as_ref().map(|s| format!("{:.0}", s.prefill_tps())).unwrap_or("skipped".into())).collect());
    row("long: ttft s (cold)", reps.iter().map(|r| r.long_cold.as_ref().map(|s| format!("{:.2}", s.ttft_s)).unwrap_or("skipped".into())).collect());
    row("long: answer correct", reps.iter().map(|r| r.long_cold.as_ref().map(|s| if s.note.is_none() { "yes".to_string() } else { "NO".to_string() }).unwrap_or("skipped".into())).collect());
    row("long: ttft s (cached)", reps.iter().map(|r| r.long_cached.as_ref().map(|s| format!("{:.2}", s.ttft_s)).unwrap_or("skipped".into())).collect());
    row("tools: valid call", reps.iter().map(|r| r.tools.as_ref().map(|s| {
        let ok = !s.tool_calls.is_empty() && s.tool_calls.iter().all(|t| t.arguments_valid_json);
        format!("{} ({:.1}s)", if ok { "yes" } else { "NO" }, s.total_s)
    }).unwrap_or("skipped".into())).collect());
    row("free memory % (before -> after)", reps.iter().map(|r| format!("{} -> {}", r.mem_before.free_pct.map(|v| v.to_string()).unwrap_or("?".into()), r.mem_after.free_pct.map(|v| v.to_string()).unwrap_or("?".into()))).collect());
    row("server RSS GB (see notes)", reps.iter().map(|r| r.mem_after.model_rss_gb.map(|v| format!("{v:.1}")).unwrap_or("n/a".into())).collect());
    row("swap used MB (before -> after)", reps.iter().map(|r| format!("{:.0} -> {:.0}", r.mem_before.swap_used_mb.unwrap_or(0.0), r.mem_after.swap_used_mb.unwrap_or(0.0))).collect());
    println!("\nnotes: RSS counts the server processes' resident memory. Ollama keeps the weights in Metal-mapped memory that ps does not attribute to the process, so its figure is far below the real ~17 GB; compare the free-memory row instead.");
    for r in reps {
        for s in r.short.iter().chain(r.long_cold.iter()).chain(r.tools.iter()) {
            if let Some(n) = &s.note {
                println!("note ({}): {n}", r.backend);
            }
        }
    }
}
