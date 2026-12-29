//! `glimmer`: run Meta's Muse Glimmer 1.5 locally, through either of two backends,
//! and benchmark them against each other.
//!
//! - muse-inference: Meta's reference server, run as a child process (serve / serve -d / stop).
//! - ollama: the Ollama service you already run; glimmer creates a `glimmer` model
//!   with the right context length and loads / unloads it.

mod bench;
mod muse;
mod ollama;
mod opencode;
mod paths;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use std::fs;
use std::process::ExitCode;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Backend {
    /// Meta's muse-inference server (port 8344).
    Muse,
    /// The Ollama service (port 11434).
    Ollama,
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Backend::Muse => "muse",
            Backend::Ollama => "ollama",
        }
    }
    fn parse(s: &str) -> Option<Backend> {
        match s.trim() {
            "muse" | "muse-inference" => Some(Backend::Muse),
            "ollama" => Some(Backend::Ollama),
            _ => None,
        }
    }
}

/// Which backend to use when none is given: --backend, then $GLIMMER_BACKEND,
/// then the value saved by `glimmer use`, then muse.
fn resolve_backend(flag: Option<Backend>) -> Result<Backend> {
    if let Some(b) = flag {
        return Ok(b);
    }
    if let Ok(env) = std::env::var("GLIMMER_BACKEND") {
        if let Some(b) = Backend::parse(&env) {
            return Ok(b);
        }
    }
    if let Ok(saved) = fs::read_to_string(paths::backend_path()?) {
        if let Some(b) = Backend::parse(&saved) {
            return Ok(b);
        }
    }
    Ok(Backend::Muse)
}

#[derive(Parser)]
#[command(
    name = "glimmer",
    version,
    about = "Run Meta's Muse Glimmer 1.5 locally (muse-inference or Ollama) and benchmark the two"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start serving the model. muse: foreground by default, -d detaches. ollama: load and pin the model.
    Serve(ServeArgs),
    /// Stop serving. muse: stop the detached server. ollama: unload the model.
    Stop(StopArgs),
    /// Show both backends: what is running, loaded and reachable.
    Status(StatusArgs),
    /// Choose the default backend, and point OpenCode's default model at it.
    Use(UseArgs),
    /// Print the detached muse-inference server's log.
    Logs(LogsArgs),
    /// Measure a backend (decode, prefill, cache, tool calls); --report compares saved results.
    Bench(bench::BenchArgs),
}

#[derive(Args)]
struct ServeArgs {
    /// Backend to serve with (default: the one chosen with `glimmer use`).
    #[arg(short, long, value_enum)]
    backend: Option<Backend>,

    /// muse: run in the background with a PID file and log. (ollama is always a background service.)
    #[arg(short, long)]
    detach: bool,

    #[command(flatten)]
    muse: muse::MuseArgs,

    #[command(flatten)]
    ollama: ollama::OllamaArgs,
}

#[derive(Args)]
struct StopArgs {
    /// Backend to stop (default: the one chosen with `glimmer use`).
    #[arg(short, long, value_enum)]
    backend: Option<Backend>,

    /// Stop both backends.
    #[arg(long)]
    all: bool,

    #[arg(long, default_value = ollama::DEFAULT_URL)]
    ollama_url: String,
}

#[derive(Args)]
struct StatusArgs {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = muse::DEFAULT_PORT)]
    port: u16,
    #[arg(long, default_value = ollama::DEFAULT_URL)]
    ollama_url: String,
}

#[derive(Args)]
struct UseArgs {
    /// muse or ollama.
    #[arg(value_enum)]
    backend: Backend,

    /// Context length to record in the OpenCode model entry (match `glimmer serve --context`).
    #[arg(long, default_value_t = 131072)]
    context: u32,

    /// Only save the glimmer default; leave the OpenCode config alone.
    #[arg(long)]
    no_opencode: bool,
}

#[derive(Args)]
struct LogsArgs {
    /// Keep printing as the log grows (like tail -f).
    #[arg(short, long)]
    follow: bool,
    /// Number of trailing lines to show first.
    #[arg(short = 'n', long, default_value_t = 50)]
    lines: usize,
}

fn serve(a: ServeArgs) -> Result<ExitCode> {
    match resolve_backend(a.backend)? {
        Backend::Muse => muse::serve(&a.muse, a.detach),
        Backend::Ollama => {
            if a.detach {
                println!("glimmer: Ollama already runs as a service; -d has no effect for this backend.");
            }
            ollama::serve(&a.ollama, a.muse.context)
        }
    }
}

fn stop(a: StopArgs) -> Result<ExitCode> {
    if a.all {
        let m = muse::stop()?;
        let o = ollama::stop(&a.ollama_url)?;
        return Ok(if m == ExitCode::SUCCESS && o == ExitCode::SUCCESS { ExitCode::SUCCESS } else { ExitCode::FAILURE });
    }
    match resolve_backend(a.backend)? {
        Backend::Muse => muse::stop(),
        Backend::Ollama => ollama::stop(&a.ollama_url),
    }
}

/// Apple GPU utilisation from IOKit, no sudo needed. The only cheap way to see
/// whether the model is actually generating right now: the servers log a request
/// only once it has finished.
fn gpu_utilization() -> Option<u32> {
    let out = std::process::Command::new("ioreg")
        .args(["-r", "-d", "1", "-c", "IOAccelerator"])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let key = "\"Device Utilization %\"=";
    let rest = &text[text.find(key)? + key.len()..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn status(a: StatusArgs) -> Result<ExitCode> {
    let default = resolve_backend(None)?;
    println!("default backend: {}", default.name());
    match opencode::current_default() {
        Some(m) => println!("opencode model:  {m}"),
        None => println!("opencode model:  (no ~/.config/opencode/opencode.json found)"),
    }
    match gpu_utilization() {
        Some(pct) => println!(
            "gpu busy:        {pct}%{}",
            if pct >= 50 { "  (a request is being processed)" } else { "  (idle)" }
        ),
        None => println!("gpu busy:        unknown"),
    }
    println!();
    let muse_ok = muse::status(&a.host, a.port)?;
    println!();
    let ollama_ok = ollama::status(&a.ollama_url)?;
    if muse_ok && ollama_ok {
        println!("\nwarning: Glimmer is loaded in both backends. That is ~34 GB; expect heavy swapping on a 32 GB Mac.");
    }
    let ready = match default {
        Backend::Muse => muse_ok,
        Backend::Ollama => ollama_ok,
    };
    Ok(if ready { ExitCode::SUCCESS } else { ExitCode::from(1) })
}

fn use_backend(a: UseArgs) -> Result<ExitCode> {
    fs::write(paths::backend_path()?, format!("{}\n", a.backend.name())).context("saving backend choice")?;
    println!("glimmer: default backend is now {}", a.backend.name());
    if !a.no_opencode {
        let model = opencode::set_default(a.backend, a.context)?;
        println!("glimmer: OpenCode default model set to {model}");
    }
    let hint = match a.backend {
        Backend::Muse => "glimmer serve -d",
        Backend::Ollama => "glimmer serve",
    };
    println!("glimmer: start it with `{hint}`, then run `opencode`.");
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    // Behave like other Unix tools when stdout is closed early (`glimmer status | head`):
    // exit quietly instead of panicking on EPIPE.
    unsafe {
        let _ = nix::sys::signal::signal(nix::sys::signal::Signal::SIGPIPE, nix::sys::signal::SigHandler::SigDfl);
    }
    let cli = Cli::parse();
    let result = match cli.cmd {
        Cmd::Serve(a) => serve(a),
        Cmd::Stop(a) => stop(a),
        Cmd::Status(a) => status(a),
        Cmd::Use(a) => use_backend(a),
        Cmd::Logs(a) => muse::logs(a.follow, a.lines),
        Cmd::Bench(a) => resolve_backend(None).and_then(|b| bench::run(a, b)),
    };
    match result {
        Ok(code) => code,
        Err(e) => {
            eprintln!("glimmer: {e:#}");
            ExitCode::FAILURE
        }
    }
}
