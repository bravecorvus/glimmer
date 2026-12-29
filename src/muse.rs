//! The muse-inference backend: Meta's reference server, run as a child process.

use crate::paths::{log_path, pid_path};
use anyhow::{bail, Context, Result};
use clap::Args;
use nix::sys::signal::{kill, Signal};
use nix::unistd::Pid;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::thread;
use std::time::{Duration, Instant};

pub const DEFAULT_PORT: u16 = 8344;
pub const MODEL_ID: &str = "glimmer_1_5";

#[derive(Args, Clone)]
pub struct MuseArgs {
    /// muse-inference: concurrent chat sessions. Each one costs memory; 1 is right for 32 GB.
    #[arg(long, default_value_t = 1)]
    pub concurrency: u32,

    /// muse-inference: KV-cache storage for the full-attention layers. q4_gs32_zpf16 keeps it in 4 bits.
    #[arg(long, default_value = "q4_gs32_zpf16")]
    pub kv_storage: String,

    /// Tokens per conversation. 128K fits in 32 GB with the 4-bit KV cache and keeps
    /// OpenCode from compacting mid-task; lower it if the Mac starts swapping.
    /// Ollama's derived model is capped at 64K (its KV cache is not quantized).
    #[arg(long, default_value_t = 131072)]
    pub context: u32,

    /// muse-inference: listening address.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    /// muse-inference: listening port.
    #[arg(long, default_value_t = DEFAULT_PORT)]
    pub port: u16,

    /// With -d: seconds to wait for the server to answer requests (0 = return at once).
    #[arg(long, default_value_t = 300)]
    pub wait: u64,

    /// Extra arguments passed straight to `muse-inference serve` (after `--`).
    #[arg(last = true)]
    pub extra: Vec<String>,
}

/// Locate the muse-inference executable.
/// Order: $GLIMMER_MUSE_INFERENCE, then PATH, then ~/.local/bin (where `uv tool install` puts it).
fn muse_inference_bin() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("GLIMMER_MUSE_INFERENCE") {
        return Ok(PathBuf::from(p));
    }
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            let candidate = dir.join("muse-inference");
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    if let Some(home) = dirs::home_dir() {
        let candidate = home.join(".local/bin/muse-inference");
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    bail!(
        "muse-inference not found.\n\
         Install it with:  uv tool install muse-inference --python 3.13 --prerelease allow\n\
         then pull the model:  muse-inference pull glimmer_1_5\n\
         or point GLIMMER_MUSE_INFERENCE at the executable."
    )
}

pub fn read_pid() -> Result<Option<Pid>> {
    let path = pid_path()?;
    match fs::read_to_string(&path) {
        Ok(s) => Ok(s.trim().parse::<i32>().ok().map(Pid::from_raw)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

pub fn pid_alive(pid: Pid) -> bool {
    kill(pid, None).is_ok()
}

fn addr(host: &str, port: u16) -> Result<SocketAddr> {
    (host, port)
        .to_socket_addrs()?
        .next()
        .with_context(|| format!("cannot resolve {host}:{port}"))
}

pub fn port_open(host: &str, port: u16) -> bool {
    match addr(host, port) {
        Ok(a) => TcpStream::connect_timeout(&a, Duration::from_millis(500)).is_ok(),
        Err(_) => false,
    }
}

pub fn base_url(host: &str, port: u16) -> String {
    format!("http://{host}:{port}/v1")
}

/// GET /v1/models. Ok(Some(ids)) when the server answers 200.
pub fn models(host: &str, port: u16) -> Option<Vec<String>> {
    let url = format!("{}/models", base_url(host, port));
    let resp = ureq::get(&url).timeout(Duration::from_secs(5)).call().ok()?;
    let v: serde_json::Value = resp.into_json().ok()?;
    Some(
        v["data"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|m| m["id"].as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default(),
    )
}

pub fn server_ready(host: &str, port: u16) -> bool {
    models(host, port).is_some()
}

fn build_command(bin: &Path, a: &MuseArgs) -> Command {
    let mut cmd = Command::new(bin);
    cmd.arg("serve")
        .arg("--concurrency")
        .arg(a.concurrency.to_string())
        .arg("--kv-storage")
        .arg(&a.kv_storage)
        .arg("--context")
        .arg(a.context.to_string())
        .arg("--host")
        .arg(&a.host)
        .arg("--port")
        .arg(a.port.to_string());
    cmd.args(&a.extra);
    cmd
}

fn refuse_if_running(host: &str, port: u16) -> Result<()> {
    if let Some(pid) = read_pid()? {
        if pid_alive(pid) {
            bail!("a detached glimmer server is already running (pid {pid}). Use `glimmer stop` first.");
        }
        let _ = fs::remove_file(pid_path()?);
    }
    if port_open(host, port) {
        bail!(
            "something is already listening on {host}:{port}. \
             Stop it, or pass a different --port (and update the OpenCode config to match)."
        );
    }
    Ok(())
}

pub fn serve(a: &MuseArgs, detach: bool) -> Result<ExitCode> {
    let bin = muse_inference_bin()?;
    refuse_if_running(&a.host, a.port)?;
    let mut cmd = build_command(&bin, a);

    if !detach {
        let status = cmd.status().context("running muse-inference")?;
        return Ok(match status.code() {
            Some(0) => ExitCode::SUCCESS,
            Some(c) => ExitCode::from(c.clamp(1, 255) as u8),
            None => ExitCode::FAILURE,
        });
    }

    let log = log_path()?;
    let log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log)
        .with_context(|| format!("opening {}", log.display()))?;
    let log_err = log_file.try_clone()?;
    cmd.stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err));
    // New session: detached from this terminal (no SIGHUP on close) and its own
    // process-group leader, so `stop` can signal server and worker together.
    unsafe {
        cmd.pre_exec(|| nix::unistd::setsid().map(|_| ()).map_err(io::Error::from));
    }

    let started = Instant::now();
    let child = cmd.spawn().context("spawning muse-inference")?;
    let pid = Pid::from_raw(child.id() as i32);
    fs::write(pid_path()?, format!("{pid}\n"))?;
    println!("glimmer: started muse-inference (pid {pid})");
    println!("glimmer: log  {}", log.display());

    if a.wait == 0 {
        println!("glimmer: not waiting; check with `glimmer status`");
        return Ok(ExitCode::SUCCESS);
    }

    print!("glimmer: loading model, waiting for {} ", base_url(&a.host, a.port));
    io::stdout().flush()?;
    let deadline = Instant::now() + Duration::from_secs(a.wait);
    loop {
        if server_ready(&a.host, a.port) {
            println!(
                "\nglimmer: ready in {:.1}s. OpenCode can use muse-inference/{MODEL_ID}.",
                started.elapsed().as_secs_f64()
            );
            return Ok(ExitCode::SUCCESS);
        }
        if !pid_alive(pid) {
            println!();
            let _ = fs::remove_file(pid_path()?);
            eprintln!("glimmer: muse-inference exited during startup. Last log lines:");
            print_tail(&log, 20)?;
            return Ok(ExitCode::FAILURE);
        }
        if Instant::now() >= deadline {
            println!();
            bail!(
                "not ready after {}s; it is still running (pid {pid}). \
                 Check `glimmer logs -f` or `glimmer status`.",
                a.wait
            );
        }
        print!(".");
        io::stdout().flush()?;
        thread::sleep(Duration::from_secs(1));
    }
}

pub fn stop() -> Result<ExitCode> {
    let Some(pid) = read_pid()? else {
        println!("glimmer: no detached muse-inference server recorded (no PID file).");
        return Ok(ExitCode::SUCCESS);
    };
    if !pid_alive(pid) {
        let _ = fs::remove_file(pid_path()?);
        println!("glimmer: pid {pid} is not running; removed stale PID file.");
        return Ok(ExitCode::SUCCESS);
    }

    // Started with setsid, so -pid addresses the whole process group:
    // the Python server and the native worker that holds the model weights.
    let group = Pid::from_raw(-pid.as_raw());
    let escalation = [
        (Signal::SIGINT, 15u64), // same as Ctrl+C: muse-inference's own clean shutdown
        (Signal::SIGTERM, 10u64),
        (Signal::SIGKILL, 5u64),
    ];
    for (sig, grace) in escalation {
        print!("glimmer: sending {sig:?} to pid {pid} ");
        io::stdout().flush()?;
        if let Err(e) = kill(group, sig) {
            if e == nix::errno::Errno::ESRCH {
                break;
            }
            return Err(e).context("sending signal");
        }
        let deadline = Instant::now() + Duration::from_secs(grace);
        while Instant::now() < deadline && pid_alive(pid) {
            print!(".");
            io::stdout().flush()?;
            thread::sleep(Duration::from_millis(500));
        }
        println!();
        if !pid_alive(pid) {
            break;
        }
    }
    let _ = fs::remove_file(pid_path()?);
    if pid_alive(pid) {
        bail!("pid {pid} survived SIGKILL; investigate with `ps -p {pid}`");
    }
    println!("glimmer: muse-inference stopped.");
    Ok(ExitCode::SUCCESS)
}

/// Print the muse-inference section of `glimmer status`. Returns true when ready.
pub fn status(host: &str, port: u16) -> Result<bool> {
    let pid = read_pid()?;
    let alive = pid.map(pid_alive).unwrap_or(false);
    println!("[muse-inference]");
    match (pid, alive) {
        (Some(p), true) => println!("  daemon:  running (pid {p})"),
        (Some(p), false) => println!("  daemon:  not running (stale PID file for {p})"),
        (None, _) => println!("  daemon:  not started by `glimmer serve -d`"),
    }
    println!("  log:     {}", log_path()?.display());
    if !port_open(host, port) {
        println!("  server:  nothing listening on {host}:{port}");
        return Ok(false);
    }
    match models(host, port) {
        Some(ids) => {
            println!("  server:  ready at {}", base_url(host, port));
            println!(
                "  models:  {}",
                if ids.is_empty() { "(none reported)".to_string() } else { ids.join(", ") }
            );
            if !alive {
                println!("  note:    not started by glimmer; `glimmer stop` will not manage it.");
            }
            Ok(true)
        }
        None => {
            println!("  server:  port open but not answering /v1/models yet (still loading?)");
            Ok(false)
        }
    }
}

pub fn print_tail(path: &Path, n: usize) -> Result<()> {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            println!("(no log yet at {})", path.display());
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    let lines: Vec<String> = BufReader::new(file).lines().map_while(Result::ok).collect();
    let start = lines.len().saturating_sub(n);
    for l in &lines[start..] {
        println!("{l}");
    }
    Ok(())
}

pub fn logs(follow: bool, lines: usize) -> Result<ExitCode> {
    let path = log_path()?;
    print_tail(&path, lines)?;
    if !follow {
        return Ok(ExitCode::SUCCESS);
    }
    let mut file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
    let mut pos = file.seek(SeekFrom::End(0))?;
    let mut out = io::stdout();
    let mut buf = Vec::new();
    loop {
        let len = file.metadata()?.len();
        if len < pos {
            pos = 0;
        }
        if len > pos {
            file.seek(SeekFrom::Start(pos))?;
            buf.clear();
            (&file).take(len - pos).read_to_end(&mut buf)?;
            out.write_all(&buf)?;
            out.flush()?;
            pos = len;
        }
        thread::sleep(Duration::from_millis(400));
    }
}
