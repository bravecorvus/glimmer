//! `glimmer`: run Meta's Muse Glimmer 1.5 locally as a long-running server.
//!
//! This is a thin daemon wrapper around `muse-inference serve`. It adds:
//! - memory-safe defaults for a 32 GB Apple Silicon Mac,
//! - `serve -d` to detach (PID file + log file, survives the terminal closing),
//! - `stop`, `status` and `logs` so a detached server is manageable.

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use nix::sys::signal::{kill, Signal};
use nix::unistd::Pid;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, ExitCode, Stdio};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Parser)]
#[command(
    name = "glimmer",
    version,
    about = "Run Meta's Muse Glimmer 1.5 locally as a daemon (wraps muse-inference)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start the model server. Foreground by default; -d detaches.
    Serve(ServeArgs),
    /// Stop a server started with `serve -d`.
    Stop,
    /// Show whether a server is running and reachable.
    Status(StatusArgs),
    /// Print the detached server's log.
    Logs(LogsArgs),
}

#[derive(Args)]
struct ServeArgs {
    /// Detach: run in the background, log to a file, write a PID file.
    #[arg(short, long)]
    detach: bool,

    /// Concurrent chat sessions. Each one costs memory; 1 is right for 32 GB.
    #[arg(long, default_value_t = 1)]
    concurrency: u32,

    /// KV-cache storage for the full-attention layers. q4_gs32_zpf16 keeps it in 4 bits.
    #[arg(long, default_value = "q4_gs32_zpf16")]
    kv_storage: String,

    /// Tokens per conversation. Lower values use less memory.
    #[arg(long, default_value_t = 65536)]
    context: u32,

    /// Listening address.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Listening port.
    #[arg(long, default_value_t = 8344)]
    port: u16,

    /// With -d: seconds to wait for the server to answer requests (0 = return at once).
    #[arg(long, default_value_t = 300)]
    wait: u64,

    /// Extra arguments passed straight to `muse-inference serve` (after `--`).
    #[arg(last = true)]
    extra: Vec<String>,
}

#[derive(Args)]
struct StatusArgs {
    /// Host to probe.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Port to probe.
    #[arg(long, default_value_t = 8344)]
    port: u16,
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

/// Where the PID and log files live. macOS: ~/Library/Application Support/glimmer.
fn state_dir() -> Result<PathBuf> {
    let base = dirs::data_local_dir()
        .or_else(dirs::home_dir)
        .context("cannot locate a home directory")?;
    let dir = base.join("glimmer");
    fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir)
}

fn pid_path() -> Result<PathBuf> {
    Ok(state_dir()?.join("glimmer.pid"))
}

fn log_path() -> Result<PathBuf> {
    Ok(state_dir()?.join("glimmer.log"))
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

fn read_pid() -> Result<Option<Pid>> {
    let path = pid_path()?;
    match fs::read_to_string(&path) {
        Ok(s) => Ok(s.trim().parse::<i32>().ok().map(Pid::from_raw)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

fn pid_alive(pid: Pid) -> bool {
    // Signal 0 checks existence without sending anything.
    kill(pid, None).is_ok()
}

fn addr(host: &str, port: u16) -> Result<SocketAddr> {
    use std::net::ToSocketAddrs;
    (host, port)
        .to_socket_addrs()?
        .next()
        .with_context(|| format!("cannot resolve {host}:{port}"))
}

fn port_open(host: &str, port: u16) -> bool {
    match addr(host, port) {
        Ok(a) => TcpStream::connect_timeout(&a, Duration::from_millis(500)).is_ok(),
        Err(_) => false,
    }
}

/// Minimal HTTP GET using only the standard library. Returns (status, body).
fn http_get(host: &str, port: u16, path: &str) -> Result<(u16, String)> {
    let a = addr(host, port)?;
    let mut stream = TcpStream::connect_timeout(&a, Duration::from_secs(2))?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n"
    )?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw)?;
    let status = raw
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let body = raw
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    Ok((status, body))
}

fn server_ready(host: &str, port: u16) -> bool {
    matches!(http_get(host, port, "/v1/models"), Ok((200, _)))
}

/// Pull `"id": "..."` values out of the /v1/models body without a JSON dependency.
fn model_ids(body: &str) -> Vec<String> {
    let mut ids = Vec::new();
    let mut rest = body;
    while let Some(i) = rest.find("\"id\"") {
        rest = &rest[i + 4..];
        if let Some(q1) = rest.find('"') {
            let after = &rest[q1 + 1..];
            if let Some(q2) = after.find('"') {
                ids.push(after[..q2].to_string());
                rest = &after[q2 + 1..];
                continue;
            }
        }
        break;
    }
    ids
}

fn build_command(bin: &PathBuf, a: &ServeArgs) -> Command {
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
        // Stale PID file from a crash or reboot.
        let _ = fs::remove_file(pid_path()?);
    }
    if port_open(host, port) {
        bail!(
            "something is already listening on {host}:{port}. \
             If it is a muse-inference started by hand, stop it, or pass a different --port."
        );
    }
    Ok(())
}

fn serve(a: ServeArgs) -> Result<ExitCode> {
    let bin = muse_inference_bin()?;
    refuse_if_running(&a.host, a.port)?;
    let mut cmd = build_command(&bin, &a);

    if !a.detach {
        // Foreground: inherit the terminal. Ctrl+C reaches the child directly.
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
    // New session: the child is no longer attached to this terminal, so closing the
    // terminal does not deliver SIGHUP to it. It also becomes its own process-group
    // leader, which lets `stop` signal the server and its worker together.
    unsafe {
        cmd.pre_exec(|| {
            nix::unistd::setsid().map(|_| ()).map_err(io::Error::from)
        });
    }

    let child = cmd.spawn().context("spawning muse-inference")?;
    let pid = Pid::from_raw(child.id() as i32);
    fs::write(pid_path()?, format!("{pid}\n"))?;
    println!("glimmer: started muse-inference (pid {pid})");
    println!("glimmer: log  {}", log.display());

    if a.wait == 0 {
        println!("glimmer: not waiting; check with `glimmer status`");
        return Ok(ExitCode::SUCCESS);
    }

    print!("glimmer: loading model, waiting for http://{}:{} ", a.host, a.port);
    io::stdout().flush()?;
    let deadline = Instant::now() + Duration::from_secs(a.wait);
    loop {
        if server_ready(&a.host, a.port) {
            println!("\nglimmer: ready. OpenCode can now use muse-inference/glimmer_1_5.");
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

fn stop() -> Result<ExitCode> {
    let Some(pid) = read_pid()? else {
        println!("glimmer: no detached server recorded (no PID file).");
        return Ok(ExitCode::SUCCESS);
    };
    if !pid_alive(pid) {
        let _ = fs::remove_file(pid_path()?);
        println!("glimmer: pid {pid} is not running; removed stale PID file.");
        return Ok(ExitCode::SUCCESS);
    }

    // The server was started with setsid, so -pid addresses its whole process group:
    // the Python server and the native batching worker that holds the model weights.
    let group = Pid::from_raw(-pid.as_raw());
    let escalation = [
        (Signal::SIGINT, 15u64),  // same as Ctrl+C: muse-inference's own clean shutdown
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
        while Instant::now() < deadline {
            if !pid_alive(pid) {
                break;
            }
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
    println!("glimmer: stopped.");
    Ok(ExitCode::SUCCESS)
}

fn status(a: StatusArgs) -> Result<ExitCode> {
    let (host, port) = (a.host.as_str(), a.port);
    let pid = read_pid()?;
    let alive = pid.map(pid_alive).unwrap_or(false);
    let open = port_open(host, port);

    match (pid, alive) {
        (Some(p), true) => println!("daemon:   running (pid {p})"),
        (Some(p), false) => println!("daemon:   not running (stale PID file for {p})"),
        (None, _) => println!("daemon:   not started by `glimmer serve -d`"),
    }
    println!("log:      {}", log_path()?.display());

    if !open {
        println!("server:   nothing listening on {host}:{port}");
        return Ok(ExitCode::from(1));
    }
    match http_get(host, port, "/v1/models") {
        Ok((200, body)) => {
            let ids = model_ids(&body);
            println!("server:   ready at http://{host}:{port}/v1");
            if ids.is_empty() {
                println!("models:   (none reported)");
            } else {
                println!("models:   {}", ids.join(", "));
            }
            if !alive {
                println!("note:     this server was not started by glimmer; `glimmer stop` will not manage it.");
            }
            Ok(ExitCode::SUCCESS)
        }
        Ok((code, _)) => {
            println!("server:   port open but /v1/models returned HTTP {code} (still loading?)");
            Ok(ExitCode::from(2))
        }
        Err(e) => {
            println!("server:   port open but not answering yet ({e})");
            Ok(ExitCode::from(2))
        }
    }
}

fn print_tail(path: &PathBuf, n: usize) -> Result<()> {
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

fn logs(a: LogsArgs) -> Result<ExitCode> {
    let path = log_path()?;
    print_tail(&path, a.lines)?;
    if !a.follow {
        return Ok(ExitCode::SUCCESS);
    }
    let mut file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
    let mut pos = file.seek(SeekFrom::End(0))?;
    let mut out = io::stdout();
    let mut buf = Vec::new();
    loop {
        let len = file.metadata()?.len();
        if len < pos {
            // Truncated or rotated: start over from the beginning.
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

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.cmd {
        Cmd::Serve(a) => serve(a),
        Cmd::Stop => stop(),
        Cmd::Status(a) => status(a),
        Cmd::Logs(a) => logs(a),
    };
    match result {
        Ok(code) => code,
        Err(e) => {
            eprintln!("glimmer: {e:#}");
            ExitCode::FAILURE
        }
    }
}
