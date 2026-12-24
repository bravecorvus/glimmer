//! Where glimmer keeps its state: PID file, log, chosen backend, benchmark results.
//! macOS: ~/Library/Application Support/glimmer

use anyhow::{Context, Result};
use std::fs;
use std::path::PathBuf;

pub fn state_dir() -> Result<PathBuf> {
    let base = dirs::data_local_dir()
        .or_else(dirs::home_dir)
        .context("cannot locate a home directory")?;
    let dir = base.join("glimmer");
    fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir)
}

pub fn pid_path() -> Result<PathBuf> {
    Ok(state_dir()?.join("glimmer.pid"))
}

pub fn log_path() -> Result<PathBuf> {
    Ok(state_dir()?.join("glimmer.log"))
}

pub fn backend_path() -> Result<PathBuf> {
    Ok(state_dir()?.join("backend"))
}

pub fn bench_dir() -> Result<PathBuf> {
    let dir = state_dir()?.join("bench");
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

pub fn opencode_config() -> Result<PathBuf> {
    let home = dirs::home_dir().context("cannot locate a home directory")?;
    Ok(home.join(".config/opencode/opencode.json"))
}
