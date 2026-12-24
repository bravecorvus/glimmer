# glimmer

A small Rust daemon for running Meta's **Muse Glimmer 1.5** (30B) locally on a
Mac, and the OpenCode configuration that makes it the default coding model.

`glimmer` wraps Meta's `muse-inference` server. It adds the memory-safe flags for a
32 GB Apple Silicon machine, a detached mode with a PID file and a log, and the
`stop` / `status` / `logs` commands you need to manage a background server.

```
glimmer serve        # run the model server in the foreground (Ctrl+C stops it)
glimmer serve -d     # run it detached in the background
glimmer status       # is it running and answering?
glimmer logs -f      # follow the detached server's log
glimmer stop         # stop a detached server
```

Once the server is up, run `opencode` in any project. It talks to Glimmer by default.

Coming from Claude Code? [OPENCODE.md](OPENCODE.md) maps the Claude Code
commands and shortcuts you already use to their OpenCode equivalents.

---

## Prerequisites

| What | Why | Install |
|---|---|---|
| Apple Silicon Mac, 32 GB+ unified memory, macOS 26.2+ | Meta's hardware target for the 4-bit model | |
| `uv` | installs Python tools in isolated environments | `brew install uv` |
| `muse-inference` | Meta's inference server for Muse models | see below |
| the Glimmer 1.5 model (~19 GB) | the weights, in Meta's ExecuTorch format | see below |
| OpenCode 2.x | the coding agent | `brew install anomalyco/tap/opencode-v2` |
| Rust toolchain | to build this tool | see [Rust setup](#rust-setup) |

Install the server and pull the model:

```sh
uv tool install muse-inference --python 3.13 --prerelease allow
muse-inference pull glimmer_1_5
```

Notes:

- `uv tool install` gives `muse-inference` its own Python 3.13, independent of any
  pyenv or system Python. (A pyenv global of Python 2.7 breaks `uv pip install`.)
- `--prerelease allow` is needed while muse-inference is published only as a
  release candidate.
- `uv` puts the executable in `~/.local/bin`. Make sure that is on your PATH
  (fish: `fish_add_path -U ~/.local/bin`). `glimmer` also looks there directly
  if it is missing from PATH.
- The model lands in `~/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-ExecuTorch/`.

## Rust setup

Assumes macOS with Homebrew. Rust is installed through Homebrew's `rustup`
formula, which manages toolchains the same way the official installer does.

```sh
brew install rustup
```

The formula is keg-only, so its binaries are not linked into `/opt/homebrew/bin`.
Put its bin directory on your PATH, plus `~/.cargo/bin`, where `cargo install`
drops binaries such as `glimmer`:

```sh
# fish
fish_add_path -U /opt/homebrew/opt/rustup/bin ~/.cargo/bin

# zsh
printf '%s\n' 'export PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH"' >> ~/.zshrc
```

Open a new shell, install the stable toolchain and verify:

```sh
rustup default stable
rustup --version
cargo --version        # needs 1.80 or newer
```

`cargo` and `rustc` resolve to proxies in the rustup keg that dispatch to the
toolchain you selected. Keep Rust current with `rustup update`; keep rustup
itself current with `brew upgrade rustup`.

Do not also `brew install rust`. That formula conflicts with `rustup` and puts
a second, unmanaged toolchain on your PATH.

**If you installed Homebrew rustup a while ago** and `cargo` now prints
"command not found" or the rustup version: older versions of the formula were
named `rustup-init` and created shims in `~/.cargo/bin` that pointed at a
binary Homebrew has since renamed. Either remove the stale shims and use the
PATH setup above, or point them straight at the toolchain:

```sh
TCB="$HOME/.rustup/toolchains/stable-aarch64-apple-darwin/bin"
for f in "$TCB"/*; do ln -sf "$f" ~/.cargo/bin/"$(basename "$f")"; done
ln -sf /opt/homebrew/opt/rustup/bin/rustup ~/.cargo/bin/rustup
```

## Build and install

```sh
git clone <this repo> ~/Projects/glimmer
cd ~/Projects/glimmer
cargo install --path .
```

This builds a release binary and puts `glimmer` in `~/.cargo/bin`, which the
Rust setup above put on your PATH. Check with `glimmer --version`.

To uninstall: `cargo uninstall glimmer`.

---

## Usage

### `glimmer serve`

Starts `muse-inference serve` in the foreground, attached to your terminal.
Ctrl+C stops it. The default flags are:

| Flag | Default | Why |
|---|---|---|
| `--concurrency` | `1` | muse-inference prepares 4 sessions by default; each costs memory |
| `--kv-storage` | `q4_gs32_zpf16` | 4-bit KV cache; the default on Mac is unquantized and will not fit a long context in 32 GB |
| `--context` | `65536` | the model allows 1M, but 64K leaves headroom and no OpenCode session gets near it |
| `--host` | `127.0.0.1` | |
| `--port` | `8344` | what the OpenCode config expects. Not 8000, so it never collides with a stray Python web server |

Any of these can be overridden, and anything after `--` is passed straight to
`muse-inference serve`:

```sh
glimmer serve --context 131072
glimmer serve -- --no-dflash          # disable speculative decoding
```

### `glimmer serve -d`

Same server, detached:

- the process is put in its own session (`setsid`), so closing the terminal does
  not kill it;
- stdout and stderr go to `~/Library/Application Support/glimmer/glimmer.log`;
- the PID is written to `~/Library/Application Support/glimmer/glimmer.pid`;
- `glimmer` waits (up to `--wait` seconds, default 300) until the server answers
  `/v1/models`, then returns. Model load takes roughly 20 to 40 seconds on an M2 Max.
  Pass `--wait 0` to return immediately.

`glimmer serve` refuses to start if a detached server is already running or if
something else is listening on the port. There is one PID file per user, so
`glimmer` manages one detached server at a time.

### `glimmer stop`

Stops a detached server. It signals the whole process group, so both the Python
server and the native worker that holds the model weights go away. It escalates
SIGINT (muse-inference's own clean shutdown, same as Ctrl+C), then SIGTERM, then
SIGKILL, waiting between each.

A server you started by hand with `muse-inference serve` is not managed by
`glimmer stop`. Stop it with Ctrl+C in its terminal.

### `glimmer status`

Reports whether a detached server is recorded, whether the port answers
(`--port`, default 8344), and which model IDs the server lists. Exit code is 0 when ready, 1 when nothing is
listening, 2 when the port is open but not answering yet.

### `glimmer logs [-f] [-n N]`

Prints the last N lines (default 50) of the detached server's log; `-f` keeps
following it.

---

## OpenCode configuration

The launcher that ships with muse-inference (`muse-inference serve opencode`)
starts the server, injects a one-off provider config into OpenCode through an
environment variable, and throws that config away when OpenCode exits. Nothing is
saved, so a plain `opencode` afterwards knows nothing about Glimmer.

To make `opencode` use Glimmer by default, the provider is declared permanently
in the global OpenCode config, **`~/.config/opencode/opencode.json`**. The file in
this repo at [`opencode/opencode.json`](opencode/opencode.json) is a copy of it.
Apply it with:

```sh
cp opencode/opencode.json ~/.config/opencode/opencode.json
```

### What the config does

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "lsp": true,

  // The default model for every new OpenCode session, in provider/model#variant
  // form. This line is what makes OpenCode open on Glimmer instead of, say,
  // ollama/qwen3.8:27b. "#high" picks the starting reasoning effort.
  "model": "muse-inference/glimmer_1_5#high",

  "providers": {
    // Glimmer, served by `glimmer serve` on port 8344.
    "muse-inference": {
      "name": "Muse Inference",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8344/v1", "apiKey": "muse-inference" },
      "models": {
        "glimmer_1_5": {
          "name": "Muse Glimmer 1.5 (local)",
          "limit": { "context": 65536, "output": 16384 },
          "capabilities": {
            "input": ["text"], "output": ["text"], "tools": true,
            "reasoning": { "supported": true, "effort": ["low", "medium", "high", "xhigh"] }
          },
          "compatibility": { "maxTokensField": "max_tokens", "supportsPromptCacheKey": false },
          "settings": { "reasoningEffort": "high" }
        }
      }
    },
    // Other local models through Ollama, selectable with /models.
    "ollama": {
      "name": "Ollama",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://localhost:11434/v1" },
      "models": {
        "qwen3.8:27b": { "name": "Qwen 3.8 27B (Ollama)" },
        "qwen3.5:2b":  { "name": "Qwen 3.5 2B (Ollama)" }
      }
    }
  },

  // Session titles are generated with the cheapest effort.
  "agents": { "title": { "model": "muse-inference/glimmer_1_5#low" } },

  // Meta's OpenCode plugin. It tags each request with a session id so the
  // server's per-session prefix cache keys match what OpenCode sends.
  "plugins": ["file:///Users/andrewlee/.local/share/uv/tools/muse-inference/lib/python3.13/site-packages/muse_inference/opencode/index.js"]
}
```

Key points:

- **`model`** is the default. Change it to `ollama/qwen3.8:27b` to open on Qwen
  instead, or switch per session with `/models` inside OpenCode.
- **`providers.muse-inference`** describes Glimmer to OpenCode: an
  OpenAI-compatible endpoint on port 8344, 64K context, tool calling on, four
  reasoning-effort variants. The `limit.context` value should match the
  `--context` you serve with.
- **`#high`** on the model name sets the starting reasoning effort. Inside
  OpenCode, `Ctrl+T` cycles low, medium, high, xhigh. Lower effort means fewer
  thinking tokens and faster turns; Meta's published benchmarks use xhigh.
- **`plugins`** points at the plugin inside the muse-inference install. The path
  changes if you reinstall muse-inference with a different Python version; update
  it then.
- This is the OpenCode **2** schema (`providers`, `package`, `settings`). The
  OpenCode 1 schema used `provider`, `npm`, `options`. The previous v1 file is
  kept as `~/.config/opencode/opencode.json.bak-v1`.

### Day-to-day workflow

```sh
glimmer serve -d         # once, after login; loads the model (~20-40 s)
cd ~/Projects/whatever
opencode                 # new session on Glimmer
opencode -c              # continue the last session in this directory
glimmer stop             # when you want the 17 GB back
```

Inside OpenCode: `Ctrl+X` then `L` (or `/sessions`) lists past sessions,
`Ctrl+T` changes reasoning effort, `/models` switches model.

---

## Performance notes (M2 Max, 32 GB)

- Expect 20 to 30 tokens/s of generation. Decode is memory-bandwidth bound: a
  30B dense model streams ~16 GB of weights per token and the M2 Max has
  400 GB/s. DFlash-2 speculative decoding (on by default) is what lifts it above
  the raw ~25 tok/s ceiling.
- The slow part of an agent loop is prompt processing. OpenCode's system prompt,
  tool schemas and file contents are read in at a few hundred tokens/s on this
  GPU, so the first turn of a session can take 30 s or more before any output.
  The server's prefix cache makes later turns cheaper.
- An M5 Max roughly doubles both numbers; an M5 Ultra roughly doubles again.
  More RAM on the same chip does not speed up generation; it only avoids swap
  and allows a bigger context or an unquantized KV cache.
- The model worker holds about 17 GB. With a browser and other apps open, a
  32 GB Mac starts swapping. Close heavy apps while using Glimmer, or lower
  `--context`.

## Troubleshooting

- **`opencode` says it cannot connect**: no server is running. `glimmer status`,
  then `glimmer serve -d`.
- **`glimmer serve` refuses: port in use**: something else is on 8344. Stop it,
  or `glimmer serve --port <n>` and change `baseURL` in the OpenCode config to
  match. Note that muse-inference's own default is 8000, so a server started by
  hand with `muse-inference serve` is *not* on the port OpenCode is configured
  for; use `glimmer serve` instead.
- **muse-inference not found**: `uv tool install` as above, and make sure
  `~/.local/bin` is on PATH, or set `GLIMMER_MUSE_INFERENCE=/path/to/muse-inference`.
- **OpenCode prints its help and exits** when launched by muse-inference: you have
  OpenCode 1.x. The launcher needs 2.x (`brew install anomalyco/tap/opencode-v2`).
- **Model missing**: `muse-inference pull --list` shows what is downloaded;
  `muse-inference pull glimmer_1_5` fetches it.

## Layout

```
Cargo.toml
src/main.rs             the daemon
opencode/opencode.json  the OpenCode config described above
README.md               this file
OPENCODE.md             Claude Code to OpenCode command cheat sheet
```

## License

MIT
