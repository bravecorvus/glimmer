# glimmer

A small Rust CLI for running Meta's **Muse Glimmer 1.5** (30B) locally on a Mac
through either of two backends, plus the OpenCode configuration that makes it the
default coding model, plus a benchmark that compares the backends on your machine.

| Backend | What it is | How glimmer drives it |
|---|---|---|
| `muse` | Meta's reference server, `muse-inference`, with its DFlash-2 draft and 4-bit KV cache | runs it as a child process: foreground, or detached with a PID file and log |
| `ollama` | the Ollama service you probably already run, using Ollama's own Glimmer build and draft | creates a `glimmer` model with the right context length, loads it, pins it, unloads it |

```
glimmer use ollama          # pick a backend; also points OpenCode's default model at it
glimmer serve               # muse: foreground. ollama: load + pin the model
glimmer serve -d            # muse: detached in the background
glimmer status              # both backends: running? loaded? reachable?
glimmer stop                # muse: stop the server. ollama: unload the model
glimmer logs -f             # follow the detached muse server's log
glimmer bench               # measure the current backend; --report compares saved runs
bench/run-all.sh            # measure every installed backend in turn and print the comparison
```

Once a backend is serving, run `opencode` in any project. It talks to Glimmer by default.

Coming from Claude Code? [OPENCODE.md](OPENCODE.md) maps the Claude Code
commands and shortcuts you already use to their OpenCode equivalents.
Measured numbers for the two backends are in [BENCHMARKS.md](BENCHMARKS.md).

---

## Prerequisites

| What | Why | Install |
|---|---|---|
| Apple Silicon Mac, 32 GB+ unified memory, macOS 26.2+ | Meta's hardware target for the 4-bit model | |
| OpenCode 2.x | the coding agent | `brew install anomalyco/tap/opencode-v2` |
| **ollama backend:** Ollama 0.40.25+ and the model (~19 GB) | | `brew install ollama && brew services start ollama`, then `ollama pull muse-glimmer-1.5` |
| **muse backend:** `uv`, `muse-inference`, and the model (~19 GB) in Meta's format | | see below |
| Rust toolchain | to build this tool | see [Rust setup](#rust-setup) |

You need only one backend. Ollama is the simpler install; muse-inference is
Meta's reference engine. Each has its own 19 GB copy of the weights, in different
formats, so having both costs 38 GB of disk.

**Which to pick:** for OpenCode, muse-inference. Generation speed is the same
on both, but muse-inference reuses the processed prompt between turns and, on
this model, Ollama does not. In an agent session that resends a growing context
every turn, that is the difference between a one-second and a one-minute wait
before each step. Numbers in [BENCHMARKS.md](BENCHMARKS.md). Ollama remains
fine for one-off questions and for running the other local models.

For the muse backend, install the server and pull the model:

```sh
brew install uv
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

### Choosing a backend: `glimmer use`

```sh
glimmer use ollama
glimmer use muse
```

This saves the default backend (in `~/Library/Application Support/glimmer/backend`)
and rewrites the `model` key in `~/.config/opencode/opencode.json` so OpenCode opens
on that backend's Glimmer. Pass `--no-opencode` to leave the OpenCode config alone.
`--backend` on any command, or `GLIMMER_BACKEND=ollama` in the environment,
overrides the saved choice for one invocation.

### `glimmer serve` (muse)

Starts `muse-inference serve` in the foreground, attached to your terminal.
Ctrl+C stops it. The default flags are:

| Flag | Default | Why |
|---|---|---|
| `--concurrency` | `1` | muse-inference prepares 4 sessions by default; each costs memory |
| `--kv-storage` | `q4_gs32_zpf16` | 4-bit KV cache; the default on Mac is unquantized and will not fit a long context in 32 GB |
| `--context` | `131072` | the model allows 1M; 128K fits in 32 GB with the 4-bit KV cache and keeps OpenCode from compacting mid-task. Ollama's derived model is capped at 64K |
| `--host` | `127.0.0.1` | |
| `--port` | `8344` | what the OpenCode config expects. Not 8000, so it never collides with a stray Python web server |

Any of these can be overridden, and anything after `--` is passed straight to
`muse-inference serve`:

```sh
glimmer serve --context 131072
glimmer serve -- --no-dflash          # disable speculative decoding
```

### `glimmer serve -d` (muse)

Same server, detached:

- the process is put in its own session (`setsid`), so closing the terminal does
  not kill it;
- stdout and stderr go to `~/Library/Application Support/glimmer/glimmer.log`;
- the PID is written to `~/Library/Application Support/glimmer/glimmer.pid`;
- `glimmer` waits (up to `--wait` seconds, default 300) until the server answers
  `/v1/models`, then prints the load time and returns. Pass `--wait 0` to return
  immediately.

`glimmer serve` refuses to start if a detached server is already running or if
something else is listening on the port. There is one PID file per user, so
`glimmer` manages one detached muse server at a time.

### `glimmer serve` (ollama)

Ollama itself is already a background service, so there is nothing to start.
Instead glimmer:

1. checks the service is answering on port 11434;
2. creates a model named `glimmer` from `muse-glimmer-1.5:30b` with
   `num_ctx` set to `--context` (64K), if it does not exist yet. Ollama's own
   default context is small and cannot be set through the OpenAI-compatible API
   OpenCode uses, so baking it into a derived model is the reliable way;
3. loads `glimmer` and pins it in memory (`keep_alive -1`) until `glimmer stop`.

`--from muse-glimmer-1.5:30b-nvfp4 --recreate` rebuilds the derived model on the
MLX build instead of the GGUF one. `-d` is accepted and ignored for this backend.

### `glimmer stop`

muse: stops the detached server. It signals the whole process group, so both the
Python server and the native worker that holds the model weights go away. It
escalates SIGINT (muse-inference's own clean shutdown, same as Ctrl+C), then
SIGTERM, then SIGKILL, waiting between each.

ollama: unloads every Glimmer model from Ollama, freeing the memory. The service
keeps running.

`glimmer stop --all` does both.

### `glimmer status`

Shows the default backend, the model OpenCode currently defaults to, and a
section per backend: muse (PID file, port, model list) and ollama (version,
whether the `glimmer` model exists, what is loaded and with which context).
It warns if Glimmer is loaded in both at once, which is about 34 GB.
Exit code is 0 when the default backend is ready.

#### Is it actually computing?

`glimmer status` prints a `gpu busy:` line read from IOKit. Above ~50 % while
OpenCode shows a spinner means a request is being processed; the servers only
log a request after it finishes, so this is the live signal. If OpenCode has
been "thinking" for minutes with the GPU idle, the client is stuck, not the
model. To watch it:

```sh
while true; glimmer status | grep gpu; sleep 2; end     # fish
```

Also check `glimmer logs -f`: one `POST /v1/chat/completions` line per
finished request. Many requests per minute with no file changes means the
agent is looping (usually reading files, compacting, and re-reading them; see
Troubleshooting).


### `glimmer logs [-f] [-n N]`

Prints the last N lines (default 50) of the detached muse server's log; `-f`
keeps following it. Ollama's logs are Ollama's own
(`~/.ollama/logs/server.log` or `brew services` output).

### `glimmer bench`

Measures one backend with a fixed workload and saves the result as JSON under
`~/Library/Application Support/glimmer/bench/`. `glimmer bench --report` prints
the latest result of each backend side by side. See [BENCHMARKS.md](BENCHMARKS.md)
for what is measured, how, and the numbers from this machine.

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
  // ollama/qwen3.8:27b. `glimmer use muse` sets it to the line below;
  // `glimmer use ollama` sets it to "ollama/glimmer". "#medium" picks the
  // starting reasoning effort (high spends a long thinking block on every
  // tool call; use Ctrl+T to raise it for a planning question).
  "model": "muse-inference/glimmer_1_5#medium",

  "providers": {
    // Glimmer, served by `glimmer serve` on port 8344.
    "muse-inference": {
      "name": "Muse Inference",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8344/v1", "apiKey": "muse-inference" },
      "models": {
        "glimmer_1_5": {
          "name": "Muse Glimmer 1.5 (local)",
          // context must match `glimmer serve --context`; OpenCode compacts at
          // context - output, so output stays small (8K is plenty for a reply).
          "limit": { "context": 131072, "output": 8192 },
          "capabilities": {
            "input": ["text"], "output": ["text"], "tools": true,
            "reasoning": { "supported": true, "effort": ["low", "medium", "high", "xhigh"] }
          },
          "compatibility": { "maxTokensField": "max_tokens", "supportsPromptCacheKey": false },
          "settings": { "reasoningEffort": "medium" }
        }
      }
    },
    // Ollama: Glimmer through the ollama backend, plus other local models,
    // all selectable with /models. `glimmer` is the derived model that
    // `glimmer serve --backend ollama` creates with a 64K context.
    "ollama": {
      "name": "Ollama",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://localhost:11434/v1" },
      "models": {
        "glimmer": {
          "name": "Muse Glimmer 1.5 (Ollama)",
          "limit": { "context": 65536, "output": 8192 },
          "capabilities": { "input": ["text"], "output": ["text"], "tools": true }
        },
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

- **`model`** is the default. `glimmer use <backend>` rewrites it. Edit it by
  hand to open on something else, such as `ollama/qwen3.8:27b`, or switch per
  session with `/models` inside OpenCode.
- **`providers.muse-inference`** describes Glimmer to OpenCode: an
  OpenAI-compatible endpoint on port 8344, 128K context, tool calling on, four
  reasoning-effort variants. `glimmer use muse --context N` keeps
  `limit.context` in step with the `--context` you serve with.
- **`#medium`** on the model name sets the starting reasoning effort. Inside
  OpenCode, `Ctrl+T` cycles low, medium, high, xhigh. Lower effort means fewer
  thinking tokens and faster turns; medium is the right default for editing,
  high for the planning question at the start of a task. Meta's published
  benchmarks use xhigh.
- **`plugins`** points at the plugin inside the muse-inference install. The path
  changes if you reinstall muse-inference with a different Python version; update
  it then.
- This is the OpenCode **2** schema (`providers`, `package`, `settings`). The
  OpenCode 1 schema used `provider`, `npm`, `options`. The previous v1 file is
  kept as `~/.config/opencode/opencode.json.bak-v1`.

### Day-to-day workflow

```sh
glimmer use ollama       # once; or `glimmer use muse`
glimmer serve            # loads the model (~20-40 s); add -d for muse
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

**OpenCode loops: reads files, compacts, re-reads them, never writes.** The
session is near the context limit. OpenCode compacts when the context reaches
`limit.context - limit.output` (128K - 8K = ~120K tokens with the defaults
here; it was 48K with the original 64K/16K settings), the
summary drops the file contents, and the model re-reads them to "confirm",
which fills the context again. Signs: `gpu busy` stays near 100 %, request
lines keep appearing in `glimmer logs -f`, no files change for 10+ minutes.
Fixes, in order of effect: narrow the task (one file per prompt, tell it to
write before reading more); put an `AGENTS.md` in the project with the layout,
test commands and conventions so the model reads one file instead of fifty;
and make sure you are on the 128K defaults (`glimmer use muse` rewrites the
OpenCode limits; `glimmer serve -d` serves 128K). Already on: the prefix cache
(8 entries, a checkpoint every turn) and DFlash2 speculative decoding, both
muse-inference defaults, visible in `glimmer logs`.

- **`opencode` says it cannot connect**: nothing is serving the backend OpenCode
  points at. `glimmer status` shows which backend OpenCode expects and what is up;
  then `glimmer serve` (or `glimmer use <backend>` if they disagree).
- **Ollama answers but replies are truncated or forget the start of the file**:
  OpenCode is using a raw `muse-glimmer-1.5` tag with Ollama's small default
  context. Use the derived `ollama/glimmer` model (`glimmer use ollama` sets it).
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
src/main.rs             CLI, backend selection
src/muse.rs             muse-inference backend (child process, PID file, log)
src/ollama.rs           Ollama backend (derived model, load, unload)
src/opencode.rs         rewrites OpenCode's default model on `glimmer use`
src/bench.rs            the benchmark
src/paths.rs            state directory
opencode/opencode.json  the OpenCode config described above
README.md               this file
OPENCODE.md             Claude Code to OpenCode command cheat sheet
BENCHMARKS.md           methodology and measured results
bench/run-all.sh        runs the benchmark on every installed backend, one at a time
```

## License

MIT
