# OpenCode for Claude Code users

A translation table from the Claude Code habits to their OpenCode equivalents.
Everything here was checked against OpenCode 2.6 and its docs.

OpenCode's "leader" key is **Ctrl+X**. "Ctrl+X, L" below means press Ctrl+X,
release, then press L. **Ctrl+P** opens a command palette listing every action,
which is the fastest way to find anything not listed here.

## Starting and resuming

| Claude Code | OpenCode | Notes |
|---|---|---|
| `claude` | `opencode` | run from the project directory; that is where it reads files and runs commands |
| `claude --continue` | `opencode -c` | continue the most recent session **in the current directory** |
| `claude --resume` (picker) | `opencode`, then **Ctrl+X, L** or `/sessions` | in the picker, **Ctrl+A** toggles between this directory and all projects. **Ctrl+O** shows recent sessions and projects together |
| `claude --resume <id>` | `opencode -s <id>` | `opencode session list` prints ids |
| fork a session | `opencode -c --fork` or `opencode -s <id> --fork` | branch off without touching the original |
| `claude -p "prompt"` (non-interactive) | `opencode run "prompt"` | add `-c` to run it against the last session |
| `claude --model ...` | `opencode -m muse-inference/glimmer_1_5` | provider/model form; `#medium` suffix picks a reasoning variant |
| | `opencode mini` | a minimal single-pane interface instead of the full TUI |

## Naming and organizing sessions

| Claude Code | OpenCode | Notes |
|---|---|---|
| `/rename` | **Ctrl+R** | rename the current session so it is easy to find in the picker later |
| `/clear` (fresh conversation) | `/new` or **Ctrl+X, N** | the old session stays in the list |
| `/compact` | `/compact` or **Ctrl+X, C** | summarize the conversation to free context |
| | **Ctrl+X, G** | session timeline: jump to or fork from an earlier message |
| | **Ctrl+D** in the session list | delete a session |

## Inside a session

| Claude Code | OpenCode | Notes |
|---|---|---|
| Esc (interrupt) | **Esc** | stop the current generation |
| `/undo` | `/undo` or **Ctrl+X, U** | reverts the last prompt and the file changes it made; the prompt returns to the composer |
| `/redo` | `/redo` | restore reverted work |
| `@file` mention | `@` then type to search | attaches the file to the prompt |
| `!command` | `!` at the start of an empty prompt | enters shell mode; output stays in the session. Esc leaves shell mode |
| Shift+Tab (plan mode) | **Shift+Tab** | cycles agents, **Build** (edits files) and **Plan** (read-only). **Ctrl+X, A** or `/agents` lists them |
| `/model` | `/models` or **Ctrl+X, M** | **F2** cycles recently used models |
| thinking / effort | **Ctrl+T** | cycles Glimmer's low, medium, high, xhigh variants |
| open prompt in `$EDITOR` | `/editor` or **Ctrl+X, E** | save and quit to return the text |
| copy last response | **Ctrl+X, Y** | |
| `/export` | **Ctrl+X, X** | opens the session in your editor. `opencode export <id>` dumps JSON |
| `/cost` | `opencode stats` | token usage and cost, from the shell |
| `/help` | **Ctrl+P** | command palette with every action |
| exit | **Ctrl+C**, **Ctrl+D** or **Ctrl+X, Q** | |

## Project instructions

| Claude Code | OpenCode | Notes |
|---|---|---|
| `CLAUDE.md` | `AGENTS.md` | OpenCode loads `AGENTS.md` from the workspace up to home, plus a global one. **It falls back to `CLAUDE.md` in any directory without an `AGENTS.md`**, so existing Claude projects work unchanged |
| `/init` | `/init` | generates an `AGENTS.md` for the project |
| `~/.claude/CLAUDE.md` | `~/.config/opencode/AGENTS.md` | global instructions |
| `~/.claude/settings.json` | `~/.config/opencode/opencode.json` | providers, default model, permissions. See the main README for the Glimmer config |
| `.claude/commands/*.md` | `.opencode/commands/*.md` | custom slash commands |

## Glimmer-specific

| Task | Command |
|---|---|
| pick a backend (once) | `glimmer use ollama` or `glimmer use muse` |
| start the model server | `glimmer serve` (add `-d` for muse to detach) |
| is it up? | `glimmer status` |
| stop it | `glimmer stop` |
| switch to a Qwen model for a second opinion | `/models`, pick an Ollama entry. Ollama starts on demand |
| reasoning effort for this session | **Ctrl+T** until the status line shows what you want |

A typical day:

```sh
glimmer serve
cd ~/Projects/something
opencode -c            # pick up where you left off
# ... work ...
# Ctrl+R to name the session before you quit if you'll want it again
```
