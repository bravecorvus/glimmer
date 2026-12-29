# Benchmarks: muse-inference vs Ollama for Muse Glimmer 1.5

`glimmer bench` sends the same workload to one backend and records client-side
timings plus the server's own token counts. Run it once per backend, then
`glimmer bench --report` prints the latest result of each side by side. Results
are saved as JSON under `~/Library/Application Support/glimmer/bench/`, so you
can keep runs from different machines and compare them later.

## Quick start

On any Mac with the repo built and at least one backend installed:

```sh
bench/run-all.sh
```

That stops anything loaded, then for each backend whose model is present:
starts it, runs the suite, stops it. One model copy in memory at a time, so it
is safe on 32 GB. It ends with the comparison table. Budget 10 to 20 minutes.

To measure one backend by hand:

```sh
glimmer serve -d --backend muse      # or: glimmer serve --backend ollama
glimmer bench --backend muse         # or: --backend ollama
glimmer bench --report
```

Useful flags on `glimmer bench`:

| Flag | Default | Meaning |
|---|---|---|
| `--effort` | `low` | reasoning effort sent with every request (low, medium, high, xhigh) |
| `--runs` | `3` | repetitions of the short test; the median is reported |
| `--max-tokens` | `256` | length of the short generation |
| `--long-tokens` | `6000` | size of the long prompt |
| `--ollama-model` | `glimmer` | any local Ollama tag, e.g. `muse-glimmer-1.5:30b-nvfp4` |
| `--context` | `65536` | `num_ctx` sent per Ollama call; match what you serve with |
| `--label` | | free text stored with the result, shown in the report header |
| `--keep-loaded` | off | leave the Ollama model loaded afterwards |
| `--skip-long`, `--skip-tools` | | drop a section |

## What is measured

All requests use `temperature 0` and the same system prompt. Each test reports:

- **ttft**: client-measured time from sending the request to the first streamed
  token (content, reasoning or tool call). This is what you wait for after
  pressing Enter.
- **decode tok/s**: `completion_tokens / (total - ttft)`. Generation speed once
  the model is producing. Includes reasoning tokens.
- **prefill tok/s**: `prompt_tokens / ttft`. How fast the model reads the prompt.
  For Ollama the server's own `prompt_eval_duration` is also recorded; it should
  be slightly higher than the client-side figure because it excludes HTTP overhead.
- **tokens**: prompt, completion and (where the server reports them) reasoning
  and cached counts. muse-inference reports all four; Ollama reports prompt and
  completion.

Token counts come from the server, not from a client-side estimate, so the two
backends are counted the same way. Timing is client-side for both.

### The tests

1. **warm-up**: one 8-token request so the first measured run does not pay for
   anything lazy in the server. Not scored.
2. **short**: a ~230-token coding prompt ("write `parse_duration` with three
   tests"), 256 output tokens, repeated `--runs` times. Each repetition carries a
   unique ticket number so every run is a cold prefill, like a fresh user turn.
   This is the headline decode number.
3. **long cold**: a synthetic ~6K-token source listing (numbered route handlers)
   followed by a question that requires reading it. 64 output tokens. Measures
   prefill speed, which dominates the first turn of a real agent session, and
   checks that the answer names the right handler.
4. **long cached**: the identical prompt again. Measures the prefix cache. A
   good cache makes ttft drop from tens of seconds to well under one.
5. **tools**: a prompt with three tool definitions (`list_directory`,
   `read_file`, `run_command`) that asks the model to inspect a project. Passes
   if the model emits at least one tool call whose name is one of the three and
   whose arguments are valid JSON. This is the smoke test for agent use.

Memory is snapshotted before and after: free percentage, swap in use, and the
resident size of the model process (muse worker or Ollama runner).

### What is not measured

- Output quality beyond the two correctness checks. Both backends run the same
  4-bit weights, so quality differences would come from sampling, templates and
  tool-call parsing, which a speed benchmark does not capture. The tools test
  catches gross template problems only.
- Multi-turn agent loops. For that, run the same OpenCode task on each backend
  and compare wall-clock and turn count by hand.
- muse-inference load time when the server was already running. `glimmer serve
  -d` prints it.

## Fairness notes

- Run one backend at a time. Two copies of the model are about 34 GB; on a 32 GB
  Mac the second one swaps and both numbers are garbage. `run-all.sh` handles this.
- Close browsers and other heavy apps. The suite records swap use so you can see
  if the machine was under pressure.
- Keep `--effort` the same across runs. Higher effort changes the reasoning
  token count, which changes every timing.
- The Ollama `glimmer` model is created with `num_ctx` 65536 and muse-inference
  is served with `--context 65536`. Pass the same value with `--context` if you
  change one.
- On a Mac with much more memory (64 GB+), also try muse-inference without the
  4-bit KV cache (`glimmer serve -d -- --kv-storage fp32`) and a larger context.
  Neither is expected to change decode speed; both may change ttft on long prompts.

## Results

### MacBook Pro, Apple M2 Max (38-core GPU), 32 GB, macOS 27.3.1

Effort low, 3 runs, 256 tokens, 64K context. muse-inference 0.1.0rc7; Ollama
0.40.25. Each backend measured alone, the other unloaded. Run 2026-12-24.

| | muse-inference | Ollama, GGUF + bundled draft | Ollama, MLX NVFP4 |
|---|---|---|---|
| short: decode tok/s (median) | 42.1 | 44.5 | 44.8 |
| short: ttft s (median, cold) | 0.70 | 0.79 | 0.78 |
| short: reasoning tokens | 112 | not reported | not reported |
| long: prompt tokens | 6010 | 6010 | 6010 |
| long: prefill tok/s (cold) | 168 | 192 | 191 |
| long: ttft s (cold) | 35.8 | 31.3 | 31.5 |
| long: answer correct | yes | yes | yes |
| **long: ttft s (cached, identical prompt)** | **0.20** | **32.0** | **32.2** |
| tools: valid call | yes, 4.8 s | yes, 5.8 s | yes, 5.8 s |
| load time s | 3.6 to 8.9 (warm disk cache) | 10.1 | 9.3 |

What this says:

- **Generation speed is a wash.** All three decode at 42 to 45 tokens/s; the
  spread is within run-to-run noise. Both Ollama builds use their bundled draft
  model, muse-inference uses DFlash-2, and they land in the same place. The
  "20 to 30 tokens/s on an M2 Max" figure quoted around the web is what you get
  without a draft model.
- **Prompt processing is a wash too.** Ollama reads a 6K-token prompt about 14%
  faster (192 vs 168 tokens/s). Either way a fresh 6K context costs over 30
  seconds on this GPU, which is the dominant wait in a real agent session.
- **The prefix cache is the real difference.** Sent the identical 6K prompt a
  second time, muse-inference answered in 0.2 s, reporting 6009 of 6010 tokens
  served from cache. Both Ollama builds took the full 32 s again, as if cold.
  In an OpenCode session every turn resends the whole conversation, so this gap
  is paid on every tool call after the first. _See the verification note below._
- **Tool calling works on both.** Same tool, same arguments, similar time.
- The GGUF and MLX NVFP4 builds in Ollama are indistinguishable on this chip.

#### Verification of the cache result

To rule out the harness, the same 6K prompt was sent three times through
Ollama's native `/api/chat`, reading Ollama's own `prompt_eval_count`:

| request | prompt tokens Ollama evaluated | prompt eval time |
|---|---|---|
| derived `glimmer` model, 1st | 5990 | 32.3 s |
| same, 2nd (identical) | 5990 | 32.3 s |
| same, 3rd (identical) | 5990 | 31.7 s |
| raw `muse-glimmer-1.5:30b` tag, 2nd (identical) | 5990 | 31.7 s |
| derived, `think: false`, 2nd (identical) | 5990 | 31.7 s |

Ollama re-evaluates the full prompt every time for this model. muse-inference
reported 6009 of 6010 tokens as cached on the repeat.

**Why.** Glimmer 1.5 is a hybrid-attention model: only some layers keep a
normal KV cache, the rest use sliding-window or recurrent state. A prefix
cache can only resume from a point where that state was saved. Meta's server
does this explicitly (`--prefix-checkpoint-prompt-end every`, on by default:
it checkpoints at the end of each prompt). llama.cpp-based runners, which is
what Ollama uses for this model, are reported to force full reprocessing for
models with sliding-window or hybrid memory, and Apple's engine reports the
same limitation. The Ollama service on this machine also runs with
`OLLAMA_KV_CACHE_TYPE=q8_0` and flash attention on, set in its launchd plist;
that was not varied and may or may not matter.

**Also note, for both backends:** Glimmer's chat template writes today's date
near the top of every prompt, so at midnight every cached prefix becomes
invalid and the next turn pays a full read. Expect one slow turn after the
date changes in a long-running session.

**Consequence.** For a single question the backends are equivalent. For
OpenCode, which resends the whole growing conversation on every tool call,
muse-inference is the one to use on this hardware. On a faster chip the gap
shrinks in seconds but not in ratio: prompt reading scales with the same GPU
that makes generation faster.

Sources on the cache behaviour:
[Ollama issue: prompt cache only reused on exact match](https://github.com/ollama/ollama/issues/19774),
[Apple coreai-models issue: Glimmer re-reads the whole prompt on most agent turns](https://github.com/apple/coreai-models/issues/664),
[Glimmer 1.5's chat template invalidates your prompt cache at midnight](https://doug.sh/posts/glimmer-prompt-cache-midnight/).

### MacBook Pro, Apple M4 Max, 128 GB

Effort low, 3 runs, 256 tokens, 64K context. muse-inference 0.1.0rc7; Ollama
0.40.25 (GGUF build; the MLX NVFP4 build was not pulled). No swap at any point.
Run 2026-12-24 with `bench/run-all.sh`.

| | muse-inference | Ollama, GGUF + bundled draft |
|---|---|---|
| short: decode tok/s (median) | 73.0 | 88.8 |
| short: ttft s (median, cold) | 0.48 | 0.52 |
| long: prompt tokens | 6010 | 6010 |
| long: prefill tok/s (cold) | 191 | 258 |
| long: ttft s (cold) | 31.6 | 23.3 |
| long: answer correct | yes | yes |
| **long: ttft s (cached, identical prompt)** | **1.17** | **22.6** |
| tools: valid call | yes, 4.8 s | yes, 3.6 s |

#### M4 Max 128 GB vs M2 Max 32 GB

| | M2 Max | M4 Max | ratio |
|---|---|---|---|
| muse decode tok/s | 42.1 | 73.0 | 1.7x |
| Ollama decode tok/s | 44.5 | 88.8 | 2.0x |
| muse prefill tok/s | 168 | 191 | 1.1x |
| Ollama prefill tok/s | 192 | 258 | 1.3x |
| muse cached ttft | 0.20 s | 1.17 s | |
| Ollama cached ttft | 32.0 s | 22.6 s | |

What changed and what did not:

- **Generation scaled well**: 1.7x to 2x, more than the memory-bandwidth
  ratio of the two chips (546 vs 400 GB/s), because the draft model's
  acceptance rate benefits from the extra compute too.
- **Prompt processing barely moved**: 1.1x to 1.3x. Prefill is compute-bound
  and the M4 Max GPU is only modestly faster than the M2 Max's at matrix math.
  A 6K-token first turn still costs 23 to 32 seconds. The large prefill gains
  arrive with the M5 generation's GPU neural accelerators, not with M4.
- **On M4, Ollama is the faster raw engine**: 22% on decode, 35% on prefill.
  On M2 the two were even. muse-inference's Metal kernels do not seem to take
  advantage of the newer GPU as well as llama.cpp's do.
- **The cache result holds exactly**: Ollama re-reads the full prompt on the
  repeat (22.6 s vs 23.3 s cold) on this machine too. muse-inference serves it
  from cache in about a second. For OpenCode, that still makes muse-inference
  the faster backend per session despite Ollama's better per-token numbers:
  after the first turn, Ollama pays 20+ seconds of prompt reading on every
  tool call, muse-inference about one.
- 128 GB of memory changed nothing in these numbers. It removed swap, which
  the 32 GB machine was using, and would allow a bigger context or the
  unquantized KV cache (not measured here).

### Add your machine

Run `bench/run-all.sh`, paste the table `glimmer bench --report` prints into a
new subsection here with the chip, memory and OS version, and commit it.
