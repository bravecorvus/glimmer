#!/usr/bin/env bash
# Benchmark every way of running Muse Glimmer 1.5 on this Mac, one after another,
# then print the comparison. Safe on 32 GB: only one copy of the model is loaded
# at a time. Takes 10 to 20 minutes.
#
#   bench/run-all.sh                 # muse + ollama GGUF + ollama MLX (whatever is installed)
#   bench/run-all.sh --effort high   # any extra flags go to every `glimmer bench`
#
# Needs: glimmer on PATH (cargo install --path .), and for each backend you want
# measured, its model pulled (see README). Backends whose model is missing are skipped.
set -euo pipefail

# Tools installed by `uv tool install` and `cargo install` live here; make the
# script independent of whether the calling shell has them on PATH.
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

label="$(sysctl -n machdep.cpu.brand_string | tr -d ' ' | tr 'A-Z' 'a-z')-$(( $(sysctl -n hw.memsize) / 1073741824 ))gb"
extra=("$@")

# Detect what is installed. Ollama stores `ollama pull muse-glimmer-1.5` as the
# :latest tag and `ollama pull muse-glimmer-1.5:30b` as :30b; both are the same
# GGUF build, so accept either.
ollama_tags="$(ollama list 2>/dev/null | awk 'NR>1 {print $1}')"
have_tag() { printf '%s\n' "$ollama_tags" | grep -qx "$1"; }

muse_reason=""; have_muse=0
if ! command -v muse-inference >/dev/null 2>&1; then muse_reason="muse-inference not on PATH"
elif ! muse-inference pull --list 2>/dev/null | grep -E '^Artifact:' | grep -vq none; then muse_reason="no model pulled (muse-inference pull glimmer_1_5)"
else have_muse=1; fi

gguf_tag=""
for t in muse-glimmer-1.5:30b muse-glimmer-1.5:latest; do have_tag "$t" && { gguf_tag="$t"; break; }; done
nvfp4_tag=""
have_tag muse-glimmer-1.5:30b-nvfp4 && nvfp4_tag="muse-glimmer-1.5:30b-nvfp4"
command -v ollama >/dev/null 2>&1 || ollama_reason="ollama not on PATH"

echo "machine: $label"
echo "muse-inference: $([ "$have_muse" = 1 ] && echo yes || echo "skipped: $muse_reason")"
echo "ollama GGUF:    ${gguf_tag:-skipped: no muse-glimmer-1.5 tag in \`ollama list\`${ollama_reason:+ ($ollama_reason)}}"
echo "ollama MLX:     ${nvfp4_tag:-skipped: muse-glimmer-1.5:30b-nvfp4 not pulled}"
echo
if [ "$have_muse" = 0 ] && [ -z "$gguf_tag" ] && [ -z "$nvfp4_tag" ]; then
  echo "nothing to benchmark; install at least one backend (see README)." >&2
  exit 1
fi

# Start from nothing loaded.
glimmer stop --all >/dev/null 2>&1 || true

if [ "$have_muse" = 1 ]; then
  echo "=== muse-inference"
  glimmer serve -d --backend muse
  glimmer bench --backend muse --label "$label" "${extra[@]}"
  glimmer stop --backend muse
  echo
fi

if [ -n "$gguf_tag" ]; then
  echo "=== ollama, GGUF build with bundled draft ($gguf_tag)"
  glimmer serve --backend ollama --from "$gguf_tag" --recreate
  glimmer bench --backend ollama --ollama-model glimmer --label "$label gguf" "${extra[@]}"
  echo
fi

if [ -n "$nvfp4_tag" ]; then
  echo "=== ollama, MLX NVFP4 build ($nvfp4_tag)"
  glimmer bench --backend ollama --ollama-model "$nvfp4_tag" --label "$label mlx" "${extra[@]}"
  echo
fi

echo "=== comparison"
glimmer bench --report
