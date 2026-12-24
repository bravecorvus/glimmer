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

label="$(sysctl -n machdep.cpu.brand_string | tr -d ' ' | tr 'A-Z' 'a-z')-$(( $(sysctl -n hw.memsize) / 1073741824 ))gb"
extra=("$@")

have_muse=0;   command -v muse-inference >/dev/null 2>&1 && muse-inference pull --list 2>/dev/null | grep -q 'Artifact: model' && have_muse=1
have_gguf=0;   ollama list 2>/dev/null | grep -q '^muse-glimmer-1.5:30b ' && have_gguf=1
have_nvfp4=0;  ollama list 2>/dev/null | grep -q '^muse-glimmer-1.5:30b-nvfp4' && have_nvfp4=1

echo "machine: $label"
echo "backends: muse=$have_muse ollama-gguf=$have_gguf ollama-mlx=$have_nvfp4"
echo

# Start from nothing loaded.
glimmer stop --all >/dev/null 2>&1 || true

if [ "$have_muse" = 1 ]; then
  echo "=== muse-inference"
  glimmer serve -d --backend muse
  glimmer bench --backend muse --label "$label" "${extra[@]}"
  glimmer stop --backend muse
  echo
fi

if [ "$have_gguf" = 1 ]; then
  echo "=== ollama, GGUF build with bundled draft (muse-glimmer-1.5:30b)"
  glimmer serve --backend ollama --from muse-glimmer-1.5:30b --recreate
  glimmer bench --backend ollama --ollama-model glimmer --label "$label gguf" "${extra[@]}"
  echo
fi

if [ "$have_nvfp4" = 1 ]; then
  echo "=== ollama, MLX NVFP4 build (muse-glimmer-1.5:30b-nvfp4)"
  glimmer bench --backend ollama --ollama-model muse-glimmer-1.5:30b-nvfp4 --label "$label mlx" "${extra[@]}"
  echo
fi

echo "=== comparison"
glimmer bench --report
