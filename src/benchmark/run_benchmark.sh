#!/usr/bin/env bash
# Run the inference benchmark on this machine with consistent settings.
#
# Usage:  src/benchmark/run_benchmark.sh [device-label] [extra benchmark args]
# Example: src/benchmark/run_benchmark.sh jetson-nano --checkpoint-dir src/training/results/scenario1/seed42
#
# Environment overrides: PYTHON (default python3), OUTPUT_DIR (default
# <repo>/benchmark_results).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/benchmark_results}"
LABEL="${1:-}"
if [[ $# -gt 0 ]]; then
    shift
fi
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

label_args() {
    if [[ -n "$LABEL" ]]; then
        echo "--label $LABEL-$1"
    fi
}

if [[ -f /etc/nv_tegra_release ]]; then
    echo "Jetson detected. For stable numbers run first:"
    echo "  sudo nvpmodel -m 0 && sudo jetson_clocks"
    echo "Power mode: $(nvpmodel -q 2>/dev/null | head -n 1 || echo unknown)"
fi

echo "== CPU (fp32) =="
# shellcheck disable=SC2046
"$PYTHON" -m benchmark --device cpu --torchscript \
    --output-dir "$OUTPUT_DIR" $(label_args cpu) "$@"

if "$PYTHON" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "== CUDA (fp32) =="
    # shellcheck disable=SC2046
    "$PYTHON" -m benchmark --device cuda --torchscript \
        --output-dir "$OUTPUT_DIR" $(label_args cuda-fp32) "$@"
    echo "== CUDA (fp16) =="
    # shellcheck disable=SC2046
    "$PYTHON" -m benchmark --device cuda --precision fp16 --torchscript \
        --no-preprocessing --output-dir "$OUTPUT_DIR" $(label_args cuda-fp16) "$@"
else
    echo "CUDA not available; skipped GPU runs."
fi

echo
echo "Copy $OUTPUT_DIR/*.json from every device into one folder, then run:"
echo "  PYTHONPATH=src $PYTHON -m benchmark.compare <folder> --output-dir <folder>/comparison"
