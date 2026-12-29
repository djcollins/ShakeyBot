#!/usr/bin/env bash
# Run against the shared checkout. Keep Linux builds and test data in Ubuntu.
set -euo pipefail
cd "$(dirname "$0")/.."
source "${SHAKEYBOT_VENV:-$HOME/.venvs/shakeybot}/bin/activate"
export SHAKEYBOT_WORK="${SHAKEYBOT_WORK:-$HOME/shakeybot-work}"
mkdir -p "$SHAKEYBOT_WORK/scratch"
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cuda,cpu
build="$SHAKEYBOT_WORK/build"

check() {
    local step log
    for step in engine data gpu; do
        log="$SHAKEYBOT_WORK/check-$step.log"
        echo "Checking $step..."
        if ! bash training/wsl.sh "$step" >"$log" 2>&1; then
            tail -n 40 "$log" >&2
            echo "Full output: $log" >&2
            return 1
        fi
        grep -E '^(SKIP neural|PASS all|Ran [0-9]+ tests|dataset correctness suite:|JAX |GPU training and export:)' "$log" || true
    done
    echo "Checks complete. Full logs in $SHAKEYBOT_WORK/check-*.log"
}

engine() {
    make -j6 MODE=release BUILD_DIR="$build/engine"
    local model=models/halfkp_wp_h512_e6_13b_clip30_quant.txt
    local args=()
    if [[ ! -f "$model" ]]; then
        echo "SKIP neural accumulator smoke test. Install the release model at $model to enable it."
        args+=(--skip-neural)
    fi
    python docs/uci_smoke_test.py --engine "$build/engine/bin/ShakeyBot" "${args[@]}"
}

data() {
    make -C training/tools/halfkp_preprocess_cpp MODE=release BUILD_DIR="$build/halfkp"
    # The suite skips parity if the binary is missing. Require it here.
    test -x "$build/halfkp/bin/halfkp_preprocess"
    python training/run_dataset_correctness_tests.py --cpp-binary "$build/halfkp/bin/halfkp_preprocess"
}

gpu() {
    python - <<'PY'
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import jax
import jax.numpy as jnp
import optax

result = jax.jit(lambda x: x @ x)(jnp.eye(8)).block_until_ready()
print(f"JAX {jax.__version__}, Optax {optax.__version__}, {result.device.device_kind}", flush=True)
if result.device.platform != "gpu" or float(result.trace()) != 8:
    raise RuntimeError("JAX GPU computation failed")

with tempfile.TemporaryDirectory(dir=Path(os.environ["SHAKEYBOT_WORK"]) / "scratch",
                                 prefix="golden-") as work:
    subprocess.run([
        sys.executable, "training/run_dataset_pilot.py",
        "--input", "training/tests/golden_valid.csv",
        "--provenance", "training/tests/golden_provenance.json",
        "--work-dir", work, "--workers", "2", "--validation-permille", "300",
        "--batch-size", "8", "--hidden-size", "16", "--max-train-batches", "1",
    ], check=True)
    model = Path(work) / "model"
    metrics = json.loads((model / "training_log.jsonl").read_text())
    if (metrics["train_rows"] != 8 or metrics["global_step"] != 1
            or not math.isfinite(metrics["train_loss"])
            or not math.isfinite(metrics["val_mae_cp"])):
        raise RuntimeError("Unexpected GPU training results")
    subprocess.run([sys.executable, "training/halfkp_train.py", "check-export",
                    "--model", str(model / "halfkp_model.txt")], check=True)
print("GPU training and export: PASS (synthetic fixtures only)")
PY
}

stream_train() {
    local src=training/tools/halfkp_preprocess_cpp data="${SHAKEYBOT_DATA:-$HOME/ShakeyBotData}" lib="$build/halfkp/stream.so"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    if [[ "${1:-status}" != status && "${1:-status}" != stop ]]; then
        mkdir -p "$build/halfkp"
        # Only archives predating occurrence masks need the optional scanner.
        if [[ -f "$data/cpp/conflict_scan.cpp" &&
              ( ! -x "$build/halfkp/scan" || "$data/cpp/conflict_scan.cpp" -nt "$build/halfkp/scan" ) ]]; then
            g++ -std=c++20 -O3 -DNDEBUG "$data/cpp/conflict_scan.cpp" -o "$build/halfkp/scan.tmp.$$"
            mv "$build/halfkp/scan.tmp.$$" "$build/halfkp/scan"
        fi
        if [[ ! -f "$lib" || "$src/main.cpp" -nt "$lib" || "$src/stream.inc" -nt "$lib" ||
              external/chess.hpp -nt "$lib" || training/wsl.sh -nt "$lib" ]]; then
            g++ -std=c++20 -O3 -DNDEBUG -march=native -pthread -shared -fPIC -DSHAKEYBOT_STREAM \
                -Iexternal "$src/main.cpp" -o "$lib.tmp.$$"
            mv "$lib.tmp.$$" "$lib"
        fi
    fi
    if [[ "${1:-status}" == test ]]; then
        python -m unittest training.streaming.tests -v
    elif [[ "${1:-status}" == verify ]]; then
        shift
        g++ -O2 -std=c++20 -Iexternal -Iinclude training/streaming/check_engine.cpp \
            src/evaluation.cpp src/config.cpp src/path_utils.cpp -pthread -o "$build/halfkp/check_engine.tmp.$$"
        mv "$build/halfkp/check_engine.tmp.$$" "$build/halfkp/check_engine"
        python -m training.streaming.verify "$@"
    else
        python -u -m training.streaming "$@"
    fi
}

case "${1:-check}" in
    check) check ;;
    engine) engine ;;
    data) data ;;
    labels|lichess)
        if [[ ! -f training/local/data.sh ]]; then
            echo "This command requires the separate local data preparation tools." >&2
            exit 2
        fi
        source training/local/data.sh
        action=$1
        shift
        "$action" "$@" ;;
    train) shift; stream_train "$@" ;;
    gpu) gpu ;;
    shell) exec bash -i ;;
    *) echo "Usage: training/wsl.sh [check|engine|data|train|gpu|shell]" >&2; exit 2 ;;
esac
