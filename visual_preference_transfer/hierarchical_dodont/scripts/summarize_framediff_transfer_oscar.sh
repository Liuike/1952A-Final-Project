#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/oscar/scratch/ezhan153/metra-quadruped-1952a}"
METRA_DIR="${METRA_DIR:-${PROJECT_ROOT}/METRA}"
PKG_DIR="${PKG_DIR:-${PROJECT_ROOT}/hierarchical_dodont}"
VENV_PYTHON="${VENV_PYTHON:-${PROJECT_ROOT}/.venv/bin/python}"
LOG_GROUP="${LOG_GROUP:-FrameDiffTransfer-1M}"
BASELINE_LOG_GROUP="${BASELINE_LOG_GROUP:-BehaviorTransfer-1M}"
EXP_DIR="${EXP_DIR:-${PKG_DIR}/exp/${LOG_GROUP}}"
BASELINE_EXP_DIR="${BASELINE_EXP_DIR:-${PKG_DIR}/exp/${BASELINE_LOG_GROUP}}"
READY_BUNDLE="${READY_BUNDLE:-}"
EXPECTED_FRAMEDIFF_SHA256="${EXPECTED_FRAMEDIFF_SHA256:-}"
EXPECTED_BEHAVIOR_LAMBDA="${EXPECTED_BEHAVIOR_LAMBDA:-}"
EXPECTED_TRANSITIONS="${EXPECTED_TRANSITIONS:-1000000}"

if [[ -n "$READY_BUNDLE" ]]; then
    if [[ ! -f "$READY_BUNDLE" ]]; then
        echo "READY_BUNDLE does not exist: ${READY_BUNDLE}" >&2
        exit 1
    fi
    BUNDLE_PARSED="$(PYTHONPATH="${PROJECT_ROOT}:${METRA_DIR}:${METRA_DIR}/garaged/src" "$VENV_PYTHON" -B - "$READY_BUNDLE" "$EXPECTED_FRAMEDIFF_SHA256" "$EXPECTED_BEHAVIOR_LAMBDA" <<'PY'
import math, sys
from pathlib import Path
from hierarchical_dodont.framediff_scorer import validate_ready_bundle_descriptor

d = validate_ready_bundle_descriptor(Path(sys.argv[1]))
b_sha = str(d["checkpoint_sha256"]).strip().lower()
b_lam = float(d["behavior_lambda"])
ov_sha = sys.argv[2].strip().lower()
ov_lam = sys.argv[3].strip()
if ov_sha and ov_sha != b_sha:
    raise SystemExit(f"Conflicting EXPECTED_FRAMEDIFF_SHA256 ({ov_sha}) != READY_BUNDLE ({b_sha})")
if ov_lam:
    if not math.isclose(float(ov_lam), b_lam, rel_tol=1e-6, abs_tol=1e-12):
        raise SystemExit(f"Conflicting EXPECTED_BEHAVIOR_LAMBDA ({ov_lam}) != READY_BUNDLE ({b_lam})")
print(b_sha)
print(f"{b_lam:.8f}")
PY
    )"
    mapfile -t BUNDLE_LINES <<< "$BUNDLE_PARSED"
    if (( ${#BUNDLE_LINES[@]} != 2 )); then
        echo "Failed to parse READY_BUNDLE fields from ${READY_BUNDLE}" >&2
        exit 1
    fi
    EXPECTED_FRAMEDIFF_SHA256="${BUNDLE_LINES[0]}"
    EXPECTED_BEHAVIOR_LAMBDA="${BUNDLE_LINES[1]}"
fi

if [[ -z "$EXPECTED_FRAMEDIFF_SHA256" || -z "$EXPECTED_BEHAVIOR_LAMBDA" ]]; then
    echo "Pass READY_BUNDLE=/path/to/bundle_<sha12>/ready_bundle_<id>.json (or both EXPECTED_FRAMEDIFF_SHA256 and EXPECTED_BEHAVIOR_LAMBDA)." >&2
    exit 1
fi

OUT_DIR="${OUT_DIR:-${PKG_DIR}/artifacts/oscar_framediff_locked}"
mkdir -p "$OUT_DIR"
OUTPUT_JSON="${OUTPUT_JSON:-${OUT_DIR}/framediff_transfer_summary_${LOG_GROUP}.json}"

export PYTHONPATH="${PROJECT_ROOT}:${METRA_DIR}:${METRA_DIR}/garaged/src"
"$VENV_PYTHON" -B -u "${PKG_DIR}/evaluate_behavior_transfer.py" \
    --summarize_exp_dir "$EXP_DIR" \
    --baseline_exp_dir "$BASELINE_EXP_DIR" \
    --guided_mode framediff_additive \
    --expected_framediff_sha256 "$EXPECTED_FRAMEDIFF_SHA256" \
    --expected_behavior_lambda "$EXPECTED_BEHAVIOR_LAMBDA" \
    --expected_transitions "$EXPECTED_TRANSITIONS" \
    --verify_locked_config \
    --output "$OUTPUT_JSON"
