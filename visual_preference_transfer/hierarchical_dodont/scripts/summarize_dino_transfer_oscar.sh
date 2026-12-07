#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/oscar/scratch/ezhan153/metra-quadruped-1952a}"
METRA_DIR="${METRA_DIR:-${PROJECT_ROOT}/METRA}"
PKG_DIR="${PKG_DIR:-${PROJECT_ROOT}/hierarchical_dodont}"
VENV_PYTHON="${VENV_PYTHON:-${PROJECT_ROOT}/.venv/bin/python}"
LOG_GROUP="${LOG_GROUP:-DINOv2Transfer-1M}"
BASELINE_LOG_GROUP="${BASELINE_LOG_GROUP:-BehaviorTransfer-1M}"
EXP_DIR="${EXP_DIR:-${PKG_DIR}/exp/${LOG_GROUP}}"
BASELINE_EXP_DIR="${BASELINE_EXP_DIR:-${PKG_DIR}/exp/${BASELINE_LOG_GROUP}}"
READY_BUNDLE="${READY_BUNDLE:-}"
EXPECTED_DINO_SHA256="${EXPECTED_DINO_SHA256:-}"
EXPECTED_DINO_BACKBONE_SHA256="${EXPECTED_DINO_BACKBONE_SHA256:-}"
EXPECTED_READY_BUNDLE_SHA256="${EXPECTED_READY_BUNDLE_SHA256:-}"
EXPECTED_BEHAVIOR_LAMBDA="${EXPECTED_BEHAVIOR_LAMBDA:-}"
EXPECTED_TRANSITIONS="${EXPECTED_TRANSITIONS:-1000000}"

if [[ -n "$READY_BUNDLE" ]]; then
    if [[ ! -f "$READY_BUNDLE" ]]; then
        echo "READY_BUNDLE does not exist: ${READY_BUNDLE}" >&2
        exit 1
    fi
    BUNDLE_PARSED="$(PYTHONPATH="${PROJECT_ROOT}:${METRA_DIR}:${METRA_DIR}/garaged/src" "$VENV_PYTHON" -B - "$READY_BUNDLE" "$EXPECTED_DINO_SHA256" "$EXPECTED_DINO_BACKBONE_SHA256" "$EXPECTED_BEHAVIOR_LAMBDA" "$EXPECTED_READY_BUNDLE_SHA256" <<'PY'
import sys
from pathlib import Path
from hierarchical_dodont.dino_scorer import validate_dino_ready_bundle_descriptor

d = validate_dino_ready_bundle_descriptor(Path(sys.argv[1]))
b_head = str(d["head_sha256"]).strip().lower()
b_bb = str(d["backbone_sha256"]).strip().lower()
b_lam = str(d["behavior_lambda_str"]).strip()
b_desc = str(d["descriptor_sha256"]).strip().lower()

ov_head = sys.argv[2].strip().lower()
ov_bb = sys.argv[3].strip().lower()
ov_lam = sys.argv[4].strip()
ov_desc = sys.argv[5].strip().lower()
if ov_head and ov_head != b_head:
    raise SystemExit(f"Conflicting EXPECTED_DINO_SHA256 ({ov_head}) != READY_BUNDLE ({b_head})")
if ov_bb and ov_bb != b_bb:
    raise SystemExit(f"Conflicting EXPECTED_DINO_BACKBONE_SHA256 ({ov_bb}) != READY_BUNDLE ({b_bb})")
if ov_lam and f"{float(ov_lam):.8f}" != b_lam:
    raise SystemExit(f"Conflicting EXPECTED_BEHAVIOR_LAMBDA ({ov_lam}) != READY_BUNDLE ({b_lam})")
if ov_desc and ov_desc != b_desc:
    raise SystemExit(f"Conflicting EXPECTED_READY_BUNDLE_SHA256 ({ov_desc}) != READY_BUNDLE ({b_desc})")
print(b_head)
print(b_bb)
print(b_lam)
print(b_desc)
PY
    )"
    mapfile -t BUNDLE_LINES <<< "$BUNDLE_PARSED"
    if (( ${#BUNDLE_LINES[@]} != 4 )); then
        echo "Failed to parse READY_BUNDLE fields from ${READY_BUNDLE}" >&2
        exit 1
    fi
    EXPECTED_DINO_SHA256="${BUNDLE_LINES[0]}"
    EXPECTED_DINO_BACKBONE_SHA256="${BUNDLE_LINES[1]}"
    EXPECTED_BEHAVIOR_LAMBDA="${BUNDLE_LINES[2]}"
    EXPECTED_READY_BUNDLE_SHA256="${BUNDLE_LINES[3]}"
fi

if [[ -z "$EXPECTED_DINO_SHA256" || -z "$EXPECTED_DINO_BACKBONE_SHA256" || -z "$EXPECTED_BEHAVIOR_LAMBDA" ]]; then
    echo "Pass READY_BUNDLE=/path/to/bundle_<sha12>/ready_bundle_<id>.json." >&2
    exit 1
fi

OUT_DIR="${OUT_DIR:-${PKG_DIR}/artifacts/oscar_dino_locked}"
mkdir -p "$OUT_DIR"
OUTPUT_JSON="${OUTPUT_JSON:-${OUT_DIR}/dino_transfer_summary_${LOG_GROUP}.json}"

export PYTHONPATH="${PROJECT_ROOT}:${METRA_DIR}:${METRA_DIR}/garaged/src"
"$VENV_PYTHON" -B -u "${PKG_DIR}/evaluate_behavior_transfer.py" \
    --summarize_exp_dir "$EXP_DIR" \
    --baseline_exp_dir "$BASELINE_EXP_DIR" \
    --guided_mode dino_additive \
    --targets quad_target_long_light,cheetah,walker \
    --local_baseline_targets walker \
    --expected_dino_sha256 "$EXPECTED_DINO_SHA256" \
    --expected_dino_backbone_sha256 "$EXPECTED_DINO_BACKBONE_SHA256" \
    --expected_ready_bundle_sha256 "$EXPECTED_READY_BUNDLE_SHA256" \
    --expected_behavior_lambda "$EXPECTED_BEHAVIOR_LAMBDA" \
    --expected_transitions "$EXPECTED_TRANSITIONS" \
    --verify_locked_config \
    --output "$OUTPUT_JSON"
