#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/oscar/scratch/ezhan153/metra-quadruped-1952a}"
METRA_DIR="${METRA_DIR:-${PROJECT_ROOT}/METRA}"
PKG_DIR="${PKG_DIR:-${PROJECT_ROOT}/hierarchical_dodont}"
VENV_PYTHON="${VENV_PYTHON:-${PROJECT_ROOT}/.venv/bin/python}"
LOG_GROUP="${LOG_GROUP:-MetraStateNorm-2M}"
EXP_DIR="${EXP_DIR:-${PKG_DIR}/exp/${LOG_GROUP}}"
PRESET_DIR="${PRESET_DIR:-${PKG_DIR}/artifacts/obs_normalizer_presets}"
EXPECTED_TRANSITIONS="${EXPECTED_TRANSITIONS:-2000000}"
OUT_DIR="${OUT_DIR:-${PKG_DIR}/artifacts/oscar_results}"
mkdir -p "$OUT_DIR"
OUTPUT_JSON="${OUTPUT_JSON:-${OUT_DIR}/metra_state_norm_summary_${LOG_GROUP}.json}"

SHA_QUAD_NOM="${SHA_QUAD_NOM:-$(tr -d '[:space:]' < "${PRESET_DIR}/quad_nominal.sha256")}"
SHA_QUAD_TARGET="${SHA_QUAD_TARGET:-$(tr -d '[:space:]' < "${PRESET_DIR}/quad_target_long_light.sha256")}"
SHA_CHEETAH="${SHA_CHEETAH:-$(tr -d '[:space:]' < "${PRESET_DIR}/cheetah.sha256")}"
SHA_MAP="quad_nominal=${SHA_QUAD_NOM},quad_target_long_light=${SHA_QUAD_TARGET},cheetah=${SHA_CHEETAH}"

export PYTHONPATH="${PROJECT_ROOT}:${METRA_DIR}:${METRA_DIR}/garaged/src"
"$VENV_PYTHON" -B -u "${PKG_DIR}/evaluate_behavior_transfer.py" \
    --summarize_metra_baseline_dir "$EXP_DIR" \
    --expected_transitions "$EXPECTED_TRANSITIONS" \
    --expected_obs_normalizer_sha256_map "$SHA_MAP" \
    --output "$OUTPUT_JSON"
