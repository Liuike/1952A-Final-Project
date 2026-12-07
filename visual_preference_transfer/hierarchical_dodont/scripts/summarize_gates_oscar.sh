#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/oscar/scratch/ezhan153/metra-quadruped-1952a}"
METRA_DIR="${METRA_DIR:-${PROJECT_ROOT}/METRA}"
PKG_DIR="${PKG_DIR:-${PROJECT_ROOT}/hierarchical_dodont}"
VENV_PYTHON="${VENV_PYTHON:-${PROJECT_ROOT}/.venv/bin/python}"
LOG_GROUP="${LOG_GROUP:-HierarchicalDoDontFull-1M}"
EXP_DIR="${EXP_DIR:-${PKG_DIR}/exp/${LOG_GROUP}}"
OFFLINE_REPORT="${OFFLINE_REPORT:-${PKG_DIR}/artifacts/oscar_locked/knowledge_package.offline_report.json}"
OUTPUT_JSON="${OUTPUT_JSON:-${PKG_DIR}/artifacts/oscar_locked/oscar_gate_report_${LOG_GROUP}.json}"

export PYTHONPATH="${PROJECT_ROOT}:${METRA_DIR}:${METRA_DIR}/garaged/src"
"$VENV_PYTHON" -B -u "${PKG_DIR}/summarize_oscar_gates.py" \
    --exp_dir "$EXP_DIR" \
    --offline_report "$OFFLINE_REPORT" \
    --output "$OUTPUT_JSON"
