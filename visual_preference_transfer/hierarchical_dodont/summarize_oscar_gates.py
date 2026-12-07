"""Aggregate completed Oscar runs into a unified Gate 1-4 comparison report."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _THIS_DIR.parent
_METRA_DIR = _PROJECT_DIR / "METRA"
for _p in (_PROJECT_DIR, _METRA_DIR, _METRA_DIR / "garaged" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hierarchical_dodont.embodiments import ONLINE_TARGET_EMBODIMENTS  # noqa: E402
from hierarchical_dodont.eval_gates import (  # noqa: E402
    judge_gate1,
    judge_gate2,
    judge_gate3,
    judge_gate4,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp_dir", type=Path, required=True)
    parser.add_argument("--offline_report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    offline = json.loads(args.offline_report.read_text(encoding="utf-8"))
    expected_sha = offline["package_sha256"]

    nominal_metra: List[Dict[str, Any]] = []
    nominal_dodont: List[Dict[str, Any]] = []
    target_runs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        emb: {"metra": [], "hierarchical_dodont": []}
        for emb in ONLINE_TARGET_EMBODIMENTS
    }

    for manifest_path in sorted(args.exp_dir.rglob("run_manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        eval_path = manifest_path.parent / "skill_eval.json"
        if not eval_path.is_file():
            continue
        manifest["eval"] = json.loads(eval_path.read_text(encoding="utf-8"))
        emb = manifest.get("embodiment")
        mode = manifest.get("guidance_mode")
        if emb == "quad_nominal" and mode == "metra":
            nominal_metra.append(manifest)
        elif emb == "quad_nominal" and mode == "dodont":
            nominal_dodont.append(manifest)
        elif emb in target_runs and mode in target_runs[emb]:
            target_runs[emb][mode].append(manifest)

    report = {
        "expected_package_sha256": expected_sha,
        "gate1": judge_gate1(nominal_metra, nominal_dodont),
        "gate2": judge_gate2(
            offline.get("gate2_source_val"),
            offline.get("gate2_locked_target_audit"),
            expected_package_sha256=expected_sha,
        ),
        "gate3": judge_gate3(target_runs, expected_package_sha256=expected_sha),
        "gate4": judge_gate4(target_runs),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "expected_package_sha256": expected_sha,
                "gate1_status": report["gate1"]["status"],
                "gate1_metrics": report["gate1"]["metrics"],
                "gate2_status": report["gate2"]["status"],
                "gate3_status": report["gate3"]["status"],
                "gate3_per_embodiment": report["gate3"]["per_embodiment"],
                "gate4_status": report["gate4"]["status"],
                "gate4_per_embodiment": report["gate4"]["per_embodiment"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
