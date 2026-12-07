"""Post-training locked-protocol evaluator CLI for a single GuidedMETRA run directory."""

import argparse
import json
import os
from pathlib import Path
import sys

if os.name == "nt":
    os.environ.setdefault("MUJOCO_GL", "glfw")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("WANDB_MODE", "disabled")

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _THIS_DIR.parent
_METRA_DIR = _PROJECT_DIR / "METRA"
for _p in (_PROJECT_DIR, _METRA_DIR, _METRA_DIR / "garaged" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402

from hierarchical_dodont.eval_gates import (  # noqa: E402
    ACCEPTANCE_SPEC,
    evaluate_policy_checkpoint,
)


def _find_latest_checkpoint(run_dir: Path, manifest: dict) -> Path:
    latest_name = manifest.get("latest_checkpoint_file")
    if latest_name:
        cand = run_dir / latest_name
        if cand.is_file():
            return cand
    pts = sorted(
        run_dir.glob("option_policy*.pt"),
        key=lambda p: int("".join(ch for ch in p.stem if ch.isdigit()) or "0"),
    )
    if not pts:
        raise FileNotFoundError("No option_policy*.pt found in {}".format(run_dir))
    return pts[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=ACCEPTANCE_SPEC["rollout_protocol"]["steps"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    run_dir = args.run_dir
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("run_manifest.json not found in {}".format(run_dir))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    ckpt_path = _find_latest_checkpoint(run_dir, manifest)
    eval_report = evaluate_policy_checkpoint(
        checkpoint_path=ckpt_path,
        embodiment_name=manifest["embodiment"],
        encoder=int(manifest.get("encoder", 0)),
        frame_stack=manifest.get("frame_stack"),
        steps=args.steps,
        reset_seeds=ACCEPTANCE_SPEC["rollout_protocol"]["reset_seeds"],
    )

    out_path = args.output or (run_dir / "skill_eval.json")
    tmp_out = out_path.with_suffix(".json.tmp")
    tmp_out.write_text(
        json.dumps(eval_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    tmp_out.replace(out_path)

    manifest["eval_report_path"] = str(out_path)
    tmp_m = manifest_path.with_suffix(".json.tmp")
    tmp_m.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    tmp_m.replace(manifest_path)

    compact = {k: v for k, v in eval_report.items() if k != "skills"}
    print(json.dumps(compact, indent=2), flush=True)


if __name__ == "__main__":
    main()
