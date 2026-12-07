"""End-to-end CPU smoke runner exercising M1-M6 and Gates 1-4 reporting.

Steps:
  1. Build and freeze the offline knowledge package (M1-M5) once on source
     embodiments and lock its SHA-256 digest.
  2. Run Gate 2 diagnostics (source_val + read-only locked_target_audit).
  3. Run short CPU smoke training on:
       - quad_nominal: vanilla METRA vs frozen DoDont baseline (Gate 1 smoke)
       - quad_target_long_light: vanilla METRA vs Hierarchical DoDont with
         pinned SHA-256 package (Gate 3/4 smoke)
  4. Evaluate saved checkpoints with the locked 8-basis-skill protocol and
     emit smoke_gate_report.json (explicitly marking scientific gates as
     NOT_EVALUATED due to smoke budget / proxy preferences).
"""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Dict

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _THIS_DIR.parent
_METRA_DIR = _PROJECT_DIR / "METRA"
for _p in (_PROJECT_DIR, _METRA_DIR, _METRA_DIR / "garaged" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hierarchical_dodont.eval_gates import (  # noqa: E402
    evaluate_policy_checkpoint,
    judge_gate1,
    judge_gate2,
    judge_gate3,
    judge_gate4,
)
from hierarchical_dodont.offline_train import (  # noqa: E402
    DEFAULT_SOURCE_DIR,
    build_and_save_knowledge_package,
)
from hierarchical_dodont.online.train import (  # noqa: E402
    DEFAULT_DODONT_CKPT,
    build_argparser,
    run_online_training,
)


def _read_last_progress_row(log_dir: Path) -> Dict[str, Any]:
    csv_path = log_dir / "progress.csv"
    if not csv_path.is_file():
        return {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows[-1] if rows else {}


def _latest_policy_checkpoint(log_dir: Path) -> Path:
    pts = sorted(
        log_dir.glob("option_policy*.pt"),
        key=lambda p: int("".join(ch for ch in p.stem if ch.isdigit()) or "0"),
    )
    if not pts:
        raise FileNotFoundError("No option_policy*.pt found in {}".format(log_dir))
    return pts[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", type=Path, default=_THIS_DIR / "artifacts" / "smoke")
    parser.add_argument("--online_epochs", type=int, default=4)
    parser.add_argument("--eval_steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    t0 = perf_counter()
    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    pkg_path = work_dir / "knowledge_package.pt"

    print("[1/4] Building frozen offline knowledge package (M1-M5)...", flush=True)
    offline_report = build_and_save_knowledge_package(
        source_dir=DEFAULT_SOURCE_DIR,
        output_path=pkg_path,
        manifold_epochs=25,
        expert_epochs=50,
        router_epochs=40,
        seed=17,
        device="cpu",
        run_locked_target_audit=True,
    )
    digest = offline_report["package_sha256"]
    print(
        "      Locked package_sha256={} | active_phases={}".format(
            digest[:16] + "...", offline_report["active_phases"]
        ),
        flush=True,
    )

    exp_dir = work_dir / "exp"
    base_cli = [
        "--run_group", "Smoke",
        "--exp_dir", str(exp_dir),
        "--encoder", "0",
        "--dim_option", "4",
        "--max_path_length", "40",
        "--n_epochs", str(args.online_epochs),
        "--traj_batch_size", "2",
        "--trans_minibatch_size", "32",
        "--trans_optimization_epochs", "4",
        "--sac_min_buffer_size", "64",
        "--sac_max_buffer_size", "2000",
        "--model_master_dim", "128",
        "--n_epochs_per_eval", str(max(1, args.online_epochs // 2)),
        "--n_epochs_per_log", "1",
        "--n_epochs_per_save", str(max(1, args.online_epochs // 2)),
        "--n_epochs_per_pt_save", str(max(1, args.online_epochs // 2)),
        "--num_random_trajectories", "4",
        "--seed", str(args.seed),
        "--local_sampler",
    ]
    train_parser = build_argparser()

    def _run_one(emb: str, mode: str) -> Dict[str, Any]:
        cli = list(base_cli) + ["--embodiment", emb, "--guidance_mode", mode]
        if mode == "hierarchical_dodont":
            cli += [
                "--knowledge_package", str(pkg_path),
                "--expected_package_sha256", digest,
            ]
        elif mode == "dodont":
            cli += ["--dodont_checkpoint", str(DEFAULT_DODONT_CKPT)]
        t_args = train_parser.parse_args(cli)
        manifest = run_online_training(t_args)
        log_dir = Path(manifest["log_dir"])
        ckpt = _latest_policy_checkpoint(log_dir)
        ev = evaluate_policy_checkpoint(
            ckpt,
            embodiment_name=emb,
            encoder=0,
            steps=args.eval_steps,
            reset_seeds=[101, 102, 103],
        )
        last_row = _read_last_progress_row(log_dir)
        manifest["eval"] = ev
        manifest["last_progress"] = last_row
        return manifest

    print("[2/4] Running Gate 1 smoke: quad_nominal (metra vs dodont)...", flush=True)
    nom_metra = _run_one("quad_nominal", "metra")
    nom_dodont = _run_one("quad_nominal", "dodont")

    print("[3/4] Running Gate 3/4 smoke: quad_target_long_light (metra vs hierarchical_dodont)...", flush=True)
    tgt_metra = _run_one("quad_target_long_light", "metra")
    tgt_hier = _run_one("quad_target_long_light", "hierarchical_dodont")

    print("[4/4] Computing Gate 1-4 report...", flush=True)
    gate1 = judge_gate1([nom_metra], [nom_dodont])
    gate2 = judge_gate2(
        offline_report["gate2_source_val"],
        offline_report["gate2_locked_target_audit"],
    )
    target_runs = {
        "quad_target_long_light": {
            "metra": [tgt_metra],
            "hierarchical_dodont": [tgt_hier],
        }
    }
    gate3 = judge_gate3(target_runs, expected_package_sha256=digest)
    gate4 = judge_gate4(target_runs)

    summary = {
        "elapsed_seconds": round(perf_counter() - t0, 2),
        "package_sha256": digest,
        "active_phases": offline_report["active_phases"],
        "gate1": gate1,
        "gate2": gate2,
        "gate3": gate3,
        "gate4": gate4,
        "runs": {
            "quad_nominal_metra": {
                "total_env_steps": nom_metra["total_env_steps"],
                "upright_final_half": nom_metra["eval"]["mean_upright_fraction_final_half"],
                "bins": nom_metra["eval"]["one_meter_bins_visited"],
            },
            "quad_nominal_dodont": {
                "total_env_steps": nom_dodont["total_env_steps"],
                "upright_final_half": nom_dodont["eval"]["mean_upright_fraction_final_half"],
                "bins": nom_dodont["eval"]["one_meter_bins_visited"],
            },
            "quad_target_long_light_metra": {
                "total_env_steps": tgt_metra["total_env_steps"],
                "upright_final_half": tgt_metra["eval"]["mean_upright_fraction_final_half"],
                "bins": tgt_metra["eval"]["one_meter_bins_visited"],
            },
            "quad_target_long_light_hierarchical_dodont": {
                "total_env_steps": tgt_hier["total_env_steps"],
                "package_sha256": tgt_hier["package_sha256"],
                "digest_pinned": tgt_hier["digest_pinned"],
                "fallback_rate": tgt_hier["fallback_rate"],
                "upright_final_half": tgt_hier["eval"]["mean_upright_fraction_final_half"],
                "bins": tgt_hier["eval"]["one_meter_bins_visited"],
            },
        },
    }
    out_path = work_dir / "smoke_gate_report.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "elapsed_seconds": summary["elapsed_seconds"],
                "package_sha256": digest,
                "active_phases": summary["active_phases"],
                "gate1_status": gate1["status"],
                "gate2_status": gate2["status"],
                "gate2_source_val_numeric_pass": gate2["source_val_numeric_pass"],
                "gate2_locked_target_numeric_pass": gate2["locked_target_numeric_pass"],
                "gate3_status": gate3["status"],
                "gate4_status": gate4["status"],
                "runs": summary["runs"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
