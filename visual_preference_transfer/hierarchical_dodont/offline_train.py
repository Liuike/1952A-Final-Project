"""Offline once-only training CLI for the frozen hierarchical preference knowledge package.

Executes M1 (episode-first source dataset) -> M3 (shared skill manifold E) ->
M2 (hierarchical Bradley-Terry experts + validation quantile calibration) ->
M5 (frozen stage classifier + FSM + calibrated hard/soft OOD support), saves a
single immutable knowledge_package.pt with SHA-256 digest, runs source-val
Gate 2 diagnostics, and optionally runs a strictly read-only post-lock Gate 2
audit on held-out target embodiments.
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _THIS_DIR.parent
_METRA_DIR = _PROJECT_DIR / "METRA"
for _p in (_PROJECT_DIR, _METRA_DIR, _METRA_DIR / "garaged" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hierarchical_dodont.canonical import (  # noqa: E402
    CANONICAL_SCHEMA_VERSION,
    CanonicalNormalizer,
)
from hierarchical_dodont.dataset import (  # noqa: E402
    PhaseRuleConfig,
    build_locked_audit_dataset,
    build_offline_dataset,
)
from hierarchical_dodont.diagnostics import run_gate2_diagnostics  # noqa: E402
from hierarchical_dodont.embodiments import (  # noqa: E402
    ONLINE_TARGET_EMBODIMENTS,
    SOURCE_FIT_EMBODIMENTS,
    SOURCE_VAL_EMBODIMENTS,
)
from hierarchical_dodont.knowledge_package import (  # noqa: E402
    FrozenKnowledgePackage,
    load_knowledge_package,
    save_knowledge_package,
)
from hierarchical_dodont.manifold import train_shared_manifold  # noqa: E402
from hierarchical_dodont.preferences import train_preference_experts  # noqa: E402
from hierarchical_dodont.router import FSMConfig, train_router_and_ood  # noqa: E402


DEFAULT_SOURCE_DIR = _PROJECT_DIR / "dodont-quadruped" / ".work" / "source"
DEFAULT_OUTPUT_PATH = _THIS_DIR / "artifacts" / "knowledge_package.pt"


def build_and_save_knowledge_package(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    human_preferences_jsonl: Optional[Path] = None,
    human_audit_preferences_jsonl: Optional[Path] = None,
    manifold_epochs: int = 40,
    expert_epochs: int = 80,
    router_epochs: int = 60,
    min_val_pairs: int = 16,
    min_val_acc: float = 0.70,
    max_val_ece: float = 0.15,
    seed: int = 17,
    device: str = "cpu",
    run_locked_target_audit: bool = True,
) -> Dict[str, Any]:
    """Train offline M1-M5 once on source embodiments, freeze, hash, and audit."""
    phase_cfg = PhaseRuleConfig()
    dataset = build_offline_dataset(
        source_dir=source_dir,
        fit_embodiments=SOURCE_FIT_EMBODIMENTS,
        val_embodiments=SOURCE_VAL_EMBODIMENTS,
        phase_config=phase_cfg,
        human_preferences_jsonl=human_preferences_jsonl,
        seed=seed,
    )

    # Fit canonical normalizer strictly on source-fit windows
    fit_feats = np.stack([w.feats for w in dataset.fit_windows], axis=0)
    fit_masks = np.stack([w.masks for w in dataset.fit_windows], axis=0)
    normalizer = CanonicalNormalizer().fit(fit_feats, fit_masks)

    # M3: Shared skill manifold E
    manifold, manifold_report = train_shared_manifold(
        dataset=dataset,
        normalizer=normalizer,
        epochs=manifold_epochs,
        seed=seed,
        device=device,
    )

    # M2: Hierarchical Bradley-Terry experts & validation quantile calibration
    experts, calibrator, active_phases, pref_report = train_preference_experts(
        manifold=manifold,
        dataset=dataset,
        normalizer=normalizer,
        epochs=expert_epochs,
        min_val_pairs=min_val_pairs,
        min_val_acc=min_val_acc,
        max_val_ece=max_val_ece,
        seed=seed,
        device=device,
    )

    # M5: Frozen stage classifier, FSM config, calibrated hard/soft OOD support
    stage_classifier, ood_model, fsm_config, router_report = train_router_and_ood(
        manifold=manifold,
        dataset=dataset,
        normalizer=normalizer,
        epochs=router_epochs,
        fsm_config=FSMConfig(),
        seed=seed,
        device=device,
    )

    provenance = {
        "seed": seed,
        "dataset_summary": dataset.summary(),
        "episode_hashes": dataset.episode_hashes,
        "preference_source": dataset.preference_source,
        "manifold_report": manifold_report,
        "preference_report": pref_report,
        "router_report": router_report,
    }

    package = FrozenKnowledgePackage(
        canonical_schema_version=CANONICAL_SCHEMA_VERSION,
        phase_rule_config=phase_cfg,
        normalizer=normalizer,
        manifold=manifold,
        experts=experts,
        calibrator=calibrator,
        active_phases=active_phases,
        stage_classifier=stage_classifier,
        ood_model=ood_model,
        fsm_config=fsm_config,
        provenance=provenance,
        device=device,
    )

    digest = save_knowledge_package(package, output_path)

    # Reload via pinned pre-deserialization SHA-256 verification
    reloaded = load_knowledge_package(
        output_path, expected_sha256=digest, device=device
    )

    # Gate 2: Source validation diagnostics
    gate2_source_val = run_gate2_diagnostics(
        reloaded,
        dataset.val_windows,
        dataset.val_bt_pairs,
        split_label="source_val",
        preference_source=dataset.preference_source,
        seed=seed,
    )

    # Gate 2: Optional read-only post-lock audit on held-out target embodiments
    gate2_locked_target = None
    if run_locked_target_audit:
        audit_data = build_locked_audit_dataset(
            source_dir=source_dir,
            target_embodiments=ONLINE_TARGET_EMBODIMENTS,
            phase_config=reloaded.phase_rule_config,
            human_audit_preferences_jsonl=human_audit_preferences_jsonl,
            seed=seed + 2000,
        )
        gate2_locked_target = run_gate2_diagnostics(
            reloaded,
            audit_data["windows"],
            audit_data["bt_pairs"],
            split_label="locked_target_audit",
            preference_source=audit_data["preference_source"],
            seed=seed,
        )

    full_report = {
        "package_path": str(output_path),
        "package_sha256": digest,
        "active_phases": reloaded.active_phases,
        "preference_source": dataset.preference_source,
        "dataset_summary": dataset.summary(),
        "manifold_report": manifold_report,
        "preference_report": pref_report,
        "router_report": router_report,
        "gate2_source_val": gate2_source_val,
        "gate2_locked_target_audit": gate2_locked_target,
    }
    report_path = Path(output_path).with_suffix(".offline_report.json")
    report_path.write_text(
        json.dumps(full_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return full_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--human_preferences_jsonl", type=Path, default=None)
    parser.add_argument("--human_audit_preferences_jsonl", type=Path, default=None)
    parser.add_argument("--manifold_epochs", type=int, default=40)
    parser.add_argument("--expert_epochs", type=int, default=80)
    parser.add_argument("--router_epochs", type=int, default=60)
    parser.add_argument("--min_val_pairs", type=int, default=16)
    parser.add_argument("--min_val_acc", type=float, default=0.70)
    parser.add_argument("--max_val_ece", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--skip_target_audit", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    report = build_and_save_knowledge_package(
        source_dir=args.source_dir,
        output_path=args.output,
        human_preferences_jsonl=args.human_preferences_jsonl,
        human_audit_preferences_jsonl=args.human_audit_preferences_jsonl,
        manifold_epochs=args.manifold_epochs,
        expert_epochs=args.expert_epochs,
        router_epochs=args.router_epochs,
        min_val_pairs=args.min_val_pairs,
        min_val_acc=args.min_val_acc,
        max_val_ece=args.max_val_ece,
        seed=args.seed,
        device=args.device,
        run_locked_target_audit=not args.skip_target_audit,
    )
    print(
        json.dumps(
            {
                "package_path": report["package_path"],
                "package_sha256": report["package_sha256"],
                "active_phases": report["active_phases"],
                "preference_source": report["preference_source"],
                "gate2_source_val_phase_acc": report["gate2_source_val"]["frozen_phase_acc"],
                "gate2_source_val_top1_retrieval": report["gate2_source_val"]["retrieval"][
                    "top1_phase_acc"
                ],
                "gate2_source_val_pref_acc": report["gate2_source_val"][
                    "preference_pair_acc_active"
                ],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
