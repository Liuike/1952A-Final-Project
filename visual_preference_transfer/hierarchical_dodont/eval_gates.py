"""Locked M1-M6 & Gates 1-4 Evaluation Protocol and Decision Engine.

Matches metra-baseline/evaluate_skills.py's deterministic 8-basis-skill (+-e_i)
x 3-reset-seed rollout protocol while extending it with:
  - Single-read TOCTOU-safe checkpoint loading & SHA-256 manifest binding
  - Exact 8-skill x 3-seed = 24-rollout grid & completed-horizon validation
  - Exact maximum-independent-set distinct directional skill counting
  - Distinct training seed, guidance_mode, embodiment, and measured-transition checks
  - Required positive denominators, probe_ran, split identity, and package-digest binding
  - Strict PASSED | FAILED | NOT_EVALUATED decision rules.
"""

from hashlib import sha256
import io
from itertools import combinations
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from hierarchical_dodont.dataset import (
    IDX_TO_PHASE,
    PhaseRuleConfig,
    classify_causal_window,
)
from hierarchical_dodont.embodiments import ONLINE_TARGET_EMBODIMENTS
from hierarchical_dodont.online.train import make_guided_quadruped_env


STATUS_PASSED = "PASSED"
STATUS_FAILED = "FAILED"
STATUS_NOT_EVALUATED = "NOT_EVALUATED"

# Locked evaluation & acceptance specification (frozen prior to target evaluation)
ACCEPTANCE_SPEC: Dict[str, Any] = {
    "rollout_protocol": {
        "steps": 100,
        "reset_seeds": [101, 102, 103],
        "dim_option": 4,
        "basis_skills": "signed_unit_basis_8",  # +e_0..+e_3, -e_0..-e_3
        "expected_rollouts": 24,  # 8 skills x 3 reset seeds
        "min_travel_meters": 2.0,
        "upright_threshold": 0.70,
        "min_upright_fraction_final_half": 0.80,
        "fall_upright_threshold": 0.20,
        "max_within_skill_angle_deg": 45.0,
        "min_across_skill_angle_deg": 60.0,
    },
    "gate1": {
        "embodiment": "quad_nominal",
        "min_env_steps": 1_000_000,
        "min_seeds": 3,
        "upright_gain_min": 0.10,
        "upright_abs_min": 0.80,
        "coverage_ratio_min": 0.80,
    },
    "gate2": {
        "require_human_preferences": True,
        "retrieval_margin_over_chance": 0.20,
        "retrieval_abs_min": 0.65,
        "phase_acc_min": 0.70,
        "pref_pair_acc_min": 0.70,
        "pref_kendall_tau_min": 0.40,
        "embodiment_leakage_max": 0.75,
        "require_both_source_val_and_locked_target": True,
    },
    "gate3": {
        "target_embodiments": list(ONLINE_TARGET_EMBODIMENTS),
        "min_env_steps": 1_000_000,
        "min_seeds": 3,
        "require_human_preferences": True,
        "require_pinned_digest": True,
        "min_active_expert_fraction": 0.10,
        "min_passing_embodiments": 2,
        "upright_gain_min": 0.05,
        "coverage_ratio_min": 0.85,
    },
    "gate4": {
        "target_embodiments": list(ONLINE_TARGET_EMBODIMENTS),
        "min_env_steps": 1_000_000,
        "min_seeds": 3,
        "require_human_preferences": True,
        "min_passing_embodiments": 2,
        "min_distinct_stable_skills": 2,
        "max_fall_rate": 0.25,
        "min_startup_steady_attainment": 0.50,
        "max_energy_ratio_vs_metra": 1.35,
    },
}


def locked_protocol_dict() -> Dict[str, Any]:
    """Return canonical locked rollout protocol dict for provenance & fixtures."""
    proto = ACCEPTANCE_SPEC["rollout_protocol"]
    return {
        "steps": int(proto["steps"]),
        "reset_seeds": list(proto["reset_seeds"]),
        "dim_option": int(proto["dim_option"]),
        "discrete": False,
        "basis_skills": str(proto["basis_skills"]),
        "expected_rollouts": int(proto["expected_rollouts"]),
        "completed_rollouts": int(proto["expected_rollouts"]),
        "all_rollouts_complete_horizon": True,
        "matches_locked_protocol": True,
    }


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _add_unique(reasons: List[str], item: str) -> None:
    if item not in reasons:
        reasons.append(item)


def _safe_mean_eval_metric(
    runs: Sequence[Dict[str, Any]],
    key: str,
) -> Optional[float]:
    if not runs:
        return None
    vals: List[float] = []
    for r in runs:
        ev = r.get("eval")
        if not isinstance(ev, dict) or key not in ev or not _is_finite_number(ev[key]):
            return None
        vals.append(float(ev[key]))
    return float(np.mean(vals))


def _measured_training_steps(run: Dict[str, Any]) -> Optional[int]:
    """Return measured training transitions (never trusting configured_max_env_steps alone)."""
    val = run.get("measured_train_transitions")
    if val is None:
        val = run.get("total_env_steps")
    if not _is_finite_number(val):
        return None
    return int(val)


def _validate_run_and_eval_binding(
    run: Dict[str, Any],
    expected_embodiment: str,
    expected_mode: str,
    min_env_steps: int,
    reasons: List[str],
) -> None:
    """Validate training manifest <-> checkpoint evaluation binding, protocol, and budget."""
    proto = ACCEPTANCE_SPEC["rollout_protocol"]

    # 1. Measured training budget
    measured_steps = _measured_training_steps(run)
    if measured_steps is None or measured_steps < min_env_steps:
        _add_unique(reasons, "smoke_budget")

    # 2. Embodiment and method binding on BOTH training manifest and evaluation record
    run_emb = run.get("embodiment")
    run_mode = run.get("guidance_mode")
    if run_emb != expected_embodiment:
        _add_unique(reasons, "wrong_or_missing_embodiment")
    if run_mode != expected_mode:
        _add_unique(reasons, "wrong_or_missing_guidance_mode")

    ev = run.get("eval")
    if not isinstance(ev, dict):
        _add_unique(reasons, "missing_evaluation_record")
        return

    if ev.get("embodiment") != expected_embodiment:
        _add_unique(reasons, "eval_embodiment_mismatch")

    # 3. Checkpoint SHA-256 binding between training manifest and evaluated checkpoint
    ev_ckpt_sha = ev.get("checkpoint_sha256")
    manifest_shas = set()
    if run.get("latest_checkpoint_sha256"):
        manifest_shas.add(str(run["latest_checkpoint_sha256"]))
    if isinstance(run.get("checkpoint_sha256s"), dict):
        for v in run["checkpoint_sha256s"].values():
            if v:
                manifest_shas.add(str(v))
    if not ev_ckpt_sha or not manifest_shas or str(ev_ckpt_sha) not in manifest_shas:
        _add_unique(reasons, "checkpoint_digest_mismatch_or_missing")

    # 4. Locked rollout protocol + completed 8x3=24 grid + full-horizon completion
    ep = ev.get("protocol")
    if not isinstance(ep, dict):
        _add_unique(reasons, "off_protocol_evaluation")
        return
    proto_ok = bool(
        ep.get("steps") == proto["steps"]
        and list(ep.get("reset_seeds", [])) == list(proto["reset_seeds"])
        and ep.get("dim_option") == proto["dim_option"]
        and ep.get("discrete") is False
        and ep.get("basis_skills") == proto["basis_skills"]
        and ep.get("completed_rollouts") == proto["expected_rollouts"]
        and ep.get("all_rollouts_complete_horizon") is True
        and ep.get("matches_locked_protocol") is True
    )
    if not proto_ok:
        _add_unique(reasons, "off_protocol_evaluation")


def _distinct_seed_check(
    runs: Sequence[Dict[str, Any]],
    min_seeds: int,
) -> Tuple[bool, int, List[str]]:
    """Verify runs represent at least `min_seeds` distinct integer training seeds."""
    reasons: List[str] = []
    seen = set()
    for r in runs:
        if "seed" not in r or r["seed"] is None or isinstance(r["seed"], bool):
            _add_unique(reasons, "missing_training_seed")
            continue
        seed_val = int(r["seed"])
        if seed_val in seen:
            _add_unique(reasons, "duplicate_training_seed")
        seen.add(seed_val)
    if len(seen) < min_seeds:
        _add_unique(reasons, "insufficient_distinct_seeds")
    return (len(reasons) == 0), len(seen), reasons


def _signed_basis_skills(dim_option: int) -> np.ndarray:
    eye = np.eye(dim_option, dtype=np.float32)
    return np.vstack((eye, -eye))


def _rollout_single(
    env: Any,
    policy: Any,
    skill: np.ndarray,
    reset_seed: int,
    steps: int,
    phase_cfg: PhaseRuleConfig,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    proto = ACCEPTANCE_SPEC["rollout_protocol"]
    env.task.random.seed(reset_seed)
    obs = env.reset()
    reset_hash = sha256(env.physics.get_state().tobytes()).hexdigest()

    positions: List[np.ndarray] = []
    uprights: List[float] = []
    action_sq_norms: List[float] = []
    canonical_seq: List[np.ndarray] = []

    terminated_early = False
    for _ in range(steps):
        inp = np.concatenate((obs, skill))[None]
        actions, _ = policy.get_mode_actions(inp)
        act = np.asarray(actions[0], dtype=np.float32)
        obs, _, done, info = env.step(act)
        if not positions:
            positions.append(np.asarray(info["coordinates"], dtype=np.float64))
        positions.append(np.asarray(info["next_coordinates"], dtype=np.float64))
        uprights.append(float(info.get("torso_upright", env.physics.torso_upright())))
        action_sq_norms.append(float(np.mean(np.square(act))))
        if "canonical_next" in info:
            canonical_seq.append(np.asarray(info["canonical_next"], dtype=np.float32))
        if done:
            terminated_early = len(uprights) < steps
            break

    coords = np.stack(positions, axis=0)
    endpoint = coords[-1] - coords[0]
    net_disp = float(np.linalg.norm(endpoint))
    u_arr = np.asarray(uprights, dtype=np.float64)
    half_idx = max(1, len(u_arr) // 2)
    upright_final_half = float(np.mean(u_arr[half_idx:] >= proto["upright_threshold"]))
    upright_mean = float(np.mean(u_arr))
    fell = bool(np.any(u_arr < proto["fall_upright_threshold"]))

    attained_phases = set()
    if len(canonical_seq) >= phase_cfg.window_size:
        c_arr = np.stack(canonical_seq, axis=0)
        for start in range(0, len(c_arr) - phase_cfg.window_size + 1, phase_cfg.stride):
            p_idx, _, _ = classify_causal_window(
                c_arr[start : start + phase_cfg.window_size], phase_cfg
            )
            if p_idx >= 0:
                attained_phases.add(IDX_TO_PHASE[p_idx])

    return coords, {
        "reset_seed": int(reset_seed),
        "reset_hash": reset_hash,
        "steps_completed": len(uprights),
        "terminated_early": terminated_early,
        "end_displacement_xy_m": endpoint.tolist(),
        "net_displacement_m": net_disp,
        "upright_mean": upright_mean,
        "upright_fraction_final_half": upright_final_half,
        "fell": fell,
        "mean_action_sq_norm": float(np.mean(action_sq_norms)) if action_sq_norms else 0.0,
        "attained_phases": sorted(attained_phases),
    }


def _summarize_skill(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    proto = ACCEPTANCE_SPEC["rollout_protocol"]
    endpoints = np.asarray([r["end_displacement_xy_m"] for r in rows], dtype=np.float64)
    distances = np.linalg.norm(endpoints, axis=1)
    mean_ep = endpoints.mean(axis=0)

    passing = sum(
        1
        for r in rows
        if r["net_displacement_m"] >= proto["min_travel_meters"]
        and r["upright_fraction_final_half"] >= proto["min_upright_fraction_final_half"]
    )
    repeatable = passing == len(rows)
    if repeatable and np.all(distances > 1e-6):
        headings = endpoints / distances[:, None]
        cos_lim = float(np.cos(np.deg2rad(proto["max_within_skill_angle_deg"])))
        repeatable = bool(np.all((headings @ headings.T) >= cos_lim))
    else:
        repeatable = False

    return {
        "mean_end_displacement_xy_m": mean_ep.tolist(),
        "rollouts_passing": passing,
        "repeatable_directional_locomotion": repeatable,
        "rollouts": list(rows),
    }


def _count_distinct_directional_skills(
    summaries: Sequence[Dict[str, Any]],
    min_angle_deg: float,
) -> Tuple[List[int], List[List[int]], int]:
    """Exact maximum pairwise-separated subset count over repeatable moving skills."""
    movers = [
        i
        for i, s in enumerate(summaries)
        if s["repeatable_directional_locomotion"]
        and float(np.linalg.norm(s["mean_end_displacement_xy_m"])) > 1e-6
    ]
    cos_thresh = float(np.cos(np.deg2rad(min_angle_deg)))

    unit_vecs: Dict[int, np.ndarray] = {}
    for idx in movers:
        v = np.asarray(summaries[idx]["mean_end_displacement_xy_m"], dtype=np.float64)
        unit_vecs[idx] = v / float(np.linalg.norm(v))

    distinct_pairs: List[List[int]] = []
    pair_ok = set()
    for a_idx, b_idx in combinations(movers, 2):
        cos_val = float(unit_vecs[a_idx] @ unit_vecs[b_idx])
        if cos_val <= cos_thresh + 1e-12:
            distinct_pairs.append([a_idx, b_idx])
            pair_ok.add((a_idx, b_idx))
            pair_ok.add((b_idx, a_idx))

    best_count = 0
    for size in range(len(movers), 0, -1):
        found = False
        for subset in combinations(movers, size):
            if all((u, v) in pair_ok for u, v in combinations(subset, 2)):
                best_count = size
                found = True
                break
        if found:
            break

    return movers, distinct_pairs, best_count


@torch.inference_mode()
def evaluate_policy_checkpoint(
    checkpoint_path: Path,
    embodiment_name: str,
    encoder: int = 0,
    frame_stack: Optional[int] = None,
    steps: Optional[int] = None,
    reset_seeds: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Single-read TOCTOU-safe checkpoint evaluation recording complete rollout grid & digest."""
    proto = ACCEPTANCE_SPEC["rollout_protocol"]
    eval_steps = int(steps if steps is not None else proto["steps"])
    seeds = [int(s) for s in (reset_seeds if reset_seeds is not None else proto["reset_seeds"])]
    phase_cfg = PhaseRuleConfig()

    # Single-read TOCTOU-safe hash + deserialize from the exact same bytes buffer
    ckpt_path = Path(checkpoint_path)
    raw_bytes = ckpt_path.read_bytes()
    ckpt_sha256 = sha256(raw_bytes).hexdigest()
    ckpt = torch.load(io.BytesIO(raw_bytes), map_location="cpu")

    policy = ckpt["policy"].eval()
    dim_option = int(ckpt["dim_option"])
    discrete = bool(ckpt.get("discrete", False))
    skills = _signed_basis_skills(dim_option)
    basis_label = "signed_unit_basis_{}".format(2 * dim_option)

    env = make_guided_quadruped_env(
        embodiment_name=embodiment_name,
        seed=seeds[0],
        encoder=encoder,
        frame_stack=frame_stack if encoder else None,
        capture_dodont_rgb=False,
    )
    try:
        summaries: List[Dict[str, Any]] = []
        all_coords: List[np.ndarray] = []
        all_rows: List[Dict[str, Any]] = []
        for code in skills:
            coords_list, rows_list = zip(
                *(
                    _rollout_single(env, policy, code, s, eval_steps, phase_cfg)
                    for s in seeds
                )
            )
            all_coords.extend(coords_list)
            all_rows.extend(rows_list)
            summaries.append({"skill": code.tolist(), **_summarize_skill(rows_list)})
    finally:
        env.close()

    all_complete_horizon = bool(
        all(r["steps_completed"] == eval_steps for r in all_rows)
    )
    completed_rollouts = len(all_rows)
    matches_locked = bool(
        (not discrete)
        and eval_steps == int(proto["steps"])
        and seeds == list(proto["reset_seeds"])
        and dim_option == int(proto["dim_option"])
        and basis_label == str(proto["basis_skills"])
        and completed_rollouts == int(proto["expected_rollouts"])
        and all_complete_horizon
    )

    movers, distinct_pairs, distinct_count = _count_distinct_directional_skills(
        summaries, proto["min_across_skill_angle_deg"]
    )
    bins_visited = int(
        len(np.unique(np.floor(np.concatenate(all_coords, axis=0)), axis=0))
    )
    distances = np.asarray([r["net_displacement_m"] for r in all_rows], dtype=np.float64)
    upright_mean = float(np.mean([r["upright_mean"] for r in all_rows]))
    upright_final_half = float(
        np.mean([r["upright_fraction_final_half"] for r in all_rows])
    )
    fall_rate = float(np.mean([1.0 if r["fell"] else 0.0 for r in all_rows]))
    energy_proxy = float(np.mean([r["mean_action_sq_norm"] for r in all_rows]))
    startup_or_steady = float(
        np.mean(
            [
                1.0
                if ("startup" in r["attained_phases"] or "steady" in r["attained_phases"])
                else 0.0
                for r in all_rows
            ]
        )
    )

    return {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha256,
        "embodiment": embodiment_name,
        "protocol": {
            "steps": eval_steps,
            "reset_seeds": seeds,
            "dim_option": dim_option,
            "discrete": discrete,
            "basis_skills": basis_label,
            "expected_rollouts": int(len(skills) * len(seeds)),
            "completed_rollouts": completed_rollouts,
            "all_rollouts_complete_horizon": all_complete_horizon,
            "matches_locked_protocol": matches_locked,
        },
        "rollouts": completed_rollouts,
        "one_meter_bins_visited": bins_visited,
        "median_net_displacement_m": float(np.median(distances)),
        "max_net_displacement_m": float(np.max(distances)),
        "mean_upright": upright_mean,
        "mean_upright_fraction_final_half": upright_final_half,
        "fall_rate": fall_rate,
        "energy_proxy": energy_proxy,
        "startup_steady_attainment": startup_or_steady,
        "repeatable_moving_codes": movers,
        "distinct_directional_code_pairs": distinct_pairs,
        "distinct_stable_skill_count": distinct_count,
        "skills": summaries,
    }


def judge_gate1(
    metra_runs: Sequence[Dict[str, Any]],
    dodont_runs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Gate 1: Nominal Quadruped METRA vs DoDont baseline replication."""
    spec = ACCEPTANCE_SPEC["gate1"]
    reasons: List[str] = []

    _, n_m_seeds, r_m = _distinct_seed_check(metra_runs, spec["min_seeds"])
    _, n_d_seeds, r_d = _distinct_seed_check(dodont_runs, spec["min_seeds"])
    for item in r_m + r_d:
        _add_unique(reasons, item)

    for r in metra_runs:
        _validate_run_and_eval_binding(
            r, spec["embodiment"], "metra", spec["min_env_steps"], reasons
        )
    for r in dodont_runs:
        _validate_run_and_eval_binding(
            r, spec["embodiment"], "dodont", spec["min_env_steps"], reasons
        )

    all_steps = [
        s
        for s in (_measured_training_steps(r) for r in list(metra_runs) + list(dodont_runs))
        if s is not None
    ]
    min_steps = min(all_steps) if all_steps else 0

    metra_u = _safe_mean_eval_metric(metra_runs, "mean_upright_fraction_final_half")
    dodont_u = _safe_mean_eval_metric(dodont_runs, "mean_upright_fraction_final_half")
    metra_bins = _safe_mean_eval_metric(metra_runs, "one_meter_bins_visited")
    dodont_bins = _safe_mean_eval_metric(dodont_runs, "one_meter_bins_visited")

    if any(x is None for x in (metra_u, dodont_u, metra_bins, dodont_bins)):
        _add_unique(reasons, "missing_or_nonfinite_metrics")

    if reasons:
        status = STATUS_NOT_EVALUATED
    else:
        assert metra_u is not None and dodont_u is not None and metra_bins is not None and dodont_bins is not None
        upright_ok = (dodont_u >= metra_u + spec["upright_gain_min"]) or (
            dodont_u >= spec["upright_abs_min"]
        )
        cov_ok = dodont_bins >= spec["coverage_ratio_min"] * max(metra_bins, 1e-6)
        status = STATUS_PASSED if (upright_ok and cov_ok) else STATUS_FAILED
        if not upright_ok:
            _add_unique(reasons, "upright_threshold_not_met")
        if not cov_ok:
            _add_unique(reasons, "coverage_ratio_not_met")

    return {
        "gate": "Gate1_Replication",
        "status": status,
        "reasons": reasons,
        "metrics": {
            "metra_upright_final_half": metra_u,
            "dodont_upright_final_half": dodont_u,
            "metra_bins": metra_bins,
            "dodont_bins": dodont_bins,
            "min_measured_env_steps": min_steps,
            "n_metra_distinct_seeds": n_m_seeds,
            "n_dodont_distinct_seeds": n_d_seeds,
        },
    }


def _check_gate2_split(
    diag: Optional[Dict[str, Any]],
    expected_split_label: str,
) -> Tuple[bool, bool, List[str], List[str]]:
    """Strictly validate Gate 2 split identity, required counts/denominators, and thresholds."""
    spec = ACCEPTANCE_SPEC["gate2"]
    invalid: List[str] = []
    fails: List[str] = []

    if not isinstance(diag, dict):
        return False, False, ["missing_split_diagnostics"], []

    if diag.get("split_label") != expected_split_label:
        _add_unique(invalid, "wrong_or_missing_split_label")

    if not diag.get("package_sha256"):
        _add_unique(invalid, "missing_package_sha256")

    if expected_split_label == "locked_target_audit":
        present = set(diag.get("embodiments_present") or [])
        probe_embs = set((diag.get("embodiment_leakage_probe") or {}).get("embodiments") or [])
        if not ((present | probe_embs) & set(ONLINE_TARGET_EMBODIMENTS)):
            _add_unique(invalid, "missing_heldout_target_embodiments")

    ret = diag.get("retrieval")
    leak = diag.get("embodiment_leakage_probe")
    per_phase_pref = diag.get("per_phase_preference")
    if not isinstance(ret, dict) or not isinstance(leak, dict) or not isinstance(per_phase_pref, dict):
        return False, False, invalid + ["missing_required_metric_section"], []

    # Strictly REQUIRED positive denominators (never optional!)
    num_queries = ret.get("num_queries")
    if not _is_finite_number(num_queries) or int(num_queries) <= 0:
        _add_unique(invalid, "missing_or_zero_retrieval_queries")

    num_embs = leak.get("num_embodiments")
    if not _is_finite_number(num_embs) or int(num_embs) < 2:
        _add_unique(invalid, "missing_or_insufficient_probe_embodiments")

    if leak.get("probe_ran") is not True:
        _add_unique(invalid, "embodiment_probe_did_not_run")

    active_pairs = 0
    for row in per_phase_pref.values():
        if isinstance(row, dict) and row.get("active") is True:
            n_p = row.get("non_tie_pairs")
            if _is_finite_number(n_p):
                active_pairs += int(n_p)
    if active_pairs <= 0:
        _add_unique(invalid, "zero_active_preference_pairs")

    req_vals = {
        "chance_top1": ret.get("chance_top1"),
        "top1_phase_acc": ret.get("top1_phase_acc"),
        "frozen_phase_acc": diag.get("frozen_phase_acc"),
        "preference_pair_acc_active": diag.get("preference_pair_acc_active"),
        "preference_kendall_tau_active": diag.get("preference_kendall_tau_active"),
        "probe_test_acc": leak.get("probe_test_acc"),
    }
    for k, v in req_vals.items():
        if not _is_finite_number(v):
            _add_unique(invalid, "missing_or_nonfinite_" + k)

    if invalid:
        return False, False, invalid, []

    chance = float(req_vals["chance_top1"])
    top1 = float(req_vals["top1_phase_acc"])
    phase_acc = float(req_vals["frozen_phase_acc"])
    pref_acc = float(req_vals["preference_pair_acc_active"])
    pref_tau = float(req_vals["preference_kendall_tau_active"])
    probe_acc = float(req_vals["probe_test_acc"])

    min_ret = max(chance + spec["retrieval_margin_over_chance"], spec["retrieval_abs_min"])
    if top1 < min_ret:
        fails.append("retrieval_top1_below_{:.2f}".format(min_ret))
    if phase_acc < spec["phase_acc_min"]:
        fails.append("phase_acc_below_{:.2f}".format(spec["phase_acc_min"]))
    if pref_acc < spec["pref_pair_acc_min"]:
        fails.append("pref_pair_acc_below_{:.2f}".format(spec["pref_pair_acc_min"]))
    if pref_tau < spec["pref_kendall_tau_min"]:
        fails.append("pref_tau_below_{:.2f}".format(spec["pref_kendall_tau_min"]))
    if probe_acc > spec["embodiment_leakage_max"]:
        fails.append("embodiment_leakage_above_{:.2f}".format(spec["embodiment_leakage_max"]))

    return True, (len(fails) == 0), [], fails


def judge_gate2(
    source_val_diag: Optional[Dict[str, Any]],
    locked_target_diag: Optional[Dict[str, Any]],
    expected_package_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Gate 2: Shared manifold cross-embodiment transfer (independent pass on both splits)."""
    spec = ACCEPTANCE_SPEC["gate2"]
    eligibility_reasons: List[str] = []
    digest_mismatch = False

    if source_val_diag is None:
        _add_unique(eligibility_reasons, "missing_source_val_diag")
    if spec["require_both_source_val_and_locked_target"] and locked_target_diag is None:
        _add_unique(eligibility_reasons, "missing_locked_target_audit")

    # Package digest consistency across both splits and expected pinned digest
    sv_sha = source_val_diag.get("package_sha256") if isinstance(source_val_diag, dict) else None
    lt_sha = locked_target_diag.get("package_sha256") if isinstance(locked_target_diag, dict) else None
    if sv_sha and lt_sha and sv_sha != lt_sha:
        digest_mismatch = True
    if expected_package_sha256 is not None:
        if (sv_sha is not None and sv_sha != expected_package_sha256) or (
            lt_sha is not None and lt_sha != expected_package_sha256
        ):
            digest_mismatch = True

    if spec["require_human_preferences"]:
        sv_pref = source_val_diag.get("preference_source") if isinstance(source_val_diag, dict) else None
        lt_pref = locked_target_diag.get("preference_source") if isinstance(locked_target_diag, dict) else None
        if sv_pref != "human_jsonl" or (locked_target_diag is not None and lt_pref != "human_jsonl"):
            _add_unique(eligibility_reasons, "proxy_preferences_only")

    sv_valid, sv_ok, sv_inv, sv_fails = _check_gate2_split(source_val_diag, "source_val")
    lt_valid, lt_ok, lt_inv, lt_fails = _check_gate2_split(
        locked_target_diag, "locked_target_audit"
    )

    for item in sv_inv:
        _add_unique(eligibility_reasons, "source_val:" + item)
    for item in lt_inv:
        _add_unique(eligibility_reasons, "locked_target:" + item)

    reasons = list(eligibility_reasons)
    if digest_mismatch:
        _add_unique(reasons, "package_sha256_mismatch")
        status = STATUS_FAILED
    elif eligibility_reasons:
        status = STATUS_NOT_EVALUATED
    elif sv_ok and lt_ok:
        status = STATUS_PASSED
    else:
        status = STATUS_FAILED
        for item in sv_fails:
            _add_unique(reasons, "source_val:" + item)
        for item in lt_fails:
            _add_unique(reasons, "locked_target:" + item)

    return {
        "gate": "Gate2_SharedManifold",
        "status": status,
        "reasons": reasons,
        "source_val_valid_evidence": sv_valid,
        "locked_target_valid_evidence": lt_valid,
        "source_val_numeric_pass": sv_ok,
        "locked_target_numeric_pass": lt_ok,
        "source_val_failures": sv_fails,
        "locked_target_failures": lt_fails,
        "source_val": source_val_diag,
        "locked_target_audit": locked_target_diag,
    }


def _extract_measured_fallback_rate(run: Dict[str, Any]) -> Optional[float]:
    """Extract measured fallback rate; never fabricate 1.0 when routing counts are missing."""
    routed = run.get("measured_routed_transitions")
    fb = run.get("measured_fallback_transitions")
    if _is_finite_number(routed) and _is_finite_number(fb):
        if int(routed) <= 0:
            return None
        return float(int(fb) / float(int(routed)))
    fr = run.get("fallback_rate")
    if _is_finite_number(fr):
        val = float(fr)
        if 0.0 <= val <= 1.0:
            return val
    return None


def judge_gate3(
    runs_by_embodiment: Dict[str, Dict[str, Sequence[Dict[str, Any]]]],
    expected_package_sha256: str,
) -> Dict[str, Any]:
    """Gate 3: End-to-end held-out target skill discovery with pinned frozen package."""
    spec = ACCEPTANCE_SPEC["gate3"]
    reasons: List[str] = []
    passing_embodiments: List[str] = []
    per_emb: Dict[str, Any] = {}

    for emb in spec["target_embodiments"]:
        entry = runs_by_embodiment.get(emb, {})
        m_runs = list(entry.get("metra", []))
        h_runs = list(entry.get("hierarchical_dodont", []))

        _, n_m_seeds, r_m = _distinct_seed_check(m_runs, spec["min_seeds"])
        _, n_h_seeds, r_h = _distinct_seed_check(h_runs, spec["min_seeds"])
        for item in r_m + r_h:
            _add_unique(reasons, item)

        for r in m_runs:
            _validate_run_and_eval_binding(r, emb, "metra", spec["min_env_steps"], reasons)
        for r in h_runs:
            _validate_run_and_eval_binding(
                r, emb, "hierarchical_dodont", spec["min_env_steps"], reasons
            )
            if spec["require_human_preferences"] and r.get("preference_source") != "human_jsonl":
                _add_unique(reasons, "proxy_preferences_only")
            if spec["require_pinned_digest"] and not r.get("digest_pinned", False):
                _add_unique(reasons, "unpinned_package_digest")
            if r.get("package_sha256") != expected_package_sha256:
                _add_unique(reasons, "package_sha256_mismatch")

        fb_rates = [_extract_measured_fallback_rate(r) for r in h_runs]
        if not h_runs or any(fr is None for fr in fb_rates):
            _add_unique(reasons, "missing_routing_evidence")
            active_frac: Optional[float] = None
        else:
            active_frac = float(np.mean([1.0 - float(fr) for fr in fb_rates]))

        m_u = _safe_mean_eval_metric(m_runs, "mean_upright_fraction_final_half")
        h_u = _safe_mean_eval_metric(h_runs, "mean_upright_fraction_final_half")
        m_sk = _safe_mean_eval_metric(m_runs, "distinct_stable_skill_count")
        h_sk = _safe_mean_eval_metric(h_runs, "distinct_stable_skill_count")
        m_bins = _safe_mean_eval_metric(m_runs, "one_meter_bins_visited")
        h_bins = _safe_mean_eval_metric(h_runs, "one_meter_bins_visited")
        if any(x is None for x in (m_u, h_u, m_sk, h_sk, m_bins, h_bins)):
            _add_unique(reasons, "missing_or_nonfinite_metrics")
            emb_pass = False
        else:
            assert m_u is not None and h_u is not None and m_sk is not None and h_sk is not None and m_bins is not None and h_bins is not None
            emb_pass = bool(
                active_frac is not None
                and active_frac >= spec["min_active_expert_fraction"]
                and ((h_u >= m_u + spec["upright_gain_min"]) or (h_sk >= m_sk + 1.0))
                and (h_bins >= spec["coverage_ratio_min"] * max(m_bins, 1e-6))
            )
        if emb_pass:
            passing_embodiments.append(emb)
        per_emb[emb] = {
            "n_metra_distinct_seeds": n_m_seeds,
            "n_hierarchical_distinct_seeds": n_h_seeds,
            "metra_upright": m_u,
            "hierarchical_upright": h_u,
            "metra_stable_skills": m_sk,
            "hierarchical_stable_skills": h_sk,
            "metra_bins": m_bins,
            "hierarchical_bins": h_bins,
            "active_expert_fraction": active_frac,
            "numeric_pass": emb_pass,
        }

    if "package_sha256_mismatch" in reasons:
        status = STATUS_FAILED
    elif reasons:
        status = STATUS_NOT_EVALUATED
    elif len(passing_embodiments) >= spec["min_passing_embodiments"]:
        status = STATUS_PASSED
    else:
        status = STATUS_FAILED
        _add_unique(
            reasons,
            "fewer_than_{}_passing_embodiments".format(spec["min_passing_embodiments"]),
        )

    return {
        "gate": "Gate3_EndToEndHeldout",
        "status": status,
        "reasons": reasons,
        "expected_package_sha256": expected_package_sha256,
        "passing_embodiments": passing_embodiments,
        "per_embodiment": per_emb,
    }


def judge_gate4(
    runs_by_embodiment: Dict[str, Dict[str, Sequence[Dict[str, Any]]]],
) -> Dict[str, Any]:
    """Gate 4: Re-specialization across held-out embodiments."""
    spec = ACCEPTANCE_SPEC["gate4"]
    reasons: List[str] = []
    passing_embodiments: List[str] = []
    per_emb: Dict[str, Any] = {}

    for emb in spec["target_embodiments"]:
        entry = runs_by_embodiment.get(emb, {})
        m_runs = list(entry.get("metra", []))
        h_runs = list(entry.get("hierarchical_dodont", []))

        _, n_m_seeds, r_m = _distinct_seed_check(m_runs, spec["min_seeds"])
        _, n_h_seeds, r_h = _distinct_seed_check(h_runs, spec["min_seeds"])
        for item in r_m + r_h:
            _add_unique(reasons, item)

        for r in m_runs:
            _validate_run_and_eval_binding(r, emb, "metra", spec["min_env_steps"], reasons)
        for r in h_runs:
            _validate_run_and_eval_binding(
                r, emb, "hierarchical_dodont", spec["min_env_steps"], reasons
            )
            if spec["require_human_preferences"] and r.get("preference_source") != "human_jsonl":
                _add_unique(reasons, "proxy_preferences_only")

        h_skills = _safe_mean_eval_metric(h_runs, "distinct_stable_skill_count")
        h_fall = _safe_mean_eval_metric(h_runs, "fall_rate")
        h_attain = _safe_mean_eval_metric(h_runs, "startup_steady_attainment")
        h_energy = _safe_mean_eval_metric(h_runs, "energy_proxy")
        m_energy = _safe_mean_eval_metric(m_runs, "energy_proxy")
        if any(x is None for x in (h_skills, h_fall, h_attain, h_energy, m_energy)):
            _add_unique(reasons, "missing_or_nonfinite_metrics")
            emb_pass = False
        else:
            assert h_skills is not None and h_fall is not None and h_attain is not None and h_energy is not None and m_energy is not None
            emb_pass = bool(
                h_skills >= spec["min_distinct_stable_skills"]
                and h_fall <= spec["max_fall_rate"]
                and h_attain >= spec["min_startup_steady_attainment"]
                and h_energy <= spec["max_energy_ratio_vs_metra"] * max(m_energy, 1e-6)
            )
        if emb_pass:
            passing_embodiments.append(emb)
        per_emb[emb] = {
            "n_metra_distinct_seeds": n_m_seeds,
            "n_hierarchical_distinct_seeds": n_h_seeds,
            "distinct_stable_skills_mean": h_skills,
            "fall_rate_mean": h_fall,
            "startup_steady_attainment_mean": h_attain,
            "energy_proxy_mean": h_energy,
            "metra_energy_proxy_mean": m_energy,
            "numeric_pass": emb_pass,
        }

    if reasons:
        status = STATUS_NOT_EVALUATED
    elif len(passing_embodiments) >= spec["min_passing_embodiments"]:
        status = STATUS_PASSED
    else:
        status = STATUS_FAILED
        _add_unique(
            reasons,
            "fewer_than_{}_passing_embodiments".format(spec["min_passing_embodiments"]),
        )

    return {
        "gate": "Gate4_Respecialization",
        "status": status,
        "reasons": reasons,
        "passing_embodiments": passing_embodiments,
        "per_embodiment": per_emb,
    }
