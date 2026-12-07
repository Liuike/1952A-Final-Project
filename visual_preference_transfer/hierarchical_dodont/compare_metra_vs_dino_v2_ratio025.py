"""Generate publication-quality graphs and side-by-side videos comparing
2M Normalized Vanilla METRA vs. DINOv2 v2 (dimensionless ratio rho=0.25).
"""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

import imageio.v2 as imageio  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import get_data_path  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
import torch  # noqa: E402

from hierarchical_dodont.behavior_reward import extract_torso_snapshot  # noqa: E402
from hierarchical_dodont.dino_scorer import (  # noqa: E402
    DINO_RENDER_SIZE,
    DINO_VITS14_EXPECTED_SHA256,
    load_dino_scorer,
)
from hierarchical_dodont.evaluate_behavior_transfer import (  # noqa: E402
    DEFAULT_ACTION_REPEAT,
    DEFAULT_STEPS,
    _load_policy_checkpoint_with_meta,
    _resolve_eval_policy_context,
    _rollout_substep_eval,
    generate_skill_bank,
)


DINO_V2_HEAD_SHA256 = "3e39beec75c3e962728f40676c504879129667f076e48ea3f62ec95a6736a0df"

CAMERAS = {
    "quad_nominal": "y",
    "quad_target_long_light": "y",
    "cheetah": "side",
}
FRAME_LAGS = {
    "quad_nominal": 1,
    "quad_target_long_light": 1,
    "cheetah": 2,
}
EMB_ORDER = ("quad_nominal", "quad_target_long_light", "cheetah")
EMB_LABELS = {
    "quad_nominal": "Quadruped\n(Source Nominal)",
    "quad_target_long_light": "Quadruped\n(Unseen Long-Light)",
    "cheetah": "Cheetah\n(Cross-Embodiment)",
}
EMB_SHORT = {
    "quad_nominal": "Quadruped (Nominal)",
    "quad_target_long_light": "Quadruped (Long-Light)",
    "cheetah": "Cheetah (Side-View)",
}
BASELINE_COND_KEYS = {
    "quad_nominal": "quad_nominal_cont_d4",
    "quad_target_long_light": "quad_target_long_light_cont_d4",
    "cheetah": "cheetah_cont_d4",
}

WIDTH, HEIGHT = 400, 272
HEADER_H = 60
FOOTER_H = 48
GAP = 10


def _load_summary_and_logs(
    baseline_summary_path: Path,
    dino_logs_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, np.ndarray]]]]:
    baseline_doc = json.loads(baseline_summary_path.read_text(encoding="utf-8"))
    by_emb: Dict[str, List[Dict[str, Any]]] = {e: [] for e in EMB_ORDER}
    curves: Dict[str, List[Dict[str, np.ndarray]]] = {e: [] for e in EMB_ORDER}

    for run_dir in sorted(dino_logs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        mpath = run_dir / "run_manifest.json"
        epath = run_dir / "behavior_eval.json"
        ppath = run_dir / "progress.csv"
        if not mpath.is_file() or not epath.is_file():
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        ev = json.loads(epath.read_text(encoding="utf-8"))
        emb = str(m["embodiment"])
        if emb not in by_emb:
            continue
        by_emb[emb].append(
            {
                "seed": int(m["seed"]),
                "run_name": run_dir.name,
                "measured_train_transitions": int(m["measured_train_transitions"]),
                "behavior_scaling_mode": str(m["behavior_scaling_mode"]),
                "behavior_ratio": float(m["behavior_ratio"]),
                "behavior_ratio_momentum": float(m["behavior_ratio_momentum"]),
                "mean_effective_behavior_lambda": float(m["mean_effective_behavior_lambda"]),
                "final_effective_behavior_lambda": float(m["final_effective_behavior_lambda"]),
                "final_ema_raw_reward_std": float(m["final_ema_raw_reward_std"]),
                "final_ema_behavior_score_std": float(m["final_ema_behavior_score_std"]),
                "behavior_ratio_updates": int(m["behavior_ratio_updates"]),
                "primary_locomotion_mean": float(ev["primary_locomotion_mean"]),
                "upright_gated_score_mean": float(ev["upright_gated_score_mean"]),
                "upright_final_half_frac": float(ev["upright_final_half_frac"]),
                "upright_mean": float(ev["upright_mean"]),
                "net_displacement_m": float(ev["net_displacement_m"]),
                "endpoint_spread_median": float(ev["endpoint_spread_median"]),
                "native_dmc_reward_mean": float(ev["native_dmc_reward_mean"]),
            }
        )
        if ppath.is_file():
            cols: Dict[str, List[float]] = {
                "steps": [],
                "eff_lam": [],
                "std_ratio": [],
                "b_score": [],
                "dino_static": [],
                "dino_motion": [],
            }
            with ppath.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        st = float(row.get("TotalEnvSteps", ""))
                        lam = float(row.get("TrainSp/GuidedMETRA/EffectiveBehaviorLambda", ""))
                        sr = float(row.get("TrainSp/GuidedMETRA/BehaviorBonusToRawStdRatio", ""))
                        bs = float(row.get("TrainSp/GuidedMETRA/BehaviorScoreMean", ""))
                        ds = float(row.get("TrainSp/GuidedMETRA/DinoStaticMean", ""))
                        dm = float(row.get("TrainSp/GuidedMETRA/DinoMotionMean", ""))
                    except ValueError:
                        continue
                    cols["steps"].append(st / 1e6)
                    cols["eff_lam"].append(lam)
                    cols["std_ratio"].append(sr)
                    cols["b_score"].append(bs)
                    cols["dino_static"].append(ds)
                    cols["dino_motion"].append(dm)
            curves[emb].append({k: np.asarray(v, dtype=np.float64) for k, v in cols.items()})

    summary: Dict[str, Any] = {
        "cohort": "DinoV2Ratio025-Norm2M",
        "baseline_cohort": "MetraStateNorm-2M",
        "dino_head_sha256": DINO_V2_HEAD_SHA256,
        "behavior_ratio": 0.25,
        "behavior_ratio_momentum": 0.005,
        "per_embodiment": {},
    }
    for emb in EMB_ORDER:
        bl = baseline_doc["per_condition"][BASELINE_COND_KEYS[emb]]
        dn_rows = sorted(by_emb[emb], key=lambda r: r["seed"])
        bl_rows = sorted(bl["per_seed"], key=lambda r: int(r["seed"]))

        def _agg(rows: List[Dict[str, Any]], key: str) -> Dict[str, float]:
            vals = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
            return {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=0)),
                "per_seed": [float(v) for v in vals],
            }

        metrics_out: Dict[str, Any] = {}
        for k in (
            "primary_locomotion_mean",
            "upright_final_half_frac",
            "upright_mean",
            "net_displacement_m",
            "endpoint_spread_median",
            "native_dmc_reward_mean",
        ):
            b_a = _agg(bl_rows, k)
            d_a = _agg(dn_rows, k)
            delta = d_a["mean"] - b_a["mean"]
            rel_pct = (100.0 * delta / abs(b_a["mean"])) if abs(b_a["mean"]) > 1e-12 else 0.0
            metrics_out[k] = {
                "metra_norm2m": b_a,
                "dino_v2_ratio025": d_a,
                "delta": float(delta),
                "rel_change_pct": float(rel_pct),
            }
        summary["per_embodiment"][emb] = {
            "n_seeds": len(dn_rows),
            "metrics": metrics_out,
            "mean_effective_behavior_lambda": _agg(dn_rows, "mean_effective_behavior_lambda"),
            "final_effective_behavior_lambda": _agg(dn_rows, "final_effective_behavior_lambda"),
            "per_seed_runs": dn_rows,
        }
    return summary, curves


def _plot_metrics_comparison(summary: Dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    panels = [
        ("primary_locomotion_mean", "Primary Locomotion Score", 1.0, (0.0, 0.96), "{:.2f}"),
        ("upright_final_half_frac", "Upright Final-Half (%)", 100.0, (0.0, 114.0), "{:.0f}%"),
        ("net_displacement_m", "Mean Net Displacement (m)", 1.0, (0.0, 24.5), "{:.1f}m"),
        ("endpoint_spread_median", "Skill Endpoint Spread (m)", 1.0, (0.0, 28.5), "{:.1f}m"),
    ]

    x = np.arange(len(EMB_ORDER))
    w = 0.34
    c_bl = "#64748B"
    c_dn = "#0F766E"
    c_bl_dot = "#334155"
    c_dn_dot = "#064E3B"

    for ax, (mkey, title, scale, ylim, fmt) in zip(axes.flat, panels):
        ax.set_facecolor("#F8FAFC")
        ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.55, color="#CBD5E1", zorder=0)
        ax.set_axisbelow(True)

        bl_means, bl_stds, dn_means, dn_stds = [], [], [], []
        for idx, emb in enumerate(EMB_ORDER):
            info = summary["per_embodiment"][emb]["metrics"][mkey]
            bm = info["metra_norm2m"]["mean"] * scale
            bs = info["metra_norm2m"]["std"] * scale
            dm = info["dino_v2_ratio025"]["mean"] * scale
            ds = info["dino_v2_ratio025"]["std"] * scale
            bl_means.append(bm)
            bl_stds.append(bs)
            dn_means.append(dm)
            dn_stds.append(ds)

            # Plot individual seeds
            offsets = (-0.06, 0.0, 0.06)
            for s_i, val in enumerate(info["metra_norm2m"]["per_seed"]):
                ax.scatter(
                    x[idx] - w / 2 + offsets[s_i % 3],
                    val * scale,
                    color=c_bl_dot,
                    s=26,
                    zorder=5,
                    edgecolors="#FFFFFF",
                    linewidths=0.6,
                )
            for s_i, val in enumerate(info["dino_v2_ratio025"]["per_seed"]):
                ax.scatter(
                    x[idx] + w / 2 + offsets[s_i % 3],
                    val * scale,
                    color=c_dn_dot,
                    s=26,
                    zorder=5,
                    edgecolors="#FFFFFF",
                    linewidths=0.6,
                )

        b1 = ax.bar(
            x - w / 2,
            bl_means,
            width=w,
            yerr=bl_stds,
            capsize=4,
            color=c_bl,
            alpha=0.88,
            edgecolor="#334155",
            linewidth=0.8,
            label="Vanilla METRA (2M Norm)",
            zorder=3,
            error_kw={"ecolor": "#1E293B", "elinewidth": 1.1},
        )
        b2 = ax.bar(
            x + w / 2,
            dn_means,
            width=w,
            yerr=dn_stds,
            capsize=4,
            color=c_dn,
            alpha=0.92,
            edgecolor="#064E3B",
            linewidth=0.8,
            label="DINOv2 v2 (rho=0.25, 2M Norm)",
            zorder=3,
            error_kw={"ecolor": "#064E3B", "elinewidth": 1.1},
        )

        # Annotate bar values and relative gain
        for idx, emb in enumerate(EMB_ORDER):
            info = summary["per_embodiment"][emb]["metrics"][mkey]
            bm, bs = bl_means[idx], bl_stds[idx]
            dm, ds = dn_means[idx], dn_stds[idx]
            bl_top = max(bm + bs, max(info["metra_norm2m"]["per_seed"]) * scale)
            dn_top = max(dm + ds, max(info["dino_v2_ratio025"]["per_seed"]) * scale)
            pad = 0.025 * (ylim[1] - ylim[0])
            ax.text(
                x[idx] - w / 2,
                bl_top + pad * 0.45,
                fmt.format(bm),
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#334155",
                fontweight="bold",
            )
            delta_str = "{:+.0f}%".format(info["rel_change_pct"])
            if mkey == "upright_final_half_frac":
                delta_str = "{:+.1f}pp".format(dm - bm)
            ax.text(
                x[idx] + w / 2,
                dn_top + pad * 0.45,
                "{}\n({})".format(fmt.format(dm), delta_str),
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#065F46" if dm >= bm else "#9A3412",
                fontweight="bold",
            )

        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0F172A", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([EMB_LABELS[e] for e in EMB_ORDER], fontsize=9.2, color="#1E293B")
        ax.set_ylim(*ylim)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=10,
    )
    fig.suptitle(
        "Zero-Shot Visual Preference Transfer: Vanilla METRA vs. DINOv2 v2 (rho = 0.25, 2M Normalized Steps, 3 Seeds)",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_training_dynamics(
    curves: Dict[str, List[Dict[str, np.ndarray]]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    colors = {
        "quad_nominal": "#2563EB",
        "quad_target_long_light": "#0F766E",
        "cheetah": "#D97706",
    }

    grid_x = np.linspace(0.02, 2.0, 200)

    def _interp_band(emb: str, key: str) -> Tuple[np.ndarray, np.ndarray]:
        ys = []
        for c in curves[emb]:
            if len(c["steps"]) < 2:
                continue
            ys.append(np.interp(grid_x, c["steps"], c[key]))
        arr = np.vstack(ys)
        return arr.mean(axis=0), arr.std(axis=0, ddof=0)

    specs = [
        ("eff_lam", "Auto-Scaled Effective Weight (lambda_eff)", "lambda_eff", None),
        ("std_ratio", "Realized SAC Signal Ratio: std(bonus) / std(r_METRA)", "Std Ratio", 0.25),
        ("b_score", "Online DINOv2 v2 Preference Score (Mean s_t)", "Mean s_t", 0.0),
    ]

    for ax, (key, title, ylabel, ref_y) in zip(axes, specs):
        ax.set_facecolor("#F8FAFC")
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.55, color="#CBD5E1")
        for emb in EMB_ORDER:
            mean_y, std_y = _interp_band(emb, key)
            ax.plot(
                grid_x,
                mean_y,
                color=colors[emb],
                linewidth=2.0,
                label=EMB_SHORT[emb],
            )
            ax.fill_between(
                grid_x,
                mean_y - std_y,
                mean_y + std_y,
                color=colors[emb],
                alpha=0.16,
            )
        if ref_y is not None:
            ref_lbl = "Target rho = 0.25" if key == "std_ratio" else "Neutral (s_t = 0)"
            ax.axhline(
                ref_y,
                color="#1E293B",
                linestyle="--",
                linewidth=1.2,
                alpha=0.8,
                label=ref_lbl,
            )
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)
        ax.set_xlabel("Environment Transitions (Millions)", fontsize=9.5, color="#1E293B")
        ax.set_ylabel(ylabel, fontsize=9.5, color="#1E293B")
        ax.set_xlim(0.0, 2.02)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[1].set_ylim(0.10, 0.36)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=9.8,
    )
    fig.suptitle(
        "Dimensionless EMA Std Scaling Dynamics Over 2M Steps (Mean +/- Std Across 3 Seeds)",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.86))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _load_run_policy(
    run_dir: Path,
) -> Tuple[Any, int, bool, Optional[np.ndarray], Optional[np.ndarray], float]:
    mpath = run_dir / "run_manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file() else {}
    ckpt_path = run_dir / "option_policy_final.pt"
    exp_sha = (manifest.get("checkpoint_sha256s") or {}).get("option_policy_final.pt")
    policy, dim_opt, _sha, ckpt_meta = _load_policy_checkpoint_with_meta(
        ckpt_path, expected_sha256=exp_sha
    )
    disc, mean, std, eps, _norm_sha = _resolve_eval_policy_context(
        ckpt_meta=ckpt_meta,
        manifest=manifest,
        obs_mean=None,
        obs_std=None,
        obs_norm_eps=1e-8,
        discrete=None,
    )
    return policy, dim_opt, disc, mean, std, eps


def _select_representative_skills(
    target: str,
    policy: Any,
    skill_bank: np.ndarray,
    *,
    obs_mean: Optional[np.ndarray],
    obs_std: Optional[np.ndarray],
    obs_norm_eps: float,
    reset_seed: int = 101,
    steps: int = DEFAULT_STEPS,
) -> List[Tuple[str, int]]:
    """Select Best (#1), Median (#16), and Lower-Quartile (#24) skills by primary locomotion."""
    scored: List[Tuple[float, int]] = []
    for idx in range(len(skill_bank)):
        m = _rollout_substep_eval(
            target_name=target,
            policy=policy,
            skill=skill_bank[idx],
            reset_seed=reset_seed,
            steps=steps,
            action_repeat=DEFAULT_ACTION_REPEAT,
            obs_mean=obs_mean,
            obs_std=obs_std,
            obs_norm_eps=obs_norm_eps,
        )
        scored.append((float(m["primary_locomotion_mean"]), int(idx)))
    scored.sort(key=lambda t: t[0], reverse=True)
    n = len(scored)
    return [
        ("Best (#1/32)", scored[0][1]),
        ("Median (#16/32)", scored[n // 2][1]),
        ("Lower-Q (#24/32)", scored[(3 * n) // 4][1]),
    ]


def _capture_and_score_rollout(
    target: str,
    policy: Any,
    skill: np.ndarray,
    *,
    obs_mean: Optional[np.ndarray],
    obs_std: Optional[np.ndarray],
    obs_norm_eps: float,
    scorer: Any,
    device: torch.device,
    reset_seed: int = 101,
    steps: int = DEFAULT_STEPS,
) -> Dict[str, Any]:
    cam = CAMERAS[target]
    lag = FRAME_LAGS[target]
    display_frames: List[np.ndarray] = []
    dino_frames: List[np.ndarray] = []
    times: List[float] = []
    uprights: List[float] = []
    disps: List[float] = []
    start_com: List[np.ndarray] = []

    def on_frame(physics: Any) -> None:
        display_frames.append(
            np.ascontiguousarray(
                physics.render(height=HEIGHT, width=WIDTH, camera_id=cam), dtype=np.uint8
            )
        )
        dino_frames.append(
            np.ascontiguousarray(
                physics.render(height=DINO_RENDER_SIZE, width=DINO_RENDER_SIZE, camera_id=cam),
                dtype=np.uint8,
            )
        )
        times.append(float(physics.time()))
        com_xy, up = extract_torso_snapshot(physics)
        if not start_com:
            start_com.append(com_xy.copy())
        uprights.append(float(up))
        disps.append(float(np.linalg.norm(com_xy - start_com[0])))

    phys_metrics = _rollout_substep_eval(
        target_name=target,
        policy=policy,
        skill=skill,
        reset_seed=reset_seed,
        steps=steps,
        action_repeat=DEFAULT_ACTION_REPEAT,
        obs_mean=obs_mean,
        obs_std=obs_std,
        obs_norm_eps=obs_norm_eps,
        on_frame=on_frame,
    )

    dino_arr = np.stack(dino_frames, axis=0)
    n_frames = len(dino_arr)
    cls_all, patch_all = scorer.extract_embeddings(dino_arr, device=device, batch_size=64)
    prev_idx = torch.arange(0, n_frames - lag, dtype=torch.long, device=device)
    curr_idx = torch.arange(lag, n_frames, dtype=torch.long, device=device)
    scores, probs, u_st, u_mo, u_mo_g = scorer.score_embedding_pairs(
        cls_all, patch_all, prev_idx, curr_idx
    )

    pad = np.zeros(lag, dtype=np.float32)
    dt = times[1] - times[0] if len(times) > 1 else 0.04
    fps = round(1.0 / max(dt, 1e-6), 4)
    return {
        "display_frames": display_frames,
        "fps": fps,
        "times": np.asarray(times, dtype=np.float32),
        "uprights": np.asarray(uprights, dtype=np.float32),
        "disps": np.asarray(disps, dtype=np.float32),
        "dino_score": np.concatenate([pad, scores]),
        "dino_u_st": np.concatenate([pad, u_st]),
        "dino_u_mo": np.concatenate([pad, u_mo]),
        "dino_score_mean": float(np.mean(scores)),
        "phys_metrics": phys_metrics,
    }


def _score_color(val: float) -> str:
    if val >= 0.20:
        return "#4CE08A"
    if val >= -0.10:
        return "#F5C259"
    return "#FF6B6B"


def _render_side_by_side_video(
    left_label: str,
    left_rollouts: List[Tuple[str, int, Dict[str, Any]]],
    right_label: str,
    right_rollouts: List[Tuple[str, int, Dict[str, Any]]],
    target: str,
    reset_seed: int,
    mp4_path: Path,
    gif_path: Path,
) -> None:
    font_dir = Path(get_data_path()) / "fonts" / "ttf"
    title_font = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), 15)
    sub_font = ImageFont.truetype(str(font_dir / "DejaVuSans.ttf"), 12)
    hud_font = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), 12)

    total_w = 2 * WIDTH + GAP
    total_h = HEADER_H + HEIGHT + FOOTER_H
    fps = left_rollouts[0][2]["fps"]
    gif_stride = 2 if fps <= 30 else 3
    gif_frames: List[np.ndarray] = []

    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=str(mp4_path.parent)) as tmp:
        tmp_mp4 = Path(tmp) / "out.mp4"
        with imageio.get_writer(
            str(tmp_mp4), fps=fps, codec="libx264", macro_block_size=1
        ) as writer:
            for k in range(len(left_rollouts)):
                rank_lbl, l_sid, l_r = left_rollouts[k]
                _r_lbl, r_sid, r_r = right_rollouts[k]
                max_len = max(len(l_r["display_frames"]), len(r_r["display_frames"]))

                bg = Image.new("RGB", (total_w, total_h), "#0F172A")
                draw_bg = ImageDraw.Draw(bg)
                draw_bg.text(
                    (12, 8),
                    "{}  |  Skill {}  (opt {:02d} vs opt {:02d})  |  seed 0  |  reset {}".format(
                        EMB_SHORT[target], rank_lbl, l_sid, r_sid, reset_seed
                    ),
                    font=sub_font,
                    fill="#94A3B8",
                )
                draw_bg.text((12, 32), left_label, font=title_font, fill="#E2E8F0")
                draw_bg.text((WIDTH + GAP + 12, 32), right_label, font=title_font, fill="#5EEAD4")

                for f_idx in range(max_len):
                    canvas = bg.copy()
                    draw = ImageDraw.Draw(canvas)
                    draw.text(
                        (total_w - 68, 8),
                        "{:5.2f} s".format(f_idx / fps),
                        font=sub_font,
                        fill="#CBD5E1",
                    )
                    for p_idx, r in enumerate((l_r, r_r)):
                        idx = min(f_idx, len(r["display_frames"]) - 1)
                        x0 = p_idx * (WIDTH + GAP)
                        canvas.paste(Image.fromarray(r["display_frames"][idx]), (x0, HEADER_H))

                        s_val = float(r["dino_score"][idx])
                        st_val = float(r["dino_u_st"][idx])
                        mo_val = float(r["dino_u_mo"][idx])
                        disp_val = float(r["disps"][idx])
                        up_val = float(r["uprights"][idx])
                        up_tag = "UP" if up_val >= 0.7 else "TILT/FALL"
                        y1 = HEADER_H + HEIGHT + 6
                        y2 = HEADER_H + HEIGHT + 26
                        draw.text(
                            (x0 + 10, y1),
                            "DINOv2 s={:+.2f}   (u_st={:+.2f}, u_mo={:+.2f})".format(
                                s_val, st_val, mo_val
                            ),
                            font=hud_font,
                            fill=_score_color(s_val),
                        )
                        draw.text(
                            (x0 + 10, y2),
                            "disp={:5.2f}m   up={:+.2f} ({})   prim={:.2f}".format(
                                disp_val,
                                up_val,
                                up_tag,
                                float(r["phys_metrics"]["primary_locomotion_mean"]),
                            ),
                            font=sub_font,
                            fill="#CBD5E1",
                        )

                    frame_np = np.asarray(canvas, dtype=np.uint8)
                    writer.append_data(frame_np)
                    if f_idx % gif_stride == 0:
                        gif_frames.append(frame_np)
        os.replace(str(tmp_mp4), str(mp4_path))

    gif_fps = max(1.0, fps / float(gif_stride))
    imageio.mimsave(str(gif_path), gif_frames, duration=1.0 / gif_fps, loop=0)


def _render_filmstrip(
    median_pairs: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 6, figsize=(16.5, 7.6), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    fracs = (0.20, 0.55, 0.90)
    for row_idx, emb in enumerate(EMB_ORDER):
        l_r, r_r = median_pairs[emb]
        for col_offset, (r_data, method_lbl, border_col) in enumerate(
            (
                (l_r, "Vanilla METRA", "#64748B"),
                (r_r, "DINOv2 v2 (rho=0.25)", "#0F766E"),
            )
        ):
            frames = r_data["display_frames"]
            n_f = len(frames)
            for t_i, frac in enumerate(fracs):
                col_idx = col_offset * 3 + t_i
                ax = axes[row_idx, col_idx]
                f_i = min(n_f - 1, int(round(frac * (n_f - 1))))
                ax.imshow(frames[f_i])
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor(border_col)
                    spine.set_linewidth(2.2)
                t_sec = float(r_data["times"][f_i])
                s_val = float(r_data["dino_score"][f_i])
                disp_v = float(r_data["disps"][f_i])
                up_v = float(r_data["uprights"][f_i])
                if row_idx == 0:
                    ax.set_title(
                        "{}  (t={:.1f}s)".format(method_lbl, t_sec),
                        fontsize=9.2,
                        fontweight="bold",
                        color=border_col,
                        pad=5,
                    )
                else:
                    ax.set_title("t={:.1f}s".format(t_sec), fontsize=8.5, color="#334155", pad=3)
                ax.set_xlabel(
                    "s={:+.2f} | d={:.1f}m | up={:.2f}".format(s_val, disp_v, up_v),
                    fontsize=8.0,
                    color="#1E293B",
                    labelpad=3,
                )
        axes[row_idx, 0].set_ylabel(
            EMB_SHORT[emb], fontsize=10.0, fontweight="bold", color="#0F172A", labelpad=8
        )

    fig.suptitle(
        "Visual Rollout Filmstrip (Seed 0, Median Skill #16/32): Vanilla METRA (Left) vs. DINOv2 v2 rho=0.25 (Right)",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache_dir",
        type=Path,
        default=_THIS_DIR / "artifacts" / "comparison_cache",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=_THIS_DIR / "artifacts" / "oscar_results",
    )
    parser.add_argument("--reset_seed", type=int, default=101)
    parser.add_argument("--skip_videos", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 4))

    baseline_summary_path = args.out_dir / "metra_state_norm_summary_MetraStateNorm-2M.json"
    dino_logs_dir = args.cache_dir / "dino_v2_ratio025_all_logs"
    summary, curves = _load_summary_and_logs(baseline_summary_path, dino_logs_dir)

    summary_out = args.out_dir / "dino_v2_ratio025_norm2m_summary.json"
    summary_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("Wrote summary:", summary_out, flush=True)

    fig_metrics = args.out_dir / "figures" / "metra_vs_dino_v2_ratio025_metrics.png"
    _plot_metrics_comparison(summary, fig_metrics)
    print("Wrote metrics figure:", fig_metrics, flush=True)

    fig_dyn = args.out_dir / "figures" / "dino_v2_ratio025_training_dynamics.png"
    _plot_training_dynamics(curves, fig_dyn)
    print("Wrote training dynamics figure:", fig_dyn, flush=True)

    if args.skip_videos:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorer, _hsha, _bsha, _meta = load_dino_scorer(
        args.cache_dir / "dino_v2" / "dino_head.pt",
        backbone_path=args.cache_dir / "dino" / "dinov2_vits14_pretrain.pth",
        expected_head_sha256=DINO_V2_HEAD_SHA256,
        expected_backbone_sha256=DINO_VITS14_EXPECTED_SHA256,
        device=device,
    )

    run_pairs = {
        "quad_nominal": (
            args.cache_dir / "new_quad_nominal",
            args.cache_dir / "dino_v2_ratio025_quad_nominal",
        ),
        "quad_target_long_light": (
            args.cache_dir / "new_quad_target",
            args.cache_dir / "dino_v2_ratio025_quad_target",
        ),
        "cheetah": (
            args.cache_dir / "new_cheetah_cont",
            args.cache_dir / "dino_v2_ratio025_cheetah",
        ),
    }

    median_pairs: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    for emb in EMB_ORDER:
        bl_dir, dn_dir = run_pairs[emb]
        print(f"Rendering {emb} (Vanilla METRA vs DINOv2 v2 rho=0.25)...", flush=True)
        bl_pol, dim_opt, disc, bl_m, bl_s, bl_e = _load_run_policy(bl_dir)
        dn_pol, _d2, _disc2, dn_m, dn_s, dn_e = _load_run_policy(dn_dir)
        skill_bank = generate_skill_bank(num_skills=32, dim_option=dim_opt, seed=0)

        bl_picks = _select_representative_skills(
            emb, bl_pol, skill_bank, obs_mean=bl_m, obs_std=bl_s, obs_norm_eps=bl_e, reset_seed=args.reset_seed
        )
        dn_picks = _select_representative_skills(
            emb, dn_pol, skill_bank, obs_mean=dn_m, obs_std=dn_s, obs_norm_eps=dn_e, reset_seed=args.reset_seed
        )

        bl_rollouts: List[Tuple[str, int, Dict[str, Any]]] = []
        dn_rollouts: List[Tuple[str, int, Dict[str, Any]]] = []
        for (rank_lbl, bl_sid), (_rl2, dn_sid) in zip(bl_picks, dn_picks):
            bl_r = _capture_and_score_rollout(
                emb,
                bl_pol,
                skill_bank[bl_sid],
                obs_mean=bl_m,
                obs_std=bl_s,
                obs_norm_eps=bl_e,
                scorer=scorer,
                device=device,
                reset_seed=args.reset_seed,
            )
            dn_r = _capture_and_score_rollout(
                emb,
                dn_pol,
                skill_bank[dn_sid],
                obs_mean=dn_m,
                obs_std=dn_s,
                obs_norm_eps=dn_e,
                scorer=scorer,
                device=device,
                reset_seed=args.reset_seed,
            )
            bl_rollouts.append((rank_lbl, bl_sid, bl_r))
            dn_rollouts.append((rank_lbl, dn_sid, dn_r))
            print(
                f"  {emb} {rank_lbl}: BL(opt {bl_sid:02d}) prim={bl_r['phys_metrics']['primary_locomotion_mean']:.3f} "
                f"s={bl_r['dino_score_mean']:+.3f} vs DINOv2(opt {dn_sid:02d}) "
                f"prim={dn_r['phys_metrics']['primary_locomotion_mean']:.3f} s={dn_r['dino_score_mean']:+.3f}",
                flush=True,
            )

        median_pairs[emb] = (bl_rollouts[1][2], dn_rollouts[1][2])
        vid_stem = f"compare_norm2m_vs_dino_v2_ratio025_{emb}"
        mp4_path = args.out_dir / "skill_videos" / f"{vid_stem}.mp4"
        gif_path = args.out_dir / "skill_videos" / f"{vid_stem}.gif"
        _render_side_by_side_video(
            left_label="Vanilla METRA (2M Norm)",
            left_rollouts=bl_rollouts,
            right_label="DINOv2 v2 (rho=0.25, 2M Norm)",
            right_rollouts=dn_rollouts,
            target=emb,
            reset_seed=args.reset_seed,
            mp4_path=mp4_path,
            gif_path=gif_path,
        )
        print(f"Wrote {mp4_path} and {gif_path}", flush=True)

    filmstrip_path = args.out_dir / "figures" / "metra_vs_dino_v2_ratio025_filmstrip.png"
    _render_filmstrip(median_pairs, filmstrip_path)
    print("Wrote filmstrip:", filmstrip_path, flush=True)


if __name__ == "__main__":
    main()
