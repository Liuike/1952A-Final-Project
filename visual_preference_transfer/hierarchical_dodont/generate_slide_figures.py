"""Generate slide-ready figures including the 3-way FrameDiff control and method diagram."""

import csv
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


_THIS_DIR = Path(__file__).resolve().parent
_CACHE_DIR = _THIS_DIR / "artifacts" / "comparison_cache"
_RES_DIR = _THIS_DIR / "artifacts" / "oscar_results"
_FIG_DIR = _RES_DIR / "figures"


def _load_progress_curves(logs_dir: Path, filter_emb: str = None) -> List[Dict[str, np.ndarray]]:
    out = []
    for run_dir in sorted(logs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        mpath = run_dir / "run_manifest.json"
        ppath = run_dir / "progress.csv"
        if not mpath.is_file() or not ppath.is_file():
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        if filter_emb is not None and m.get("embodiment") != filter_emb:
            continue
        cols = {"steps": [], "eff_lam": [], "std_ratio": [], "b_score": []}
        with ppath.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    cols["steps"].append(float(row["TotalEnvSteps"]) / 1e6)
                    cols["eff_lam"].append(float(row["TrainSp/GuidedMETRA/EffectiveBehaviorLambda"]))
                    cols["std_ratio"].append(float(row["TrainSp/GuidedMETRA/BehaviorBonusToRawStdRatio"]))
                    cols["b_score"].append(float(row["TrainSp/GuidedMETRA/BehaviorScoreMean"]))
                except (KeyError, ValueError):
                    continue
        if len(cols["steps"]) >= 2:
            out.append({k: np.asarray(v, dtype=np.float64) for k, v in cols.items()})
    return out


def _load_framediff_evals(fd_dir: Path) -> Dict[str, Any]:
    rows = []
    for run_dir in sorted(fd_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        m = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        ev = json.loads((run_dir / "behavior_eval.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "seed": int(m["seed"]),
                "primary_locomotion_mean": float(ev["primary_locomotion_mean"]),
                "upright_final_half_frac": float(ev["upright_final_half_frac"]),
                "upright_mean": float(ev["upright_mean"]),
                "net_displacement_m": float(ev["net_displacement_m"]),
                "endpoint_spread_median": float(ev["endpoint_spread_median"]),
                "native_dmc_reward_mean": float(ev["native_dmc_reward_mean"]),
                "mean_effective_behavior_lambda": float(m["mean_effective_behavior_lambda"]),
                "final_effective_behavior_lambda": float(m["final_effective_behavior_lambda"]),
            }
        )
    rows.sort(key=lambda r: r["seed"])
    agg = {}
    for k in (
        "primary_locomotion_mean",
        "upright_final_half_frac",
        "upright_mean",
        "net_displacement_m",
        "endpoint_spread_median",
        "native_dmc_reward_mean",
    ):
        vals = np.asarray([r[k] for r in rows], dtype=np.float64)
        agg[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0)), "per_seed": vals.tolist()}
    return agg


def plot_3way_metrics(dino_summary: Dict[str, Any], fd_agg: Dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.6), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")

    embs = ("quad_nominal", "quad_target_long_light", "cheetah")
    emb_labels = [
        "Quadruped\n(Source Nominal)",
        "Quadruped\n(Unseen Long-Light)",
        "Cheetah\n(Cross-Topology)",
    ]
    panels = [
        ("primary_locomotion_mean", "Primary Locomotion Score", 1.0, (0.0, 0.98), "{:.2f}"),
        ("upright_final_half_frac", "Upright Final-Half (%)", 100.0, (0.0, 118.0), "{:.0f}%"),
        ("net_displacement_m", "Mean Net Displacement (m)", 1.0, (0.0, 25.0), "{:.1f}m"),
        ("endpoint_spread_median", "Endpoint Dispersion (m)", 1.0, (0.0, 30.5), "{:.1f}m"),
    ]

    c_bl, c_fd, c_dn = "#64748B", "#D97706", "#0F766E"
    dot_bl, dot_fd, dot_dn = "#334155", "#92400E", "#064E3B"

    # x-centers for the 3 embodiment groups (wider middle group for 3 bars)
    centers = [0.0, 1.15, 2.30]
    w = 0.25

    for ax, (mkey, title, scale, ylim, fmt) in zip(axes.flat, panels):
        ax.set_facecolor("#F8FAFC")
        ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.55, color="#CBD5E1", zorder=0)
        ax.set_axisbelow(True)
        pad = 0.025 * (ylim[1] - ylim[0])

        for g_idx, emb in enumerate(embs):
            cx = centers[g_idx]
            info = dino_summary["per_embodiment"][emb]["metrics"][mkey]
            bl_d = info["metra_norm2m"]
            dn_d = info["dino_v2_ratio025"]

            if emb == "quad_target_long_light":
                items = [
                    (cx - w, bl_d, c_bl, dot_bl, "#334155", "Vanilla METRA (2M Norm)" if g_idx == 1 else None, False),
                    (cx, fd_agg[mkey], c_fd, dot_fd, "#92400E", "FrameDiff CNN (rho=0.25)" if g_idx == 1 else None, False),
                    (cx + w, dn_d, c_dn, dot_dn, "#065F46", "DINOv2 v2 (rho=0.25, Ours)" if g_idx == 1 else None, True),
                ]
            else:
                items = [
                    (cx - w * 0.55, bl_d, c_bl, dot_bl, "#334155", None, False),
                    (cx + w * 0.55, dn_d, c_dn, dot_dn, "#065F46", None, True),
                ]

            for xpos, dat, col, dcol, tcol, lbl, is_ours in items:
                mean_v = dat["mean"] * scale
                std_v = dat["std"] * scale
                seeds_v = [v * scale for v in dat["per_seed"]]
                ax.bar(
                    xpos,
                    mean_v,
                    width=w * 0.92,
                    yerr=std_v,
                    capsize=3.5,
                    color=col,
                    alpha=0.90,
                    edgecolor="#1E293B",
                    linewidth=0.75,
                    label=lbl,
                    zorder=3,
                    error_kw={"ecolor": "#1E293B", "elinewidth": 1.0},
                )
                for s_i, sv in enumerate(seeds_v):
                    ax.scatter(
                        xpos + (-0.045, 0.0, 0.045)[s_i % 3],
                        sv,
                        color=dcol,
                        s=22,
                        zorder=5,
                        edgecolors="#FFFFFF",
                        linewidths=0.55,
                    )
                top = max(mean_v + std_v, max(seeds_v))
                if is_ours:
                    bl_m = bl_d["mean"] * scale
                    if mkey == "upright_final_half_frac":
                        delta_s = f"{mean_v - bl_m:+.0f}pp"
                    else:
                        rel = 100.0 * (mean_v - bl_m) / max(abs(bl_m), 1e-8)
                        delta_s = f"{rel:+.0f}%"
                    txt = f"{fmt.format(mean_v)}\n({delta_s})"
                    tcol_use = "#065F46" if mean_v >= bl_m else "#9A3412"
                else:
                    txt = fmt.format(mean_v)
                    tcol_use = tcol
                ax.text(
                    xpos,
                    top + pad * 0.35,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold",
                    color=tcol_use,
                )

        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0F172A", pad=7)
        ax.set_xticks(centers)
        ax.set_xticklabels(emb_labels, fontsize=9.2, color="#1E293B")
        ax.set_xlim(-0.55, 2.85)
        ax.set_ylim(*ylim)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.962),
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=10.2,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_training_dynamics_with_fd(out_path: Path) -> None:
    dino_logs = _CACHE_DIR / "dino_v2_ratio025_all_logs"
    fd_logs = _CACHE_DIR / "framediff_ratio025_all_logs"

    series = [
        ("Quadruped Nominal (DINOv2 v2)", _load_progress_curves(dino_logs, "quad_nominal"), "#2563EB", "-"),
        ("Quadruped Long-Light (DINOv2 v2)", _load_progress_curves(dino_logs, "quad_target_long_light"), "#0F766E", "-"),
        ("Cheetah Side-View (DINOv2 v2)", _load_progress_curves(dino_logs, "cheetah"), "#7C3AED", "-"),
        ("Quadruped Long-Light (FrameDiff)", _load_progress_curves(fd_logs, "quad_target_long_light"), "#D97706", "--"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    grid_x = np.linspace(0.02, 2.0, 200)

    specs = [
        ("eff_lam", "Auto-Scaled Effective Weight (lambda_eff)", "lambda_eff", None),
        ("std_ratio", "Realized SAC Signal Ratio: std(bonus) / std(r_METRA)", "Std Ratio", 0.25),
        ("b_score", "Online Visual Preference Score (Mean s_t)", "Mean s_t", 0.0),
    ]

    for ax, (key, title, ylabel, ref_y) in zip(axes, specs):
        ax.set_facecolor("#F8FAFC")
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.55, color="#CBD5E1")
        for lbl, crvs, col, ls in series:
            ys = np.vstack([np.interp(grid_x, c["steps"], c[key]) for c in crvs])
            m, s = ys.mean(axis=0), ys.std(axis=0, ddof=0)
            ax.plot(grid_x, m, color=col, linestyle=ls, linewidth=2.1, label=lbl)
            ax.fill_between(grid_x, m - s, m + s, color=col, alpha=0.14)
        if ref_y is not None:
            ax.axhline(ref_y, color="#0F172A", linestyle=":", linewidth=1.3, alpha=0.85)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0F172A", pad=7)
        ax.set_xlabel("Environment Transitions (Millions)", fontsize=9.3, color="#1E293B")
        ax.set_ylabel(ylabel, fontsize=9.3, color="#1E293B")
        ax.set_xlim(0.0, 2.02)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[1].set_ylim(0.10, 0.36)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=9.6,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.84))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_architecture_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.6, 5.2), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_col="#0F172A", body_col="#334155", title_fs=10.0, body_fs=8.4):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=2
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="top", fontsize=title_fs, fontweight="bold", color=title_col, zorder=3)
        if body:
            ax.text(x + w / 2, y + h - 0.66, body, ha="center", va="top", fontsize=body_fs, color=body_col, linespacing=1.35, zorder=3)

    def arrow(x1, y1, x2, y2, col="#475569", lw=1.7, rad=0.0):
        a = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=6.5,head_width=4.0",
            color=col, linewidth=lw,
            connectionstyle=f"arc3,rad={rad}", zorder=4
        )
        ax.add_patch(a)

    # Top banner: Frozen Offline Stage
    p_top = FancyBboxPatch((0.2, 2.55), 8.55, 2.55, boxstyle="round,pad=0.08,rounding_size=0.16",
                           facecolor="#F0FDFA", edgecolor="#99F6E4", linewidth=1.2, linestyle="--", zorder=1)
    ax.add_patch(p_top)
    ax.text(0.4, 5.02, "FROZEN VISUAL PREFERENCE SCORER  (Fitted Once on 8 Source quad_nominal Clips — Zero Target Labels)",
            fontsize=8.4, fontweight="bold", color="#0F766E", va="top")

    box(0.45, 2.80, 2.15, 1.78, "8 Source Clips", "4 Upright Walk ('Do')\n4 Random ('Don't')\nquad_nominal, 25 Hz\n(150 frames/clip)", "#FFFFFF", "#0F766E")
    box(3.05, 2.80, 2.25, 1.78, "Frozen DINOv2", "ViT-S/14 (224x224)\nSingle GPU forward\nfp16 batched (~4k fps)\n0 RGB in replay buffer", "#E0F2FE", "#0284C7")
    box(5.75, 3.74, 2.75, 0.88, "Static Posture (u_st)", "0-param CLS cosine prototype\n6 color-jitter views + 4-fold OOF", "#FFFFFF", "#0F766E", title_fs=9.3, body_fs=7.8)
    box(5.75, 2.70, 2.75, 0.88, "Semantic Motion (u_mo)", "1156-d patch-token deltas (40ms)\nL2 LogReg (C=0.005) + 4-fold OOF", "#FFFFFF", "#0284C7", title_fs=9.3, body_fs=7.8)

    arrow(2.65, 3.69, 3.00, 3.69, "#0F766E")
    arrow(5.35, 4.08, 5.70, 4.18, "#0F766E")
    arrow(5.35, 3.30, 5.70, 3.14, "#0284C7")

    # Right-top: Posture-Gated Fusion
    box(9.10, 2.80, 4.15, 1.85, "Asymmetric Posture-Gated Fusion",
        "pos_gate = clip(1 + u_st, 0, 1)   [neg_only]\nu_mo_gated = u_mo if u_mo <= 0 else pos_gate * u_mo\ns_t = 0.5 * (u_st + u_mo_gated)  in (-1, 1)\nThrottles inverted tumbling; preserves neutral motion",
        "#ECFDF5", "#059669", title_col="#065F46", title_fs=9.8, body_fs=8.0)
    arrow(8.55, 4.18, 9.05, 3.96, "#059669")
    arrow(8.55, 3.14, 9.05, 3.50, "#059669")

    # Bottom banner: Online Target Skill Discovery
    p_bot = FancyBboxPatch((0.2, 0.18), 13.15, 2.12, boxstyle="round,pad=0.08,rounding_size=0.16",
                           facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.2, linestyle="--", zorder=1)
    ax.add_patch(p_bot)
    ax.text(0.4, 2.16, "ONLINE TARGET SKILL DISCOVERY  (2M State-Normalized Transitions — Unseen Morphologies & Topologies)",
            fontsize=8.6, fontweight="bold", color="#334155")

    box(0.45, 0.40, 2.55, 1.52, "Target Environment", "Fixed state obs normalizer\n(10k unlabeled random rollouts)\nRollout frames scored per epoch", "#FFFFFF", "#475569")
    box(3.45, 0.40, 2.85, 1.52, "METRA Representation", "Encoder phi_theta & dual_lam\n100% UNCHANGED\nRaw intrinsic reward r_METRA", "#EEF2FF", "#4F46E5", title_col="#312E81")
    box(6.75, 0.40, 3.35, 1.52, "Dimensionless EMA Ratio (rho=0.25)",
        "lambda_eff = rho * EMA(std(r_M)) / EMA(std(s_t))\nMomentum m=0.005, bias-corrected, detached\nAuto-adapts across scorers & robots",
        "#FEF3C7", "#D97706", title_col="#92400E", title_fs=9.3, body_fs=7.9)
    box(10.50, 0.40, 2.65, 1.52, "SAC Policy & Critics", "r_SAC = r_METRA + lambda_eff * s_t\nDetached, sign-safe additive\nLearns upright diverse skills", "#F0FDFA", "#0F766E", title_col="#065F46")

    arrow(3.05, 1.16, 3.40, 1.16, "#475569")
    arrow(6.35, 1.16, 6.70, 1.16, "#4F46E5")
    arrow(10.15, 1.16, 10.45, 1.16, "#D97706")
    # Connect s_t down into EMA Ratio controller
    arrow(11.15, 2.76, 8.42, 1.98, "#059669", lw=1.9, rad=-0.12)
    ax.text(10.65, 2.38, "detached s_t", fontsize=8.4, fontweight="bold", color="#059669",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="none", alpha=0.92), zorder=5)

    fig.tight_layout(pad=0.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    dino_summary = json.loads((_RES_DIR / "dino_v2_ratio025_norm2m_summary.json").read_text(encoding="utf-8"))
    fd_agg = _load_framediff_evals(_CACHE_DIR / "framediff_ratio025_all_logs")

    p1 = _FIG_DIR / "slide_fig_3way_metrics.png"
    plot_3way_metrics(dino_summary, fd_agg, p1)
    print("Wrote:", p1)

    p2 = _FIG_DIR / "slide_fig_training_dynamics_4arms.png"
    plot_training_dynamics_with_fd(p2)
    print("Wrote:", p2)

    p3 = _FIG_DIR / "slide_fig_architecture.png"
    plot_architecture_diagram(p3)
    print("Wrote:", p3)


if __name__ == "__main__":
    main()
