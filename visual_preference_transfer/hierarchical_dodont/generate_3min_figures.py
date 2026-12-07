"""Generate uncluttered, large-font figures tailored for the 3-minute CS1952A pitch deck."""

import json
import os
from pathlib import Path
from typing import Any, Dict

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image


_THIS_DIR = Path(__file__).resolve().parent
_CACHE_DIR = _THIS_DIR / "artifacts" / "comparison_cache"
_RES_DIR = _THIS_DIR / "artifacts" / "oscar_results"
_FIG_DIR = _RES_DIR / "figures"


def _load_framediff_agg(fd_dir: Path) -> Dict[str, Any]:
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
                "net_displacement_m": float(ev["net_displacement_m"]),
                "endpoint_spread_median": float(ev["endpoint_spread_median"]),
            }
        )
    rows.sort(key=lambda r: r["seed"])
    out = {}
    for k in ("primary_locomotion_mean", "upright_final_half_frac", "net_displacement_m", "endpoint_spread_median"):
        vals = np.asarray([r[k] for r in rows], dtype=np.float64)
        out[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0)), "per_seed": vals.tolist()}
    return out


def plot_3min_method(out_path: Path) -> None:
    """Ultra-clean 4-step pipeline diagram readable from the back of a lecture hall."""
    fig, ax = plt.subplots(figsize=(13.2, 4.3), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    def card(x, y, w, h, step_tag, title, body, fc, ec, tc):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.10,rounding_size=0.20",
            facecolor=fc, edgecolor=ec, linewidth=2.0, zorder=2
        )
        ax.add_patch(p)
        ax.text(x + 0.16, y + h - 0.22, step_tag, ha="left", va="top", fontsize=9.2, fontweight="bold", color=tc, zorder=3)
        ax.text(x + w / 2, y + h - 0.62, title, ha="center", va="top", fontsize=12.4, fontweight="bold", color="#0F172A", zorder=3)
        ax.text(x + w / 2, y + h - 1.15, body, ha="center", va="top", fontsize=10.2, color="#334155", linespacing=1.42, zorder=3)

    def arrow(x1, y1, x2, y2, col="#0F766E"):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1), (x2, y2),
                arrowstyle="-|>,head_length=8.0,head_width=5.0",
                color=col, linewidth=2.4, zorder=4
            )
        )

    y0, h0 = 0.72, 3.15
    card(0.25, y0, 2.72, h0, "STEP 1  |  SOURCE ONLY", "8 Video Clips",
         "4 Upright Walk ('Do')\n4 Random ('Don't')\n\n1 source quadruped only\n0 target labels or demos",
         "#F0FDFA", "#0F766E", "#0F766E")

    card(3.48, y0, 3.05, h0, "STEP 2  |  FROZEN DINOv2", "Posture-Gated Score s_t",
         "CLS Prototype  ->  posture u_st\nPatch Deltas   ->  motion u_mo\n\nGate throttles positive motion\nonly when inverted (u_st < 0)",
         "#EFF6FF", "#1D4ED8", "#1D4ED8")

    card(7.04, y0, 2.86, h0, "STEP 3  |  AUTO-SCALE", "Target Ratio  rho = 0.25",
         "lambda_eff scales std(bonus)\nto 25% of std(r_METRA)\n\nOne target ratio reused\nacross scorers & robots",
         "#FEF3C7", "#D97706", "#B45309")

    card(10.41, y0, 2.54, h0, "STEP 4  |  TARGET RL", "Detached SAC Bonus",
         "r_SAC = r_M + lambda_eff * s_t\n\nEnters SAC reward only;\nMETRA representation\nloss stays unchanged",
         "#ECFDF5", "#059669", "#047857")

    mid_y = y0 + h0 / 2.0
    arrow(3.04, mid_y, 3.41, mid_y, "#0F766E")
    arrow(6.60, mid_y, 6.97, mid_y, "#1D4ED8")
    arrow(9.97, mid_y, 10.34, mid_y, "#D97706")

    ax.text(
        6.60,
        0.22,
        "Target policy trains on state observations (2M transitions) while frozen DINOv2 scores rendered frames per epoch (0 RGB in replay buffer).",
        ha="center",
        va="center",
        fontsize=9.8,
        fontweight="bold",
        color="#475569",
    )

    fig.tight_layout(pad=0.15)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_3min_results(dino_summary: Dict[str, Any], fd_agg: Dict[str, Any], out_path: Path) -> None:
    """Clean 3-panel pitch chart: Unseen Quadruped 3-way (Locomotion & Upright%) + All 3 Robots."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7), dpi=220, gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})
    fig.patch.set_facecolor("#FFFFFF")

    c_bl, c_fd, c_dn = "#64748B", "#D97706", "#0F766E"
    d_bl, d_fd, d_dn = "#334155", "#92400E", "#064E3B"

    qt_prim_bl = dino_summary["per_embodiment"]["quad_target_long_light"]["metrics"]["primary_locomotion_mean"]["metra_norm2m"]
    qt_prim_dn = dino_summary["per_embodiment"]["quad_target_long_light"]["metrics"]["primary_locomotion_mean"]["dino_v2_ratio025"]
    qt_up_bl = dino_summary["per_embodiment"]["quad_target_long_light"]["metrics"]["upright_final_half_frac"]["metra_norm2m"]
    qt_up_dn = dino_summary["per_embodiment"]["quad_target_long_light"]["metrics"]["upright_final_half_frac"]["dino_v2_ratio025"]

    # Panel 1 & 2: Unseen Quadruped (3-way matched control)
    three_way = [
        (axes[0], "Unseen Quad: Primary Locomotion", [qt_prim_bl, fd_agg["primary_locomotion_mean"], qt_prim_dn], 1.0, (0.0, 0.98), "{:.3f}", True),
        (axes[1], "Unseen Quad: Final-Half Upright (%)", [qt_up_bl, fd_agg["upright_final_half_frac"], qt_up_dn], 100.0, (0.0, 118.0), "{:.1f}%", False),
    ]
    x3 = np.arange(3)
    labels3 = ["Vanilla\nMETRA", "FrameDiff\n(rho=0.25)", "DINOv2 v2\n(Ours)"]
    cols3 = [c_bl, c_fd, c_dn]
    dcols3 = [d_bl, d_fd, d_dn]

    for ax, title, dlist, scale, ylim, fmt, is_prim in three_way:
        ax.set_facecolor("#F8FAFC")
        ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.55, color="#CBD5E1", zorder=0)
        ax.set_axisbelow(True)
        pad = 0.03 * (ylim[1] - ylim[0])
        for i, dat in enumerate(dlist):
            m = dat["mean"] * scale
            s = dat["std"] * scale
            pts = [v * scale for v in dat["per_seed"]]
            ax.bar(x3[i], m, width=0.58, yerr=s, capsize=4, color=cols3[i], alpha=0.92,
                   edgecolor="#1E293B", linewidth=0.9, zorder=3, error_kw={"ecolor": "#1E293B", "elinewidth": 1.1})
            for j, pv in enumerate(pts):
                ax.scatter(x3[i] + (-0.10, 0.0, 0.10)[j % 3], pv, color=dcols3[i], s=32, zorder=5,
                           edgecolors="#FFFFFF", linewidths=0.7)
            top = max(m + s, max(pts))
            if i == 2:
                if is_prim:
                    rel_bl = 100.0 * (m - dlist[0]["mean"] * scale) / (dlist[0]["mean"] * scale)
                    rel_fd = 100.0 * (m - dlist[1]["mean"] * scale) / (dlist[1]["mean"] * scale)
                    txt = f"{fmt.format(m)}\n(+{rel_bl:.0f}% vs METRA\n+{rel_fd:.1f}% vs FD)"
                else:
                    txt = f"{fmt.format(m)}\n(+{m - dlist[0]['mean']*scale:.0f}pp)"
                col_t = "#065F46"
            else:
                txt = fmt.format(m)
                col_t = "#334155" if i == 0 else "#92400E"
            ax.text(x3[i], top + pad * 0.4, txt, ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=col_t)
        ax.set_title(title, fontsize=11.2, fontweight="bold", color="#0F172A", pad=8)
        ax.set_xticks(x3)
        ax.set_xticklabels(labels3, fontsize=9.8, fontweight="bold", color="#1E293B")
        ax.set_ylim(*ylim)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel 3: Primary Locomotion Across All 3 Robots
    ax3 = axes[2]
    ax3.set_facecolor("#F8FAFC")
    ax3.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.55, color="#CBD5E1", zorder=0)
    ax3.set_axisbelow(True)
    embs = ("quad_nominal", "quad_target_long_light", "cheetah")
    elbls = ["Nominal\nQuad", "Unseen Red\nQuad", "Cheetah\n(Cross-Top.)"]
    xg = np.arange(3)
    w = 0.34
    for i, emb in enumerate(embs):
        info = dino_summary["per_embodiment"][emb]["metrics"]["primary_locomotion_mean"]
        bl, dn = info["metra_norm2m"], info["dino_v2_ratio025"]
        ax3.bar(xg[i] - w / 2, bl["mean"], width=w * 0.92, yerr=bl["std"], capsize=3.5, color=c_bl, alpha=0.90,
                edgecolor="#1E293B", linewidth=0.8, label="Vanilla METRA" if i == 0 else None, zorder=3)
        ax3.bar(xg[i] + w / 2, dn["mean"], width=w * 0.92, yerr=dn["std"], capsize=3.5, color=c_dn, alpha=0.92,
                edgecolor="#1E293B", linewidth=0.8, label="DINOv2 v2 (rho=0.25)" if i == 0 else None, zorder=3)
        for j, pv in enumerate(bl["per_seed"]):
            ax3.scatter(xg[i] - w / 2 + (-0.06, 0.0, 0.06)[j % 3], pv, color=d_bl, s=24, zorder=5, edgecolors="#FFFFFF", linewidths=0.6)
        for j, pv in enumerate(dn["per_seed"]):
            ax3.scatter(xg[i] + w / 2 + (-0.06, 0.0, 0.06)[j % 3], pv, color=d_dn, s=24, zorder=5, edgecolors="#FFFFFF", linewidths=0.6)
        top_bl = max(bl["mean"] + bl["std"], max(bl["per_seed"]))
        top_dn = max(dn["mean"] + dn["std"], max(dn["per_seed"]))
        ax3.text(xg[i] - w / 2, top_bl + 0.02, f"{bl['mean']:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#334155")
        ax3.text(xg[i] + w / 2, top_dn + 0.02, f"{dn['mean']:.3f}\n(+{info['rel_change_pct']:.0f}%)",
                 ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#065F46")

    ax3.set_title("Primary Locomotion Across All 3 Robots", fontsize=11.2, fontweight="bold", color="#0F172A", pad=8)
    ax3.set_xticks(xg)
    ax3.set_xticklabels(elbls, fontsize=9.5, fontweight="bold", color="#1E293B")
    ax3.set_ylim(0.0, 0.98)
    ax3.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.6)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def make_cropped_visuals() -> None:
    """Create clean cropped filmstrips from our existing rendered filmstrip (no re-sim needed)."""
    src = _FIG_DIR / "metra_vs_dino_v2_ratio025_filmstrip.png"
    with Image.open(src) as im:
        w, h = im.size
        # 1. Crop top 2 quadruped rows (Nominal + Unseen Long-Light) + column titles (skip super-title & cheetah row)
        quad_crop = im.crop((0, int(h * 0.075), w, int(h * 0.695)))
        quad_crop.save(_FIG_DIR / "slide3m_fig_filmstrip_quad.png")

        # 2. Crop Vanilla METRA red-quadruped tumbling sequence (left half of row 2) for Motivation slide!
        tumble_crop = im.crop((int(w * 0.025), int(h * 0.402), int(w * 0.505), int(h * 0.695)))
        tumble_crop.save(_FIG_DIR / "slide3m_fig_tumble_hook.png")
    print("Wrote cropped filmstrips.")


def main() -> None:
    dino_summary = json.loads((_RES_DIR / "dino_v2_ratio025_norm2m_summary.json").read_text(encoding="utf-8"))
    fd_agg = _load_framediff_agg(_CACHE_DIR / "framediff_ratio025_all_logs")

    p1 = _FIG_DIR / "slide3m_fig_method.png"
    plot_3min_method(p1)
    print("Wrote:", p1)

    p2 = _FIG_DIR / "slide3m_fig_results.png"
    plot_3min_results(dino_summary, fd_agg, p2)
    print("Wrote:", p2)

    make_cropped_visuals()


if __name__ == "__main__":
    main()
