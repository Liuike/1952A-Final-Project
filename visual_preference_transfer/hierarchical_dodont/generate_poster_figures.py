"""Generate crisp, information-dense figures for the v2 48x36 CS1952A research poster."""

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

if __package__:
    from .benchmark_manifest import resolve_published_benchmark_artifacts
else:
    from benchmark_manifest import resolve_published_benchmark_artifacts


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


def make_setup_and_filmstrip_assets() -> None:
    """Create (1) Source->Targets morphology graphic & (2) tight 3-row filmstrip without super-title."""
    src = _FIG_DIR / "metra_vs_dino_v2_ratio025_filmstrip.png"
    with Image.open(src) as im:
        w, h = im.size
        # 1. Tight 3-row filmstrip (keeps column headers + all 3 robot rows + bottom annotations)
        all3 = im.crop((0, int(h * 0.112), w, int(h * 0.985)))
        all3.save(_FIG_DIR / "poster_fig_filmstrip_all3.png")

        # 2. Extract 3 clean individual rendered robot frames for Source -> Targets graphic
        # Grid has 6 cols across x ~ [0.022..0.992] and 3 rows across y ~ [0.145..0.370], [0.432..0.658], [0.718..0.945]
        def grab_panel(row_idx: int, col_idx: int) -> Image.Image:
            y_ranges = [(0.152, 0.362), (0.440, 0.648), (0.726, 0.934)]
            col_w = (0.988 - 0.024) / 6.0
            x0 = 0.024 + col_idx * col_w + 0.011
            x1 = 0.024 + (col_idx + 1) * col_w - 0.008
            y0, y1 = y_ranges[row_idx]
            return im.crop((int(w * x0), int(h * y0), int(w * x1), int(h * y1)))

        img_src = np.asarray(grab_panel(0, 4))    # Nominal Tan Quadruped (upright)
        img_red = np.asarray(grab_panel(1, 3))    # Unseen Long-Light Red Quadruped (upright)
        img_cht = np.asarray(grab_panel(2, 0))    # Cross-Topology Side-View Cheetah (upright)

    # Compose crisp Source -> Target Transfer Schematic
    fig = plt.figure(figsize=(7.6, 6.2), dpi=240, facecolor="#FFFFFF")
    ax_bg = fig.add_axes([0, 0, 1, 1])
    ax_bg.set_xlim(0, 10)
    ax_bg.set_ylim(0, 8.2)
    ax_bg.axis("off")

    # Top box: Source (8 clips)
    ax_bg.add_patch(FancyBboxPatch((0.35, 4.65), 9.30, 3.25, boxstyle="round,pad=0.10,rounding_size=0.22",
                                   facecolor="#F0FDFA", edgecolor="#0F766E", linewidth=2.2))
    ax_bg.text(0.65, 7.62, "SOURCE DOMAIN  (ONLY 8 VIDEO CLIPS)", fontsize=12.5, fontweight="bold", color="#0F766E", va="top")
    ax_bg.text(4.85, 6.95, "Nominal Tan Quadruped", fontsize=14.0, fontweight="bold", color="#0F172A", va="top")
    ax_bg.text(4.85, 6.32, "• 4 Upright Walk ('Do')\n• 4 Random ('Don't')\n• Frozen scorer fitted here only",
               fontsize=11.8, color="#334155", va="top", linespacing=1.35)

    # Bottom box: Target Domains (Zero target preference labels)
    ax_bg.add_patch(FancyBboxPatch((0.35, 0.25), 9.30, 3.65, boxstyle="round,pad=0.10,rounding_size=0.22",
                                   facecolor="#EFF6FF", edgecolor="#1D4ED8", linewidth=2.2))
    ax_bg.text(0.65, 3.65, "TARGET DOMAINS  (0 TARGET PREFERENCE LABELS TO FIT SCORER)",
               fontsize=11.5, fontweight="bold", color="#1D4ED8", va="top")
    ax_bg.text(2.65, 0.50, "Unseen Red Long-Light Quad\n(New color, longer legs, lighter)",
               fontsize=10.8, fontweight="bold", color="#0F172A", ha="center", va="bottom", linespacing=1.18)
    ax_bg.text(7.35, 0.50, "HalfCheetah (Side-View)\n(Cross-topology + camera shift)",
               fontsize=10.8, fontweight="bold", color="#0F172A", ha="center", va="bottom", linespacing=1.18)

    # Transfer Arrow between Source and Targets
    ax_bg.add_patch(FancyArrowPatch((5.0, 4.58), (5.0, 3.98), arrowstyle="-|>,head_length=9.5,head_width=6.5",
                                    color="#0F766E", linewidth=3.0, zorder=5))
    ax_bg.text(5.32, 4.28, "Frozen DINOv2 Scorer", fontsize=11.0, fontweight="bold", color="#0F766E", va="center")

    # Place rendered image thumbnails cleanly
    ax_s = fig.add_axes([0.065, 0.585, 0.39, 0.30])
    ax_s.imshow(img_src)
    ax_s.set_xticks([]); ax_s.set_yticks([])
    for sp in ax_s.spines.values():
        sp.set_edgecolor("#0F766E"); sp.set_linewidth(2.0)

    ax_t1 = fig.add_axes([0.075, 0.165, 0.38, 0.24])
    ax_t1.imshow(img_red)
    ax_t1.set_xticks([]); ax_t1.set_yticks([])
    for sp in ax_t1.spines.values():
        sp.set_edgecolor("#1D4ED8"); sp.set_linewidth(2.0)

    ax_t2 = fig.add_axes([0.545, 0.165, 0.38, 0.24])
    ax_t2.imshow(img_cht)
    ax_t2.set_xticks([]); ax_t2.set_yticks([])
    for sp in ax_t2.spines.values():
        sp.set_edgecolor("#D97706"); sp.set_linewidth(2.0)

    fig.savefig(_FIG_DIR / "poster_fig_setup.png", dpi=240)
    plt.close(fig)
    print("Wrote poster_fig_setup.png and poster_fig_filmstrip_all3.png")


def plot_poster_method_v2(out_path: Path) -> None:
    """Zero-crossing, color-coded top-to-bottom dual-stream signal-flow architecture diagram."""
    fig, ax = plt.subplots(figsize=(15.0, 17.4), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 15.0)
    ax.set_ylim(0, 17.4)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, tc="#0F172A", bc="#1E293B", tfs=15.0, bfs=13.4, lw=2.4, ls="-", title_align="center", body_align="center", pad=0.08):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={pad},rounding_size=0.18",
                                    facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2))
        if title:
            tx = x + w / 2 if title_align == "center" else x + 0.22
            ax.text(tx, y + h - 0.16, title, ha=title_align, va="top", fontsize=tfs, fontweight="bold", color=tc, zorder=3)
        if body:
            bx = x + w / 2 if body_align == "center" else x + 0.22
            by = (y + h - 0.62) if title else (y + h / 2)
            va = "top" if title else "center"
            ax.text(bx, by, body, ha=body_align, va=va, fontsize=bfs, color=bc, linespacing=1.30, zorder=3)

    def arrow(x1, y1, x2, y2, col="#334155", lw=3.0, ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=10.0,head_width=6.4",
                                     color=col, linewidth=lw, linestyle=ls, zorder=5))

    def stage_banner(x, y, w, h, label, fc, ec, tc, ls="-", lw=2.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.20",
                                    facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=1))
        # Colored top header strip inside stage so arrows NEVER cross stage title text
        ax.add_patch(FancyBboxPatch((x, y + h - 0.46), w, 0.46, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    facecolor=ec, edgecolor=ec, linewidth=1.0, zorder=2))
        ax.text(x + 0.24, y + h - 0.23, label, fontsize=12.4, fontweight="bold", color="#FFFFFF", va="center", ha="left", zorder=3)

    # =========================================================================
    # STAGE 1: OFFLINE SOURCE FITTING (y = 14.35 .. 17.20)
    # Center = 8 Clips -> Left = Frozen Pose Prototype | Right = Frozen Motion Head
    # =========================================================================
    stage_banner(0.25, 14.35, 14.50, 2.85,
                 "STAGE 1  |  OFFLINE SOURCE FITTING (ONCE ON 8 CLIPS OF 1 NOMINAL QUADRUPED)",
                 "#F8FAFC", "#475569", "#FFFFFF", ls="--", lw=2.0)

    box(0.50, 14.56, 4.35, 1.98, "Frozen Pose Prototype",
        "DINOv2 [CLS] cosine prototype\n(6 color-jitter views)\n+ source OOF mean / std",
        "#CCFBF1", "#0F766E", tc="#065F46", tfs=14.4, bfs=12.8)
    box(5.40, 14.56, 4.20, 1.98, "8 Source Video Clips",
        "4 Upright Walk ('Do')\n4 Random ('Don't')\n0 target labels to fit scorer",
        "#FFFFFF", "#334155", tc="#0F172A", tfs=14.4, bfs=12.8)
    box(10.15, 14.56, 4.35, 1.98, "Frozen Motion Head",
        "DINOv2 patch-delta linear\nhead ($L_2$, $C = 0.005$)\n+ source OOF mean / std",
        "#DBEAFE", "#1D4ED8", tc="#1E40AF", tfs=14.4, bfs=12.8)

    # Clean left & right arrows from center 8 Clips -> Pose & Motion Heads (zero crossing!)
    arrow(5.30, 15.55, 4.96, 15.55, "#0F766E", lw=2.8)
    arrow(9.70, 15.55, 10.04, 15.55, "#1D4ED8", lw=2.8)

    # =========================================================================
    # STAGE 2: ONLINE EPOCH SCORING — DUAL STREAMS (y = 9.45 .. 13.70)
    # =========================================================================
    stage_banner(0.25, 9.45, 14.50, 4.25,
                 "STAGE 2  |  ONLINE EPOCH SCORING ON TARGET ROLLOUTS (FROZEN DINOv2 ViT-S/14)",
                 "#FFFFFF", "#334155", "#FFFFFF", ls="-", lw=2.0)

    # Centered Backbone Box (leaves clean left/right vertical lanes at x=1.55 and x=13.45!)
    box(2.75, 12.18, 9.50, 0.86, "",
        r"Rendered Target Rollout Frames $(I_{t-k},\, I_t)$  $\rightarrow$  Frozen DINOv2 ViT-S/14",
        "#F1F5F9", "#334155", bfs=14.2, lw=2.2)

    # Left Teal Pose Branch (I_t ONLY)
    box(0.55, 9.72, 6.55, 1.88, r"Static Posture Branch (Current Frame $I_t$ Only)",
        r"Extract $[\mathrm{CLS}](I_t)$ $\rightarrow$ Frozen Cosine Prototype" + "\n"
        r"Source OOF z-score $z_{\mathrm{st}}$ $\rightarrow$ $u_{\mathrm{st}} = \tanh(z_{\mathrm{st}} / 1.5)$",
        "#F0FDFA", "#0F766E", tc="#0F766E", tfs=14.4, bfs=13.2, lw=2.8)

    # Right Blue Motion Branch (I_{t-k}, I_t)
    box(7.90, 9.72, 6.55, 1.88, r"Motion Branch (Frame Pair $I_{t-k},\, I_t$)",
        r"Patch delta $\Delta P(I_{t-k}, I_t)$ $\rightarrow$ Frozen Linear Head" + "\n"
        r"Source OOF z-score $z_{\mathrm{mo}}$ $\rightarrow$ $u_{\mathrm{mo}} = \tanh(z_{\mathrm{mo}} / 1.5)$",
        "#EFF6FF", "#1D4ED8", tc="#1D4ED8", tfs=14.4, bfs=13.2, lw=2.8)

    # Straight vertical dotted frozen-weight channels on outer left (x=1.55) & outer right (x=13.45) — ZERO box crossings!
    arrow(1.55, 14.46, 1.55, 11.72, "#0F766E", lw=2.4, ls=":")
    ax.text(1.75, 14.02, "frozen pose head", fontsize=11.4, fontweight="bold", color="#0F766E", ha="left", va="center",
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.2), zorder=6)
    arrow(13.45, 14.46, 13.45, 11.72, "#1D4ED8", lw=2.4, ls=":")
    ax.text(13.25, 14.02, "frozen motion head", fontsize=11.4, fontweight="bold", color="#1D4ED8", ha="right", va="center",
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.2), zorder=6)

    # Clean arrows from DINOv2 backbone down to Pose & Motion branches
    arrow(5.25, 12.08, 4.40, 11.72, "#0F766E", lw=3.0)
    arrow(9.75, 12.08, 10.60, 11.72, "#1D4ED8", lw=3.0)

    # =========================================================================
    # STAGE 3: ASYMMETRIC neg_only GATE & FUSION -> SCALAR REPLAY (y = 5.45 .. 8.80)
    # =========================================================================
    stage_banner(0.25, 5.45, 14.50, 3.35,
                 "STAGE 3  |  ASYMMETRIC neg_only GATE & FUSION  →  SCALAR REPLAY BUFFER",
                 "#ECFDF5", "#059669", "#FFFFFF", ls="-", lw=2.4)

    box(0.55, 5.70, 7.95, 2.40, "Posture-Gated Fusion Equations",
        r"$\mathrm{pos\_gate} = \mathrm{clip}(1 + u_{\mathrm{st}},\, 0,\, 1)$" + "\n"
        r"$u_{\mathrm{mo}}^{\mathrm{gated}} = \mathrm{pos\_gate}\cdot u_{\mathrm{mo}}\ (\mathrm{if}\ u_{\mathrm{mo}}>0)\ \mathrm{else}\ u_{\mathrm{mo}}$" + "\n"
        r"$s_t = 0.5\,(u_{\mathrm{st}} + u_{\mathrm{mo}}^{\mathrm{gated}})\ \in (-1, 1)$",
        "#FFFFFF", "#059669", tc="#065F46", tfs=14.4, bfs=13.4, body_align="left")

    box(8.85, 6.72, 5.60, 1.38, "Gate Semantics",
        "Negative pose score attenuates positive motion.\nNegative motion scores pass through.",
        "#D1FAE5", "#047857", tc="#065F46", tfs=13.8, bfs=12.6)

    box(8.85, 5.70, 5.60, 0.82, "",
        r"Scalar Replay Buffer: stores $s_t$ only (0 RGB)",
        "#0F172A", "#0F172A", bc="#FFFFFF", bfs=13.0, lw=1.8)
    ax.texts[-1].set_fontweight("bold")

    # Clean orthogonal connectors from Stage 2 Pose & Motion branches into Fusion box (routed via gap y=9.12, never hitting banner text!)
    ax.plot([3.82, 3.82], [9.62, 8.95], color="#0F766E", linewidth=3.2, zorder=4)
    ax.plot([11.18, 11.18, 6.80], [9.62, 9.12, 9.12], color="#1D4ED8", linewidth=3.2, solid_capstyle="round", zorder=4)
    arrow(3.82, 8.98, 3.82, 8.20, "#0F766E", lw=3.2)
    arrow(6.80, 9.14, 6.80, 8.20, "#1D4ED8", lw=3.2)
    ax.text(3.55, 9.12, r"$u_{\mathrm{st}}$", fontsize=14.0, fontweight="bold", color="#0F766E", ha="right", va="center",
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.0), zorder=6)
    ax.text(9.10, 9.12, r"$u_{\mathrm{mo}}$", fontsize=14.0, fontweight="bold", color="#1D4ED8", ha="center", va="center",
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.2), zorder=6)
    arrow(8.60, 6.11, 8.76, 6.11, "#065F46", lw=2.8)

    # =========================================================================
    # STAGE 4: PER-SAC-MINIBATCH EMA AUTO-SCALING & CRITIC/ACTOR vs UNCHANGED METRA (y = 0.25 .. 4.75)
    # =========================================================================
    stage_banner(0.25, 0.25, 9.20, 4.50,
                 "STAGE 4  |  PER-SAC-MINIBATCH SCALING & POLICY UPDATE",
                 "#FFFBEB", "#D97706", "#FFFFFF", ls="-", lw=2.4)

    box(0.55, 2.38, 8.60, 1.65, r"Bias-Corrected EMA Std Ratio (Shared $\rho = 0.25$)",
        r"$\lambda_{\mathrm{eff}} = \mathrm{clip}\!\left(\rho \cdot \mathrm{EMA\_std}(r_M)\,/\,\max(\mathrm{EMA\_std}(s_t),\, 10^{-4}),\; 0,\; 10.0\right)$" + "\n"
        r"Denominator floor $10^{-4}$ & cap $10.0$ stabilize scaling per minibatch",
        "#FEF3C7", "#D97706", tc="#92400E", tfs=14.0, bfs=12.8)

    box(0.55, 0.50, 4.45, 1.40, "Detached SAC Reward",
        r"$r_{\mathrm{SAC}} = \mathrm{sg}\!\left(r_M + \lambda_{\mathrm{eff}}\, s_t\right)$" + "\nEnters SAC Critic Target only",
        "#ECFDF5", "#059669", tc="#065F46", tfs=14.0, bfs=13.2)

    box(5.45, 0.50, 3.70, 1.40, "SAC Critic & Actor",
        r"Critic $Q_\psi$ target uses $r_{\mathrm{SAC}}$" + "\n" + r"Actor $\pi$ updates via $Q_\psi$",
        "#EFF6FF", "#1D4ED8", tc="#1E40AF", tfs=14.0, bfs=12.8)

    # Parallel Right Box: METRA UNCHANGED (clean gap x = 9.45 .. 10.10 for r_M arrow!)
    stage_banner(10.10, 0.25, 4.65, 4.50,
                 "METRA (UNCHANGED)",
                 "#F1F5F9", "#475569", "#FFFFFF", ls="--", lw=2.2)

    box(10.35, 2.38, 4.15, 1.65, r"Intrinsic Reward $r_M$",
        r"$r_M = (\phi_\theta(s') - \phi_\theta(s))^\top z$" + "\nState obs $(s, s')$ only",
        "#FFFFFF", "#64748B", tc="#1E293B", tfs=13.8, bfs=12.6)
    box(10.35, 0.50, 4.15, 1.40, "Separate Rep. Loss",
        r"$\phi_\theta$ & Dual $\lambda$ keep own" + "\nMETRA loss (0 grad from $r_{\mathrm{SAC}}$)",
        "#E2E8F0", "#475569", tc="#0F172A", tfs=13.8, bfs=12.2)

    # Clean orthogonal route from Scalar Replay -> EMA Scaling (via gap y=5.08, NEVER crossing Stage 4 header text!)
    ax.plot([11.65, 11.65, 7.20], [5.60, 5.08, 5.08], color="#0F172A", linewidth=3.0, solid_capstyle="round", zorder=4)
    arrow(7.20, 5.10, 7.20, 4.14, "#0F172A", lw=3.0)
    ax.text(9.55, 5.08, r"minibatch $s_t$", fontsize=12.4, fontweight="bold", color="#0F172A", ha="center", va="center",
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.4), zorder=6)

    # Horizontal r_M arrow in clean channel x = 9.45 .. 10.10
    arrow(10.24, 3.20, 9.26, 3.20, "#475569", lw=3.0)
    ax.text(9.78, 3.58, r"$r_M$", fontsize=13.5, fontweight="bold", color="#334155", ha="center",
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.8), zorder=6)

    # Vertical lambda_eff arrow + Horizontal r_SAC arrow
    arrow(2.78, 2.28, 2.78, 2.00, "#D97706", lw=3.0)
    ax.text(3.05, 2.14, r"$\lambda_{\mathrm{eff}}$", fontsize=13.0, fontweight="bold", color="#B45309", va="center")
    arrow(5.10, 1.20, 5.36, 1.20, "#059669", lw=3.0)

    fig.tight_layout(pad=0.04)
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    print("Wrote:", out_path)


def plot_poster_results_v2(dino_summary: Dict[str, Any], fd_agg: Dict[str, Any], out_path: Path) -> None:
    """Crisp 3-panel hero chart with embodiment-accurate primary metric labels."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 7.0), dpi=240, gridspec_kw={"width_ratios": [1.0, 1.0, 1.32]})
    fig.patch.set_facecolor("#FFFFFF")

    c_bl, c_fd, c_dn = "#64748B", "#D97706", "#0F766E"
    d_bl, d_fd, d_dn = "#334155", "#92400E", "#064E3B"

    qt_prim_bl = dino_summary["per_embodiment"]["quad_target_long_light"]["metrics"]["primary_locomotion_mean"]["metra_norm2m"]
    qt_prim_dn = dino_summary["per_embodiment"]["quad_target_long_light"]["metrics"]["primary_locomotion_mean"]["dino_v2_ratio025"]
    qt_up_bl = dino_summary["per_embodiment"]["quad_target_long_light"]["metrics"]["upright_final_half_frac"]["metra_norm2m"]
    qt_up_dn = dino_summary["per_embodiment"]["quad_target_long_light"]["metrics"]["upright_final_half_frac"]["dino_v2_ratio025"]

    three_way = [
        (axes[0], "Unseen Red Quad:\nPrimary Movement Score", [qt_prim_bl, fd_agg["primary_locomotion_mean"], qt_prim_dn], 1.0, (0.0, 1.06), "{:.3f}", True),
        (axes[1], "Unseen Red Quad:\nFinal-Half Upright (%)", [qt_up_bl, fd_agg["upright_final_half_frac"], qt_up_dn], 100.0, (0.0, 122.0), "{:.1f}%", False),
    ]
    x3 = np.arange(3)
    labels3 = ["Vanilla\nMETRA", "FrameDiff\n(ρ=0.25)", "DINOv2 v2\n(Ours)"]
    cols3 = [c_bl, c_fd, c_dn]
    dcols3 = [d_bl, d_fd, d_dn]

    for ax, title, dlist, scale, ylim, fmt, is_prim in three_way:
        ax.set_facecolor("#F8FAFC")
        ax.grid(axis="y", linestyle="--", linewidth=0.9, alpha=0.60, color="#CBD5E1", zorder=0)
        ax.set_axisbelow(True)
        pad = 0.030 * (ylim[1] - ylim[0])
        for i, dat in enumerate(dlist):
            m = dat["mean"] * scale
            s = dat["std"] * scale
            pts = [v * scale for v in dat["per_seed"]]
            ax.bar(x3[i], m, width=0.60, yerr=s, capsize=7, color=cols3[i], alpha=0.92,
                   edgecolor="#1E293B", linewidth=1.4, zorder=3, error_kw={"ecolor": "#1E293B", "elinewidth": 1.8})
            for j, pv in enumerate(pts):
                ax.scatter(x3[i] + (-0.11, 0.0, 0.11)[j % 3], pv, color=dcols3[i], s=78, zorder=5,
                           edgecolors="#FFFFFF", linewidths=1.1)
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
            ax.text(x3[i], top + pad * 0.45, txt, ha="center", va="bottom", fontsize=13.5, fontweight="bold", color=col_t)
        ax.set_title(title, fontsize=16.5, fontweight="bold", color="#0F172A", pad=10)
        ax.set_xticks(x3)
        ax.set_xticklabels(labels3, fontsize=14.0, fontweight="bold", color="#1E293B")
        ax.tick_params(axis="y", labelsize=13.5)
        ax.set_ylim(*ylim)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax3 = axes[2]
    ax3.set_facecolor("#F8FAFC")
    ax3.grid(axis="y", linestyle="--", linewidth=0.9, alpha=0.60, color="#CBD5E1", zorder=0)
    ax3.set_axisbelow(True)
    embs = ("quad_nominal", "quad_target_long_light", "cheetah")
    elbls = ["Nominal\nQuad", "Unseen Red\nQuad", "Cheetah\n(|v|/10)*"]
    xg = np.arange(3)
    w = 0.36
    for i, emb in enumerate(embs):
        info = dino_summary["per_embodiment"][emb]["metrics"]["primary_locomotion_mean"]
        bl, dn = info["metra_norm2m"], info["dino_v2_ratio025"]
        ax3.bar(xg[i] - w / 2, bl["mean"], width=w * 0.92, yerr=bl["std"], capsize=6, color=c_bl, alpha=0.90,
                edgecolor="#1E293B", linewidth=1.3, label="Vanilla METRA" if i == 0 else None, zorder=3,
                error_kw={"ecolor": "#1E293B", "elinewidth": 1.6})
        ax3.bar(xg[i] + w / 2, dn["mean"], width=w * 0.92, yerr=dn["std"], capsize=6, color=c_dn, alpha=0.92,
                edgecolor="#1E293B", linewidth=1.3, label="DINOv2 v2 (ρ=0.25)" if i == 0 else None, zorder=3,
                error_kw={"ecolor": "#1E293B", "elinewidth": 1.6})
        for j, pv in enumerate(bl["per_seed"]):
            ax3.scatter(xg[i] - w / 2 + (-0.06, 0.0, 0.06)[j % 3], pv, color=d_bl, s=60, zorder=5, edgecolors="#FFFFFF", linewidths=0.9)
        for j, pv in enumerate(dn["per_seed"]):
            ax3.scatter(xg[i] + w / 2 + (-0.06, 0.0, 0.06)[j % 3], pv, color=d_dn, s=60, zorder=5, edgecolors="#FFFFFF", linewidths=0.9)
        top_bl = max(bl["mean"] + bl["std"], max(bl["per_seed"]))
        top_dn = max(dn["mean"] + dn["std"], max(dn["per_seed"]))
        ax3.text(xg[i] - w / 2, top_bl + 0.025, f"{bl['mean']:.3f}", ha="center", va="bottom", fontsize=13.0, fontweight="bold", color="#334155")
        ax3.text(xg[i] + w / 2, top_dn + 0.025, f"{dn['mean']:.3f}\n(+{info['rel_change_pct']:.0f}%)",
                 ha="center", va="bottom", fontsize=13.5, fontweight="bold", color="#065F46")

    ax3.set_title("Primary Locomotion Score\nAcross All 3 Robots (n=3 SD)", fontsize=16.5, fontweight="bold", color="#0F172A", pad=10)
    ax3.set_xticks(xg)
    ax3.set_xticklabels(elbls, fontsize=13.8, fontweight="bold", color="#1E293B")
    ax3.tick_params(axis="y", labelsize=13.5)
    ax3.set_ylim(0.0, 1.06)
    ax3.legend(loc="upper right", fontsize=13.0, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.7)
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    print("Wrote:", out_path)


def plot_poster_offline_v2(bench: Dict[str, Any], out_path: Path) -> None:
    """Stacked 2-panel offline audit chart with exact speed-filtered protocol labels."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.8, 10.6), dpi=240, gridspec_kw={"height_ratios": [1.0, 1.08]})
    fig.patch.set_facecolor("#FFFFFF")

    qt = bench["quad_target_long_light"]
    models_top = [
        ("dino_v2_full", "DINOv2 v2\n(Ours)"),
        ("framediff", "FrameDiff\nCNN"),
        ("clip_raw", "CLIP ViT-B/32\n(Raw)"),
        ("clip_jitter6", "CLIP ViT-B/32\n(6-View)"),
        ("rgb_dodont", "RGB DoDont\nCNN"),
    ]
    y1 = np.arange(len(models_top))[::-1]
    h = 0.37
    wt_vals = [qt["walk_vs_tumble"][k]["rollout_auc"] for k, _ in models_top]
    wi_vals = [qt["walk_vs_idle"][k]["rollout_auc"] for k, _ in models_top]

    ax1.set_facecolor("#F8FAFC")
    ax1.grid(axis="x", linestyle="--", linewidth=0.9, alpha=0.60, color="#CBD5E1", zorder=0)
    ax1.set_axisbelow(True)
    ax1.axvline(0.5, color="#94A3B8", linestyle=":", linewidth=1.8, zorder=1)
    ax1.barh(y1 + h / 2, wt_vals, height=h * 0.90, color="#0F766E", edgecolor="#1E293B", linewidth=1.1, label="Walk vs. Tumble", zorder=3)
    ax1.barh(y1 - h / 2, wi_vals, height=h * 0.90, color="#2563EB", edgecolor="#1E293B", linewidth=1.1, label="Walk vs. Idle", zorder=3)

    for yi, vwt, vwi in zip(y1, wt_vals, wi_vals):
        ax1.text(vwt + 0.020, yi + h / 2, f"{vwt:.3f}", va="center", ha="left", fontsize=14.0, fontweight="bold", color="#065F46")
        col_wi = "#B91C1C" if vwi < 0.5 else "#1E40AF"
        suffix = " (inv!)" if vwi < 0.5 else ""
        ax1.text(vwi + 0.020, yi - h / 2, f"{vwi:.3f}{suffix}", va="center", ha="left", fontsize=14.0, fontweight="bold", color=col_wi,
                 bbox=dict(facecolor="#F8FAFC", edgecolor="none", pad=0.8) if vwi < 0.5 else None, zorder=5)

    ax1.set_yticks(y1)
    ax1.set_yticklabels([lbl for _, lbl in models_top], fontsize=13.8, fontweight="bold", color="#1E293B")
    ax1.set_xlim(0.0, 1.24)
    ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.tick_params(axis="x", labelsize=13.0)
    ax1.set_xlabel("Rollout ROC-AUC (Unseen Red Quad, N = 16 / regime)", fontsize=13.5, fontweight="bold", color="#334155")
    ax1.set_title("A. Unseen Red Quadruped: Walk vs. Tumble & Idle", fontsize=16.0, fontweight="bold", color="#0F172A", pad=8)
    ax1.legend(loc="lower right", fontsize=12.8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ch = bench["cheetah_speed_matched_flip_diagnostic"]["per_model"]
    models_bot = [
        ("dino_v2_static", "DINOv2 Static\n(CLS Pose)", "#0F766E"),
        ("dino_v2_full", "DINOv2 v2 Full\n(Pose-Gated)", "#0D9488"),
        ("clip_jitter6", "CLIP ViT-B/32\n(6-View)", "#64748B"),
        ("framediff", "FrameDiff CNN\n(Motion Only)", "#D97706"),
        ("dino_v2_motion", "DINOv2 Motion\n(Patch Delta)", "#EA580C"),
        ("rgb_dodont", "RGB DoDont\nCNN", "#B91C1C"),
    ]
    y2 = np.arange(len(models_bot))[::-1]
    c_vals = [ch[k]["auc_upright_vs_flipped"] for k, _, _ in models_bot]
    c_cols = [col for _, _, col in models_bot]

    ax2.set_facecolor("#F8FAFC")
    ax2.grid(axis="x", linestyle="--", linewidth=0.9, alpha=0.60, color="#CBD5E1", zorder=0)
    ax2.set_axisbelow(True)
    ax2.axvline(0.5, color="#B91C1C", linestyle="--", linewidth=1.8, alpha=0.60, zorder=1)
    ax2.text(0.52, -0.48, "0.50 Chance", fontsize=12.8, fontweight="bold", color="#B91C1C", va="bottom", ha="left")

    ax2.barh(y2, c_vals, height=0.64, color=c_cols, alpha=0.92, edgecolor="#1E293B", linewidth=1.1, zorder=3)
    for yi, v in zip(y2, c_vals):
        tag = " (inv!)" if v < 0.45 else ""
        tcol = "#B91C1C" if v < 0.45 else ("#065F46" if v > 0.70 else "#334155")
        ax2.text(v + 0.020, yi, f"{v:.3f}{tag}", va="center", ha="left", fontsize=14.0, fontweight="bold", color=tcol,
                 bbox=dict(facecolor="#F8FAFC", edgecolor="none", pad=1.0), zorder=5)

    ax2.set_yticks(y2)
    ax2.set_yticklabels([lbl for _, lbl, _ in models_bot], fontsize=13.8, fontweight="bold", color="#1E293B")
    ax2.set_xlim(0.0, 1.24)
    ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylim(-0.68, len(models_bot) - 0.35)
    ax2.tick_params(axis="x", labelsize=13.0)
    ax2.set_xlabel("Pairwise ROC-AUC (Speed-Filtered ≥1.5 m/s: Upright 4.57 vs. Flipped 2.72 m/s)", fontsize=12.5, fontweight="bold", color="#334155")
    ax2.set_title("B. Speed-Filtered Cheetah Flip Audit (400 Pairs / Class)", fontsize=16.0, fontweight="bold", color="#0F172A", pad=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.8, h_pad=1.3)
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    print("Wrote:", out_path)


def main() -> None:
    dino_summary = json.loads((_RES_DIR / "dino_v2_ratio025_norm2m_summary.json").read_text(encoding="utf-8"))
    fd_agg = _load_framediff_agg(_CACHE_DIR / "framediff_ratio025_all_logs")
    bench_json, _ = resolve_published_benchmark_artifacts(
        _RES_DIR, "offline_4scorer_benchmark"
    )
    bench = json.loads(bench_json.read_text(encoding="utf-8"))

    make_setup_and_filmstrip_assets()
    plot_poster_method_v2(_FIG_DIR / "poster_fig_method_v2.png")
    plot_poster_results_v2(dino_summary, fd_agg, _FIG_DIR / "poster_fig_results.png")
    plot_poster_offline_v2(bench, _FIG_DIR / "poster_fig_offline.png")


if __name__ == "__main__":
    main()
