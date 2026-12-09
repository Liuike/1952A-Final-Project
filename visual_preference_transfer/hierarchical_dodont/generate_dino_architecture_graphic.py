"""Generate a detailed, code-verified architecture graphic for the Frozen DINOv2 v2
posture-gated visual preference scorer and detached METRA+SAC coupling.

Output:
  artifacts/oscar_results/figures/dinov2_v2_architecture_detailed.png
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


OUT_PATH = (
    Path(__file__).resolve().parent
    / "artifacts"
    / "oscar_results"
    / "figures"
    / "dinov2_v2_architecture_detailed.png"
)


def draw_band(ax, x, y, w, h, title, fc, ec, title_color, title_x_offset=0.011):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.014",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(box)
    ax.text(
        x + title_x_offset,
        y + h - 0.011,
        title,
        fontsize=10.2,
        fontweight="bold",
        color=title_color,
        va="top",
        ha="left",
        zorder=5,
    )


def draw_card(
    ax,
    x,
    y,
    w,
    h,
    header,
    lines,
    *,
    fc="#FFFFFF",
    ec="#334155",
    header_fc="#334155",
    header_fg="#FFFFFF",
    step_num=None,
    badge=None,
    body_fontsize=8.1,
    line_spacing=0.0195,
    header_h=0.032,
):
    body = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.003,rounding_size=0.011",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5,
        zorder=3,
    )
    ax.add_patch(body)

    hdr = FancyBboxPatch(
        (x, y + h - header_h),
        w,
        header_h,
        boxstyle="round,pad=0.003,rounding_size=0.011",
        facecolor=header_fc,
        edgecolor=ec,
        linewidth=1.1,
        zorder=4,
    )
    ax.add_patch(hdr)

    title_x = x + 0.008
    if step_num is not None:
        s_txt = str(step_num)
        pill_w = 0.017 if len(s_txt) == 1 else 0.023
        pill_h = 0.020
        pill = FancyBboxPatch(
            (x + 0.0055, y + h - header_h + (header_h - pill_h) / 2),
            pill_w,
            pill_h,
            boxstyle="round,pad=0.0015,rounding_size=0.006",
            facecolor="#FFFFFF",
            edgecolor="none",
            zorder=5,
        )
        ax.add_patch(pill)
        ax.text(
            x + 0.0055 + pill_w / 2,
            y + h - header_h / 2,
            s_txt,
            fontsize=7.8,
            fontweight="bold",
            color=header_fc,
            ha="center",
            va="center",
            zorder=6,
        )
        title_x = x + 0.011 + pill_w

    ax.text(
        title_x,
        y + h - header_h / 2,
        header,
        fontsize=8.7,
        fontweight="bold",
        color=header_fg,
        ha="left",
        va="center",
        zorder=6,
    )

    if badge is not None:
        bw = max(0.044, 0.0049 * len(badge) + 0.010)
        bh = 0.019
        bx = x + w - bw - 0.0055
        by = y + h - header_h + (header_h - bh) / 2
        bpatch = FancyBboxPatch(
            (bx, by),
            bw,
            bh,
            boxstyle="round,pad=0.0015,rounding_size=0.005",
            facecolor="#FFFFFF",
            edgecolor="none",
            alpha=0.92,
            zorder=5,
        )
        ax.add_patch(bpatch)
        ax.text(
            bx + bw / 2,
            by + bh / 2,
            badge,
            fontsize=6.9,
            fontweight="bold",
            color=header_fc,
            ha="center",
            va="center",
            zorder=6,
        )

    cur_y = y + h - header_h - 0.012
    for item in lines:
        if isinstance(item, tuple):
            txt, weight, color, fs = item
        else:
            txt, weight, color, fs = item, "normal", "#1E293B", body_fontsize
        if txt == "":
            cur_y -= line_spacing * 0.42
            continue
        ax.text(
            x + 0.009,
            cur_y,
            txt,
            fontsize=fs,
            fontweight=weight,
            color=color,
            ha="left",
            va="top",
            zorder=6,
        )
        cur_y -= line_spacing


def draw_arrow(
    ax,
    p0,
    p1,
    *,
    color="#334155",
    lw=1.8,
    rad=0.0,
    ls="-",
    label=None,
    label_pos=None,
    label_fc="#FFFFFF",
    label_ec=None,
    label_fs=7.5,
):
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=6.0,head_width=3.8",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=8,
    )
    ax.add_patch(arr)
    if label:
        lx, ly = label_pos if label_pos is not None else ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
        ax.text(
            lx,
            ly,
            label,
            fontsize=label_fs,
            fontweight="bold",
            color=color,
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.18,rounding_size=0.12",
                facecolor=label_fc,
                edgecolor=label_ec or color,
                linewidth=0.8,
            ),
            zorder=9,
        )


def draw_poly_arrow(
    ax,
    pts,
    *,
    color="#334155",
    lw=1.8,
    ls="-",
    label=None,
    label_pos=None,
    label_fc="#FFFFFF",
    label_ec=None,
    label_fs=7.5,
):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=8)
    draw_arrow(
        ax,
        pts[-2],
        pts[-1],
        color=color,
        lw=lw,
        ls=ls,
        label=label,
        label_pos=label_pos,
        label_fc=label_fc,
        label_ec=label_ec,
        label_fs=label_fs,
    )


def build_figure(out_path: Path = OUT_PATH) -> None:
    fig = plt.figure(figsize=(19.8, 12.8), dpi=300, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ------------------------------------------------------------------
    # Title banner (y in [0.925, 0.992])
    # ------------------------------------------------------------------
    ax.text(
        0.018,
        0.985,
        "Frozen DINOv2 v2 Posture-Gated Visual Preference Architecture",
        fontsize=15.8,
        fontweight="bold",
        color="#0F172A",
        ha="left",
        va="top",
    )
    ax.text(
        0.018,
        0.955,
        "Pure-RGB offline fitting on 8 quad_nominal clips, batched ViT-S/14 factorized scoring, "
        "and detached EMA-scaled SAC shaping for state-normalized METRA (dino_scorer.py & guided_metra.py)",
        fontsize=9.4,
        color="#475569",
        ha="left",
        va="top",
    )

    top_pills = [
        ("ZERO TARGET LABELS", "#FEF2F2", "#B91C1C", "#991B1B"),
        ("RGB-ONLY PREF FEATURES", "#EFF6FF", "#1D4ED8", "#1E40AF"),
        ("0 RGB IN REPLAY", "#ECFDF5", "#047857", "#065F46"),
        ("METRA OBJECTIVE UNCHANGED", "#EEF2FF", "#4338CA", "#3730A3"),
    ]
    px = 0.982
    for text, pfc, pec, pfg in reversed(top_pills):
        pw = 0.0052 * len(text) + 0.014
        px -= pw
        pbox = FancyBboxPatch(
            (px, 0.963),
            pw,
            0.023,
            boxstyle="round,pad=0.0015,rounding_size=0.007",
            facecolor=pfc,
            edgecolor=pec,
            linewidth=1.0,
            zorder=6,
        )
        ax.add_patch(pbox)
        ax.text(
            px + pw / 2,
            0.9745,
            text,
            fontsize=7.3,
            fontweight="bold",
            color=pfg,
            ha="center",
            va="center",
            zorder=7,
        )
        px -= 0.0065

    # ------------------------------------------------------------------
    # STAGE 1 — OFFLINE PREFERENCE FITTING  y in [0.715, 0.928]
    # ------------------------------------------------------------------
    draw_band(
        ax,
        0.015,
        0.716,
        0.970,
        0.214,
        "STAGE 1 — OFFLINE PREFERENCE FITTING  (Run Once on 8 Pinned quad_nominal Clips  |  Zero Target Labels  |  Frozen SHA-256 Artifact)",
        fc="#F0FDFA",
        ec="#0D9488",
        title_color="#0F766E",
    )

    # Card 1: Source Clips
    draw_card(
        ax,
        0.025,
        0.728,
        0.205,
        0.168,
        "8 Pinned Source Clips",
        [
            ("4 Expert Walk ('Do') + 4 Random ('Don't')", "bold", "#0F766E", 8.0),
            "DMC quad_nominal (SHA-256 pinned NPZ)",
            "Slice [200:500:2] -> 150 frames @ 25 Hz",
            "Render: 128x128 uint8, camera_id='y'",
            r"149 pairs/clip = 1,192 pairs $(f_{t-1}, f_t)$",
            "4 prespecified paired episode-disjoint folds",
            "Matched 40 ms inter-frame delta (dt=0.04s)",
        ],
        fc="#FFFFFF",
        ec="#0F766E",
        header_fc="#0F766E",
        step_num=1,
        line_spacing=0.0175,
    )

    # Card 2a (Top): Static 6-View Color Jitter -> CLS
    draw_card(
        ax,
        0.264,
        0.816,
        0.222,
        0.080,
        "6-View Color Jitter -> CLS",
        [
            (r"Static stream only (applied to $f_t$):", "bold", "#0F766E", 7.8),
            "orig | gray | GBR | BRG | warm | cool -> ViT-S/14",
            r"6 x 1,192 = 7,152 L2-norm CLS tokens ($z_t \in \mathbb{S}^{383}$)",
        ],
        fc="#FFFFFF",
        ec="#0F766E",
        header_fc="#0F766E",
        step_num="2a",
        header_h=0.026,
        line_spacing=0.0155,
    )

    # Card 2b (Bottom): Original Pairs -> Patch-Delta Features
    draw_card(
        ax,
        0.264,
        0.728,
        0.222,
        0.079,
        "Original Pairs -> Patch-Delta Feats",
        [
            (r"Motion stream (un-jittered $f_{t-1}, f_t$):", "bold", "#1D4ED8", 7.8),
            "Frozen ViT-S/14 L2-norm patches (256x384)",
            r"1,192 pairs -> 1,156-d summary vector $x_\Delta$",
        ],
        fc="#FFFFFF",
        ec="#2563EB",
        header_fc="#2563EB",
        step_num="2b",
        header_h=0.026,
        line_spacing=0.0155,
    )

    # Card 3: Dual-Head Fit & 4-Fold CV
    draw_card(
        ax,
        0.520,
        0.728,
        0.232,
        0.168,
        "Dual-Head Fit & 4-Fold CV",
        [
            ("Static Prototypes (0 learned weights):", "bold", "#0F766E", 8.0),
            r"  $\mu_{\mathrm{do}}, \mu_{\mathrm{dont}} = \mathrm{norm}(\mathrm{mean}(z_{\mathrm{cls}})) \in \mathbb{S}^{383}$",
            ("Motion Probe (1,156-d patch deltas):", "bold", "#1D4ED8", 8.0),
            "  StandardScaler + L2 LogisticRegression",
            "  C = 0.005 selected from {0.005, 0.02, 0.1, 0.5, 2.0}",
            "  4-fold episode CV (fused score):",
            ("  ROC-AUC = 0.9998  |  Bal-Acc = 0.9723", "bold", "#0F172A", 8.0),
        ],
        fc="#FFFFFF",
        ec="#0F766E",
        header_fc="#0F766E",
        step_num=3,
        line_spacing=0.0175,
    )

    # Card 4: OOF Calibration & Freeze
    draw_card(
        ax,
        0.778,
        0.728,
        0.197,
        0.168,
        "OOF Calib & Freeze",
        [
            (r"4-fold OOF stats ($\tau = 1.5$, neg_only):", "bold", "#0F766E", 7.9),
            r"  Static (6-view OOF): $\mu_{\mathrm{st}}=0.0225$, $\sigma_{\mathrm{st}}=0.0557$",
            r"  Motion (OOF): $\mu_{\mathrm{mo}}=0.5156$, $\sigma_{\mathrm{mo}}=6.1019$",
            "Artifact: dino_v2_head.pt (27 KB)",
            "SHA-256: 3e39beec75c3 (checked pre-load)",
            "All buffers frozen (requires_grad = False)",
            "Source Do/Don't mean: +0.441 / -0.530",
        ],
        fc="#FFFFFF",
        ec="#0F766E",
        header_fc="#0F766E",
        step_num=4,
        badge="FROZEN 27 KB",
        line_spacing=0.0175,
    )

    # Band 1 split arrows: 1 -> 2a (f_t) & 1 -> 2b (f_{t-1}, f_t) -> 3 -> 4
    draw_poly_arrow(
        ax,
        [(0.230, 0.838), (0.246, 0.838), (0.246, 0.856), (0.264, 0.856)],
        color="#0F766E",
        lw=1.7,
        label=r"$f_t$",
        label_pos=(0.246, 0.875),
        label_fc="#F0FDFA",
        label_fs=7.4,
    )
    draw_poly_arrow(
        ax,
        [(0.230, 0.782), (0.246, 0.782), (0.246, 0.768), (0.264, 0.768)],
        color="#2563EB",
        lw=1.7,
        label=r"$f_{t-1},f_t$",
        label_pos=(0.246, 0.745),
        label_fc="#EFF6FF",
        label_fs=6.8,
    )
    draw_arrow(
        ax,
        (0.486, 0.856),
        (0.520, 0.856),
        color="#0F766E",
        lw=1.7,
        label="CLS",
        label_pos=(0.503, 0.873),
        label_fc="#F0FDFA",
        label_fs=7.1,
    )
    draw_arrow(
        ax,
        (0.486, 0.768),
        (0.520, 0.768),
        color="#2563EB",
        lw=1.7,
        label=r"$x_\Delta$",
        label_pos=(0.503, 0.785),
        label_fc="#EFF6FF",
        label_fs=7.3,
    )
    draw_arrow(ax, (0.752, 0.812), (0.778, 0.812), color="#0F766E", lw=1.8)

    # ------------------------------------------------------------------
    # STAGE 2 — FROZEN DINOv2 v2 EPOCH SCORER  y in [0.352, 0.674]
    # ------------------------------------------------------------------
    draw_band(
        ax,
        0.015,
        0.352,
        0.970,
        0.324,
        "STAGE 2 — FROZEN DINOv2 v2 EPOCH SCORER  (One Encoding per Frame, Batched at 256  |  ~4,024 fps on L40S  |  dino_scorer.py)",
        fc="#F8FAFC",
        ec="#2563EB",
        title_color="#1D4ED8",
    )

    # Card 5: Capture & Preprocessing
    draw_card(
        ax,
        0.025,
        0.365,
        0.184,
        0.276,
        "Capture & Preproc",
        [
            ("DinoFrameCaptureWrapper:", "bold", "#1E293B", 8.1),
            "128x128x3 uint8 RGB (cam 'y')",
            "0 ViT math in rollout workers",
            "Meta: ep_uid, ep_step, ep_term,",
            r"  lag $\ell$ (40 ms: $\ell=1$ quad, $\ell=2$ cheetah)",
            "",
            ("score_dino_epoch_paths():", "bold", "#1D4ED8", 8.1),
            "1. Pops 'dino_rgb' BEFORE replay",
            "2. Concat epoch (8x200 = 1,600 fr)",
            "3. Bilinear resize (antialias=True)",
            "   128x128 -> 224x224, / 255.0",
            "4. ImageNet mean/std norm",
        ],
        fc="#FFFFFF",
        ec="#334155",
        header_fc="#334155",
        step_num=5,
        badge="POPS RGB",
        line_spacing=0.0185,
    )

    # Card 6: Frozen DINOv2 ViT-S/14 Backbone
    draw_card(
        ax,
        0.232,
        0.365,
        0.206,
        0.276,
        "Frozen ViT-S/14",
        [
            ("Pure PyTorch 3.8 DINOv2ViTSmall", "bold", "#1D4ED8", 8.1),
            "dinov2_vits14_pretrain.pth (strict=True)",
            "SHA-256: b938bf1b... (eval, 0 grad, fp16)",
            "",
            (r"Epoch Encoding (7 batches, $\leq$256 fr each):", "bold", "#1E293B", 7.9),
            "• PatchEmbed Conv2d(3->384, k=14, s=14)",
            "    -> 16x16 = 256 patches + 1 [CLS]",
            "• Bicubic PosEmbed (518 -> 224 px,",
            "    interpolate_offset = 0.1)",
            "• 12x ViT Block: 6 heads, dim=384,",
            "    MLP=1536, LayerScale, SDPA",
            "• LayerNorm -> L2-normalize outputs:",
            (r"  $z_t \in \mathbb{R}^{384}$  &  $P_t \in \mathbb{R}^{256 \times 384}$", "bold", "#1D4ED8", 8.1),
        ],
        fc="#EFF6FF",
        ec="#1D4ED8",
        header_fc="#1D4ED8",
        step_num=6,
        badge="FROZEN fp16",
        line_spacing=0.0174,
    )

    # Card 7a (Upper): Static Posture Stream
    draw_card(
        ax,
        0.478,
        0.511,
        0.236,
        0.130,
        "Static Posture (u_st)",
        [
            (r"Current-frame CLS token $z_t \in \mathbb{S}^{383}$:", "bold", "#0F766E", 7.9),
            "Data-derived prototypes (0 learned weights):",
            (r"  $s_{\mathrm{st}} = z_t^\top (\mu_{\mathrm{do}} - \mu_{\mathrm{dont}})$", "bold", "#0F172A", 8.4),
            r"OOF standardization + tanh ($\tau=1.5$):",
            (r"  $u_{\mathrm{st}} = \tanh((s_{\mathrm{st}} - \mu_{\mathrm{st}}) / (1.5\,\sigma_{\mathrm{st}}))$", "bold", "#0F766E", 8.2),
        ],
        fc="#FFFFFF",
        ec="#0F766E",
        header_fc="#0F766E",
        step_num="7a",
        badge="FIXED PROTOS",
        line_spacing=0.0176,
    )

    # Card 7b (Lower): Semantic Motion Stream
    draw_card(
        ax,
        0.478,
        0.365,
        0.236,
        0.134,
        "Semantic Motion (u_mo)",
        [
            (r"Contiguous pair $(P_{t-\ell}, P_t)$ at 40 ms lag:", "bold", "#1D4ED8", 7.9),
            r"$\Delta P = P_t - P_{t-\ell} \in \mathbb{R}^{256\times 384}$,  $m_p = \|\Delta P_p\|_2$",
            r"1,156-d: $\mathrm{mean}(\Delta P) \parallel \mathrm{mean}(|\Delta P|) \parallel \mathrm{std}(|\Delta P|)$",
            r"  $\parallel\ [\mathrm{mean}, \mathrm{std}, \mathrm{p90}, \mathrm{p50}](m_p)$",
            r"StandardScaler + L2 LogReg $\rightarrow$ decision $s_{\mathrm{mo}}$",
            (r"  $u_{\mathrm{mo}} = \tanh((s_{\mathrm{mo}} - \mu_{\mathrm{mo}}) / (1.5\,\sigma_{\mathrm{mo}}))$", "bold", "#1D4ED8", 8.1),
        ],
        fc="#FFFFFF",
        ec="#2563EB",
        header_fc="#2563EB",
        step_num="7b",
        badge="1,156-d",
        line_spacing=0.0160,
    )

    # Card 8: Asymmetric neg_only Fusion
    draw_card(
        ax,
        0.752,
        0.365,
        0.223,
        0.276,
        "neg_only Fusion",
        [
            ("Throttles inverted tumbling while", "bold", "#047857", 8.0),
            ("preserving neutral-posture motion:", "bold", "#047857", 8.0),
            "",
            (r"pos_gate $= \mathrm{clip}(1 + u_{\mathrm{st}},\, 0,\, 1)$", "bold", "#0F172A", 8.3),
            (r"$u_{\mathrm{mo}}^{\mathrm{gated}} = u_{\mathrm{mo}}$   if $u_{\mathrm{mo}} \leq 0$", "bold", "#0F172A", 8.1),
            (r"           $=$ pos_gate $\cdot\ u_{\mathrm{mo}}$   if $u_{\mathrm{mo}} > 0$", "bold", "#0F172A", 8.1),
            (r"$s_t = \mathrm{clip}(0.5\,(u_{\mathrm{st}} + u_{\mathrm{mo}}^{\mathrm{gated}}), -1, 1)$", "bold", "#047857", 8.2),
            "",
            ("Contiguity & Warmup Contract:", "bold", "#334155", 8.0),
            r"• Requires same ep_uid, step diff 1,",
            r"  and !ep_term across $t-\ell \dots t-1$",
            r"• First $\ell$ steps / breaks $\rightarrow s_t=0.0$ (warmup)",
            "• Fail-closed check on any NaN/Inf",
        ],
        fc="#ECFDF5",
        ec="#047857",
        header_fc="#047857",
        step_num=8,
        badge="s_t in [-1, 1]",
        line_spacing=0.0176,
    )

    # Arrows inside Stage 2
    draw_arrow(ax, (0.209, 0.503), (0.232, 0.503), color="#1D4ED8")
    draw_arrow(
        ax,
        (0.438, 0.562),
        (0.478, 0.576),
        color="#0F766E",
        label=r"$z_t$",
        label_pos=(0.458, 0.590),
        label_fc="#F0FDFA",
        label_fs=7.7,
    )
    draw_arrow(
        ax,
        (0.438, 0.442),
        (0.478, 0.432),
        color="#2563EB",
        label=r"$P_{t-\ell}, P_t$",
        label_pos=(0.458, 0.408),
        label_fc="#EFF6FF",
        label_fs=7.1,
    )
    draw_arrow(
        ax,
        (0.714, 0.576),
        (0.752, 0.548),
        color="#0F766E",
        label=r"$u_{\mathrm{st}}$",
        label_pos=(0.733, 0.583),
        label_fc="#F0FDFA",
        label_fs=7.7,
    )
    draw_arrow(
        ax,
        (0.714, 0.432),
        (0.752, 0.460),
        color="#2563EB",
        label=r"$u_{\mathrm{mo}}$",
        label_pos=(0.733, 0.422),
        label_fc="#EFF6FF",
        label_fs=7.7,
    )

    # Clean orthogonal dashed frozen-head bus between Stage 1 (y=0.716) and Stage 2 (y=0.676): channel y=0.696
    ax.plot([0.876, 0.876], [0.728, 0.696], color="#0F766E", lw=1.5, ls="--", zorder=8)
    ax.plot([0.596, 0.876], [0.696, 0.696], color="#0F766E", lw=1.5, ls="--", zorder=8)
    draw_arrow(ax, (0.596, 0.696), (0.596, 0.641), color="#0F766E", lw=1.5, ls="--")
    draw_arrow(ax, (0.863, 0.696), (0.863, 0.641), color="#0F766E", lw=1.5, ls="--")
    ax.text(
        0.736,
        0.696,
        r"Frozen bundle (dino_v2_head.pt $\rightarrow$ 7a, 7b, 8): $\mu_{\mathrm{do}}, \mu_{\mathrm{dont}}$, LogReg, OOF stats, gate",
        fontsize=7.4,
        fontweight="bold",
        color="#0F766E",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.18,rounding_size=0.12",
            facecolor="#F0FDFA",
            edgecolor="#0F766E",
            linewidth=0.8,
        ),
        zorder=9,
    )

    # ------------------------------------------------------------------
    # STAGE 3 — ONLINE METRA + DETACHED SAC COUPLING  y in [0.048, 0.304]
    # ------------------------------------------------------------------
    draw_band(
        ax,
        0.015,
        0.048,
        0.970,
        0.258,
        "STAGE 3 — ONLINE TARGET SKILL DISCOVERY  (2M State-Normalized Transitions  |  Detached SAC-Only Shaping  |  guided_metra.py)",
        fc="#F8FAFC",
        ec="#4338CA",
        title_color="#3730A3",
        title_x_offset=0.215,
    )

    # Card 9: Normalized Env & Replay Buffer
    draw_card(
        ax,
        0.025,
        0.090,
        0.206,
        0.182,
        "Env & Scalar Replay",
        [
            ("Fixed Unlabeled Obs Normalizer:", "bold", "#334155", 8.0),
            "Per-dim (mean, std) from 10k x 50 random",
            "  rollouts (SHA-256 pinned per target)",
            ("Scalar-Only Replay Buffer (1M cap):", "bold", "#334155", 8.0),
            r"Stores $(s_{\mathrm{norm}}, a, s'_{\mathrm{norm}}, z, s_t)$ — 0 RGB",
            "1,600 transitions/epoch (8 x 200 steps)",
            "100 opt epochs x 256 minibatch/epoch",
        ],
        fc="#FFFFFF",
        ec="#334155",
        header_fc="#334155",
        step_num=9,
        badge="0 RGB",
        line_spacing=0.0185,
    )

    # Card 10: Unmodified METRA Representation
    draw_card(
        ax,
        0.264,
        0.090,
        0.214,
        0.182,
        "METRA (phi & dual)",
        [
            ("METRA Objective 100% Unchanged:", "bold", "#3730A3", 8.0),
            r"Encoder $\phi_\theta(s) \in \mathbb{R}^4$ (unit skill $\|z\|_2 = 1$)",
            r"Dual constraint (dual_dist='one'):",
            r"  $\|\phi_\theta(s') - \phi_\theta(s)\|_2 \leq 1$  (dual_lam)",
            "Computes raw intrinsic reward:",
            (r"  $r_M = (\phi_\theta(s') - \phi_\theta(s))^\top z$", "bold", "#3730A3", 8.2),
            (r"Trains on $r_M$ only — 0 grad from $s_t$", "bold", "#B91C1C", 7.9),
        ],
        fc="#EEF2FF",
        ec="#4338CA",
        header_fc="#4338CA",
        step_num=10,
        badge="UNCHANGED OBJ",
        line_spacing=0.0185,
    )

    # Card 11: Bias-Corrected EMA Std-Ratio Scaling
    draw_card(
        ax,
        0.512,
        0.090,
        0.232,
        0.182,
        "EMA Ratio Scaling",
        [
            (r"Zero per-robot tuning ($\rho=0.25, m=0.005$):", "bold", "#92400E", 7.9),
            "Minibatch float64 stds (unbiased=False):",
            r"  $\mathrm{EMA}_m \leftarrow (1-m)\mathrm{EMA}_m + m\,\mathrm{std}(r_M)$",
            r"  $\mathrm{EMA}_s \leftarrow (1-m)\mathrm{EMA}_s + m\,\mathrm{std}(s_t)$",
            r"  $\hat{\sigma} = \mathrm{EMA} / (1 - (1-m)^t)$  (bias-corrected)",
            (r"$\lambda_{\mathrm{eff}} = \min(\rho\,\hat{\sigma}_m / \max(\hat{\sigma}_s, 10^{-4}),\, 10)$", "bold", "#92400E", 8.0),
            (r"$r_{\mathrm{SAC}} = \mathrm{sg}(r_M + \lambda_{\mathrm{eff}}\, s_t)$  [auto: 0.35-0.65]", "bold", "#0F172A", 8.0),
        ],
        fc="#FFFBEB",
        ec="#D97706",
        header_fc="#D97706",
        step_num=11,
        badge="DETACHED",
        line_spacing=0.0185,
    )

    # Card 12: SAC Critics & Skill-Conditioned Actor
    draw_card(
        ax,
        0.778,
        0.090,
        0.197,
        0.182,
        "SAC Critics & Actor",
        [
            ("Twin Q-Critics (1024x2 MLP):", "bold", "#047857", 8.0),
            r"  Target uses $r_{\mathrm{SAC}}$ ($\gamma=0.99, \tau=5\mathrm{e}{-3}$)",
            ("Skill Policy " + r"$\pi(a \mid s, z)$:", "bold", "#047857", 8.0),
            r"  Updates via learned $Q$ + entropy ($\alpha=0.01$)",
            "  Continuous 4D unit skills, lr = 1e-4",
            ("Unseen Red Quad (2M, 3 seeds):", "bold", "#0F172A", 7.9),
            "  +142% primary | 90.2% up | 18.2m disp",
        ],
        fc="#ECFDF5",
        ec="#047857",
        header_fc="#047857",
        step_num=12,
        badge="Q + ENTROPY",
        line_spacing=0.0185,
    )

    # Cross-band channel between Stage 2 (y=0.352) and Stage 3 (y=0.306): center y=0.329
    # 1. Env rollout RGB: Card 9 (left side) -> Card 5
    draw_poly_arrow(
        ax,
        [(0.056, 0.272), (0.056, 0.365)],
        color="#334155",
        lw=1.8,
        label="rollout RGB",
        label_pos=(0.056, 0.329),
        label_fc="#F8FAFC",
        label_fs=7.4,
    )
    # 2. Detached s_t insertion: Card 8 -> Card 9 ONLY (cleanly routed at y=0.329, entering right of rollout arrow!)
    draw_poly_arrow(
        ax,
        [(0.863, 0.365), (0.863, 0.329), (0.165, 0.329), (0.165, 0.272)],
        color="#047857",
        lw=1.9,
        label=r"detached scalar $s_t \in [-1, 1]$  (inserted into replay BEFORE SAC updates)",
        label_pos=(0.525, 0.329),
        label_fc="#ECFDF5",
        label_fs=7.8,
    )

    # Band 3 primary arrows (honest replay-minibatch wiring!)
    draw_arrow(
        ax,
        (0.231, 0.181),
        (0.264, 0.181),
        color="#4338CA",
        lw=1.8,
        label=r"$s,s',z$",
        label_pos=(0.2475, 0.203),
        label_fc="#EEF2FF",
        label_fs=7.0,
    )
    draw_arrow(
        ax,
        (0.478, 0.181),
        (0.512, 0.181),
        color="#4338CA",
        lw=1.8,
        label=r"$r_M$",
        label_pos=(0.495, 0.203),
        label_fc="#EEF2FF",
        label_fs=7.5,
    )
    draw_arrow(
        ax,
        (0.744, 0.181),
        (0.778, 0.181),
        color="#D97706",
        lw=1.8,
        label=r"$r_{\mathrm{SAC}}$",
        label_pos=(0.761, 0.203),
        label_fc="#FFFBEB",
        label_fs=7.3,
    )

    # Bottom minibatch rail inside Stage 3 (y=0.068): Card 9 -> Card 11 (sampled s_t) & Card 9 -> Card 12 (sampled s,a,s',z)
    ax.plot([0.128, 0.128], [0.090, 0.067], color="#334155", lw=1.5, ls="--", zorder=8)
    ax.plot([0.128, 0.876], [0.067, 0.067], color="#334155", lw=1.5, ls="--", zorder=8)
    draw_arrow(ax, (0.628, 0.067), (0.628, 0.090), color="#047857", lw=1.6, ls="--")
    draw_arrow(ax, (0.876, 0.067), (0.876, 0.090), color="#334155", lw=1.6, ls="--")
    ax.text(
        0.382,
        0.067,
        r"same replay minibatch: sampled $s_t$ $\rightarrow$ EMA scaling",
        fontsize=7.3,
        fontweight="bold",
        color="#065F46",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.15,rounding_size=0.10",
            facecolor="#ECFDF5",
            edgecolor="#047857",
            linewidth=0.75,
        ),
        zorder=9,
    )
    ax.text(
        0.752,
        0.067,
        r"sampled $(s_{\mathrm{norm}}, a, s'_{\mathrm{norm}}, z)$ $\rightarrow$ SAC",
        fontsize=7.3,
        fontweight="bold",
        color="#334155",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.15,rounding_size=0.10",
            facecolor="#F8FAFC",
            edgecolor="#334155",
            linewidth=0.75,
        ),
        zorder=9,
    )

    # ------------------------------------------------------------------
    # Footer note
    # ------------------------------------------------------------------
    ax.text(
        0.018,
        0.021,
        r"Verified against visual_preference_transfer/hierarchical_dodont/dino_scorer.py (bundle 3e39beec75c3, 27 KB) "
        r"and online/guided_metra.py (ratio_ema_std).  "
        r"Notation: $\mathrm{sg}(\cdot)$ = stop-gradient/detached; $\mathbb{S}^{383}$ = L2 unit sphere; $\ell$ = matched 40 ms lag.",
        fontsize=8.0,
        color="#64748B",
        ha="left",
        va="center",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved detailed DINOv2 v2 architecture graphic to: {out_path}")


if __name__ == "__main__":
    build_figure()
