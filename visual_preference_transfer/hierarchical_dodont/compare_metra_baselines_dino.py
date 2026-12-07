"""Compare old (unnormalized 1M) vs. new (normalized 2M) METRA baselines with visual renders & frozen DINOv2 rewards."""

import argparse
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

WIDTH, HEIGHT = 352, 240
HEADER_H = 56
FOOTER_H = 44
GAP = 8


def _load_run_policy(run_dir: Path) -> Tuple[Any, int, bool, Optional[np.ndarray], Optional[np.ndarray], float]:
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
    capture_display: bool = True,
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
        if capture_display:
            display_frames.append(
                np.ascontiguousarray(physics.render(height=HEIGHT, width=WIDTH, camera_id=cam), dtype=np.uint8)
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

    # Pad initial `lag` warmup frames with 0.0 for frame-aligned HUD / trace indexing
    pad = np.zeros(lag, dtype=np.float32)
    s_aligned = np.concatenate([pad, scores])
    st_aligned = np.concatenate([pad, u_st])
    mo_aligned = np.concatenate([pad, u_mo])
    mog_aligned = np.concatenate([pad, u_mo_g])

    dt = times[1] - times[0] if len(times) > 1 else 0.04
    fps = round(1.0 / max(dt, 1e-6), 4)
    return {
        "display_frames": display_frames,
        "fps": fps,
        "times": np.asarray(times, dtype=np.float32),
        "uprights": np.asarray(uprights, dtype=np.float32),
        "disps": np.asarray(disps, dtype=np.float32),
        "dino_score": s_aligned,
        "dino_u_st": st_aligned,
        "dino_u_mo": mo_aligned,
        "dino_u_mo_gated": mog_aligned,
        "dino_score_mean": float(np.mean(scores)),
        "dino_u_st_mean": float(np.mean(u_st)),
        "dino_u_mo_mean": float(np.mean(u_mo)),
        "dino_u_mo_gated_mean": float(np.mean(u_mo_g)),
        "dino_prob_mean": float(np.mean(probs)),
        "phys_metrics": phys_metrics,
    }


def _score_color(val: float) -> str:
    if val >= 0.20:
        return "#4CE08A"
    if val >= -0.10:
        return "#F5C259"
    return "#FF6B6B"


def _render_multipanel_video(
    panels: Sequence[Tuple[str, List[Dict[str, Any]], List[int]]],
    target: str,
    reset_seed: int,
    mp4_path: Path,
    gif_path: Path,
) -> None:
    font_dir = Path(get_data_path()) / "fonts" / "ttf"
    title_font = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), 15)
    sub_font = ImageFont.truetype(str(font_dir / "DejaVuSans.ttf"), 12)
    hud_font = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), 12)

    n_panels = len(panels)
    total_w = n_panels * WIDTH + (n_panels - 1) * GAP
    total_h = HEADER_H + HEIGHT + FOOTER_H
    fps = panels[0][1][0]["fps"]
    n_skills = len(panels[0][1])

    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    gif_frames: List[np.ndarray] = []
    gif_stride = 2 if fps <= 30 else 3

    with TemporaryDirectory(dir=str(mp4_path.parent)) as tmp:
        tmp_mp4 = Path(tmp) / "out.mp4"
        with imageio.get_writer(str(tmp_mp4), fps=fps, codec="libx264", macro_block_size=1) as writer:
            for k in range(n_skills):
                max_len = max(len(p[1][k]["display_frames"]) for p in panels)
                bg = Image.new("RGB", (total_w, total_h), "#121E2D")
                draw_bg = ImageDraw.Draw(bg)
                skill_tags = " / ".join("opt {:02d}".format(p[2][k]) for p in panels)
                draw_bg.text(
                    (10, 7),
                    "{}  |  {}  |  reset {}  |  Frozen DINOv2 (quad_nominal 8-clip)".format(
                        target, skill_tags, reset_seed
                    ),
                    font=sub_font,
                    fill="#B9CDE3",
                )
                for p_idx, (label, _rollouts, _sids) in enumerate(panels):
                    x0 = p_idx * (WIDTH + GAP)
                    draw_bg.text((x0 + 10, 29), label, font=title_font, fill="#FFFFFF")

                for f_idx in range(max_len):
                    canvas = bg.copy()
                    draw = ImageDraw.Draw(canvas)
                    elapsed = f_idx / fps
                    draw.text(
                        (total_w - 64, 7),
                        "{:5.2f} s".format(elapsed),
                        font=sub_font,
                        fill="#D4E2F1",
                    )
                    for p_idx, (_label, rollouts, _sids) in enumerate(panels):
                        r = rollouts[k]
                        idx = min(f_idx, len(r["display_frames"]) - 1)
                        x0 = p_idx * (WIDTH + GAP)
                        canvas.paste(Image.fromarray(r["display_frames"][idx]), (x0, HEADER_H))

                        s_val = float(r["dino_score"][idx])
                        st_val = float(r["dino_u_st"][idx])
                        mo_val = float(r["dino_u_mo"][idx])
                        disp_val = float(r["disps"][idx])
                        up_val = float(r["uprights"][idx])
                        y_foot = HEADER_H + HEIGHT + 5
                        draw.text(
                            (x0 + 8, y_foot),
                            "DINO s={:+.2f}".format(s_val),
                            font=hud_font,
                            fill=_score_color(s_val),
                        )
                        draw.text(
                            (x0 + 110, y_foot),
                            "st={:+.2f}  mo={:+.2f}".format(st_val, mo_val),
                            font=sub_font,
                            fill="#DCE7F3",
                        )
                        draw.text(
                            (x0 + 8, y_foot + 19),
                            "disp={:.2f} m   upright={:+.2f}   avg_s={:+.2f}".format(
                                disp_val, up_val, r["dino_score_mean"]
                            ),
                            font=sub_font,
                            fill="#9FB7D0",
                        )
                    arr = np.asarray(canvas)
                    writer.append_data(arr)
                    if f_idx % gif_stride == 0:
                        gif_frames.append(arr)
        tmp_mp4.replace(mp4_path)

    gif_fps = max(6.0, fps / float(gif_stride))
    imageio.mimsave(str(gif_path), gif_frames, duration=1.0 / gif_fps, loop=0)


def _draw_comparison_figure(
    summary: Dict[str, Any],
    traces: Dict[str, Dict[str, Dict[str, Any]]],
    out_path: Path,
) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#46586B", "axes.linewidth": 0.8})
    fig = plt.figure(figsize=(14.5, 9.2), facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.26,
                          left=0.06, right=0.97, top=0.88, bottom=0.08)

    fig.suptitle(
        "Old Unnormalized 1M METRA vs. New Normalized 2M METRA — Physical & Frozen DINOv2 Reward Comparison",
        fontsize=14,
        fontweight="bold",
        color="#152538",
        y=0.96,
    )
    fig.text(
        0.5,
        0.922,
        "Seed 0 final checkpoints evaluated on 4 matched skills (reset 101) with frozen quad_nominal DINOv2 posture-gated head (bundle_569553fa8d7a)",
        ha="center",
        fontsize=9.8,
        color="#46586B",
    )

    groups = [
        ("quad_nominal", "Quad Nominal"),
        ("quad_target_long_light", "Quad Long-Light"),
        ("cheetah", "Cheetah"),
    ]
    c_old = "#6C8EAD"
    c_new = "#E07A5F"
    c_disc = "#2A9D8F"

    # Panel A: Frozen DINOv2 Fused Score s_t
    ax0 = fig.add_subplot(gs[0, 0])
    xs = np.arange(len(groups))
    w = 0.26
    old_s = [summary[g]["old_1m"]["dino_score_mean"] for g, _ in groups]
    new_s = [summary[g]["new_2m_cont"]["dino_score_mean"] for g, _ in groups]
    ax0.bar(xs - w / 2, old_s, width=w, color=c_old, label="Old METRA (1M, unnorm)")
    ax0.bar(xs + w / 2, new_s, width=w, color=c_new, label="New METRA (2M, norm d=4)")
    disc_s = summary["cheetah"]["new_2m_disc"]["dino_score_mean"]
    ax0.bar([2 + 1.5 * w], [disc_s], width=w, color=c_disc, label="New METRA (2M, norm d=16 disc)")
    ax0.axhline(0.0, color="#666666", lw=0.8, ls="--")
    ax0.set_xticks(xs)
    ax0.set_xticklabels([lbl for _, lbl in groups])
    ax0.set_ylabel("Mean Frozen DINOv2 Score $s_t$")
    ax0.set_title("A. Frozen DINOv2 Fused Reward $s_t$", fontweight="bold", color="#152538")
    ax0.set_ylim(-0.65, 0.75)
    ax0.grid(axis="y", alpha=0.25)
    ax0.legend(frameon=False, fontsize=8, loc="upper left")
    for i, (ov, nv) in enumerate(zip(old_s, new_s)):
        ax0.text(i - w / 2, ov + (0.03 if ov >= 0 else -0.06), "{:+.2f}".format(ov), ha="center", fontsize=8)
        ax0.text(i + w / 2, nv + (0.03 if nv >= 0 else -0.06), "{:+.2f}".format(nv), ha="center", fontsize=8)
    ax0.text(2 + 1.5 * w, disc_s + (0.03 if disc_s >= 0 else -0.06), "{:+.2f}".format(disc_s), ha="center", fontsize=8)

    # Panel B: DINOv2 Posture (u_st) vs Motion (u_mo)
    ax1 = fig.add_subplot(gs[0, 1])
    x_pos = np.arange(len(groups))
    bw = 0.18
    ax1.bar(x_pos - 1.5 * bw, [summary[g]["old_1m"]["dino_u_st_mean"] for g, _ in groups],
            width=bw, color="#4A709A", label="Old: Posture $u_{st}$")
    ax1.bar(x_pos - 0.5 * bw, [summary[g]["old_1m"]["dino_u_mo_mean"] for g, _ in groups],
            width=bw, color="#A8C5E0", label="Old: Motion $u_{mo}$")
    ax1.bar(x_pos + 0.5 * bw, [summary[g]["new_2m_cont"]["dino_u_st_mean"] for g, _ in groups],
            width=bw, color="#C8553D", label="New (d=4): Posture $u_{st}$")
    ax1.bar(x_pos + 1.5 * bw, [summary[g]["new_2m_cont"]["dino_u_mo_mean"] for g, _ in groups],
            width=bw, color="#F2B880", label="New (d=4): Motion $u_{mo}$")
    ax1.axhline(0.0, color="#666666", lw=0.8, ls="--")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([lbl for _, lbl in groups])
    ax1.set_ylabel("Mean Stream Score")
    ax1.set_title("B. DINOv2 Posture ($u_{st}$) vs. Motion ($u_{mo}$)", fontweight="bold", color="#152538")
    ax1.set_ylim(-0.95, 1.05)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(frameon=False, fontsize=7.6, ncol=2, loc="upper left")

    # Panel C: Physical Net Displacement (m) & Uprightness annotation
    ax2 = fig.add_subplot(gs[0, 2])
    old_d = [summary[g]["old_1m"]["net_displacement_m"] for g, _ in groups]
    new_d = [summary[g]["new_2m_cont"]["net_displacement_m"] for g, _ in groups]
    disc_d = summary["cheetah"]["new_2m_disc"]["net_displacement_m"]
    ax2.bar(xs - w / 2, old_d, width=w, color=c_old, label="Old METRA (1M)")
    ax2.bar(xs + w / 2, new_d, width=w, color=c_new, label="New METRA (2M, d=4)")
    ax2.bar([2 + 1.5 * w], [disc_d], width=w, color=c_disc, label="New METRA (2M, d=16)")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl for _, lbl in groups])
    ax2.set_ylabel("Mean Net Displacement (m)")
    ax2.set_title("C. Physical Displacement (with upright %)", fontweight="bold", color="#152538")
    ax2.set_ylim(0, max(max(new_d), disc_d) * 1.28)
    ax2.grid(axis="y", alpha=0.25)
    for i, (g, _) in enumerate(groups):
        ou = summary[g]["old_1m"]["upright_final_half_frac"]
        nu = summary[g]["new_2m_cont"]["upright_final_half_frac"]
        ax2.text(i - w / 2, old_d[i] + 0.3, "{:.1f}m\n({:.0f}% up)".format(old_d[i], 100 * ou), ha="center", fontsize=7.5)
        ax2.text(i + w / 2, new_d[i] + 0.3, "{:.1f}m\n({:.0f}% up)".format(new_d[i], 100 * nu), ha="center", fontsize=7.5)
    du = summary["cheetah"]["new_2m_disc"]["upright_final_half_frac"]
    ax2.text(2 + 1.5 * w, disc_d + 0.3, "{:.1f}m\n({:.0f}% up)".format(disc_d, 100 * du), ha="center", fontsize=7.5)

    # Row 2: Time-series traces of DINOv2 s_t and Physical Uprightness for option 08
    for col, (g, title) in enumerate(groups):
        ax = fig.add_subplot(gs[1, col])
        t_old = traces[g]["old_1m"]
        t_new = traces[g]["new_2m_cont"]
        ax.plot(t_old["times"], t_old["dino_score"], color=c_old, lw=1.8, label="Old METRA: DINO $s_t$")
        ax.plot(t_new["times"], t_new["dino_score"], color=c_new, lw=1.8, label="New METRA (d=4): DINO $s_t$")
        ax.plot(t_new["times"], t_new["dino_u_st"], color=c_new, lw=1.0, ls=":", alpha=0.75, label="New: Posture $u_{st}$")
        ax.plot(t_new["times"], t_new["dino_u_mo"], color="#264653", lw=1.0, ls="--", alpha=0.70, label="New: Motion $u_{mo}$")
        if g == "cheetah" and "new_2m_disc" in traces[g]:
            t_disc = traces[g]["new_2m_disc"]
            ax.plot(t_disc["times"], t_disc["dino_score"], color=c_disc, lw=1.5, alpha=0.9, label="New (d=16): DINO $s_t$")
        ax.axhline(0.0, color="#888888", lw=0.7, ls="--")
        ax.set_ylim(-1.05, 1.05)
        ax.set_xlabel("Simulation Time (s)")
        if col == 0:
            ax.set_ylabel("Frozen DINOv2 Score")
        ax.set_title("{}: DINOv2 Trace (opt 08)".format(title), fontweight="bold", color="#152538")
        ax.grid(alpha=0.25)
        if col == 0 or col == 2:
            ax.legend(frameon=False, fontsize=7.4, loc="lower left")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=180)
    plt.close(fig)


def main() -> int:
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
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(12, os.cpu_count() or 4))
    dino_dir = args.cache_dir / "dino"
    head_sha = (dino_dir / "dino_head.sha256").read_text(encoding="utf-8").strip()
    scorer, _, _, _ = load_dino_scorer(
        dino_dir / "dino_head.pt",
        backbone_path=dino_dir / "dinov2_vits14_pretrain.pth",
        expected_head_sha256=head_sha,
        expected_backbone_sha256=DINO_VITS14_EXPECTED_SHA256,
        device=device,
    )
    print("Loaded frozen DINOv2 scorer on device={} (head_sha={})".format(device, head_sha[:12]), flush=True)

    bank_d4 = generate_skill_bank(dim_option=4)
    bank_d16 = np.eye(16, dtype=np.float32)

    eval_skill_ids_d4 = [0, 8, 16, 24]
    eval_skill_ids_d16 = [0, 4, 8, 12]
    video_skill_ids_d4 = [0, 8, 16, 24]
    video_skill_ids_d16 = [0, 4, 8, 12]

    specs = {
        "quad_nominal": [
            ("old_1m", "Old METRA (1M unnorm)", args.cache_dir / "old_quad_nominal", bank_d4, eval_skill_ids_d4, video_skill_ids_d4),
            ("new_2m_cont", "New METRA (2M norm d=4)", args.cache_dir / "new_quad_nominal", bank_d4, eval_skill_ids_d4, video_skill_ids_d4),
        ],
        "quad_target_long_light": [
            ("old_1m", "Old METRA (1M unnorm)", args.cache_dir / "old_quad_target", bank_d4, eval_skill_ids_d4, video_skill_ids_d4),
            ("new_2m_cont", "New METRA (2M norm d=4)", args.cache_dir / "new_quad_target", bank_d4, eval_skill_ids_d4, video_skill_ids_d4),
        ],
        "cheetah": [
            ("old_1m", "Old METRA (1M unnorm)", args.cache_dir / "old_cheetah", bank_d4, eval_skill_ids_d4, video_skill_ids_d4),
            ("new_2m_cont", "New METRA (2M norm d=4)", args.cache_dir / "new_cheetah_cont", bank_d4, eval_skill_ids_d4, video_skill_ids_d4),
            ("new_2m_disc", "New METRA (2M norm d=16)", args.cache_dir / "new_cheetah_disc", bank_d16, eval_skill_ids_d16, video_skill_ids_d16),
        ],
    }

    summary: Dict[str, Any] = {}
    traces: Dict[str, Dict[str, Dict[str, Any]]] = {}
    video_dir = args.out_dir / "skill_videos"
    fig_dir = args.out_dir / "figures"

    for target, runs in specs.items():
        summary[target] = {}
        traces[target] = {}
        video_panels: List[Tuple[str, List[Dict[str, Any]], List[int]]] = []

        for key, label, run_dir, bank, eval_ids, vid_ids in runs:
            policy, dim_opt, disc, mean, std, eps = _load_run_policy(run_dir)
            print("Evaluating {} / {} (dim={}, disc={}, norm={})...".format(
                target, key, dim_opt, disc, mean is not None
            ), flush=True)
            rollouts_by_id: Dict[int, Dict[str, Any]] = {}
            for sid in eval_ids:
                want_vid = sid in vid_ids
                rollouts_by_id[sid] = _capture_and_score_rollout(
                    target,
                    policy,
                    bank[sid],
                    obs_mean=mean,
                    obs_std=std,
                    obs_norm_eps=eps,
                    scorer=scorer,
                    device=device,
                    reset_seed=args.reset_seed,
                    steps=args.steps,
                    capture_display=want_vid,
                )

            all_r = [rollouts_by_id[sid] for sid in eval_ids]
            summary[target][key] = {
                "label": label,
                "dim_option": int(dim_opt),
                "discrete": bool(disc),
                "normalize_obs": bool(mean is not None),
                "n_eval_skills": len(eval_ids),
                "dino_score_mean": float(np.mean([r["dino_score_mean"] for r in all_r])),
                "dino_score_std": float(np.std([r["dino_score_mean"] for r in all_r])),
                "dino_u_st_mean": float(np.mean([r["dino_u_st_mean"] for r in all_r])),
                "dino_u_mo_mean": float(np.mean([r["dino_u_mo_mean"] for r in all_r])),
                "dino_u_mo_gated_mean": float(np.mean([r["dino_u_mo_gated_mean"] for r in all_r])),
                "dino_prob_mean": float(np.mean([r["dino_prob_mean"] for r in all_r])),
                "primary_locomotion_mean": float(np.mean([r["phys_metrics"]["primary_locomotion_mean"] for r in all_r])),
                "net_displacement_m": float(np.mean([r["phys_metrics"]["net_displacement_m"] for r in all_r])),
                "upright_final_half_frac": float(np.mean([r["phys_metrics"]["upright_final_half_frac"] for r in all_r])),
                "upright_mean": float(np.mean([r["phys_metrics"]["upright_mean"] for r in all_r])),
                "native_dmc_reward_mean": float(np.mean([r["phys_metrics"]["native_dmc_reward_mean"] for r in all_r])),
            }

            trace_sid = 8 if 8 in rollouts_by_id else eval_ids[1]
            traces[target][key] = rollouts_by_id[trace_sid]
            video_panels.append((label, [rollouts_by_id[sid] for sid in vid_ids], list(vid_ids)))

        mp4_path = video_dir / "{}_old_vs_new_metra_dino.mp4".format(target)
        gif_path = video_dir / "{}_old_vs_new_metra_dino.gif".format(target)
        print("Rendering {} & {}...".format(mp4_path.name, gif_path.name), flush=True)
        _render_multipanel_video(video_panels, target, args.reset_seed, mp4_path, gif_path)

    fig_path = fig_dir / "old_vs_new_metra_dino_comparison.png"
    _draw_comparison_figure(summary, traces, fig_path)

    json_path = args.out_dir / "old_vs_new_metra_dino_eval.json"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("Saved figure:", fig_path)
    print("Saved JSON:", json_path)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
