"""Measure the fitted DINOv2 reward's sensitivity to occluding replay frames."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from PIL import Image, ImageFilter
import torch

from evaluate_behavior_transfer import (
    DEFAULT_ACTION_REPEAT,
    _load_policy_checkpoint,
    _rollout_substep_eval,
    generate_skill_bank,
)
from hierarchical_dodont.dino_scorer import DINO_RENDER_SIZE, load_dino_scorer


OPTION_INDEX = 8
RESET_SEED = 101
GRID_STEP = 16
MASK_RADIUS = 16
# Filename suffixes match the seed-0 Oscar downloads verified against their manifests.
EXAMPLES = (
    ("quad_target_long_light", "Quadruped\nDINOv2-guided", " (2)", "y", 45, 1),
    ("quad_target_long_light", "Quadruped\nVanilla METRA", " (3)", "y", 100, 1),
    ("cheetah", "Cheetah\nDINOv2-guided", "", "side", 138, 2),
    ("walker", "Walker\nDINOv2-guided", " (4)", "side", 16, 1),
)


def replay_frame_pair(checkpoint, manifest, camera, decision, lag):
    policy, dim, _ = _load_policy_checkpoint(
        checkpoint, expected_sha256=manifest["latest_checkpoint_sha256"]
    )
    skill = generate_skill_bank(dim)[OPTION_INDEX]
    pair = []
    times = []
    frame_index = 0

    def capture(physics):
        nonlocal frame_index
        if frame_index in (decision - lag, decision):
            pair.append(physics.render(height=DINO_RENDER_SIZE, width=DINO_RENDER_SIZE, camera_id=camera))
            times.append(physics.time())
        frame_index += 1

    _rollout_substep_eval(manifest["embodiment"], policy, skill, RESET_SEED, decision,
                          DEFAULT_ACTION_REPEAT, on_frame=capture)
    return np.stack(pair), times[1], round(1000 * (times[1] - times[0]))


def region_masks(image_size):
    centers = np.arange(GRID_STEP / 2, image_size, GRID_STEP)
    yy, xx = np.ogrid[:image_size, :image_size]
    for cy in centers:
        for cx in centers:
            distance = np.maximum(np.abs(yy - cy), np.abs(xx - cx))
            # A fully covered center with a four-pixel feather around its edge.
            yield np.clip((MASK_RADIUS - distance) / 4, 0, 1)[..., None]


def score_sensitivity(scorer, pair):
    midpoint = np.rint(pair.astype(np.float32).mean(axis=0)).astype(np.uint8)
    fill = np.asarray(Image.fromarray(midpoint).filter(ImageFilter.GaussianBlur(radius=10)))
    experiments = [pair]
    for alpha in region_masks(pair.shape[1]):
        # The fill is identical in both images, removing change inside the masked area.
        experiments.append(np.rint(pair * (1 - alpha) + fill * alpha).astype(np.uint8))
    cls, patch = scorer.extract_embeddings(np.concatenate(experiments), device=torch.device("cpu"), batch_size=12)
    prev = torch.arange(0, len(cls), 2)
    fused, _, posture, motion, _ = scorer.score_embedding_pairs(cls, patch, prev, prev + 1)
    side = pair.shape[1] // GRID_STEP
    baseline = np.array([posture[0], motion[0], fused[0]])
    changes = np.stack([posture[0] - posture[1:], motion[0] - motion[1:]]).reshape(2, side, side)
    return baseline, changes


def draw_examples(examples, output):
    limit = max(0.05, np.quantile(np.abs(np.stack([ex[4] for ex in examples])), 0.98))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    cmap = matplotlib.colormaps["RdBu_r"]
    ink, muted = "#18283A", "#46586B"
    fig, axes = plt.subplots(len(examples), 3, figsize=(9.8, 12.4))
    fig.subplots_adjust(left=.19, right=.897, top=.852, bottom=.105, hspace=.28, wspace=.12)
    fig.text(.06, .969, "What drives the DINOv2 reward?", fontsize=25, color=ink, weight="bold", va="top")
    fig.text(.061, .918, "Fitted reward head on MuJoCo rollouts from 1M-step METRA checkpoints",
             fontsize=11, color=muted)
    fig.text(.061, .893, "Training seed 0  \u00b7  Evaluation option 08  \u00b7  Reset 101",
             fontsize=9.5, color=muted)
    for ax, title in zip(axes[0], ("Simulator frame", "Posture sensitivity", "Motion sensitivity")):
        ax.set_title(title, fontsize=12, weight="bold", color=ink, pad=10)

    extent = (-.5, DINO_RENDER_SIZE-.5, DINO_RENDER_SIZE-.5, -.5)
    for row, (label, pair, seconds, lag_ms, changes, scores) in zip(axes, examples):
        for ax in row:
            ax.imshow(pair[1])
            ax.set_axis_off()
        for ax, change, name, score in zip(row[1:], changes, ("Posture", "Motion"), scores[:2]):
            rgba = cmap(norm(change))
            rgba[:, :, 3] = np.clip(np.abs(change) / limit, 0, 1)**0.75 * 0.87
            ax.imshow(rgba, extent=extent, interpolation="nearest")
            ax.text(.5, -.035, f"{name} {score:+.2f}", transform=ax.transAxes, ha="center", va="top",
                    fontsize=8.5, color=muted)
        box = row[0].get_position()
        mid = (box.y0 + box.y1) / 2
        fig.text(.06, mid+.017, label, fontsize=10.5, color=ink, weight="bold", va="center")
        fig.text(.061, mid-.035, f"{seconds:.2f} s  /  {lag_ms} ms lag", fontsize=8.3, color=muted)
        row[0].text(.5, -.035, f"Fused score {scores[2]:+.2f}", transform=row[0].transAxes,
                    ha="center", va="top", fontsize=8.5, color=muted)

    cax = fig.add_axes([.918, .34, .014, .288])
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="both")
    bar.set_label("Original score minus masked score", fontsize=8.8, color=muted)
    bar.ax.tick_params(labelsize=8, length=2, colors=muted)
    bar.outline.set_visible(False)
    fig.text(.061, .061, "Red regions support the original score. Blue regions suppress it under this masking test.",
             fontsize=9, color=muted)
    fig.text(.061, .039, "The same 32-pixel mask fill was applied to both frames. Motion is shown before posture gating.",
             fontsize=9, color=muted)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--run-downloads", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    source_manifest = json.loads((args.run_downloads / "run_manifest.json").read_text(encoding="utf-8"))
    scorer, head_hash, backbone_hash, _ = load_dino_scorer(
        args.head, backbone_path=args.backbone, expected_head_sha256=source_manifest["dino_scorer_sha256"],
        expected_backbone_sha256=source_manifest["dino_backbone_sha256"], device=torch.device("cpu")
    )
    print("Fitted head and backbone match the experiment manifest.", flush=True)
    examples = []
    for target, label, suffix, camera, decision, lag in EXAMPLES:
        manifest_path = args.run_downloads / f"run_manifest{suffix}.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        mode = "metra" if "Vanilla" in label else "dino_additive"
        if (manifest["embodiment"], manifest["guidance_mode"], manifest["measured_train_transitions"],
                manifest["seed"]) != (target, mode, 1_000_000, 0):
            raise ValueError(f"Unexpected replay configuration in {manifest_path}")
        if mode == "dino_additive" and (
            manifest["dino_scorer_sha256"], manifest["dino_backbone_sha256"]
        ) != (head_hash, backbone_hash):
            raise ValueError(f"DINOv2 reward mismatch in {manifest_path}")
        checkpoint = args.run_downloads / f"option_policy_final{suffix}.pt"
        pair, seconds, lag_ms = replay_frame_pair(checkpoint, manifest, camera, decision, lag)
        baseline, changes = score_sensitivity(scorer, pair)
        if not np.isfinite(changes).all() or not np.isfinite(baseline).all():
            raise RuntimeError(f"Non-finite reward values for {target} {mode}")
        examples.append((label, pair, seconds, lag_ms, changes, baseline))
        print(f"{target} {mode} at {seconds:.2f}s: posture, motion, fused = {baseline}", flush=True)
    draw_examples(examples, args.output)


if __name__ == "__main__":
    main()
