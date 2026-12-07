"""Replay paired reward-transfer checkpoints as a side-by-side MuJoCo video."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v2 as imageio
from matplotlib import get_data_path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluate_behavior_transfer import (
    DEFAULT_ACTION_REPEAT,
    DEFAULT_NUM_SKILLS,
    DEFAULT_RESET_SEEDS,
    DEFAULT_STEPS,
    _load_policy_checkpoint,
    _rollout_substep_eval,
    generate_skill_bank,
)


CAMERAS = {"quad_target_long_light": "y", "cheetah": "side", "walker": "side"}
METHODS = ("Vanilla METRA", "DINOv2-guided METRA")
WIDTH, HEIGHT = 384, 256
HEADER = 60
GAP = 8


def capture_rollout(target, policy, skill, reset_seed, steps):
    frames = []
    times = []

    def capture(physics):
        frames.append(physics.render(height=HEIGHT, width=WIDTH, camera_id=CAMERAS[target]))
        times.append(physics.time())

    _rollout_substep_eval(
        target, policy, skill, reset_seed, steps, DEFAULT_ACTION_REPEAT, on_frame=capture
    )
    return frames, round(1.0 / (times[1] - times[0]), 6)


def paired_frames(left, right, target, skill_idx, reset_seed, fps):
    font_dir = Path(get_data_path()) / "fonts" / "ttf"
    label_font = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), 17)
    detail_font = ImageFont.truetype(str(font_dir / "DejaVuSans.ttf"), 13)
    background = Image.new("RGB", (2 * WIDTH + GAP, HEIGHT + HEADER), "#152538")
    draw = ImageDraw.Draw(background)
    panel_starts = (0, WIDTH + GAP)
    draw.text((12, 8), f"{target}  |  option {skill_idx:02d}  |  reset {reset_seed}",
              font=detail_font, fill="#D4E2F1")
    for x, method in zip(panel_starts, METHODS):
        draw.text((x + 12, 32), method, font=label_font, fill="white")

    for frame_idx in range(max(len(left), len(right))):
        frame = background.copy()
        elapsed = frame_idx / fps
        ImageDraw.Draw(frame).text((2 * WIDTH - 67, 8), f"{elapsed:5.2f} s",
                                   font=detail_font, fill="#D4E2F1")
        for x, frames in zip(panel_starts, (left, right)):
            frame.paste(Image.fromarray(frames[min(frame_idx, len(frames) - 1)]), (x, HEADER))
        yield np.asarray(frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=CAMERAS, required=True)
    parser.add_argument("--vanilla", type=Path, required=True, help="Vanilla policy checkpoint")
    parser.add_argument("--dino", type=Path, required=True, help="DINOv2-guided policy checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Path to the MP4 video")
    parser.add_argument("--skills", type=int, nargs="+", default=[0, 8, 16, 24],
                        help="Zero-based option indices in the fixed evaluation bank")
    parser.add_argument("--reset-seed", type=int, choices=DEFAULT_RESET_SEEDS, default=DEFAULT_RESET_SEEDS[0])
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="Policy decisions per option")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output must end in .mp4")
    if not 0 < args.steps <= DEFAULT_STEPS:
        parser.error(f"--steps must be between 1 and {DEFAULT_STEPS}")
    if any(not 0 <= index < DEFAULT_NUM_SKILLS for index in args.skills):
        parser.error(f"option indices must be between 0 and {DEFAULT_NUM_SKILLS - 1}")

    vanilla, vanilla_dim, _ = _load_policy_checkpoint(args.vanilla)
    dino, dino_dim, _ = _load_policy_checkpoint(args.dino)
    if vanilla_dim != dino_dim:
        parser.error("checkpoints must have matching option dimensions")
    bank = generate_skill_bank(dim_option=vanilla_dim)

    def render_options():
        for idx in args.skills:
            left, fps = capture_rollout(args.target, vanilla, bank[idx], args.reset_seed, args.steps)
            right, right_fps = capture_rollout(args.target, dino, bank[idx], args.reset_seed, args.steps)
            if fps != right_fps:
                raise RuntimeError("Paired rollouts have different frame rates")
            yield fps, paired_frames(left, right, args.target, idx, args.reset_seed, fps)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=str(args.output.parent)) as temp_dir:
        temp_video = Path(temp_dir) / "rollout.mp4"
        options = render_options()
        fps, first_option = next(options)
        with imageio.get_writer(str(temp_video), fps=fps, codec="libx264", macro_block_size=1) as writer:
            for frame in first_option:
                writer.append_data(frame)
            for option_fps, frames in options:
                if option_fps != fps:
                    raise RuntimeError("Options have different frame rates")
                for frame in frames:
                    writer.append_data(frame)
        temp_video.replace(args.output)


if __name__ == "__main__":
    main()
