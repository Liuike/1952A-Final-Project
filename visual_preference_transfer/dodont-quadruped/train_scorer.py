"""Train and load a DoDont instruction scorer for adjacent RGB frames."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import imageio_ffmpeg
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints" / "dodont_scorer.pt"
IMAGE_SIZE = 84
BATCH_SIZE = 1024
MICROBATCH_SIZE = 128
SHIFT_PIXELS = 4
LEARNING_RATE = 1e-4
SEED = 17
HOLDOUT = {"clips/do/do_04.mp4", "clips/dont/dont_04.mp4"}


def resize_frames(frames):
    if frames.shape[-2:] == (IMAGE_SIZE, IMAGE_SIZE):
        return frames
    return F.interpolate(
        frames.float(), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
        align_corners=False, antialias=True,
    ).round().to(torch.uint8)


class DoDontScorer(nn.Module):
    """Score ordered pairs of RGB frames as probabilities in [0, 1]."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(6, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def pair_logits(self, pairs):
        normalized = pairs.float().mul_(1 / 255).sub_(0.5)
        features = self.backbone(normalized.contiguous(memory_format=torch.channels_last))
        # sigmoid(2*x) equals (tanh(x) + 1) / 2 and gives stable logit-space BCE.
        return 2 * self.head(features).squeeze(-1)

    def forward(self, current, following):
        """Accept two equally shaped uint8 tensors with shape N x 3 x H x W."""
        if (current.shape != following.shape or current.ndim != 4
                or current.shape[1] != 3 or current.dtype != torch.uint8
                or following.dtype != torch.uint8):
            raise ValueError("Expected equally shaped uint8 RGB batches (N x 3 x H x W).")
        pairs = resize_frames(torch.cat((current, following), dim=1))
        return self.pair_logits(pairs).sigmoid()


def load_scorer(path=CHECKPOINT):
    """Load a frozen scorer on CPU for inference."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["format_version"] != 1:
        raise ValueError("Unsupported instruction scorer checkpoint format.")
    model = DoDontScorer().to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval().requires_grad_(False)


def decode_frames(path):
    stream = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        metadata = next(stream)
        width, height = metadata["size"]
        video = b"".join(stream)
    finally:
        stream.close()

    frame_bytes = width * height * 3
    if not video or len(video) % frame_bytes:
        raise ValueError(f"Invalid RGB frames in {path.name}.")
    frames = np.frombuffer(video, dtype=np.uint8).reshape(-1, height, width, 3).copy()
    return torch.from_numpy(frames).permute(0, 3, 1, 2)


def load_clips(manifest):
    clips = []
    for item in manifest["clips"]:
        path = ROOT / item["file"]
        if sha256(path.read_bytes()).hexdigest() != item["video_sha256"]:
            raise ValueError(f"Video checksum mismatch for {item['file']}.")
        frames = decode_frames(path)
        if len(frames) != item["frames"] or len(frames) < 2:
            raise ValueError(f"Unexpected number of frames in {item['file']}.")
        frames = resize_frames(frames)
        clips.append((item["file"], item["target"], torch.cat((frames[:-1], frames[1:]), dim=1)))
    if Counter(label for _, label, _ in clips) != {0: 4, 1: 4}:
        raise ValueError("Expected four Do and four Don't clips.")
    return clips


def random_shift(pairs):
    padded = F.pad(pairs, (SHIFT_PIXELS,) * 4, mode="replicate")
    indices = torch.arange(IMAGE_SIZE)
    shifts = torch.randint(2 * SHIFT_PIXELS + 1, (len(pairs), 2, 1, 1))
    rows = indices[None, :, None] + shifts[:, 0]
    cols = indices[None, None, :] + shifts[:, 1]
    batch = torch.arange(len(pairs))[:, None, None]
    return padded.permute(0, 2, 3, 1)[batch, rows, cols].permute(0, 3, 1, 2)


def fit(clips, steps, name):
    torch.manual_seed(SEED)
    model = DoDontScorer().to(memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    group = [
        torch.cat([pairs for _, label, pairs in clips if label == target])
        for target in (0, 1)
    ]
    total_pairs = sum(map(len, group))
    print(f"{name}: {len(clips)} clips, {total_pairs} unique frame pairs", flush=True)
    start = perf_counter()
    half = BATCH_SIZE // 2
    targets = torch.cat((torch.zeros(half), torch.ones(half)))
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        pairs = torch.cat([samples[torch.randint(len(samples), (half,))] for samples in group])
        permutation = torch.randperm(BATCH_SIZE)
        total_loss = 0.0
        for indices in permutation.split(MICROBATCH_SIZE):
            logits = model.pair_logits(random_shift(pairs[indices].float()))
            loss = F.binary_cross_entropy_with_logits(logits, targets[indices], reduction="sum")
            (loss / BATCH_SIZE).backward()
            total_loss += float(loss.detach()) / BATCH_SIZE
        optimizer.step()
        if step == 1 or step % 20 == 0 or step == steps:
            print(f"{name}: step {step}/{steps}, BCE {total_loss:.4f}, "
                  f"{perf_counter() - start:.1f} s", flush=True)
    return model.eval()


@torch.inference_mode()
def evaluate(model, clips):
    reports = []
    for file, label, pairs in clips:
        logits = torch.cat([model.pair_logits(batch) for batch in pairs.split(MICROBATCH_SIZE)])
        scores = logits.sigmoid()
        targets = torch.full_like(logits, label)
        reports.append({
            "file": file, "target": label, "pairs": len(pairs),
            "mean_do_score": float(scores.mean()),
            "correct_pairs": int((logits.ge(0) == bool(label)).sum()),
            "bce": float(F.binary_cross_entropy_with_logits(logits, targets)),
        })
    return {
        "pair_accuracy": sum(row["correct_pairs"] for row in reports) / sum(row["pairs"] for row in reports),
        "clips": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=240, help="Adam steps per fit.")
    parser.add_argument("--threads", type=int, default=8, help="CPU threads.")
    args = parser.parse_args()
    if args.steps < 1 or args.threads < 1:
        parser.error("--steps and --threads must be positive.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    manifest_bytes = (ROOT / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    clips = load_clips(manifest)
    validation = [clip for clip in clips if clip[0] in HOLDOUT]
    training = [clip for clip in clips if clip[0] not in HOLDOUT]
    if Counter(label for _, label, _ in validation) != {0: 1, 1: 1}:
        raise ValueError("Expected one complete held-out clip per class.")

    diagnostic = evaluate(fit(training, args.steps, "Holdout fit"), validation)
    print("Held-out clip results:", json.dumps(diagnostic), flush=True)

    scorer = fit(clips, args.steps, "Final fit")
    training_report = evaluate(scorer, clips)
    print("All-clip fit results:", json.dumps(training_report), flush=True)

    CHECKPOINT.parent.mkdir(exist_ok=True)
    pending_checkpoint = CHECKPOINT.with_suffix(".tmp")
    torch.save({
        "format_version": 1,
        "model_state_dict": scorer.state_dict(),
        "input": {
            "rgb": True, "dtype": "uint8", "layout": "NCHW",
            "resize": IMAGE_SIZE, "source_fps": manifest["video"]["fps"],
            "frame_gap": 1, "positive_label": "do",
        },
        "training": {
            "seed": SEED, "steps": args.steps, "batch_size": BATCH_SIZE,
            "unique_pairs": sum(len(clip[2]) for clip in clips),
            "adam_learning_rate": LEARNING_RATE, "shared_shift_pixels": SHIFT_PIXELS,
            "manifest_sha256": sha256(manifest_bytes).hexdigest(),
            "video_sha256": {item["file"]: item["video_sha256"] for item in manifest["clips"]},
            "torch_version": str(torch.__version__),
        },
        "holdout_diagnostic": diagnostic,
        "training_report": training_report,
    }, pending_checkpoint)
    reloaded = load_scorer(pending_checkpoint)
    frames = decode_frames(ROOT / clips[0][0])[:2]
    with torch.inference_mode():
        expected = scorer(frames[:1], frames[1:])
        actual = reloaded(frames[:1], frames[1:])
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    if not bool(((actual >= 0) & (actual <= 1)).all()):
        raise ValueError("Reloaded scorer returned an invalid probability.")
    pending_checkpoint.replace(CHECKPOINT)
    print(f"Saved and verified {CHECKPOINT}", flush=True)


if __name__ == "__main__":
    main()
