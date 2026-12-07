"""Recreate eight matched DoDont-style DMC Quadruped Run clips."""

from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from zipfile import ZipFile

from dm_control import suite
import fsspec
import imageio_ffmpeg
import numpy as np
import requests


ROOT = Path(__file__).resolve().parent
WORK = ROOT / ".work"
CACHE = WORK / "source"
MASKDP_BASE = "https://huggingface.co/datasets/fangchenliu/maskdp_data/resolve/main"
MASKDP_RUN = "maskdp_train/quadruped/expert/quadruped_run/train"
EXORL = "https://dl.fbaipublicfiles.com/exorl/quadruped/random.zip"
EXPERT_EPISODES = (1, 6, 13, 15)
EXORL_EPISODES = (1, 201, 301, 501)
CAMERA = "y"
SIZE = 256
FPS = 25
START_SECONDS = 4
DURATION_SECONDS = 6


def episode_name(episode):
    return f"episode_{episode:06}_1000.npz"


def cache_episode(path, data):
    partial = path.with_suffix(".part")
    partial.write_bytes(data)
    partial.replace(path)


def expert_source(episode):
    path = CACHE / f"expert_{episode:06}.npz"
    member = f"{MASKDP_RUN}/{episode_name(episode)}"
    url = f"{MASKDP_BASE}/{member}"
    if not path.is_file():
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        cache_episode(path, response.content)
    return path, url, member


def cache_exorl_episodes():
    missing = [episode_name(episode) for episode in EXORL_EPISODES
               if not (CACHE / episode_name(episode)).is_file()]
    if not missing:
        return
    with fsspec.open(EXORL, "rb", block_size=1024**2,
                     headers={"Accept-Encoding": "identity"}) as stream:
        with ZipFile(stream) as archive:
            for filename in missing:
                cache_episode(CACHE / filename, archive.read(f"buffer/{filename}"))


def render_episode(physics, step_seconds, label, index, episode, source, url, member):
    start = round(START_SECONDS / step_seconds)
    stop = start + round(DURATION_SECONDS / step_seconds)
    stride = round(1 / (FPS * step_seconds))
    if not np.isclose(FPS * step_seconds * stride, 1):
        raise ValueError("Video frame rate is incompatible with the simulation timestep.")

    with np.load(source, allow_pickle=False) as data:
        states = data["physics"][start:stop]
        rewards = data["reward"][start + 1:stop + 1]
    if (states.shape != (stop - start, physics.get_state().size)
            or not np.isfinite(states).all()):
        raise ValueError(f"Invalid simulation states in {source.name}.")
    if len(rewards) != len(states) or not np.isfinite(rewards).all():
        raise ValueError(f"Invalid reward values in {source.name}.")

    speed = float(np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1).mean() / step_seconds)
    mean_reward = float(rewards.mean())
    if label == "do" and (speed < 3.5 or mean_reward < 0.84):
        raise ValueError(f"Expert clip {source.name} failed the running quality check.")

    output = ROOT / "clips" / label / f"{label}_{index:02}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = WORK / output.name
    writer = imageio_ffmpeg.write_frames(
        str(temporary), (SIZE, SIZE), fps=FPS, codec="libx264",
        pix_fmt_out="yuv420p", macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    upright = []
    try:
        for state in states[::stride]:
            physics.set_state(state)
            physics.forward()
            upright.append(float(physics.torso_upright()))
            frame = physics.render(height=SIZE, width=SIZE, camera_id=CAMERA)
            writer.send(frame.tobytes())
    finally:
        writer.close()

    count, seconds = imageio_ffmpeg.count_frames_and_secs(str(temporary))
    if count != FPS * DURATION_SECONDS or abs(seconds - DURATION_SECONDS) > 0.02:
        raise ValueError(f"Unexpected frame count or duration in {temporary.name}.")
    if label == "do" and min(upright) < 0.75:
        raise ValueError(f"Expert clip {source.name} contained a loss of upright posture.")

    temporary.replace(output)
    print(f"{output.relative_to(ROOT).as_posix()} | {count} frames | "
          f"{speed:.2f} m/s | mean recorded reward {mean_reward:.3f}", flush=True)
    return {
        "file": output.relative_to(ROOT).as_posix(),
        "label": label,
        "target": int(label == "do"),
        "source_dataset": "MaskDP expert TD3 rollouts" if label == "do" else "ExORL quadruped random",
        "source_url": url,
        "source_member": member,
        "source_episode": episode,
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "first_state_index": start,
        "last_rendered_state_index": stop - stride,
        "frames": count,
        "mean_planar_speed_m_s": round(speed, 4),
        "min_rendered_torso_upright": round(min(upright), 4),
        "mean_source_reward": round(mean_reward, 4),
        "video_sha256": sha256(output.read_bytes()).hexdigest(),
    }


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_exorl_episodes()
    env = suite.load("quadruped", "run")
    physics = env.physics
    timestep = env.control_timestep()
    clips = []
    for index, episode in enumerate(EXPERT_EPISODES, start=1):
        path, url, member = expert_source(episode)
        clips.append(render_episode(physics, timestep, "do", index, episode, path, url, member))
    for index, episode in enumerate(EXORL_EPISODES, start=1):
        filename = episode_name(episode)
        clips.append(render_episode(
            physics, timestep, "dont", index, episode,
            CACHE / filename, EXORL, f"buffer/{filename}",
        ))

    manifest = {
        "dataset": "DoDont-style Quadruped Run reconstruction",
        "environment": "DeepMind Control Suite quadruped/run",
        "simulation_timestep_seconds": timestep,
        "video": {
            "width": SIZE, "height": SIZE, "fps": FPS, "duration_seconds": DURATION_SECONDS,
            "camera": CAMERA, "codec": "H.264",
        },
        "renderer_versions": {"dm-control": version("dm-control"), "mujoco": version("mujoco")},
        "clips": clips,
    }
    temporary = WORK / "manifest.json"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(ROOT / "manifest.json")


if __name__ == "__main__":
    main()

