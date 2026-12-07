"""Compare two local METRA policy snapshots on fixed Quadruped rollouts."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import dowel_wrapper
import garage.envs
import numpy as np
import torch

from envs.custom_dmc_tasks import dmc
from envs.custom_dmc_tasks.pixel_wrappers import FrameStackWrapper, RenderWrapper
from garagei.envs.consistent_normalized_env import consistent_normalize


STEPS = 100
RESET_SEEDS = (101, 102, 103)
MIN_TRAVEL_METERS = 2.0
MIN_UPRIGHT_FRACTION = 0.8
UPRIGHT_THRESHOLD = 0.7
MAX_WITHIN_SKILL_ANGLE = 45
MIN_ACROSS_SKILL_ANGLE = 60


def make_quadruped():
    base = dmc.make(
        "quadruped_run_forward_color", obs_type="states",
        frame_stack=1, action_repeat=2, seed=RESET_SEEDS[0],
    )
    return consistent_normalize(FrameStackWrapper(RenderWrapper(base), 3), normalize_obs=False)


def rollout(env, policy, skill, seed):
    env.task.random.seed(seed)
    obs = env.reset()
    reset_hash = sha256(env.physics.get_state().tobytes()).hexdigest()
    positions = []
    upright = []
    for _ in range(STEPS):
        inputs = np.concatenate((obs, skill))[None]
        actions, _ = policy.get_mode_actions(inputs)
        obs, _, done, info = env.step(actions[0])
        if not positions:
            positions.append(info["coordinates"])
        positions.append(info["next_coordinates"])
        upright.append(float(env.physics.torso_upright()))
        if done:
            break
    if len(upright) != STEPS:
        raise RuntimeError("The environment ended before the common evaluation horizon.")
    coordinates = np.stack(positions)
    endpoint = coordinates[-1] - coordinates[0]
    upright_fraction = float(np.mean(np.asarray(upright[STEPS // 2:]) >= UPRIGHT_THRESHOLD))
    return coordinates, {
        "reset_seed": seed,
        "reset_hash": reset_hash,
        "end_displacement_xy_m": endpoint.tolist(),
        "net_displacement_m": float(np.linalg.norm(endpoint)),
        "upright_fraction_final_half": upright_fraction,
    }


def summarize_skill(rows):
    endpoints = np.asarray([row["end_displacement_xy_m"] for row in rows])
    distances = np.linalg.norm(endpoints, axis=1)
    mean = endpoints.mean(axis=0)
    count = sum(
        row["net_displacement_m"] >= MIN_TRAVEL_METERS
        and row["upright_fraction_final_half"] >= MIN_UPRIGHT_FRACTION
        for row in rows
    )
    repeatable = count == len(rows)
    if repeatable:
        headings = endpoints / distances[:, None]
        repeatable = bool(np.all(headings @ headings.T >= np.cos(np.deg2rad(MAX_WITHIN_SKILL_ANGLE))))
    return {
        "mean_end_displacement_xy_m": mean.tolist(),
        "rollouts_passing_distance_and_upright": count,
        "repeatable_directional_locomotion": repeatable,
        "rollouts": rows,
    }


@torch.inference_mode()
def evaluate(env, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    policy = checkpoint["policy"].eval()
    dim = checkpoint["dim_option"]
    if dim != 4 or checkpoint["discrete"]:
        raise ValueError("Expected the continuous four-dimensional Quadruped policy.")
    basis = np.eye(dim, dtype=np.float32)
    skills = np.vstack((basis, -basis))
    summaries = []
    all_coords = []
    for code in skills:
        coords, rows = zip(*(rollout(env, policy, code, seed) for seed in RESET_SEEDS))
        all_coords.extend(coords)
        summaries.append({"skill": code.tolist(), **summarize_skill(rows)})

    movers = [index for index, skill in enumerate(summaries) if skill["repeatable_directional_locomotion"]]
    distinct = []
    for first, second in combinations(movers, 2):
        a = np.asarray(summaries[first]["mean_end_displacement_xy_m"])
        b = np.asarray(summaries[second]["mean_end_displacement_xy_m"])
        cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        if cosine <= np.cos(np.deg2rad(MIN_ACROSS_SKILL_ANGLE)):
            distinct.append([first, second])
    endpoints = np.asarray([
        [row["end_displacement_xy_m"] for row in skill["rollouts"]]
        for skill in summaries
    ])
    skill_means = endpoints.mean(axis=1)
    within_rms = np.sqrt(np.mean(np.sum((endpoints - skill_means[:, None]) ** 2, axis=-1)))
    between_rms = np.sqrt(np.mean(np.sum((skill_means - skill_means.mean(axis=0)) ** 2, axis=-1)))
    distances = np.linalg.norm(endpoints, axis=-1)
    return {
        "checkpoint": checkpoint_path.name,
        "rollouts": len(skills) * len(RESET_SEEDS),
        "one_meter_bins_visited": len(np.unique(np.floor(np.concatenate(all_coords)), axis=0)),
        "median_net_displacement_m": float(np.median(distances)),
        "max_net_displacement_m": float(np.max(distances)),
        "between_skill_endpoint_rms_m": float(between_rms),
        "within_skill_endpoint_rms_m": float(within_rms),
        "repeatable_moving_codes": movers,
        "distinct_directional_code_pairs": distinct,
        "skills": summaries,
    }


def verify_matched_resets(results):
    for index in range(len(RESET_SEEDS)):
        hashes = {
            skill["rollouts"][index]["reset_hash"]
            for result in results for skill in result["skills"]
        }
        if len(hashes) != 1:
            raise RuntimeError("Checkpoints and skill codes must share each initial state.")
    first = results[0]["skills"][0]["rollouts"]
    if len({row["reset_hash"] for row in first}) != len(RESET_SEEDS):
        raise RuntimeError("Reset seeds did not generate distinct initial states.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("epochs", type=int, nargs=2, help="Early and late snapshot numbers.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    watch = perf_counter()
    env = make_quadruped()
    try:
        results = [evaluate(env, args.run / f"option_policy{epoch}.pt") for epoch in args.epochs]
    finally:
        env.close()
    verify_matched_resets(results)
    report = {
        "evaluation_seconds": round(perf_counter() - watch, 2),
        "controller_steps_per_rollout": STEPS,
        "reset_seeds": list(RESET_SEEDS),
        "minimum_net_displacement_m": MIN_TRAVEL_METERS,
        "upright_threshold": UPRIGHT_THRESHOLD,
        "minimum_upright_fraction_final_half": MIN_UPRIGHT_FRACTION,
        "maximum_heading_spread_within_skill_degrees": MAX_WITHIN_SKILL_ANGLE,
        "minimum_heading_separation_between_skills_degrees": MIN_ACROSS_SKILL_ANGLE,
        "checkpoints": results,
    }
    output = args.output or args.run / "skill_check.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for result in results:
        print(json.dumps({key: value for key, value in result.items() if key != "skills"}), flush=True)
    print(f"Evaluation took {report['evaluation_seconds']:.1f} seconds. Saved {output}", flush=True)


if __name__ == "__main__":
    main()
