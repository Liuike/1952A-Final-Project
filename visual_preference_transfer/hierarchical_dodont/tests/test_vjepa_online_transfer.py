"""Online V-JEPA transfer tests for causal scoring, replay, and snapshots."""

import cloudpickle
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import gym
import numpy as np
import torch

_TESTS_DIR = Path(__file__).resolve().parent
_PKG_DIR = _TESTS_DIR.parent
_PROJECT_DIR = _PKG_DIR.parent
_METRA_CANDIDATES = (
    _PROJECT_DIR / "METRA",
    _PROJECT_DIR.parents[1] / "Project Idea-code" / "METRA",
)
_METRA_DIR = next((path for path in _METRA_CANDIDATES if path.is_dir()), _METRA_CANDIDATES[0])
for _path in (_PROJECT_DIR, _METRA_DIR, _METRA_DIR / "garaged" / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import dowel_wrapper  # noqa: E402, F401
import dowel  # noqa: E402, F401
import garage.envs  # noqa: E402, F401

from hierarchical_dodont.online.guided_metra import GuidedMETRA  # noqa: E402
from hierarchical_dodont.evaluate_behavior_transfer import (  # noqa: E402
    DEFAULT_ACTION_REPEAT,
    DEFAULT_NUM_SKILLS,
    DEFAULT_RESET_SEEDS,
    DEFAULT_SKILL_SEED,
    DEFAULT_STEPS,
    EVAL_PROTOCOL_VERSION,
    LOCKED_VJEPA_2M_NORM_CONFIG,
    summarize_vjepa_12run_sweep,
)
from hierarchical_dodont.obs_normalizer import (  # noqa: E402
    DEFAULT_PRESET_DIR,
    default_preset_path,
    read_companion_sha256,
)
from hierarchical_dodont.vjepa_scorer import (  # noqa: E402
    VJEPA_FORMAT_VERSION,
    VJEPA_MODEL_SHA256,
    VJEPA_MODEL_REVISION,
    VJEPA_POOLINGS,
    VJEPA_SQUASH_TEMP,
    VJEPAFrameCaptureWrapper,
    VJEPASidecarClient,
    VJEPAScorerIntegrityError,
    get_vjepa_client,
    register_vjepa_client,
    build_causal_16frame_offsets,
    score_vjepa_epoch_paths,
    unregister_vjepa_client,
)
from test_vjepa_scorer import _TEST_MODEL_SHA256, _write_fake_sidecar  # noqa: E402


class _FeatureClient(object):
    """Small feature provider that exposes the submitted causal clip contents."""

    model_sha256 = _TEST_MODEL_SHA256
    max_batch = 16

    def __init__(self):
        self.clips = []

    def extract(self, clips):
        clips = np.asarray(clips, dtype=np.uint8)
        self.clips.append(clips.copy())
        signal = clips.astype(np.float32).mean(axis=(1, 2, 3, 4)) / 255.0
        z_static = np.zeros((len(clips), 1024), dtype=np.float32)
        x_motion = np.zeros((len(clips), 3076), dtype=np.float32)
        z_static[:, 0] = signal
        x_motion[:, 0] = signal
        return {
            "center_gauss": (z_static, x_motion),
            "uniform": (z_static.copy(), x_motion.copy()),
        }


class _FeatureHead(object):
    model_sha256 = _TEST_MODEL_SHA256

    def score_features(self, pool, z_static, x_motion):
        signal = z_static[:, 0]
        offset = 0.1 if pool == "uniform" else 0.0
        full = np.clip(2.0 * signal - 1.0 + offset, -1.0, 1.0)
        static = 2.0 * signal - 1.0
        motion = x_motion[:, 0] - 0.5
        return full.astype(np.float32), static.astype(np.float32), motion.astype(np.float32)


def _make_path(length, *, ep_uid=1, step_start=0, termination_at=None, offset=0):
    frames = np.empty((length, 128, 128, 3), dtype=np.uint8)
    for index in range(length):
        frames[index].fill((index + offset) % 240)
    episode_term = np.zeros(length, dtype=np.bool_)
    if termination_at is not None:
        episode_term[int(termination_at)] = True
    env_infos = {
        "vjepa_rgb": frames,
        "vjepa_ep_uid": np.full(length, ep_uid, dtype=np.int64),
        "vjepa_ep_step": np.arange(step_start, step_start + length, dtype=np.int32),
        "vjepa_ep_term": episode_term,
        "vjepa_fps_int": np.full(length, 25, dtype=np.int32),
    }
    return {"actions": np.zeros((length, 1), dtype=np.float32), "env_infos": env_infos}


def _write_tiny_head(path):
    mu_do = np.zeros(1024, dtype=np.float32)
    mu_do[0] = 1.0
    params = {
        "mu_do": torch.as_tensor(mu_do),
        "mu_dont": torch.as_tensor(-mu_do),
        "motion_scaler_mean": torch.zeros(3076, dtype=torch.float32),
        "motion_scaler_scale": torch.ones(3076, dtype=torch.float32),
        "motion_coef": torch.zeros(3076, dtype=torch.float32),
        "motion_intercept": torch.tensor(0.0),
        "static_mean": torch.tensor(0.0),
        "static_std": torch.tensor(1.0),
        "motion_mean": torch.tensor(0.0),
        "motion_std": torch.tensor(1.0),
    }
    torch.save(
        {
            "format_version": VJEPA_FORMAT_VERSION,
            "model_revision": VJEPA_MODEL_REVISION,
            "model_sha256": VJEPA_MODEL_SHA256,
            "gate_mode": "neg_only",
            "squash_temp": VJEPA_SQUASH_TEMP,
            "head_params": {pool: params for pool in VJEPA_POOLINGS},
        },
        str(path),
    )
    return sha256(path.read_bytes()).hexdigest()


class TestVJEPAEpochScoring(unittest.TestCase):
    def test_strict_causality_zero_order_hold_episode_cut_and_short_warmup(self):
        path = _make_path(105, termination_at=59)
        short_path = _make_path(20, ep_uid=2, offset=20)
        client = _FeatureClient()
        stats = score_vjepa_epoch_paths(
            client, _FeatureHead(), [path, short_path], pooling="center_gauss", batch_size=16
        )

        self.assertEqual(stats["resolved_anchor_stride"], 5)
        self.assertEqual(stats["vjepa_anchor_clips"], 7)
        scored_clips = np.concatenate(client.clips, axis=0)
        self.assertEqual(scored_clips.shape, (7, 16, 128, 128, 3))
        expected_anchors = np.asarray([38, 43, 48, 53, 58, 98, 103], dtype=np.int64)
        expected_frames = expected_anchors[:, None] - build_causal_16frame_offsets(25)[None, :]
        np.testing.assert_array_equal(
            scored_clips[:, :, 0, 0, 0], expected_frames.astype(np.uint8)
        )

        info = path["env_infos"]
        for key in (
            "vjepa_rgb",
            "vjepa_ep_uid",
            "vjepa_ep_step",
            "vjepa_ep_term",
            "vjepa_fps_int",
        ):
            self.assertNotIn(key, info)
        anchors = np.flatnonzero(info["vjepa_is_anchor"])
        np.testing.assert_array_equal(anchors, expected_anchors)
        self.assertEqual(float(info["behavior_warmup"][37]), 1.0)
        self.assertEqual(float(info["behavior_score"][37]), 0.0)
        self.assertEqual(float(info["behavior_prob"][37]), 0.5)
        self.assertEqual(float(info["behavior_warmup"][60]), 1.0)
        self.assertEqual(float(info["behavior_warmup"][97]), 1.0)
        self.assertEqual(float(info["behavior_warmup"][98]), 0.0)

        # Zero-order hold retains the latest score until the next anchor.
        self.assertEqual(float(info["vjepa_is_anchor"][38]), 1.0)
        self.assertEqual(float(info["vjepa_is_anchor"][39]), 0.0)
        self.assertAlmostEqual(float(info["behavior_score"][38]), float(info["behavior_score"][42]))
        self.assertNotAlmostEqual(float(info["behavior_score"][42]), float(info["behavior_score"][43]))
        # The horizon ends on a held score from the last causal anchor.
        self.assertEqual(float(info["vjepa_is_anchor"][103]), 1.0)
        self.assertAlmostEqual(float(info["behavior_score"][103]), float(info["behavior_score"][104]))
        np.testing.assert_array_equal(info["vjepa_is_anchor"], (info["vjepa_is_anchor"] > 0).astype(np.float32))

        short_info = short_path["env_infos"]
        np.testing.assert_array_equal(short_info["behavior_score"], np.zeros(20, dtype=np.float32))
        np.testing.assert_array_equal(short_info["behavior_prob"], np.full(20, 0.5, dtype=np.float32))
        np.testing.assert_array_equal(short_info["behavior_warmup"], np.ones(20, dtype=np.float32))
        np.testing.assert_array_equal(short_info["vjepa_is_anchor"], np.zeros(20, dtype=np.float32))

    def test_pooling_selects_full_score_and_future_mutation_does_not_change_prefix(self):
        original = _make_path(55)
        mutated = _make_path(55)
        mutated["env_infos"]["vjepa_rgb"][49:] = 239
        original_client = _FeatureClient()
        mutated_client = _FeatureClient()
        score_vjepa_epoch_paths(
            original_client, _FeatureHead(), [original], pooling="uniform", batch_size=16
        )
        score_vjepa_epoch_paths(
            mutated_client, _FeatureHead(), [mutated], pooling="uniform", batch_size=16
        )
        orig_info = original["env_infos"]
        mut_info = mutated["env_infos"]
        np.testing.assert_array_equal(orig_info["behavior_score"][:53], mut_info["behavior_score"][:53])
        self.assertAlmostEqual(float(orig_info["behavior_score"][38]), float(orig_info["vjepa_static_u"][38]) + 0.1)
        self.assertEqual(float(orig_info["vjepa_is_anchor"][43]), 1.0)
        self.assertEqual(float(orig_info["vjepa_is_anchor"][44]), 0.0)
        self.assertTrue(np.all(np.isfinite(orig_info["behavior_score"])))
        self.assertTrue(np.all((-1.0 <= orig_info["behavior_score"]) & (orig_info["behavior_score"] <= 1.0)))

    def test_missing_or_mismatched_capture_metadata_fails_closed(self):
        missing = _make_path(50)
        del missing["env_infos"]["vjepa_rgb"]
        with self.assertRaises((KeyError, ValueError)):
            score_vjepa_epoch_paths(_FeatureClient(), _FeatureHead(), [missing], pooling="center_gauss")

        mismatched = _make_path(50)
        mismatched["env_infos"]["vjepa_ep_step"] = np.zeros(1, dtype=np.int32)
        with self.assertRaises((KeyError, ValueError)):
            score_vjepa_epoch_paths(_FeatureClient(), _FeatureHead(), [mismatched], pooling="center_gauss")


class _RenderPhysics(object):
    def render(self, height, width, camera_id):
        del camera_id
        return np.full((height, width, 3), 17, dtype=np.uint8)


class _RenderEnv(gym.Env):
    dt = 0.04

    def __init__(self):
        self.physics = _RenderPhysics()
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def reset(self, **kwargs):
        del kwargs
        return np.zeros(2, dtype=np.float32)

    def step(self, action):
        del action
        return np.ones(2, dtype=np.float32), 1.0, False, {}


class TestVJEPAFrameCapture(unittest.TestCase):
    def test_capture_shapes_timing_and_episode_metadata(self):
        wrapped = VJEPAFrameCaptureWrapper(
            _RenderEnv(), camera_id="y", expected_dt=0.04, fps_int=25
        )
        wrapped.reset()
        _, _, _, first = wrapped.step(0)
        _, _, _, second = wrapped.step(1)
        self.assertEqual(first["vjepa_rgb"].shape, (128, 128, 3))
        self.assertEqual(first["vjepa_rgb"].dtype, np.uint8)
        self.assertEqual(int(first["vjepa_ep_step"]), 0)
        self.assertEqual(int(second["vjepa_ep_step"]), 1)
        self.assertEqual(int(first["vjepa_fps_int"]), 25)
        self.assertEqual(int(first["vjepa_ep_uid"]), int(second["vjepa_ep_uid"]))
        self.assertFalse(bool(first["vjepa_ep_term"]))
        with self.assertRaises(ValueError):
            VJEPAFrameCaptureWrapper(_RenderEnv(), camera_id="y", expected_dt=0.05, fps_int=20)
        with self.assertRaises(ValueError):
            VJEPAFrameCaptureWrapper(_RenderEnv(), camera_id="y", expected_dt=0.04, fps_int=20)


class _GuidanceHarness(object):
    guidance_mode = "vjepa_additive"
    behavior_lambda = 0.2
    behavior_ratio = None
    _post_warmup_abs_raw_r_sum = 0.0
    _post_warmup_abs_raw_r_count = 0
    _last_vjepa_static_mean = 0.1
    _last_vjepa_motion_mean = -0.2
    _last_vjepa_anchor_clips = 3
    _eff_lambda_sum = 0.0
    _eff_lambda_count = 0


class TestVJEPARewardIsolation(unittest.TestCase):
    def test_additive_score_cannot_backpropagate_to_phi_dual_or_frozen_head(self):
        phi = torch.nn.Parameter(torch.tensor(2.0))
        dual = torch.nn.Parameter(torch.tensor(3.0))
        raw_reward = phi * torch.tensor([1.0, -1.0, 2.0]) + dual * torch.tensor([0.5, 1.0, -0.5])
        behavior_score = torch.tensor([-0.5, 0.25, 0.75], requires_grad=True)
        values = {"rewards": raw_reward, "behavior_score": behavior_score}
        stats = {}
        harness = _GuidanceHarness()
        GuidedMETRA._apply_guidance_to_sac_rewards(harness, stats, values)
        self.assertFalse(values["rewards"].requires_grad)
        q_value = torch.nn.Parameter(torch.zeros(3))
        ((values["rewards"] - q_value) ** 2).sum().backward()
        self.assertIsNotNone(q_value.grad)
        self.assertIsNone(phi.grad)
        self.assertIsNone(dual.grad)
        self.assertIsNone(behavior_score.grad)
        self.assertAlmostEqual(float(stats["VJEPAMotionMean"]), -0.2, places=6)
        self.assertEqual(float(stats["VJEPAAnchorClips"]), 3.0)

    def test_frozen_head_is_rejected_if_added_to_online_optimizer(self):
        head = torch.nn.Linear(2, 1)
        head.eval().requires_grad_(False)
        phi = torch.nn.Parameter(torch.ones(1))
        dual = torch.nn.Parameter(torch.ones(1))
        algo = type("AlgoHarness", (), {})()
        algo.knowledge_package = None
        algo.dodont_scorer = None
        algo.dino_scorer = None
        algo.vjepa_head = head
        algo.param_modules = {"traj_encoder": torch.nn.Linear(1, 1), "dual_lam": torch.nn.Linear(1, 1)}
        algo._optimizer = type("OptimizerGroup", (), {})()
        algo._optimizer._optimizers = {"online": torch.optim.SGD([phi, dual], lr=0.1)}
        GuidedMETRA._verify_frozen_excluded_from_optimizers(algo)
        algo._optimizer._optimizers["online"] = torch.optim.SGD(
            list([phi, dual]) + list(head.parameters()), lr=0.1
        )
        with self.assertRaises(RuntimeError):
            GuidedMETRA._verify_frozen_excluded_from_optimizers(algo)


def _spawn_token_worker(algo, result_queue):
    result_queue.put(
        (algo._vjepa_client_token, hasattr(algo, "_vjepa_client"), hasattr(algo, "vjepa_client"))
    )


class TestVJEPASidecarSnapshots(unittest.TestCase):
    def _client(self, sidecar_path, mode="good", timeout=2.0):
        return VJEPASidecarClient(
            vjepa_python=Path(sys.executable),
            expected_model_sha256=_TEST_MODEL_SHA256,
            timeout=timeout,
            sidecar_script=sidecar_path,
        )

    def test_real_spawn_and_epoch_snapshot_roundtrips_keep_only_registry_token(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            sidecar_path = _write_fake_sidecar(temp_dir)
            client = self._client(sidecar_path)
            client.__enter__()
            token = register_vjepa_client(client)
            try:
                # Full GuidedMETRA instances are roundtripped from real runner snapshots below.
                # This carrier isolates spawn IPC and confirms that only its token crosses process boundaries.
                algo = SimpleNamespace(_vjepa_client_token=token)
                self.assertIs(get_vjepa_client(token), client)
                for snapshot_name in ("epoch_0.pkl", "epoch_1.pkl"):
                    snapshot_path = Path(temp_dir) / snapshot_name
                    snapshot_path.write_bytes(cloudpickle.dumps({"algo": algo}))
                    restored = cloudpickle.loads(snapshot_path.read_bytes())["algo"]
                    self.assertEqual(restored._vjepa_client_token, token)
                    self.assertFalse(hasattr(restored, "_vjepa_client"))
                    self.assertFalse(hasattr(restored, "vjepa_client"))

                context = multiprocessing.get_context("spawn")
                result_queue = context.Queue()
                worker = context.Process(target=_spawn_token_worker, args=(algo, result_queue))
                worker.start()
                worker.join(20.0)
                if worker.is_alive():
                    worker.terminate()
                    worker.join()
                    self.fail("spawned worker did not finish")
                self.assertEqual(worker.exitcode, 0)
                self.assertEqual(result_queue.get(timeout=3.0), (token, False, False))
                result_queue.close()
                result_queue.join_thread()

                # A genuine sidecar request still succeeds after spawning workers.
                client.extract(np.zeros((1, 16, 128, 128, 3), dtype=np.uint8))
            finally:
                unregister_vjepa_client(token)
                client.close()
            with self.assertRaises(VJEPAScorerIntegrityError):
                get_vjepa_client(token)

    def test_ipc_failure_kills_child_and_registry_cleanup_is_reliable(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            client = self._client(_write_fake_sidecar(temp_dir, mode="crash"))
            client.__enter__()
            token = register_vjepa_client(client)
            try:
                with self.assertRaises(Exception):
                    client.extract(np.zeros((1, 16, 128, 128, 3), dtype=np.uint8))
                self.assertIsNone(client._process)
            finally:
                unregister_vjepa_client(token)
                client.close()
            with self.assertRaises(VJEPAScorerIntegrityError):
                get_vjepa_client(token)


class TestVJEPAOnlineTrainingSnapshots(unittest.TestCase):
    def test_spawned_training_scores_frames_and_saves_safe_epoch_snapshots(self):
        from hierarchical_dodont.online import train as train_module

        with tempfile.TemporaryDirectory(prefix="vjepa_online_spawn_") as temp_dir:
            checkpoint_path = Path(temp_dir) / "tiny_vjepa_head.pt"
            expected_head_sha = _write_tiny_head(checkpoint_path)
            fake_sidecar = _write_fake_sidecar(temp_dir)
            fake_sidecar.write_text(
                fake_sidecar.read_text(encoding="utf-8").replace(
                    _TEST_MODEL_SHA256, VJEPA_MODEL_SHA256
                ),
                encoding="utf-8",
            )
            real_client_cls = VJEPASidecarClient

            def make_fake_client(*args, **kwargs):
                del args, kwargs
                return real_client_cls(
                    vjepa_python=Path(sys.executable),
                    expected_model_sha256=VJEPA_MODEL_SHA256,
                    sidecar_script=fake_sidecar,
                    timeout=10.0,
                )

            args = train_module.build_argparser().parse_args(
                [
                    "--run_group", "VJEPAOnlineSmoke",
                    "--run_name", "vjepa_spawn_snapshots",
                    "--exp_dir", temp_dir,
                    "--embodiment", "walker",
                    "--guidance_mode", "vjepa_additive",
                    "--encoder", "0",
                    "--behavior_lambda", "0.1",
                    "--vjepa_checkpoint", str(checkpoint_path),
                    "--expected_vjepa_sha256", expected_head_sha,
                    "--expected_vjepa_model_sha256", VJEPA_MODEL_SHA256,
                    "--vjepa_python", sys.executable,
                    "--vjepa_pooling", "center_gauss",
                    "--vjepa_batch_size", "4",
                    "--vjepa_internal_batch_size", "8",
                    "--max_path_length", "40",
                    "--n_epochs", "2",
                    "--traj_batch_size", "4",
                    "--trans_minibatch_size", "8",
                    "--trans_optimization_epochs", "1",
                    "--sac_min_buffer_size", "1",
                    "--sac_max_buffer_size", "500",
                    "--model_master_dim", "16",
                    "--model_master_num_layers", "1",
                    "--n_epochs_per_eval", "1",
                    "--n_epochs_per_log", "1",
                    "--n_epochs_per_save", "1",
                    "--n_epochs_per_pt_save", "1",
                    "--num_random_trajectories", "1",
                    "--use_gpu", "0",
                    "--n_parallel", "4",
                    "--n_thread", "1",
                ]
            )
            old_gl = os.environ.get("MUJOCO_GL")
            os.environ["MUJOCO_GL"] = "glfw" if os.name == "nt" else "egl"
            multiprocessing.set_start_method("spawn", force=True)
            try:
                with mock.patch.object(train_module, "VJEPASidecarClient", side_effect=make_fake_client):
                    manifest = train_module.run_online_training(args)
            finally:
                dowel.logger.remove_all()
                if old_gl is None:
                    os.environ.pop("MUJOCO_GL", None)
                else:
                    os.environ["MUJOCO_GL"] = old_gl

            self.assertEqual(manifest["guidance_mode"], "vjepa_additive")
            self.assertEqual(manifest["vjepa_pooling"], "center_gauss")
            self.assertEqual(manifest["vjepa_anchor_stride"], 4)
            self.assertEqual(manifest["measured_vjepa_anchor_clips"], 24)
            self.assertFalse(manifest["execution_env"]["replay_has_rgb"])
            self.assertFalse(manifest["replay_has_rgb"])
            self.assertTrue(manifest["execution_env"]["sac_updates_ran"])
            self.assertEqual(manifest["execution_env"]["vjepa_batch_size"], 4)
            self.assertEqual(manifest["execution_env"]["vjepa_pooling"], "center_gauss")
            self.assertEqual(manifest["execution_env"]["vjepa_anchor_stride"], 4)

            log_dir = Path(manifest["log_dir"])
            snapshots = []
            for name in ("params.pkl", "itr_1.pkl"):
                snapshot_path = log_dir / name
                self.assertTrue(snapshot_path.is_file(), "missing snapshot {}".format(name))
                saved = cloudpickle.loads(snapshot_path.read_bytes())
                algo = saved["algo"]
                self.assertIsInstance(algo._vjepa_client_token, str)
                self.assertGreater(len(algo._vjepa_client_token), 0)
                self.assertFalse(hasattr(algo, "_vjepa_client"))
                self.assertFalse(hasattr(algo, "vjepa_client"))
                snapshots.append(algo._vjepa_client_token)
            self.assertEqual(snapshots[0], snapshots[1])
            with self.assertRaises(VJEPAScorerIntegrityError):
                get_vjepa_client(snapshots[0])


def _write_valid_vjepa_sweep(root):
    targets = ("quad_target_long_light", "cheetah")
    head_sha = "a" * 64
    model_sha = VJEPA_MODEL_SHA256
    obs_norm_sha_by_target = {
        target: read_companion_sha256(default_preset_path(target, preset_dir=DEFAULT_PRESET_DIR))
        for target in targets
    }
    runs = {}
    root.mkdir(parents=True)
    for target in targets:
        stride = 5 if target == "quad_target_long_light" else 10
        obs_norm_sha = obs_norm_sha_by_target[target]
        for pooling in VJEPA_POOLINGS:
            for seed in (0, 1, 2):
                run_dir = root / "{}_{}_s{}".format(target, pooling, seed)
                run_dir.mkdir()
                checkpoint = run_dir / "option_policy_final.pt"
                checkpoint.write_bytes(("checkpoint:{}:{}:{}".format(target, pooling, seed)).encode("ascii"))
                checkpoint_sha = sha256(checkpoint.read_bytes()).hexdigest()
                resolved_cfg = dict(LOCKED_VJEPA_2M_NORM_CONFIG)
                resolved_cfg.pop("measured_train_transitions", None)
                manifest = {
                    "embodiment": target,
                    "guidance_mode": "vjepa_additive",
                    "encoder": 0,
                    "normalizer_type": "preset",
                    "normalize_obs": True,
                    "obs_normalizer_sha256": obs_norm_sha,
                    "seed": seed,
                    "dim_option": 4,
                    "discrete": 0,
                    "unit_length": 1,
                    "n_epochs": 1250,
                    "traj_batch_size": 8,
                    "max_path_length": 200,
                    "action_repeat": 2,
                    "measured_train_transitions": 2000000,
                    "resolved_training_config": resolved_cfg,
                    "latest_checkpoint_file": "option_policy_final.pt",
                    "latest_checkpoint_sha256": checkpoint_sha,
                    "checkpoint_sha256s": {"option_policy_final.pt": checkpoint_sha},
                    "digest_pinned": True,
                    "vjepa_checkpoint_path": "artifacts/scorers/vjepa_v2_head.pt",
                    "vjepa_head_sha256": head_sha,
                    "vjepa_model_sha256": model_sha,
                    "vjepa_pooling": pooling,
                    "vjepa_anchor_stride": stride,
                    "vjepa_batch_size": 16,
                    "vjepa_internal_batch_size": 8,
                    "measured_vjepa_anchor_clips": 40000,
                    "preference_source": "vjepa2_{}_quad_nominal_8clips".format(pooling),
                    "replay_has_rgb": False,
                    "behavior_scaling_mode": "ratio_ema_std",
                    "behavior_lambda": 0.0,
                    "behavior_ratio": 0.25,
                    "behavior_ratio_momentum": 0.005,
                    "behavior_ratio_eps": 1e-4,
                    "behavior_ratio_max_lambda": 10.0,
                    "behavior_ratio_updates": 1250,
                    "execution_env": {
                        "device": "cuda",
                        "n_parallel": 4,
                        "local_sampler": False,
                        "start_method": "spawn",
                        "mujoco_gl": "egl",
                        "replay_has_rgb": False,
                        "sac_updates_ran": True,
                        "vjepa_batch_size": 16,
                        "vjepa_pooling": pooling,
                        "vjepa_anchor_stride": stride,
                    },
                }
                evaluation = {
                    "protocol_version": EVAL_PROTOCOL_VERSION,
                    "target_name": target,
                    "checkpoint_sha256": checkpoint_sha,
                    "normalize_obs": True,
                    "obs_normalizer_sha256": obs_norm_sha,
                    "dim_option": 4,
                    "steps": DEFAULT_STEPS,
                    "num_skills": DEFAULT_NUM_SKILLS,
                    "skill_seed": DEFAULT_SKILL_SEED,
                    "reset_seeds": list(DEFAULT_RESET_SEEDS),
                    "action_repeat": DEFAULT_ACTION_REPEAT,
                    "num_rollouts": DEFAULT_NUM_SKILLS * len(DEFAULT_RESET_SEEDS),
                    "primary_locomotion_mean": 1.0,
                    "upright_gated_score_mean": 1.0,
                    "native_dmc_reward_mean": 1.0,
                    "upright_final_half_frac": 0.9,
                    "upright_mean": 0.9,
                    "net_displacement_m": 1.0,
                    "endpoint_spread_median": 1.0,
                }
                (run_dir / "run_manifest.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )
                (run_dir / "behavior_eval.json").write_text(
                    json.dumps(evaluation), encoding="utf-8"
                )
                runs[(target, pooling, seed)] = run_dir
    return runs, head_sha, model_sha


class TestVJEPA12RunSweepAudit(unittest.TestCase):
    def _summarize(self, root, head_sha, model_sha):
        return summarize_vjepa_12run_sweep(
            root,
            expected_vjepa_head_sha256=head_sha,
            expected_vjepa_model_sha256=model_sha,
        )

    def test_complete_matrix_and_rho_pooling_stride_binding_rejections(self):
        with tempfile.TemporaryDirectory(prefix="vjepa_sweep_audit_") as temp_dir:
            base = Path(temp_dir) / "complete"
            _, head_sha, model_sha = _write_valid_vjepa_sweep(base)
            summary = self._summarize(base, head_sha, model_sha)
            self.assertTrue(summary["matrix_complete"], summary)
            self.assertEqual(summary["expected_targets"], ["quad_target_long_light", "cheetah"])
            self.assertEqual(summary["expected_poolings"], list(VJEPA_POOLINGS))
            self.assertEqual(summary["expected_seeds"], [0, 1, 2])
            self.assertEqual(summary["missing_cells"], [])
            self.assertEqual(summary["duplicate_cells"], [])

            ratio_root = Path(temp_dir) / "wrong_ratio"
            ratio_runs, ratio_head, ratio_model = _write_valid_vjepa_sweep(ratio_root)
            ratio_path = ratio_runs[("quad_target_long_light", "center_gauss", 0)] / "run_manifest.json"
            ratio_manifest = json.loads(ratio_path.read_text(encoding="utf-8"))
            ratio_manifest["behavior_ratio"] = 0.5
            ratio_path.write_text(json.dumps(ratio_manifest), encoding="utf-8")
            self.assertFalse(self._summarize(ratio_root, ratio_head, ratio_model)["matrix_complete"])

            pooling_root = Path(temp_dir) / "mislabelled_pooling"
            pooling_runs, pooling_head, pooling_model = _write_valid_vjepa_sweep(pooling_root)
            pooling_path = pooling_runs[("quad_target_long_light", "center_gauss", 0)] / "run_manifest.json"
            pooling_manifest = json.loads(pooling_path.read_text(encoding="utf-8"))
            pooling_manifest["vjepa_pooling"] = "uniform"
            pooling_path.write_text(json.dumps(pooling_manifest), encoding="utf-8")
            pooling_summary = self._summarize(pooling_root, pooling_head, pooling_model)
            self.assertFalse(pooling_summary["matrix_complete"])
            self.assertTrue(pooling_summary["duplicate_cells"])

            stride_root = Path(temp_dir) / "wrong_stride"
            stride_runs, stride_head, stride_model = _write_valid_vjepa_sweep(stride_root)
            stride_path = stride_runs[("quad_target_long_light", "uniform", 1)] / "run_manifest.json"
            stride_manifest = json.loads(stride_path.read_text(encoding="utf-8"))
            stride_manifest["vjepa_anchor_stride"] = 6
            stride_manifest["execution_env"]["vjepa_anchor_stride"] = 6
            stride_path.write_text(json.dumps(stride_manifest), encoding="utf-8")
            self.assertFalse(self._summarize(stride_root, stride_head, stride_model)["matrix_complete"])

            binding_root = Path(temp_dir) / "wrong_binding"
            binding_runs, binding_head, binding_model = _write_valid_vjepa_sweep(binding_root)
            binding_path = binding_runs[("cheetah", "uniform", 2)] / "run_manifest.json"
            binding_manifest = json.loads(binding_path.read_text(encoding="utf-8"))
            del binding_manifest["vjepa_model_sha256"]
            binding_path.write_text(json.dumps(binding_manifest), encoding="utf-8")
            self.assertFalse(self._summarize(binding_root, binding_head, binding_model)["matrix_complete"])

    def test_production_defaults_reject_protocol_and_type_mismatches(self):
        mutations = (
            ("short_transitions", "manifest", lambda m: m.__setitem__("measured_train_transitions", 1000)),
            (
                "wrong_training_cfg",
                "manifest",
                lambda m: m["resolved_training_config"].__setitem__("trans_optimization_epochs", 50),
            ),
            ("unnormalized_manifest", "manifest", lambda m: m.__setitem__("normalize_obs", False)),
            ("unnormalized_eval", "eval", lambda e: e.__setitem__("normalize_obs", False)),
            ("wrong_norm_digest", "manifest", lambda m: m.__setitem__("obs_normalizer_sha256", "b" * 64)),
            ("eval_norm_digest_mismatch", "eval", lambda e: e.__setitem__("obs_normalizer_sha256", "c" * 64)),
            ("fixed_scaling_mode", "manifest", lambda m: m.__setitem__("behavior_scaling_mode", "fixed_lambda")),
            ("nonzero_fixed_lambda", "manifest", lambda m: m.__setitem__("behavior_lambda", 0.25)),
            ("string_false_digest_pinned", "manifest", lambda m: m.__setitem__("digest_pinned", "false")),
            ("null_num_rollouts", "eval", lambda e: e.__setitem__("num_rollouts", None)),
            ("contradictory_top_discrete", "manifest", lambda m: m.__setitem__("discrete", 1)),
            ("null_top_discrete", "manifest", lambda m: m.__setitem__("discrete", None)),
            ("contradictory_top_unit_length", "manifest", lambda m: m.__setitem__("unit_length", 0)),
            (
                "fractional_trans_opt_epochs",
                "manifest",
                lambda m: m["resolved_training_config"].__setitem__("trans_optimization_epochs", 100.9),
            ),
            ("null_checkpoint_sha256s", "manifest", lambda m: m.__setitem__("checkpoint_sha256s", None)),
            ("zero_vjepa_batch_size", "manifest", lambda m: m.__setitem__("vjepa_batch_size", 0)),
        )
        with tempfile.TemporaryDirectory(prefix="vjepa_sweep_strict_") as temp_dir:
            for label, target_file, mutate in mutations:
                case_root = Path(temp_dir) / label
                runs, head_sha, model_sha = _write_valid_vjepa_sweep(case_root)
                run_dir = runs[("quad_target_long_light", "center_gauss", 0)]
                json_path = run_dir / ("run_manifest.json" if target_file == "manifest" else "behavior_eval.json")
                payload = json.loads(json_path.read_text(encoding="utf-8"))
                mutate(payload)
                json_path.write_text(json.dumps(payload), encoding="utf-8")
                summary = self._summarize(case_root, head_sha, model_sha)
                self.assertFalse(
                    summary["matrix_complete"],
                    "Expected mutation {!r} to be rejected, got {}".format(label, summary),
                )
                self.assertTrue(
                    summary["invalid_runs"],
                    "Expected invalid_runs for mutation {!r}".format(label),
                )


if __name__ == "__main__":
    unittest.main()
