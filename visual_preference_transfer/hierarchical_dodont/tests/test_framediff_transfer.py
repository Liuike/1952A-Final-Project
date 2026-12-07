"""Unit and integration tests for FrameDiff CNN scorer, 40 ms wrapper, GuidedMETRA, and Oscar scripts."""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MUJOCO_GL", "glfw")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("WANDB_MODE", "disabled")

_TESTS_DIR = Path(__file__).resolve().parent
_PKG_DIR = _TESTS_DIR.parent
_PROJECT_DIR = _PKG_DIR.parent
_METRA_DIR = _PROJECT_DIR / "METRA"
for _p in (_PROJECT_DIR, _METRA_DIR, _METRA_DIR / "garaged" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import dowel_wrapper  # noqa: E402, F401
import gym  # noqa: E402
from gym import spaces  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from hierarchical_dodont.evaluate_behavior_transfer import (  # noqa: E402
    EVAL_PROTOCOL_VERSION,
    LOCKED_1M_COMPARISON_CONFIG,
    _find_final_checkpoint,
    audit_baseline_runs,
    evaluate_behavior_checkpoint,
    summarize_sweep,
)
from hierarchical_dodont.framediff_scorer import (  # noqa: E402
    FRAMEDIFF_FORMAT_VERSION,
    IMAGE_SIZE,
    PREPROC_VERSION,
    FrameDiffIntegrityError,
    FrameDiffOutcomeWrapper,
    FrameDiffScorer,
    framediff_features_from_nhwc,
    load_framediff_scorer,
    validate_ready_bundle_descriptor,
    write_ready_bundle_descriptor,
)
from hierarchical_dodont.online.guided_metra import (  # noqa: E402
    VALID_GUIDANCE_MODES,
    GuidedMETRA,
)
from hierarchical_dodont.online.replay_buffer import SequencePathBufferEx  # noqa: E402
from hierarchical_dodont.online.train import (  # noqa: E402
    build_argparser,
    make_target_env,
    run_online_training,
)


def _save_dummy_framediff_ckpt(path: Path, seed: int = 42) -> Tuple[Path, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = FrameDiffScorer().eval()
    payload = {
        "format_version": FRAMEDIFF_FORMAT_VERSION,
        "preproc_version": PREPROC_VERSION,
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "input": {"rgb": True, "dtype": "uint8", "resize": IMAGE_SIZE},
        "training": {"seed": seed, "source_embodiment": "quad_nominal"},
        "cv_report": {"mean_balanced_acc": 0.90, "mean_roc_auc": 0.99},
        "training_report": {"mean_do_prob": 0.95, "mean_dont_prob": 0.10},
    }
    torch.save(payload, str(path))
    digest = sha256(path.read_bytes()).hexdigest()
    return path, digest


def _valid_preflight_report(digest: str) -> Dict[str, Any]:
    return {
        "quad_target_long_light": {
            "measured_train_transitions": 400,
            "non_warmup_scored_transitions": 400,
            "post_warmup_abs_raw_reward_mean": 0.25,
            "framediff_scorer_sha256": digest,
        },
        "cheetah": {
            "measured_train_transitions": 400,
            "non_warmup_scored_transitions": 392,
            "post_warmup_abs_raw_reward_mean": 0.20,
            "framediff_scorer_sha256": digest,
        },
    }


class _IdentifiableRenderPhysics:
    """Fake physics returning solid RGB frames tagged by integer frame_id."""

    def __init__(self) -> None:
        self.frame_id = 0

        class _NamedData:
            def __init__(self) -> None:
                self.subtree_com = {"torso": np.array([0.0, 0.0, 0.5], dtype=np.float64)}
                self.xmat = {"torso": np.eye(3, dtype=np.float64).reshape(-1)}

        class _Named:
            def __init__(self) -> None:
                self.data = _NamedData()

        self.named = _Named()

    def render(self, height: int, width: int, camera_id: str = "y") -> np.ndarray:
        return np.full((height, width, 3), self.frame_id % 256, dtype=np.uint8)


class _IdentifiableDummyEnv(gym.Env):
    """Minimal Gym env with deterministic dt and identifiable rendered frame IDs."""

    def __init__(self, dt: float, episode_len: int = 3, domain: str = "cheetah") -> None:
        super().__init__()
        self.dt = dt
        self._domain = domain
        self._episode_len = episode_len
        self._step_count = 0
        self._episode_num = 0
        self.physics = _IdentifiableRenderPhysics()
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def reset(self):
        self._episode_num += 1
        self._step_count = 0
        self.physics.frame_id = self._episode_num * 50
        return np.zeros(4, dtype=np.float32)

    def step(self, action):
        self._step_count += 1
        self.physics.frame_id = self._episode_num * 50 + self._step_count * 7
        done = self._step_count >= self._episode_len
        return np.zeros(4, dtype=np.float32), 0.0, done, {}


class _RecordingScorer(FrameDiffScorer):
    """Records exact (prev_pixel_val, next_pixel_val) pairs seen during scoring."""

    def __init__(self) -> None:
        super().__init__()
        self.seen_pairs: List[Tuple[int, int]] = []

    def forward_features(self, features: torch.Tensor) -> torch.Tensor:
        # Recover exact pixel delta from channel 0 (diff * 5.0)
        delta_val = int(round(float(features[0, 0, 0, 0].item()) / 5.0 * 255.0))
        self.seen_pairs.append((delta_val, int(features.shape[0])))
        # Return deterministic finite logit proportional to delta_val
        return torch.tensor([0.05 * float(delta_val)], dtype=torch.float32)


class TestFrameDiffTransfer(unittest.TestCase):
    def test_golden_features_and_logits(self) -> None:
        """Exact numerical parity with the verified offline visual probe (mixed-motion batch)."""
        rng = np.random.RandomState(12345)
        base0 = rng.randint(40, 120, size=(84, 84, 3), dtype=np.uint8)
        next0 = base0.copy()
        next0[:, 20:64, :] = np.clip(next0[:, 20:64, :].astype(np.int32) + 80, 0, 255).astype(np.uint8)

        base1 = rng.randint(40, 120, size=(84, 84, 3), dtype=np.uint8)
        next1 = base1.copy()
        next1[10:20, 10:20, :] = np.clip(next1[10:20, 10:20, :].astype(np.int32) + 5, 0, 255).astype(np.uint8)

        feats = framediff_features_from_nhwc(
            np.stack([base0, base1], axis=0),
            np.stack([next0, next1], axis=0),
        )
        self.assertEqual(tuple(feats.shape), (2, 3, 84, 84))
        expected_means = torch.tensor(
            [
                [0.8216620683670044, 0.8216620683670044, 0.5238094925880432],
                [0.0013894448056817055, 0.0013894448056817055, 0.014172317460179329],
            ],
            dtype=torch.float32,
        )
        torch.testing.assert_close(feats.mean(dim=(2, 3)), expected_means, atol=1e-6, rtol=1e-5)
        # Mixed-motion batch MUST normalize channel 2 per-pair (both max == 1.0)
        torch.testing.assert_close(
            feats[:, 2].abs().amax(dim=(1, 2)),
            torch.tensor([1.0, 1.0], dtype=torch.float32),
            atol=1e-6,
            rtol=1e-6,
        )

        torch.manual_seed(42)
        scorer = FrameDiffScorer().eval()
        with torch.no_grad():
            logits = scorer.forward_features(feats)
        expected_logits = torch.tensor([0.12630011141300201, 0.12863466143608093], dtype=torch.float32)
        torch.testing.assert_close(logits, expected_logits, atol=1e-6, rtol=1e-5)

    def test_sha256_integrity_and_rng_neutral_loading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path, digest = _save_dummy_framediff_ckpt(Path(tmp) / "fd.pt", seed=42)

            # Reject unpinned by default
            with self.assertRaises(FrameDiffIntegrityError):
                load_framediff_scorer(ckpt_path)

            # Reject malformed SHA-256
            with self.assertRaises(FrameDiffIntegrityError):
                load_framediff_scorer(ckpt_path, expected_sha256="not-a-sha")

            # Reject wrong SHA-256
            with self.assertRaises(FrameDiffIntegrityError):
                load_framediff_scorer(ckpt_path, expected_sha256="0" * 64)

            # RNG-neutral loading: seeded draw must be bit-for-bit identical with vs without load
            torch.manual_seed(777)
            baseline_layer = torch.nn.Linear(16, 8)
            baseline_w = baseline_layer.weight.detach().clone()

            torch.manual_seed(777)
            model, loaded_sha, _meta = load_framediff_scorer(ckpt_path, expected_sha256=digest)
            self.assertEqual(loaded_sha, digest)
            self.assertFalse(model.training)
            self.assertTrue(all(not p.requires_grad for p in model.parameters()))
            after_layer = torch.nn.Linear(16, 8)
            torch.testing.assert_close(after_layer.weight, baseline_w, atol=0.0, rtol=0.0)

            # Reject tampered bytes
            raw = bytearray(ckpt_path.read_bytes())
            raw[-1] ^= 0xFF
            ckpt_path.write_bytes(bytes(raw))
            with self.assertRaises(FrameDiffIntegrityError):
                load_framediff_scorer(ckpt_path, expected_sha256=digest)

    def test_wrapper_lag1_and_lag2_identifiable_frames_and_resets(self) -> None:
        # 1. Quadruped cadence (dt=0.04 -> lag=1): reset->step0 scored immediately, no warmup
        rec1 = _RecordingScorer()
        env1 = _IdentifiableDummyEnv(dt=0.04, episode_len=2, domain="quadruped")
        w1 = FrameDiffOutcomeWrapper(env1, expected_dt=0.04, scorer_override=rec1)
        self.assertEqual(w1.frame_lag, 1)
        w1.reset()  # frame 50
        _, _, d0, info0 = w1.step(np.zeros(2, dtype=np.float32))  # frame 57 -> delta=+7
        self.assertFalse(d0)
        self.assertEqual(float(info0["behavior_warmup"]), 0.0)
        _, _, d1, info1 = w1.step(np.zeros(2, dtype=np.float32))  # frame 64 -> delta=+7 (terminal)
        self.assertTrue(d1)
        self.assertEqual(float(info1["behavior_warmup"]), 0.0)
        # Next episode must clear history (frame 100 -> 107 = delta +7, NOT 64 -> 107 = +43!)
        w1.reset()
        _, _, _, info2 = w1.step(np.zeros(2, dtype=np.float32))
        self.assertEqual(float(info2["behavior_warmup"]), 0.0)
        self.assertEqual(rec1.seen_pairs, [(7, 1), (7, 1), (7, 1)])

        # 2. Cheetah cadence (dt=0.02 -> lag=2): step0 neutral warmup, step1 scores reset->step1 (delta=+14)
        rec2 = _RecordingScorer()
        env2 = _IdentifiableDummyEnv(dt=0.02, episode_len=3, domain="cheetah")
        w2 = FrameDiffOutcomeWrapper(env2, expected_dt=0.02, scorer_override=rec2)
        self.assertEqual(w2.frame_lag, 2)
        w2.reset()  # frame 50
        _, _, d0, i0 = w2.step(np.zeros(2, dtype=np.float32))  # frame 57 -> warmup!
        self.assertFalse(d0)
        self.assertEqual(float(i0["behavior_warmup"]), 1.0)
        self.assertEqual(float(i0["behavior_score"]), 0.0)
        self.assertEqual(float(i0["behavior_prob"]), 0.5)
        _, _, d1, i1 = w2.step(np.zeros(2, dtype=np.float32))  # frame 64 vs 50 -> delta=+14
        self.assertFalse(d1)
        self.assertEqual(float(i1["behavior_warmup"]), 0.0)
        _, _, d2, i2 = w2.step(np.zeros(2, dtype=np.float32))  # frame 71 vs 57 -> delta=+14 (terminal)
        self.assertTrue(d2)
        self.assertEqual(float(i2["behavior_warmup"]), 0.0)
        # Reset clears history -> step0 of ep2 is warmup again, step1 is 114 vs 100 (+14)
        w2.reset()
        _, _, _, i3 = w2.step(np.zeros(2, dtype=np.float32))
        self.assertEqual(float(i3["behavior_warmup"]), 1.0)
        _, _, _, i4 = w2.step(np.zeros(2, dtype=np.float32))
        self.assertEqual(float(i4["behavior_warmup"]), 0.0)
        self.assertEqual(rec2.seen_pairs, [(14, 1), (14, 1), (14, 1)])

        # 3. Invalid/mismatched dt must fail fast
        with self.assertRaises(ValueError):
            FrameDiffOutcomeWrapper(_IdentifiableDummyEnv(dt=0.03), expected_dt=0.04, scorer_override=rec1)
        with self.assertRaises(ValueError):
            FrameDiffOutcomeWrapper(_IdentifiableDummyEnv(dt=0.03), expected_dt=0.03, scorer_override=rec1)

    def test_real_quadruped_and_cheetah_framediff_envs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path, digest = _save_dummy_framediff_ckpt(Path(tmp) / "fd.pt", seed=7)

            # Reject encoder=1
            with self.assertRaises(ValueError):
                make_target_env(
                    "cheetah",
                    encoder=1,
                    framediff_checkpoint=ckpt_path,
                    framediff_expected_sha256=digest,
                )

            for emb, exp_lag, exp_warmup_step0 in (
                ("quad_target_long_light", 1, 0.0),
                ("cheetah", 2, 1.0),
            ):
                env = make_target_env(
                    emb,
                    seed=0,
                    encoder=0,
                    framediff_checkpoint=ckpt_path,
                    framediff_expected_sha256=digest,
                )
                try:
                    # Unwrap consistent_normalize -> FlatStateObservationWrapper -> FrameDiffOutcomeWrapper
                    fd_wrap = env.env.env
                    self.assertIsInstance(fd_wrap, FrameDiffOutcomeWrapper)
                    self.assertEqual(fd_wrap.frame_lag, exp_lag)
                    ob = env.reset()
                    self.assertTrue(np.all(np.isfinite(ob)))
                    act = np.zeros(env.spec.action_space.flat_dim, dtype=np.float32)
                    _, _, _, info0 = env.step(act)
                    _, _, _, info1 = env.step(act)
                    self.assertEqual(float(info0["behavior_warmup"]), exp_warmup_step0)
                    self.assertEqual(float(info1["behavior_warmup"]), 0.0)
                    self.assertGreaterEqual(float(info1["behavior_prob"]), 0.0)
                    self.assertLessEqual(float(info1["behavior_prob"]), 1.0)
                    self.assertNotIn("dodont_rgb_prev", info1)
                    self.assertNotIn("dodont_rgb_next", info1)
                finally:
                    env.close()

    def test_replay_alignment_and_additive_monotonicity(self) -> None:
        """Real SequencePathBufferEx insert -> sample -> 1:1 alignment -> GuidedMETRA SAC update."""
        self.assertIn("framediff_additive", VALID_GUIDANCE_MODES)
        buf = SequencePathBufferEx(capacity_in_transitions=100, pixel_shape=None)
        T = 8
        # Encode unique transition IDs in obs[:, 0] with deterministic matching behavior_score
        obs = np.zeros((T, 6), dtype=np.float32)
        obs[:, 0] = np.arange(T, dtype=np.float32)
        next_obs = obs + 1.0
        actions = np.zeros((T, 2), dtype=np.float32)
        dones = np.zeros((T, 1), dtype=np.float32)
        b_scores = ((obs[:, 0] / float(T - 1)) * 1.6 - 0.8).astype(np.float32).reshape(T, 1)
        b_warmups = np.zeros((T, 1), dtype=np.float32)
        buf.add_path(
            {
                "obs": obs,
                "next_obs": next_obs,
                "actions": actions,
                "dones": dones,
                "behavior_score": b_scores,
                "behavior_warmup": b_warmups,
            }
        )
        sample = buf.sample_transitions(6)
        self.assertIn("behavior_score", sample)
        self.assertNotIn("dodont_rgb_prev", sample)
        # Assert exact 1-to-1 sampled score-to-transition alignment
        sampled_ids = sample["obs"][:, 0]
        expected_sampled_b = ((sampled_ids / float(T - 1)) * 1.6 - 0.8).astype(np.float32)
        np.testing.assert_allclose(sample["behavior_score"].reshape(-1), expected_sampled_b, atol=1e-6)

        dummy = object.__new__(GuidedMETRA)
        dummy.guidance_mode = "framediff_additive"
        dummy.behavior_lambda = 0.25
        dummy._post_warmup_abs_raw_r_sum = 0.0
        dummy._post_warmup_abs_raw_r_count = 0

        # Feed actual sampled replay tensor into _apply_guidance_to_sac_rewards
        raw_from_sample = torch.full((6,), -0.2, dtype=torch.float32)
        v_sample = {
            "rewards": raw_from_sample.clone(),
            "behavior_score": torch.from_numpy(sample["behavior_score"]),
            "behavior_warmup": torch.from_numpy(sample["behavior_warmup"]),
        }
        t_sample: Dict[str, torch.Tensor] = {}
        GuidedMETRA._apply_guidance_to_sac_rewards(dummy, t_sample, v_sample)
        torch.testing.assert_close(
            v_sample["rewards"],
            raw_from_sample + 0.25 * torch.from_numpy(expected_sampled_b),
            atol=1e-6,
            rtol=1e-6,
        )

        # Direct monotonicity check across negative, zero, and positive raw_r for (B,) and (B, 1)
        raw_r = torch.tensor([-0.5, -0.05, 0.0, 0.5], dtype=torch.float32)
        low_b = torch.tensor([[-0.6], [-0.6], [-0.6], [-0.6]], dtype=torch.float32)  # (B, 1)
        high_b = torch.tensor([0.6, 0.6, 0.6, 0.6], dtype=torch.float32)  # (B,)

        v_low = {"rewards": raw_r.clone(), "behavior_score": low_b, "behavior_warmup": torch.zeros(4)}
        t_low: Dict[str, torch.Tensor] = {}
        GuidedMETRA._apply_guidance_to_sac_rewards(dummy, t_low, v_low)

        v_high = {"rewards": raw_r.clone(), "behavior_score": high_b, "behavior_warmup": torch.zeros(4)}
        t_high: Dict[str, torch.Tensor] = {}
        GuidedMETRA._apply_guidance_to_sac_rewards(dummy, t_high, v_high)

        self.assertTrue(bool((v_high["rewards"] > v_low["rewards"]).all()))
        self.assertGreater(float(v_high["rewards"][1].item()), 0.0)
        self.assertIn("BehaviorBonusToRawAbsRatio", t_high)
        self.assertFalse(v_high["rewards"].requires_grad)

    def test_ready_bundle_immutability_and_all_warmup_rejection(self) -> None:
        """Conflicting/partial/tampered descriptors, missing targets, unaudited builds, and all-warmup preflights must fail."""
        with tempfile.TemporaryDirectory() as tmp_str:
            bdir = Path(tmp_str) / "bundle"
            ckpt_path, digest = _save_dummy_framediff_ckpt(bdir / "framediff_scorer.pt", seed=9)
            good_report = _valid_preflight_report(digest)

            # Reject missing target (cheetah-only)
            with self.assertRaises(FrameDiffIntegrityError):
                write_ready_bundle_descriptor(
                    bundle_dir=bdir,
                    checkpoint_path=ckpt_path,
                    checkpoint_sha256=digest,
                    behavior_lambda=0.05,
                    preflight_report={"cheetah": good_report["cheetah"]},
                    baseline_audited=True,
                )

            # Reject missing required field
            bad_missing_field = _valid_preflight_report(digest)
            del bad_missing_field["cheetah"]["non_warmup_scored_transitions"]
            with self.assertRaises(FrameDiffIntegrityError):
                write_ready_bundle_descriptor(
                    bundle_dir=bdir,
                    checkpoint_path=ckpt_path,
                    checkpoint_sha256=digest,
                    behavior_lambda=0.05,
                    preflight_report=bad_missing_field,
                    baseline_audited=True,
                )

            # Reject all-warmup cheetah preflight (B4)
            bad_warmup = _valid_preflight_report(digest)
            bad_warmup["cheetah"]["non_warmup_scored_transitions"] = 0
            with self.assertRaises(FrameDiffIntegrityError):
                write_ready_bundle_descriptor(
                    bundle_dir=bdir,
                    checkpoint_path=ckpt_path,
                    checkpoint_sha256=digest,
                    behavior_lambda=0.05,
                    preflight_report=bad_warmup,
                    baseline_audited=True,
                )

            # Reject default/false baseline_audited (B4)
            with self.assertRaises(FrameDiffIntegrityError):
                write_ready_bundle_descriptor(
                    bundle_dir=bdir,
                    checkpoint_path=ckpt_path,
                    checkpoint_sha256=digest,
                    behavior_lambda=0.05,
                    preflight_report=good_report,
                )

            # Reject positive lambda that rounds to zero at 8 decimal places (B1)
            with self.assertRaises(ValueError):
                write_ready_bundle_descriptor(
                    bundle_dir=bdir,
                    checkpoint_path=ckpt_path,
                    checkpoint_sha256=digest,
                    behavior_lambda=1e-10,
                    preflight_report=good_report,
                    baseline_audited=True,
                )

            # Reject boolean / fractional / inconsistent transition counts (B4)
            bad_counts = _valid_preflight_report(digest)
            bad_counts["cheetah"]["non_warmup_scored_transitions"] = 999
            with self.assertRaises(FrameDiffIntegrityError):
                write_ready_bundle_descriptor(
                    bundle_dir=bdir,
                    checkpoint_path=ckpt_path,
                    checkpoint_sha256=digest,
                    behavior_lambda=0.05,
                    preflight_report=bad_counts,
                    baseline_audited=True,
                )
            bad_bool = _valid_preflight_report(digest)
            bad_bool["cheetah"]["non_warmup_scored_transitions"] = True
            with self.assertRaises(FrameDiffIntegrityError):
                write_ready_bundle_descriptor(
                    bundle_dir=bdir,
                    checkpoint_path=ckpt_path,
                    checkpoint_sha256=digest,
                    behavior_lambda=0.05,
                    preflight_report=bad_bool,
                    baseline_audited=True,
                )

            # Valid atomic no-replace content-addressed publish + idempotent repeat succeeds
            desc1 = write_ready_bundle_descriptor(
                bundle_dir=bdir,
                checkpoint_path=ckpt_path,
                checkpoint_sha256=digest,
                behavior_lambda=0.05,
                preflight_report=good_report,
                baseline_audited=True,
            )
            desc1_repeat = write_ready_bundle_descriptor(
                bundle_dir=bdir,
                checkpoint_path=ckpt_path,
                checkpoint_sha256=digest,
                behavior_lambda=0.05,
                preflight_report=good_report,
                baseline_audited=True,
            )
            self.assertEqual(desc1, desc1_repeat)
            validated = validate_ready_bundle_descriptor(desc1)
            self.assertEqual(validated["checkpoint_sha256"], digest)

            # Conflicting lambda OR preflight report at the exact same path MUST raise (B2)
            with self.assertRaises(FrameDiffIntegrityError):
                write_ready_bundle_descriptor(
                    bundle_dir=bdir,
                    checkpoint_path=ckpt_path,
                    checkpoint_sha256=digest,
                    behavior_lambda=0.09,
                    preflight_report=good_report,
                    baseline_audited=True,
                    descriptor_path=desc1,
                )

            # Interrupted partial file at target descriptor path MUST raise
            partial_p = bdir / "partial_ready.json"
            partial_p.write_text("{truncated", encoding="utf-8")
            with self.assertRaises(FrameDiffIntegrityError):
                write_ready_bundle_descriptor(
                    bundle_dir=bdir,
                    checkpoint_path=ckpt_path,
                    checkpoint_sha256=digest,
                    behavior_lambda=0.05,
                    preflight_report=good_report,
                    baseline_audited=True,
                    descriptor_path=partial_p,
                )

            # Tampering descriptor JSON invalidates descriptor_sha256
            tampered_p = bdir / "tampered_ready.json"
            tampered_data = json.loads(desc1.read_text(encoding="utf-8"))
            tampered_data["behavior_lambda"] = 0.99
            tampered_p.write_text(json.dumps(tampered_data), encoding="utf-8")
            with self.assertRaises(FrameDiffIntegrityError):
                validate_ready_bundle_descriptor(tampered_p)

            # Renaming valid descriptor to a non-content-addressed alias MUST fail validation (B2)
            alias_p = bdir / "active_alias.json"
            alias_p.write_bytes(desc1.read_bytes())
            with self.assertRaises(FrameDiffIntegrityError):
                validate_ready_bundle_descriptor(alias_p)

            # Distinct lambda produces a distinct content-addressed descriptor path
            desc2 = write_ready_bundle_descriptor(
                bundle_dir=bdir,
                checkpoint_path=ckpt_path,
                checkpoint_sha256=digest,
                behavior_lambda=0.09,
                preflight_report=good_report,
                baseline_audited=True,
            )
            self.assertNotEqual(desc1, desc2)

    def test_end_to_end_online_train_eval_audit_and_strict_summary(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="fd_e2e_"))
        try:
            self._run_end_to_end_online_train_eval_audit_and_strict_summary(tmp)
        finally:
            try:
                import dowel
                dowel.logger.remove_all()
            except Exception:
                pass
            shutil.rmtree(str(tmp), ignore_errors=True)

    def _run_end_to_end_online_train_eval_audit_and_strict_summary(self, tmp: Path) -> None:
        if True:
            ckpt_path, digest = _save_dummy_framediff_ckpt(tmp / "bundle" / "framediff_scorer.pt", seed=11)
            desc_path = write_ready_bundle_descriptor(
                bundle_dir=tmp / "bundle",
                checkpoint_path=ckpt_path,
                checkpoint_sha256=digest,
                behavior_lambda=0.05,
                preflight_report=_valid_preflight_report(digest),
                baseline_audited=True,
            )
            self.assertTrue(desc_path.is_file())

            parser = build_argparser()
            exp_dir = tmp / "exp"
            baseline_group = "BaselineTest"
            guided_group = "GuidedTest"

            for target in ("quad_target_long_light", "cheetah"):
                # 1. Vanilla METRA baseline run
                m_args = parser.parse_args(
                    [
                        "--run_group", baseline_group,
                        "--run_name", f"{target}_metra_sd0",
                        "--exp_dir", str(exp_dir),
                        "--embodiment", target,
                        "--guidance_mode", "metra",
                        "--encoder", "0",
                        "--dim_option", "4",
                        "--max_path_length", "10",
                        "--n_epochs", "2",
                        "--traj_batch_size", "2",
                        "--trans_minibatch_size", "8",
                        "--trans_optimization_epochs", "2",
                        "--sac_min_buffer_size", "16",
                        "--model_master_dim", "32",
                        "--n_epochs_per_eval", "10",
                        "--n_epochs_per_log", "1",
                        "--n_epochs_per_save", "10",
                        "--n_epochs_per_pt_save", "10",
                        "--seed", "0",
                        "--local_sampler",
                    ]
                )
                m_manifest = run_online_training(m_args)
                m_dir = Path(m_manifest["log_dir"])
                self.assertIn("resolved_training_config", m_manifest)
                m_ckpt, m_sha = _find_final_checkpoint(m_dir, m_manifest, require_final=True)
                m_ev = evaluate_behavior_checkpoint(
                    m_ckpt, target, expected_sha256=m_sha, steps=5, num_skills=2, reset_seeds=(101,)
                )
                (m_dir / "behavior_eval.json").write_text(json.dumps(m_ev), encoding="utf-8")

                # 2. FrameDiff additive run
                fd_args = parser.parse_args(
                    [
                        "--run_group", guided_group,
                        "--run_name", f"{target}_framediff_sd0",
                        "--exp_dir", str(exp_dir),
                        "--embodiment", target,
                        "--guidance_mode", "framediff_additive",
                        "--framediff_checkpoint", str(ckpt_path),
                        "--expected_framediff_sha256", digest,
                        "--behavior_lambda", "0.05",
                        "--encoder", "0",
                        "--dim_option", "4",
                        "--max_path_length", "10",
                        "--n_epochs", "2",
                        "--traj_batch_size", "2",
                        "--trans_minibatch_size", "8",
                        "--trans_optimization_epochs", "2",
                        "--sac_min_buffer_size", "16",
                        "--model_master_dim", "32",
                        "--n_epochs_per_eval", "10",
                        "--n_epochs_per_log", "1",
                        "--n_epochs_per_save", "10",
                        "--n_epochs_per_pt_save", "10",
                        "--seed", "0",
                        "--local_sampler",
                    ]
                )
                fd_manifest = run_online_training(fd_args)
                fd_dir = Path(fd_manifest["log_dir"])
                self.assertEqual(fd_manifest["framediff_scorer_sha256"], digest)
                self.assertTrue(fd_manifest["digest_pinned"])
                self.assertGreater(fd_manifest["measured_behavior_scored_transitions"], 0)
                self.assertIsNotNone(fd_manifest["post_warmup_abs_raw_reward_mean"])
                fd_ckpt, fd_sha = _find_final_checkpoint(fd_dir, fd_manifest, require_final=True)
                fd_ev = evaluate_behavior_checkpoint(
                    fd_ckpt, target, expected_sha256=fd_sha, steps=5, num_skills=2, reset_seeds=(101,)
                )
                (fd_dir / "behavior_eval.json").write_text(json.dumps(fd_ev), encoding="utf-8")

            # Add an unrelated incomplete other-mode run MISSING embodiment/seed — MUST be ignored in 2-dir mode!
            unrelated = exp_dir / baseline_group / "unrelated_other_mode"
            unrelated.mkdir(parents=True)
            (unrelated / "run_manifest.json").write_text(
                json.dumps({"guidance_mode": "dodont"}),
                encoding="utf-8",
            )

            # Audit baseline runs against matching smoke config
            smoke_cfg = dict(LOCKED_1M_COMPARISON_CONFIG)
            smoke_cfg.update(
                {
                    "max_path_length": 10,
                    "n_epochs": 2,
                    "traj_batch_size": 2,
                    "trans_minibatch_size": 8,
                    "trans_optimization_epochs": 2,
                    "sac_min_buffer_size": 16,
                    "sac_max_buffer_size": 100000,
                    "model_master_dim": 32,
                    "n_epochs_per_eval": 10,
                    "num_random_trajectories": 8,
                    "use_gpu": 0,
                    "n_parallel": 1,
                    "n_thread": 4,
                    "local_sampler": True,
                    "measured_train_transitions": 40,
                }
            )
            audit = audit_baseline_runs(
                exp_dir / baseline_group, expected_seeds=(0,), expected_config=smoke_cfg
            )
            self.assertTrue(audit["passed"], audit)

            # Valid strict two-dir summary passes matrix_complete WITH expected_training_config & lambda
            summary = summarize_sweep(
                exp_dir / guided_group,
                baseline_exp_dir=exp_dir / baseline_group,
                guided_mode="framediff_additive",
                expected_seeds=(0,),
                expected_steps=5,
                expected_num_skills=2,
                expected_reset_seeds=(101,),
                expected_framediff_sha256=digest,
                expected_behavior_lambda=0.05,
                expected_transitions=40,
                expected_training_config=smoke_cfg,
            )
            self.assertTrue(summary["matrix_complete"], summary)

            # Omitted expected_behavior_lambda in strict two-dir FrameDiff mode MUST fail closed (B3)
            missing_lam_sum = summarize_sweep(
                exp_dir / guided_group,
                baseline_exp_dir=exp_dir / baseline_group,
                guided_mode="framediff_additive",
                expected_seeds=(0,),
                expected_steps=5,
                expected_num_skills=2,
                expected_reset_seeds=(101,),
                expected_framediff_sha256=digest,
                expected_behavior_lambda=None,
                expected_transitions=40,
                expected_training_config=smoke_cfg,
            )
            self.assertFalse(missing_lam_sum["matrix_complete"])

            # Wrong expected_behavior_lambda fails closed (B3)
            bad_lam_sum = summarize_sweep(
                exp_dir / guided_group,
                baseline_exp_dir=exp_dir / baseline_group,
                guided_mode="framediff_additive",
                expected_seeds=(0,),
                expected_steps=5,
                expected_num_skills=2,
                expected_reset_seeds=(101,),
                expected_framediff_sha256=digest,
                expected_behavior_lambda=0.09,
                expected_transitions=40,
                expected_training_config=smoke_cfg,
            )
            self.assertFalse(bad_lam_sum["matrix_complete"])

            # Off-config common_lr fails closed (B3)
            off_cfg = dict(smoke_cfg, common_lr=3e-4)
            bad_cfg_sum = summarize_sweep(
                exp_dir / guided_group,
                baseline_exp_dir=exp_dir / baseline_group,
                guided_mode="framediff_additive",
                expected_seeds=(0,),
                expected_steps=5,
                expected_num_skills=2,
                expected_reset_seeds=(101,),
                expected_framediff_sha256=digest,
                expected_behavior_lambda=0.05,
                expected_transitions=40,
                expected_training_config=off_cfg,
            )
            self.assertFalse(bad_cfg_sum["matrix_complete"])

            # Contradictory ARGS vs manifest fails closed (B3)
            quad_m_path = exp_dir / baseline_group / "quad_target_long_light_metra_sd0" / "run_manifest.json"
            orig_quad_m = json.loads(quad_m_path.read_text(encoding="utf-8"))
            contradict_m = dict(orig_quad_m)
            contradict_m["resolved_training_config"] = dict(
                orig_quad_m["resolved_training_config"], common_lr=9e-4
            )
            quad_m_path.write_text(json.dumps(contradict_m), encoding="utf-8")
            bad_contradict = audit_baseline_runs(
                exp_dir / baseline_group, expected_seeds=(0,), expected_config=smoke_cfg
            )
            self.assertFalse(bad_contradict["passed"])
            quad_m_path.write_text(json.dumps(orig_quad_m), encoding="utf-8")

            # Malformed expected_framediff_sha256 fails closed
            bad_sha_sum = summarize_sweep(
                exp_dir / guided_group,
                baseline_exp_dir=exp_dir / baseline_group,
                guided_mode="framediff_additive",
                expected_seeds=(0,),
                expected_steps=5,
                expected_num_skills=2,
                expected_reset_seeds=(101,),
                expected_framediff_sha256="bad",
                expected_behavior_lambda=0.05,
                expected_transitions=40,
            )
            self.assertFalse(bad_sha_sum["matrix_complete"])

            # Tampering with num_rollouts fails closed
            cheetah_ev_p = exp_dir / guided_group / "cheetah_framediff_sd0" / "behavior_eval.json"
            orig_ev = json.loads(cheetah_ev_p.read_text(encoding="utf-8"))
            tampered_ev = dict(orig_ev, num_rollouts=1)
            cheetah_ev_p.write_text(json.dumps(tampered_ev), encoding="utf-8")
            bad_rollout_sum = summarize_sweep(
                exp_dir / guided_group,
                baseline_exp_dir=exp_dir / baseline_group,
                guided_mode="framediff_additive",
                expected_seeds=(0,),
                expected_steps=5,
                expected_num_skills=2,
                expected_reset_seeds=(101,),
                expected_framediff_sha256=digest,
                expected_behavior_lambda=0.05,
                expected_transitions=40,
            )
            self.assertFalse(bad_rollout_sum["matrix_complete"])
            cheetah_ev_p.write_text(json.dumps(orig_ev), encoding="utf-8")

            # Tampering with on-disk option_policy_final.pt fails closed
            final_p = exp_dir / guided_group / "cheetah_framediff_sd0" / "option_policy_final.pt"
            final_p.write_bytes(final_p.read_bytes() + b"tamper")
            bad_disk_sum = summarize_sweep(
                exp_dir / guided_group,
                baseline_exp_dir=exp_dir / baseline_group,
                guided_mode="framediff_additive",
                expected_seeds=(0,),
                expected_steps=5,
                expected_num_skills=2,
                expected_reset_seeds=(101,),
                expected_framediff_sha256=digest,
                expected_behavior_lambda=0.05,
                expected_transitions=40,
            )
            self.assertFalse(bad_disk_sum["matrix_complete"])

    def test_oscar_scripts_contract_and_dry_run(self) -> None:
        scripts_dir = _PKG_DIR / "scripts"
        build_sh = scripts_dir / "build_framediff_scorer_l40s.sbatch"
        run_sh = scripts_dir / "framediff_transfer_6runs_l40s.sbatch"
        sum_sh = scripts_dir / "summarize_framediff_transfer_oscar.sh"

        for p in (build_sh, run_sh, sum_sh):
            self.assertTrue(p.is_file(), f"Missing script: {p}")

        run_txt = run_sh.read_text(encoding="utf-8")
        self.assertIn("#SBATCH --array=0-5%6", run_txt)
        self.assertNotIn("OVERWRITE_RUN_DIR", run_txt)
        self.assertIn("READY_BUNDLE", run_txt)
        self.assertIn("--require_final", run_txt)

        bash_exe = shutil.which("bash")
        if bash_exe is None:
            return
        for p in (build_sh, run_sh, sum_sh):
            proc = subprocess.run(
                [bash_exe, "-n", p.name],
                cwd=str(scripts_dir),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f"bash -n failed for {p}: {proc.stderr}")

        # DRY_RUN across all 6 array tasks
        for tid in range(6):
            proc = subprocess.run(
                [bash_exe, "-c", f"DRY_RUN=1 SLURM_ARRAY_TASK_ID={tid} bash ./{run_sh.name}"],
                cwd=str(scripts_dir),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f"DRY_RUN failed for task {tid}: {proc.stderr}")
            self.assertIn("DRY_RUN=1", proc.stdout)
            exp_emb = "quad_target_long_light" if tid < 3 else "cheetah"
            exp_seed = str(tid if tid < 3 else tid - 3)
            self.assertIn(f"Embodiment: {exp_emb}", proc.stdout)
            self.assertIn(f"Seed: {exp_seed}", proc.stdout)

        # DRY_RUN for build script
        proc_b = subprocess.run(
            [bash_exe, "-c", f"DRY_RUN=1 bash ./{build_sh.name}"],
            cwd=str(scripts_dir),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc_b.returncode, 0, f"Build DRY_RUN failed: {proc_b.stderr}")
        self.assertIn("DRY_RUN=1", proc_b.stdout)

        # B1 regression: non-DRY_RUN launch MUST reject missing READY_BUNDLE even when direct vars are set
        proc_no_bundle = subprocess.run(
            [
                bash_exe,
                "-c",
                f"FRAMEDIFF_CKPT=/tmp/fake.pt FRAMEDIFF_SHA256={'a'*64} BEHAVIOR_LAMBDA=0.05 SLURM_ARRAY_TASK_ID=0 bash ./{run_sh.name}",
            ],
            cwd=str(scripts_dir),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc_no_bundle.returncode, 0)
        self.assertIn("READY_BUNDLE is required", proc_no_bundle.stderr)

        # B1 regression: malformed existing READY_BUNDLE must abort BEFORE creating any .claims directory
        bad_script = (
            "tmp_b=/tmp/fd_bad_bundle_$$.json\n"
            "tmp_e=/tmp/fd_claim_test_$$\n"
            'rm -rf "$tmp_b" "$tmp_e"\n'
            'printf "{not valid json\\n" > "$tmp_b"\n'
            f'VENV_PYTHON=/nonexistent_py READY_BUNDLE="$tmp_b" EXP_DIR="$tmp_e" SLURM_ARRAY_TASK_ID=0 bash ./{run_sh.name}\n'
            "rc=$?\n"
            "has_claims=0\n"
            'if [ -d "$tmp_e/FrameDiffTransfer-1M/.claims" ]; then has_claims=1; fi\n'
            'rm -rf "$tmp_b" "$tmp_e"\n'
            'echo "RC=$rc HAS_CLAIMS=$has_claims"\n'
        )
        proc_bad_bundle = subprocess.run(
            [bash_exe, "-s"],
            input=bad_script.encode("utf-8"),
            cwd=str(scripts_dir),
            capture_output=True,
        )
        bad_out = proc_bad_bundle.stdout.decode("utf-8", errors="replace")
        bad_err = proc_bad_bundle.stderr.decode("utf-8", errors="replace")
        self.assertIn("HAS_CLAIMS=0", bad_out, bad_err)
        self.assertNotIn("RC=0 ", bad_out, bad_err)

        # B3 regression: summarize script rejects invalid/conflicting READY_BUNDLE
        sum_script = (
            "tmp_b=/tmp/fd_sum_conflict_$$.json\n"
            'printf "{invalid}\\n" > "$tmp_b"\n'
            f'READY_BUNDLE="$tmp_b" EXPECTED_FRAMEDIFF_SHA256={"0"*64} bash ./{sum_sh.name}\n'
            "rc=$?\n"
            'rm -f "$tmp_b"\n'
            "exit $rc\n"
        )
        proc_sum_conflict = subprocess.run(
            [bash_exe, "-s"],
            input=sum_script.encode("utf-8"),
            cwd=str(scripts_dir),
            capture_output=True,
        )
        self.assertNotEqual(proc_sum_conflict.returncode, 0)

        # B5 regression: relative EXP_DIR from outside PROJECT_ROOT resolves to absolute path BEFORE cd
        proc_rel = subprocess.run(
            [
                bash_exe,
                "-c",
                f"DRY_RUN=1 EXP_DIR=rel_exp SLURM_ARRAY_TASK_ID=0 bash ./{run_sh.name}",
            ],
            cwd=str(scripts_dir),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc_rel.returncode, 0, proc_rel.stderr)
        self.assertIn("Run dir: /", proc_rel.stdout)
        self.assertIn("/rel_exp/FrameDiffTransfer-1M/", proc_rel.stdout)


if __name__ == "__main__":
    unittest.main()
