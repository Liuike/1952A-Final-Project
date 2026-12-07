"""Unit and integration tests for morphology-shared behavior reward & GuidedMETRA additive coupling."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
import torch

_TESTS_DIR = Path(__file__).resolve().parent
_PKG_DIR = _TESTS_DIR.parent
_PROJECT_DIR = _PKG_DIR.parent
_METRA_DIR = _PROJECT_DIR / "METRA"
for _p in (_PROJECT_DIR, _METRA_DIR, _METRA_DIR / "garaged" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import dowel_wrapper  # noqa: E402, F401
import dowel  # noqa: E402
import garage.envs  # noqa: E402, F401

from hierarchical_dodont.behavior_reward import (  # noqa: E402
    BodyOutcomeWrapper,
    TrailingOutcomeBuffer,
)
from hierarchical_dodont.embodiments import (  # noqa: E402
    get_embodiment,
    make_quadruped_dmc_env,
    make_quadruped_physics,
)
from hierarchical_dodont.evaluate_behavior_transfer import (  # noqa: E402
    EVAL_PROTOCOL_VERSION,
    _median_pairwise_distance,
    _score_substep,
    evaluate_behavior_checkpoint,
    generate_skill_bank,
    summarize_sweep,
)
from hierarchical_dodont.online.guided_metra import GuidedMETRA  # noqa: E402
from hierarchical_dodont.online.train import (  # noqa: E402
    build_argparser,
    make_target_env,
    run_online_training,
)


class _DummyGuidanceAlgo:
    """Minimal harness exercising GuidedMETRA._apply_guidance_to_sac_rewards directly."""

    def __init__(self, guidance_mode: str, behavior_lambda: float = 0.0) -> None:
        self.guidance_mode = guidance_mode
        self.behavior_lambda = float(behavior_lambda)
        self._post_warmup_abs_raw_r_sum = 0.0
        self._post_warmup_abs_raw_r_count = 0

    def apply(self, tensors, v):
        return GuidedMETRA._apply_guidance_to_sac_rewards(self, tensors, v)


class TestBehaviorReward(unittest.TestCase):
    def test_trailing_buffer_dt_invariance_and_warmup(self) -> None:
        """Constant velocity motion yields identical (speed, upright) at dt=0.02s and dt=0.04s."""
        vel = np.array([2.4, -1.8], dtype=np.float64)  # speed = 3.0 m/s
        expected_speed = float(np.linalg.norm(vel))
        expected_upright = 0.85

        outputs = []
        for dt in (0.02, 0.04):
            buf = TrailingOutcomeBuffer(window_seconds=0.2)
            buf.reset(0.0, np.zeros(2), expected_upright)
            feats_seen = []
            warmup_count = 0
            for step in range(1, int(round(0.6 / dt)) + 1):
                t = step * dt
                f = buf.append_and_extract(t, vel * t, expected_upright)
                if f is None:
                    warmup_count += 1
                else:
                    feats_seen.append(f)
            self.assertGreater(warmup_count, 0)
            self.assertGreater(len(feats_seen), 0)
            for f in feats_seen:
                self.assertAlmostEqual(float(f[0]), expected_speed, places=6)
                self.assertAlmostEqual(float(f[1]), expected_upright, places=6)
            outputs.append(feats_seen[-1])

        np.testing.assert_allclose(outputs[0], outputs[1], atol=1e-6, rtol=1e-6)

    def test_additive_coupling_sign_safety_and_shape_guards(self) -> None:
        """Higher behavior_score always increases r_SAC even when r_M < 0, and rejects bad shapes."""
        raw_r = torch.tensor([-1.5, 0.0, 1.5], dtype=torch.float32)
        low_s = torch.tensor([-0.8, -0.8, -0.8], dtype=torch.float32)
        high_s = torch.tensor([0.8, 0.8, 0.8], dtype=torch.float32)

        algo = _DummyGuidanceAlgo("framediff_additive", behavior_lambda=0.25)
        t_lo, v_lo = {}, {"rewards": raw_r.clone(), "behavior_score": low_s}
        t_hi, v_hi = {}, {"rewards": raw_r.clone(), "behavior_score": high_s}
        algo.apply(t_lo, v_lo)
        algo.apply(t_hi, v_hi)

        # Higher score strictly increases SAC reward for negative, zero, AND positive raw_r
        self.assertTrue(bool((v_hi["rewards"] > v_lo["rewards"]).all()))
        torch.testing.assert_close(v_hi["rewards"], raw_r + 0.25 * high_s)
        self.assertFalse(v_hi["rewards"].requires_grad)

        # Exact vanilla parity
        vanilla = _DummyGuidanceAlgo("metra", behavior_lambda=0.0)
        t_van, v_van = {}, {"rewards": raw_r.clone()}
        vanilla.apply(t_van, v_van)
        torch.testing.assert_close(v_van["rewards"], raw_r)
        self.assertAlmostEqual(
            vanilla._post_warmup_abs_raw_r_sum / vanilla._post_warmup_abs_raw_r_count,
            float(raw_r.abs().mean().item()),
            places=6,
        )

        # Singleton-column (B, 1) score works with rank-1 (B,) rewards
        v_col = {"rewards": raw_r.clone(), "behavior_score": high_s.unsqueeze(1)}
        algo.apply({}, v_col)
        torch.testing.assert_close(v_col["rewards"], raw_r + 0.25 * high_s)

        # Column-shaped (B, 1) raw rewards must be rejected (prevents (B,1)+(B,) -> (B,B) broadcast)
        with self.assertRaises(ValueError):
            algo.apply({}, {"rewards": raw_r.unsqueeze(1), "behavior_score": high_s.unsqueeze(1)})

        # Shape mismatch guard: (B, 2) must fail instead of broadcasting
        with self.assertRaises(ValueError):
            algo.apply({}, {"rewards": raw_r.clone(), "behavior_score": torch.zeros(3, 2)})

        # Non-finite guard
        with self.assertRaises(RuntimeError):
            algo.apply(
                {},
                {"rewards": raw_r.clone(), "behavior_score": torch.tensor([0.0, float("nan"), 0.0])},
            )

    def test_body_outcome_wrapper_quadruped_and_cheetah(self) -> None:
        """BodyOutcomeWrapper runs cleanly on both quad_target_long_light and cheetah."""
        for target in ("quad_target_long_light", "cheetah"):
            env = make_target_env(
                target,
                seed=0,
                use_body_outcome_wrapper=True,
            )
            obs = env.reset()
            self.assertEqual(obs.ndim, 1)
            warmups = []
            scores = []
            for _ in range(15):
                act = np.zeros(env.action_space.shape, dtype=np.float32)
                obs, _r, _d, info = env.step(act)
                warmups.append(float(info["behavior_warmup"]))
                scores.append(float(info["behavior_score"]))
                self.assertTrue(np.isfinite(info["behavior_score"]))
            # First step must be warmup -> score == 0.0; later steps must be scored (warmup == 0.0)
            self.assertEqual(warmups[0], 1.0)
            self.assertEqual(scores[0], 0.0)
            self.assertEqual(warmups[-1], 0.0)
            env.close()

    def test_cheetah_bidirectional_metric_symmetry(self) -> None:
        """Cheetah primary score is symmetric for +speed and -speed."""
        class _FakeNamedData:
            def __init__(self, upright: float) -> None:
                self.subtree_com = {"torso": np.array([1.0, 0.0, 0.5])}
                self.xmat = {"torso": np.diag([1.0, 1.0, upright]).reshape(-1)}

        class _FakePhysics:
            def __init__(self, spd: float, upright: float) -> None:
                self._spd = spd
                self.named = type("N", (), {"data": _FakeNamedData(upright)})()

            def speed(self) -> float:
                return self._spd

        p_pos, ug_pos, _, _ = _score_substep("cheetah", _FakePhysics(6.0, 0.9), 0.6)
        p_neg, ug_neg, _, _ = _score_substep("cheetah", _FakePhysics(-6.0, 0.9), 0.0)
        self.assertAlmostEqual(p_pos, 0.6, places=6)
        self.assertAlmostEqual(p_neg, 0.6, places=6)
        self.assertAlmostEqual(ug_pos, ug_neg, places=6)

    def test_quadruped_primary_metric_uses_refreshed_subtree_linvel(self) -> None:
        """Real MuJoCo quadruped physics with nonzero horizontal velocity raises primary_score above 0.5."""
        physics = make_quadruped_physics(get_embodiment("quad_target_long_light"))
        physics.reset()
        physics.data.qvel[:] = 0.0
        physics.forward()
        p_still, _, u_still, _ = _score_substep("quad_target_long_light", physics, 0.0)
        self.assertGreater(u_still, 0.95)
        self.assertAlmostEqual(p_still, 0.5, places=2)

        # Inject 4.0 m/s sideways/horizontal velocity and verify _score_substep refreshes subtree_linvel
        physics.data.qvel[0] = 0.0
        physics.data.qvel[1] = 4.0
        physics.forward()
        p_moving, _, _, _ = _score_substep("quad_target_long_light", physics, 0.0)
        self.assertGreater(p_moving, 0.80)

    def test_partial_action_repeat_uses_simulator_clock(self) -> None:
        """A time_limit ending mid-action-repeat records actual simulator time and keeps warmup."""
        # control_timestep=0.02, action_repeat=2 -> decision dt=0.04; time_limit=0.18 ends at 0.18s (step 4)
        base = make_quadruped_dmc_env(
            get_embodiment("quad_target_long_light"), seed=0, action_repeat=2, time_limit=0.18
        )
        env = BodyOutcomeWrapper(base, scorer=None)
        env.reset()
        last_info = None
        for _ in range(10):
            act = np.zeros(env.action_space.shape, dtype=np.float32)
            _obs, _r, done, info = env.step(act)
            last_info = info
            if done:
                break
        assert last_info is not None
        self.assertTrue(bool(last_info["episode_terminated"]))
        self.assertAlmostEqual(float(last_info["behavior_sim_time"]), 0.18, places=4)
        # 0.18s < 0.20s window -> MUST remain in warmup with score == 0.0
        self.assertEqual(float(last_info["behavior_warmup"]), 1.0)
        self.assertEqual(float(last_info["behavior_score"]), 0.0)
        env.close()

    def test_summarize_sweep_rejects_missing_duplicate_and_stale_runs(self) -> None:
        """summarize_sweep rejects incomplete targets, duplicate keys, and mismatched checkpoint SHAs."""
        tmp_dir = Path(tempfile.mkdtemp(prefix="beh_sweep_"))
        try:
            def _write_run(
                name: str,
                target: str,
                mode: str,
                seed: int,
                primary: float,
                sha: str = "abc",
                ev_sha: str = "abc",
                proto_ver: str = EVAL_PROTOCOL_VERSION,
                dim_opt: int = 4,
            ) -> None:
                rdir = tmp_dir / name
                rdir.mkdir(parents=True, exist_ok=True)
                (rdir / "run_manifest.json").write_text(
                    json.dumps({
                        "embodiment": target,
                        "guidance_mode": mode,
                        "seed": seed,
                        "dim_option": dim_opt,
                        "latest_checkpoint_sha256": sha,
                        "digest_pinned": True,
                        "framediff_scorer_sha256": "a" * 64,
                    }),
                    encoding="utf-8",
                )
                (rdir / "behavior_eval.json").write_text(
                    json.dumps({
                        "protocol_version": proto_ver,
                        "target_name": target,
                        "dim_option": dim_opt,
                        "checkpoint_sha256": ev_sha,
                        "steps": 200,
                        "num_skills": 32,
                        "skill_seed": 2026,
                        "reset_seeds": [101, 102, 103],
                        "action_repeat": 2,
                        "primary_locomotion_mean": primary,
                        "upright_final_half_frac": 0.8,
                        "endpoint_spread_median": 5.0,
                    }),
                    encoding="utf-8",
                )

            # Populate only one target -> second target missing must fail all_targets_met_criterion
            for sd in (0, 1, 2):
                _write_run(f"q_m_{sd}", "quad_target_long_light", "metra", sd, 0.30)
                _write_run(f"q_g_{sd}", "quad_target_long_light", "framediff_additive", sd, 0.45)
            s1 = summarize_sweep(tmp_dir, guided_mode="framediff_additive")
            self.assertFalse(s1["matrix_complete"])
            self.assertFalse(s1["all_targets_met_criterion"])
            self.assertTrue(s1["per_target"]["quad_target_long_light"]["criterion_met"])
            self.assertFalse(s1["per_target"]["cheetah"]["criterion_met"])

            # Add cheetah with stale protocol_version (v1), dim_option mismatch, and SHA mismatch
            _write_run("c_m_0", "cheetah", "metra", 0, 0.20, proto_ver="behavior_transfer_eval_v1")
            _write_run("c_m_1", "cheetah", "metra", 1, 0.20, dim_opt=2)
            _write_run("c_m_2", "cheetah", "metra", 2, 0.20)
            for sd in (0, 1, 2):
                _write_run(
                    f"c_g_{sd}", "cheetah", "framediff_additive", sd, 0.35,
                    sha="goodsha", ev_sha=("badsha" if sd == 2 else "goodsha")
                )
            s2 = summarize_sweep(tmp_dir, guided_mode="framediff_additive")
            self.assertFalse(s2["matrix_complete"])
            self.assertEqual(len(s2["invalid_runs"]), 3)
            self.assertFalse(s2["all_targets_met_criterion"])
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
