"""Unit and integration tests for dimensionless ratio scaling (--behavior_ratio)."""

from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

if os.name == "nt":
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
import dowel  # noqa: E402
import garage.envs  # noqa: E402, F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from hierarchical_dodont.dino_scorer import (  # noqa: E402
    DINO_FORMAT_VERSION,
    DINO_PREPROC_VERSION_V2,
)
from hierarchical_dodont.evaluate_behavior_transfer import (  # noqa: E402
    evaluate_behavior_checkpoint,
)
from hierarchical_dodont.obs_normalizer import default_preset_path  # noqa: E402
from hierarchical_dodont.online.guided_metra import (  # noqa: E402
    MIN_BEHAVIOR_RATIO_MOMENTUM,
    GuidedMETRA,
    validate_behavior_scaling_config,
)
from hierarchical_dodont.online.train import (  # noqa: E402
    build_argparser,
    run_online_training,
)


class _DummyRatioAlgo:
    """Lightweight harness exercising GuidedMETRA._apply_guidance_to_sac_rewards."""

    def __init__(
        self,
        guidance_mode: str = "dino_additive",
        behavior_lambda: float = 0.0,
        behavior_ratio=None,
        behavior_ratio_momentum: float = 0.005,
        behavior_ratio_eps: float = 1e-4,
        behavior_ratio_max_lambda: float = 10.0,
    ) -> None:
        cfg = validate_behavior_scaling_config(
            guidance_mode=guidance_mode,
            behavior_lambda=behavior_lambda,
            behavior_ratio=behavior_ratio,
            behavior_ratio_momentum=behavior_ratio_momentum,
            behavior_ratio_eps=behavior_ratio_eps,
            behavior_ratio_max_lambda=behavior_ratio_max_lambda,
        )
        self.guidance_mode = guidance_mode
        self.behavior_lambda = cfg["behavior_lambda"]
        self.behavior_ratio = cfg["behavior_ratio"]
        self.behavior_ratio_momentum = cfg["behavior_ratio_momentum"]
        self.behavior_ratio_eps = cfg["behavior_ratio_eps"]
        self.behavior_ratio_max_lambda = cfg["behavior_ratio_max_lambda"]
        self.behavior_scaling_mode = cfg["behavior_scaling_mode"]
        self._post_warmup_abs_raw_r_sum = 0.0
        self._post_warmup_abs_raw_r_count = 0
        self._ema_raw_r_std_num = 0.0
        self._ema_b_score_std_num = 0.0
        self._behavior_ratio_updates = 0
        self._last_effective_behavior_lambda = (
            float(self.behavior_lambda) if self.behavior_scaling_mode == "fixed_lambda" else None
        )
        self._last_ema_raw_r_std = None
        self._last_ema_b_score_std = None
        self._eff_lambda_sum = 0.0
        self._eff_lambda_count = 0
        self._last_dino_static_mean = 0.0
        self._last_dino_motion_mean = 0.0

    def apply(self, tensors, v):
        return GuidedMETRA._apply_guidance_to_sac_rewards(self, tensors, v)


class _TinyMockDINOBackbone(nn.Module):
    """Fast deterministic mock matching DINOv2ViTSmall.forward_features."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, 384, kernel_size=16, stride=16)
        with torch.no_grad():
            self.proj.weight.fill_(0.01)
            self.proj.bias.zero_()

    def forward_features(self, x: torch.Tensor):
        feat = self.proj(x)
        patches = feat.flatten(2).transpose(1, 2)
        cls_tok = patches.mean(dim=1)
        return cls_tok, patches


def _make_dummy_v2_head_bytes(backbone_sha: str, img_size: int = 64) -> bytes:
    rng = np.random.default_rng(17)
    mu_do = rng.standard_normal(384).astype(np.float32)
    mu_do /= np.linalg.norm(mu_do)
    mu_dont = -mu_do
    payload = {
        "format_version": DINO_FORMAT_VERSION,
        "preproc_version": DINO_PREPROC_VERSION_V2,
        "img_size": int(img_size),
        "backbone_sha256": backbone_sha,
        "head_params": {
            "mu_do": mu_do,
            "mu_dont": mu_dont,
            "motion_scaler_mean": np.zeros(1156, dtype=np.float32),
            "motion_scaler_scale": np.ones(1156, dtype=np.float32),
            "motion_coef": (0.02 * rng.standard_normal(1156)).astype(np.float32),
            "motion_intercept": 0.0,
            "static_mean": 0.0,
            "static_std": 0.1,
            "motion_mean": 0.0,
            "motion_std": 0.5,
            "squash_temp": 1.5,
            "gate_mode": "neg_only",
        },
        "metadata": {
            "format_version": DINO_FORMAT_VERSION,
            "preproc_version": DINO_PREPROC_VERSION_V2,
            "backbone_sha256": backbone_sha,
            "gate_mode": "neg_only",
            "cv_mean_balanced_acc": 0.95,
        },
    }
    buf = io.BytesIO()
    torch.save(payload, buf)
    return buf.getvalue()


class TestBehaviorRatioScaling(unittest.TestCase):
    def test_validate_behavior_scaling_config_fail_closed(self) -> None:
        # Valid fixed-lambda and ratio configs
        cfg_fixed = validate_behavior_scaling_config(
            guidance_mode="dino_additive", behavior_lambda=0.088
        )
        self.assertEqual(cfg_fixed["behavior_scaling_mode"], "fixed_lambda")
        self.assertIsNone(cfg_fixed["behavior_ratio"])

        cfg_ratio = validate_behavior_scaling_config(
            guidance_mode="dino_additive", behavior_ratio=0.25
        )
        self.assertEqual(cfg_ratio["behavior_scaling_mode"], "ratio_ema_std")
        self.assertAlmostEqual(cfg_ratio["behavior_ratio"], 0.25)
        self.assertAlmostEqual(cfg_ratio["behavior_lambda"], 0.0)

        cfg_metra = validate_behavior_scaling_config(guidance_mode="metra")
        self.assertEqual(cfg_metra["behavior_scaling_mode"], "none")

        # Additive mode with BOTH or NEITHER
        with self.assertRaises(ValueError):
            validate_behavior_scaling_config(
                guidance_mode="dino_additive", behavior_lambda=0.1, behavior_ratio=0.25
            )
        with self.assertRaises(ValueError):
            validate_behavior_scaling_config(
                guidance_mode="dino_additive", behavior_lambda=0.0, behavior_ratio=None
            )
        with self.assertRaises(ValueError):
            validate_behavior_scaling_config(
                guidance_mode="framediff_additive", behavior_lambda=0.0, behavior_ratio=None
            )

        # NaN or negative behavior_lambda MUST fail even when behavior_ratio is set
        for bad_lam in (float("nan"), float("inf"), -0.1):
            with self.assertRaises(ValueError):
                validate_behavior_scaling_config(
                    guidance_mode="dino_additive",
                    behavior_lambda=bad_lam,
                    behavior_ratio=0.25,
                )

        # Non-additive mode with behavior_ratio
        for mode in ("metra", "dodont", "hierarchical_dodont"):
            with self.assertRaises(ValueError):
                validate_behavior_scaling_config(guidance_mode=mode, behavior_ratio=0.25)

        # Bad ratio / momentum / eps / max_lambda
        for bad_ratio in (0.0, -0.25, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                validate_behavior_scaling_config(
                    guidance_mode="dino_additive", behavior_ratio=bad_ratio
                )
        for bad_mom in (0.0, -0.01, MIN_BEHAVIOR_RATIO_MOMENTUM * 0.5, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                validate_behavior_scaling_config(
                    guidance_mode="dino_additive",
                    behavior_ratio=0.25,
                    behavior_ratio_momentum=bad_mom,
                )
        for bad_eps in (0.0, -1e-4, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                validate_behavior_scaling_config(
                    guidance_mode="dino_additive",
                    behavior_ratio=0.25,
                    behavior_ratio_eps=bad_eps,
                )
        for bad_cap in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                validate_behavior_scaling_config(
                    guidance_mode="dino_additive",
                    behavior_ratio=0.25,
                    behavior_ratio_max_lambda=bad_cap,
                )

    def test_cli_validation_fails_before_creating_run_dir(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="ratio_cli_guard_"))
        try:
            parser = build_argparser()
            bad_cases = [
                # Both lambda and ratio
                [
                    "--exp_dir", str(tmp),
                    "--run_group", "GuardTest",
                    "--run_name", "both",
                    "--guidance_mode", "dino_additive",
                    "--behavior_lambda", "0.1",
                    "--behavior_ratio", "0.25",
                ],
                # Neither lambda nor ratio
                [
                    "--exp_dir", str(tmp),
                    "--run_group", "GuardTest",
                    "--run_name", "neither",
                    "--guidance_mode", "dino_additive",
                ],
                # Negative lambda alongside ratio
                [
                    "--exp_dir", str(tmp),
                    "--run_group", "GuardTest",
                    "--run_name", "neg_lam",
                    "--guidance_mode", "dino_additive",
                    "--behavior_lambda", "-0.05",
                    "--behavior_ratio", "0.25",
                ],
                # Ratio on vanilla metra
                [
                    "--exp_dir", str(tmp),
                    "--run_group", "GuardTest",
                    "--run_name", "metra_ratio",
                    "--guidance_mode", "metra",
                    "--behavior_ratio", "0.25",
                ],
                # Momentum below supported lower bound
                [
                    "--exp_dir", str(tmp),
                    "--run_group", "GuardTest",
                    "--run_name", "tiny_mom",
                    "--guidance_mode", "dino_additive",
                    "--behavior_ratio", "0.25",
                    "--behavior_ratio_momentum", "1e-12",
                ],
                # ready_bundle combined with behavior_ratio
                [
                    "--exp_dir", str(tmp),
                    "--run_group", "GuardTest",
                    "--run_name", "bundle_and_ratio",
                    "--guidance_mode", "dino_additive",
                    "--ready_bundle", str(tmp / "fake_bundle.json"),
                    "--behavior_ratio", "0.25",
                ],
            ]
            for argv in bad_cases:
                args = parser.parse_args(argv)
                with self.assertRaises(ValueError):
                    run_online_training(args)
            self.assertEqual(list(tmp.iterdir()), [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_full_batch_ema_math_warmup_consistency_and_edge_cases(self) -> None:
        # 1. Exact bias-corrected EMA math for m=0.005, m=1e-6, and m=1.0
        for m in (0.005, 1e-6, 1.0):
            algo = _DummyRatioAlgo(
                guidance_mode="dino_additive",
                behavior_ratio=0.25,
                behavior_ratio_momentum=m,
                behavior_ratio_eps=1e-4,
                behavior_ratio_max_lambda=10.0,
            )
            seq = [
                (torch.tensor([-1.0, 1.0, -1.0, 1.0]), torch.tensor([-0.5, 0.5, -0.5, 0.5])),
                (torch.tensor([-2.0, 2.0, -2.0, 2.0]), torch.tensor([-0.25, 0.25, -0.25, 0.25])),
                (torch.tensor([-0.5, 0.5, -0.5, 0.5]), torch.tensor([-1.0, 1.0, -1.0, 1.0])),
            ]
            num_r = 0.0
            num_b = 0.0
            for step_idx, (raw_r, b_score) in enumerate(seq, start=1):
                tensors = {}
                v = {"rewards": raw_r.clone(), "behavior_score": b_score.clone()}
                algo.apply(tensors, v)
                sr = float(raw_r.std(unbiased=False).item())
                sb = float(b_score.std(unbiased=False).item())
                num_r = (1.0 - m) * num_r + m * sr
                num_b = (1.0 - m) * num_b + m * sb
                corr = 1.0 if m == 1.0 else -math.expm1(float(step_idx) * math.log1p(-m))
                exp_hat_r = num_r / corr
                exp_hat_b = num_b / corr
                exp_lam = min(0.25 * (exp_hat_r / max(exp_hat_b, 1e-4)), 10.0)
                self.assertAlmostEqual(
                    float(tensors["EffectiveBehaviorLambda"].item()), exp_lam, places=6
                )
                self.assertAlmostEqual(
                    float(tensors["BehaviorEmaRawRewardStd"].item()), exp_hat_r, places=6
                )
                self.assertAlmostEqual(
                    float(tensors["BehaviorEmaScoreStd"].item()), exp_hat_b, places=6
                )
                torch.testing.assert_close(v["rewards"], raw_r + exp_lam * b_score)
            self.assertEqual(algo._behavior_ratio_updates, 3)

        # 2. Warmup consistency: 198 constant valid scores (1.0) + 2 warmup zeros (0.0)
        # Full-batch std matches the exact SAC bonus tensor -> realized std ratio == 0.25 (NOT ~1.0)
        algo_wu = _DummyRatioAlgo(
            guidance_mode="dino_additive",
            behavior_ratio=0.25,
            behavior_ratio_momentum=0.005,
            behavior_ratio_eps=1e-4,
            behavior_ratio_max_lambda=10.0,
        )
        raw_r_wu = torch.cat([torch.ones(100), -torch.ones(100)])  # std == 1.0
        b_wu = torch.cat([torch.zeros(2), torch.ones(198)])
        wu_flag = torch.cat([torch.ones(2), torch.zeros(198)])
        t_wu = {}
        v_wu = {
            "rewards": raw_r_wu.clone(),
            "behavior_score": b_wu.clone(),
            "behavior_warmup": wu_flag,
        }
        algo_wu.apply(t_wu, v_wu)
        self.assertAlmostEqual(float(t_wu["BehaviorBonusToRawStdRatio"].item()), 0.25, places=5)
        self.assertAlmostEqual(float(t_wu["BehaviorWarmupRate"].item()), 0.01, places=6)

        # 3. Zero raw reward std defines BehaviorBonusToRawStdRatio == 0.0 cleanly (no NaN/Inf)
        algo_z = _DummyRatioAlgo(guidance_mode="dino_additive", behavior_ratio=0.25)
        t_z = {}
        v_z = {"rewards": torch.ones(8), "behavior_score": torch.linspace(-1.0, 1.0, 8)}
        algo_z.apply(t_z, v_z)
        self.assertEqual(float(t_z["BehaviorBonusToRawStdRatio"].item()), 0.0)
        self.assertEqual(float(t_z["EffectiveBehaviorLambda"].item()), 0.0)

        # 4. Constant behavior_score triggers eps floor and max_lambda cap cleanly
        algo_cap = _DummyRatioAlgo(
            guidance_mode="dino_additive",
            behavior_ratio=0.25,
            behavior_ratio_eps=1e-4,
            behavior_ratio_max_lambda=10.0,
        )
        t_cap = {}
        v_cap = {"rewards": torch.tensor([-1.0, 1.0, -1.0, 1.0]), "behavior_score": torch.ones(4)}
        algo_cap.apply(t_cap, v_cap)
        self.assertAlmostEqual(float(t_cap["EffectiveBehaviorLambda"].item()), 10.0, places=6)

        # 4b. Subnormal-scale ratio and eps (1e-310) must not suffer intermediate quotient overflow
        algo_sub = _DummyRatioAlgo(
            guidance_mode="dino_additive",
            behavior_ratio=1e-310,
            behavior_ratio_eps=1e-310,
            behavior_ratio_max_lambda=10.0,
        )
        t_sub = {}
        v_sub = {"rewards": torch.tensor([-1.0, 1.0]), "behavior_score": torch.tensor([1.0, 1.0])}
        algo_sub.apply(t_sub, v_sub)
        self.assertAlmostEqual(float(t_sub["EffectiveBehaviorLambda"].item()), 1.0, places=6)

        # 5. Positive-scale invariance of realized bonus in interior (unclipped, above eps) regime
        raw_base = torch.tensor([-0.6, -0.2, 0.2, 0.6, -0.4, 0.4])
        s_base = torch.tensor([-0.5, -0.1, 0.1, 0.5, -0.3, 0.3])
        a1 = _DummyRatioAlgo(guidance_mode="dino_additive", behavior_ratio=0.25)
        a2 = _DummyRatioAlgo(guidance_mode="dino_additive", behavior_ratio=0.25)
        t1, v1 = {}, {"rewards": raw_base.clone(), "behavior_score": s_base.clone()}
        t2, v2 = {}, {"rewards": raw_base.clone(), "behavior_score": (4.0 * s_base).clone()}
        a1.apply(t1, v1)
        a2.apply(t2, v2)
        torch.testing.assert_close(v1["rewards"], v2["rewards"], atol=1e-6, rtol=1e-6)
        self.assertAlmostEqual(
            float(t1["EffectiveBehaviorLambda"].item()),
            4.0 * float(t2["EffectiveBehaviorLambda"].item()),
            places=6,
        )

        # 6. Gradient detachment and overflow finiteness guard
        raw_grad = torch.tensor([-1.0, 0.0, 1.0, 2.0], requires_grad=True)
        s_grad = torch.tensor([-0.5, 0.0, 0.5, 0.8])
        algo_g = _DummyRatioAlgo(guidance_mode="dino_additive", behavior_ratio=0.25)
        t_g, v_g = {}, {"rewards": raw_grad, "behavior_score": s_grad}
        algo_g.apply(t_g, v_g)
        self.assertFalse(v_g["rewards"].requires_grad)
        self.assertIs(v_g["raw_metra_rewards"], raw_grad)

        algo_ovf = _DummyRatioAlgo(
            guidance_mode="dino_additive",
            behavior_ratio=0.25,
            behavior_ratio_max_lambda=10.0,
        )
        # Constant huge b_score -> eps floor + max_lambda=10.0 -> 10.0 * 1e38 overflows float32
        with self.assertRaises(RuntimeError):
            algo_ovf.apply(
                {},
                {
                    "rewards": torch.tensor([-1.0, 1.0, -1.0, 1.0], dtype=torch.float32),
                    "behavior_score": torch.full((4,), 1e38, dtype=torch.float32),
                },
            )
        # Non-finite raw_r also fails closed
        with self.assertRaises(RuntimeError):
            algo_ovf.apply(
                {},
                {
                    "rewards": torch.tensor([float("inf"), 1.0, -1.0, 0.0], dtype=torch.float32),
                    "behavior_score": torch.tensor([-0.5, 0.5, -0.5, 0.5], dtype=torch.float32),
                },
            )

    def test_online_dino_ratio_smoke_manifest_and_final_eval(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="dino_ratio_smoke_"))
        try:
            bb_path = tmp / "mock_backbone.pth"
            bb_bytes = b"mock-dino-backbone-weights"
            bb_path.write_bytes(bb_bytes)
            bb_sha = sha256(bb_bytes).hexdigest()

            head_bytes = _make_dummy_v2_head_bytes(bb_sha, img_size=64)
            head_path = tmp / "dino_head_v2.pt"
            head_path.write_bytes(head_bytes)
            head_sha = sha256(head_bytes).hexdigest()

            preset_path = default_preset_path("quad_target_long_light")
            preset_sha = (preset_path.with_suffix(".sha256")).read_text(encoding="utf-8").strip()

            from hierarchical_dodont import dino_scorer as ds_mod

            orig_load_dino = ds_mod.load_dino_scorer

            def _patched_load_dino(*args, **kwargs):
                kwargs["backbone_override"] = _TinyMockDINOBackbone()
                return orig_load_dino(*args, **kwargs)

            parser = build_argparser()
            args = parser.parse_args(
                [
                    "--exp_dir", str(tmp / "exp"),
                    "--run_group", "RatioSmoke",
                    "--run_name", "quad_v2_ratio025_seed0",
                    "--embodiment", "quad_target_long_light",
                    "--guidance_mode", "dino_additive",
                    "--encoder", "0",
                    "--normalizer_type", "preset",
                    "--obs_normalizer_preset", str(preset_path),
                    "--expected_obs_normalizer_sha256", preset_sha,
                    "--dino_checkpoint", str(head_path),
                    "--expected_dino_sha256", head_sha,
                    "--dino_backbone_weights", str(bb_path),
                    "--expected_dino_backbone_sha256", bb_sha,
                    "--dino_batch_size", "16",
                    "--behavior_ratio", "0.25",
                    "--behavior_ratio_momentum", "0.005",
                    "--dim_option", "4",
                    "--max_path_length", "8",
                    "--n_epochs", "2",
                    "--traj_batch_size", "2",
                    "--trans_minibatch_size", "8",
                    "--trans_optimization_epochs", "2",
                    "--sac_min_buffer_size", "8",
                    "--sac_max_buffer_size", "64",
                    "--model_master_dim", "32",
                    "--model_master_num_layers", "2",
                    "--n_epochs_per_eval", "2",
                    "--n_epochs_per_log", "1",
                    "--n_epochs_per_save", "2",
                    "--n_epochs_per_pt_save", "2",
                    "--num_random_trajectories", "2",
                    "--seed", "0",
                    "--use_gpu", "0",
                    "--local_sampler",
                ]
            )

            with patch("hierarchical_dodont.online.train.load_dino_scorer", side_effect=_patched_load_dino):
                manifest = run_online_training(args)

            self.assertEqual(manifest["behavior_scaling_mode"], "ratio_ema_std")
            self.assertEqual(manifest["behavior_lambda"], 0.0)
            self.assertAlmostEqual(manifest["behavior_ratio"], 0.25, places=12)
            self.assertAlmostEqual(manifest["behavior_ratio_momentum"], 0.005, places=12)
            self.assertGreater(int(manifest["behavior_ratio_updates"]), 0)
            self.assertIsNotNone(manifest["final_effective_behavior_lambda"])
            self.assertTrue(math.isfinite(float(manifest["final_effective_behavior_lambda"])))
            self.assertGreaterEqual(float(manifest["final_effective_behavior_lambda"]), 0.0)
            self.assertIsNotNone(manifest["mean_effective_behavior_lambda"])
            self.assertIsNotNone(manifest["final_ema_raw_reward_std"])
            self.assertIsNotNone(manifest["final_ema_behavior_score_std"])
            self.assertEqual(manifest["dino_scorer_sha256"], head_sha)
            self.assertEqual(manifest["dino_backbone_sha256"], bb_sha)
            self.assertTrue(manifest["digest_pinned"])
            self.assertTrue(manifest["normalize_obs"])
            self.assertEqual(manifest["obs_normalizer_sha256"], preset_sha)
            # Ensure resolved_training_config stays free of guidance-only keys
            self.assertNotIn("behavior_ratio", manifest["resolved_training_config"])
            self.assertNotIn("behavior_lambda", manifest["resolved_training_config"])

            run_dir = Path(manifest["log_dir"])
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(_PKG_DIR / "evaluate_behavior_transfer.py"),
                    "--run_dir",
                    str(run_dir),
                    "--require_final",
                    "--steps",
                    "8",
                    "--num_skills",
                    "2",
                    "--threads",
                    "1",
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            eval_path = run_dir / "behavior_eval.json"
            self.assertTrue(eval_path.is_file())
            ev = json.loads(eval_path.read_text(encoding="utf-8"))
            self.assertEqual(ev["target_name"], "quad_target_long_light")
            self.assertEqual(ev["checkpoint_sha256"], manifest["latest_checkpoint_sha256"])
        finally:
            dowel.logger.remove_all()
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
