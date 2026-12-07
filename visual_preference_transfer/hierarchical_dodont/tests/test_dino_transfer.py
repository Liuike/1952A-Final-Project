"""Comprehensive unit and integration tests for DINOv2 transfer + Walker2D pipeline."""

from hashlib import sha256
import io
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

if os.name == "nt":
    os.environ.setdefault("MUJOCO_GL", "glfw")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("WANDB_MODE", "disabled")

_THIS_DIR = Path(__file__).resolve().parent
_PKG_DIR = _THIS_DIR.parent
_PROJECT_DIR = _PKG_DIR.parent
_METRA_DIR = _PROJECT_DIR / "METRA"
for _p in (_PROJECT_DIR, _METRA_DIR, _METRA_DIR / "garaged" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import dowel_wrapper  # noqa: E402, F401
import dowel  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from hierarchical_dodont.dino_scorer import (  # noqa: E402
    DINO_FORMAT_VERSION,
    DINO_PREPROC_VERSION,
    DINOv2ViTSmall,
    DinoFrameCaptureWrapper,
    DinoScorerIntegrityError,
    DinoTransferScorer,
    compute_patch_delta_features_np,
    compute_patch_delta_features_torch,
    fuse_posture_and_motion,
    load_dino_scorer,
    score_dino_epoch_paths,
    validate_dino_ready_bundle_descriptor,
    write_dino_ready_bundle_descriptor,
)
from hierarchical_dodont.evaluate_behavior_transfer import (  # noqa: E402
    EVAL_PROTOCOL_VERSION,
    _score_substep,
    evaluate_behavior_checkpoint,
    summarize_sweep,
)
from hierarchical_dodont.online.train import (  # noqa: E402
    build_argparser,
    make_target_env,
    make_walker_dmc_env,
    run_online_training,
)


class _TinyMockDINOBackbone(nn.Module):
    """Fast deterministic mock matching DINOv2ViTSmall.forward_features(x) -> (cls [B, 384], patches [B, 16, 384])."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, 384, kernel_size=16, stride=16)
        with torch.no_grad():
            self.proj.weight.fill_(0.01)
            self.proj.bias.zero_()

    def forward_features(self, x: torch.Tensor):
        feat = self.proj(x)  # [B, 384, H/16, W/16]
        patches = feat.flatten(2).transpose(1, 2)
        cls_tok = patches.mean(dim=1)
        return cls_tok, patches


def _make_dummy_head_payload(backbone_sha: str, img_size: int = 64) -> bytes:
    rng = np.random.default_rng(7)
    mu_do = rng.standard_normal(384).astype(np.float32)
    mu_do /= np.linalg.norm(mu_do)
    mu_dont = -mu_do
    payload = {
        "format_version": DINO_FORMAT_VERSION,
        "preproc_version": DINO_PREPROC_VERSION,
        "img_size": int(img_size),
        "backbone_sha256": backbone_sha,
        "head_params": {
            "mu_do": mu_do,
            "mu_dont": mu_dont,
            "motion_scaler_mean": np.zeros(1156, dtype=np.float32),
            "motion_scaler_scale": np.ones(1156, dtype=np.float32),
            "motion_coef": (0.01 * rng.standard_normal(1156)).astype(np.float32),
            "motion_intercept": 0.0,
            "static_mean": 0.0,
            "static_std": 0.1,
            "motion_mean": 0.0,
            "motion_std": 0.5,
            "squash_temp": 1.5,
        },
        "metadata": {
            "format_version": DINO_FORMAT_VERSION,
            "preproc_version": DINO_PREPROC_VERSION,
            "backbone_sha256": backbone_sha,
            "cv_mean_balanced_acc": 0.92,
        },
    }
    buf = io.BytesIO()
    torch.save(payload, buf)
    return buf.getvalue()


class TestDinoTransfer(unittest.TestCase):
    def test_dinov2_architecture_pos_embed_and_rng_neutral_loading(self) -> None:
        model = DINOv2ViTSmall()
        model.eval()
        with torch.inference_mode():
            c112, p112 = model.forward_features(torch.randn(2, 3, 112, 112))
            c224, p224 = model.forward_features(torch.randn(1, 3, 224, 224))
        self.assertEqual(tuple(c112.shape), (2, 384))
        self.assertEqual(tuple(p112.shape), (2, 64, 384))
        self.assertEqual(tuple(c224.shape), (1, 384))
        self.assertEqual(tuple(p224.shape), (1, 256, 384))

        # Check numpy vs torch patch-delta feature parity
        rng = np.random.default_rng(12)
        p0 = rng.standard_normal((5, 16, 384)).astype(np.float32)
        p1 = rng.standard_normal((5, 16, 384)).astype(np.float32)
        f_np = compute_patch_delta_features_np(p0, p1)
        f_th = compute_patch_delta_features_torch(
            torch.from_numpy(p0), torch.from_numpy(p1)
        ).numpy()
        self.assertEqual(f_np.shape, (5, 1156))
        np.testing.assert_allclose(f_np, f_th, atol=1e-4, rtol=1e-4)

        # Verify pre-deserialization SHA-256 check and RNG neutrality
        tmp = Path(tempfile.mkdtemp(prefix="dino_rng_test_"))
        try:
            bb_sha = "1" * 64
            head_bytes = _make_dummy_head_payload(bb_sha, img_size=64)
            head_path = tmp / "dino_head.pt"
            head_path.write_bytes(head_bytes)
            head_sha = sha256(head_bytes).hexdigest()

            with self.assertRaises(DinoScorerIntegrityError):
                load_dino_scorer(head_path, expected_head_sha256="0" * 64, backbone_override=_TinyMockDINOBackbone())

            mock_bb = _TinyMockDINOBackbone()
            random.seed(123)
            np.random.seed(123)
            torch.manual_seed(123)
            py_before = random.getstate()
            np_before = np.random.get_state()
            th_before = torch.get_rng_state()

            scorer, got_h, got_b, _ = load_dino_scorer(
                head_path,
                expected_head_sha256=head_sha,
                expected_backbone_sha256=bb_sha,
                device=torch.device("cpu"),
                backbone_override=mock_bb,
            )
            self.assertEqual(got_h, head_sha)
            self.assertEqual(got_b, bb_sha)
            self.assertEqual(random.getstate(), py_before)
            self.assertTrue(np.array_equal(np.random.get_state()[1], np_before[1]))
            self.assertTrue(torch.equal(torch.get_rng_state(), th_before))
            for p in scorer.parameters():
                self.assertFalse(p.requires_grad)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_posture_gated_fusion_invariants(self) -> None:
        # 0: upright walk (high static, high motion)
        # 1: fast tumble (very negative static, huge motion)
        # 2: upright still (mild positive static, very negative motion)
        # 3: fallen still (negative static, negative motion)
        s_st = np.array([+0.04, -0.06, +0.01, -0.06], dtype=np.float64)
        s_mo = np.array([+8.0, +25.0, -15.0, -15.0], dtype=np.float64)
        score, prob, u_st, u_mo, u_mo_g = fuse_posture_and_motion(
            s_st, s_mo, static_mean=0.0, static_std=0.04, motion_mean=0.0, motion_std=8.0
        )
        self.assertTrue(np.all(score > -1.0) and np.all(score < 1.0))
        self.assertTrue(np.all(prob > 0.0) and np.all(prob < 1.0))
        # Upright walking MUST strictly beat fast tumbling AND upright stationary standing
        self.assertGreater(float(score[0]), float(score[1]) + 0.35)
        self.assertGreater(float(score[0]), float(score[2]) + 0.40)
        # Fast tumbling must be negative despite huge raw motion logit (+25)
        self.assertLess(float(score[1]), 0.0)
        self.assertLess(float(u_mo_g[1]), 0.35 * float(u_mo[1]))
        # Upright stationary must be negative despite positive posture
        self.assertLess(float(score[2]), 0.0)

    def test_wrapper_and_epoch_scoring_chunk_boundaries_and_lag2_contiguity(self) -> None:
        # Test real envs for all 3 unseen targets
        for emb, exp_lag in (("quad_target_long_light", 1), ("cheetah", 2), ("walker", 1)):
            env = make_target_env(emb, seed=0, encoder=0, use_dino_capture=True)
            obs = env.reset()
            self.assertEqual(obs.ndim, 1)
            obs2, _r, _d, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
            self.assertEqual(obs2.shape, obs.shape)
            self.assertEqual(info["dino_rgb"].shape, (128, 128, 3))
            self.assertEqual(info["dino_rgb"].dtype, np.uint8)
            self.assertEqual(int(info["dino_frame_lag"]), exp_lag)
            env.close()

        # Test score_dino_epoch_paths across microbatch chunk boundaries (batch_size=3) + lag=2 broken contiguity
        bb_sha = "2" * 64
        payload = torch.load(io.BytesIO(_make_dummy_head_payload(bb_sha, img_size=64)), map_location="cpu")
        scorer = DinoTransferScorer(_TinyMockDINOBackbone(), payload["head_params"], img_size=64)

        rng = np.random.default_rng(99)
        T = 8
        rgb = rng.integers(0, 255, size=(T, 64, 64, 3), dtype=np.uint8)
        # Lag=2 path with:
        # t=0,1: warmup (t < 2)
        # t=2: valid (0->2)
        # t=3: valid (1->3), crosses batch_size=3 chunk boundary!
        # t=4: ep_term[3]=True -> t=4,5 MUST be warmup!
        # t=6: ep_step jumps (gap) -> t=6,7 warmup if broken; let's set step=[0,1,2,3,4,5,6,7], term[3]=True
        ep_uid = np.array([10, 10, 10, 10, 10, 10, 10, 10], dtype=np.int64)
        ep_step = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int64)
        ep_term = np.array([False, False, False, True, False, False, False, False], dtype=np.bool_)
        lag_arr = np.full(T, 2, dtype=np.int32)

        path = {
            "actions": np.zeros((T, 6), dtype=np.float32),
            "env_infos": {
                "dino_rgb": rgb,
                "dino_ep_uid": ep_uid,
                "dino_ep_step": ep_step,
                "dino_ep_term": ep_term,
                "dino_frame_lag": lag_arr,
            },
        }
        score_dino_epoch_paths(scorer, [path], device=torch.device("cpu"), batch_size=3)
        ei = path["env_infos"]
        self.assertNotIn("dino_rgb", ei)
        self.assertNotIn("dino_ep_uid", ei)
        wu = ei["behavior_warmup"]
        # Valid indices: t=2 (0..2 ok), t=3 (1..3 ok, term[3] is endpoint so 1,2 not term),
        # t=4 (term[3]=True -> warmup), t=5 (term[3]=True -> warmup), t=6 (4..6 ok), t=7 (5..7 ok)
        expected_wu = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float32)
        np.testing.assert_allclose(wu, expected_wu)
        self.assertTrue(np.all(np.isfinite(ei["behavior_score"])))
        self.assertTrue(np.all(ei["behavior_score"][wu > 0.5] == 0.0))

    def test_walker_eval_metric_hard_fall_gate_and_symmetry(self) -> None:
        class _FakeWalkerPhysics:
            def __init__(self, height: float, upright: float, vx: float) -> None:
                self._h = height
                self._u = upright
                self._vx = vx
                xmat = np.eye(3, dtype=np.float64)
                xmat[2, 2] = upright
                self.named = SimpleNamespace(
                    data=SimpleNamespace(
                        subtree_com={"torso": np.array([1.0, 0.0, height])},
                        xmat={"torso": xmat.reshape(-1)},
                    )
                )

            def torso_height(self) -> float:
                return self._h

            def torso_upright(self) -> float:
                return self._u

            def horizontal_velocity(self) -> float:
                return self._vx

        # Fallen + fast sliding -> hard zero!
        p_low, ug_low, _, _ = _score_substep("walker", _FakeWalkerPhysics(0.5, 0.95, 5.0), 0.0)
        self.assertEqual(p_low, 0.0)
        self.assertEqual(ug_low, 0.0)

        # Tilted + fast sliding -> hard zero!
        p_tilt, ug_tilt, _, _ = _score_substep("walker", _FakeWalkerPhysics(1.2, 0.3, 5.0), 0.0)
        self.assertEqual(p_tilt, 0.0)
        self.assertEqual(ug_tilt, 0.0)

        # Standing still -> zero!
        p_still, _, _, _ = _score_substep("walker", _FakeWalkerPhysics(1.3, 0.99, 0.0), 0.0)
        self.assertEqual(p_still, 0.0)

        # Bidirectional +vx vs -vx exact symmetry
        p_pos, _, _, _ = _score_substep("walker", _FakeWalkerPhysics(1.3, 0.98, +4.0), 0.0)
        p_neg, _, _, _ = _score_substep("walker", _FakeWalkerPhysics(1.3, 0.98, -4.0), 0.0)
        self.assertGreater(p_pos, 0.4)
        self.assertAlmostEqual(p_pos, p_neg, places=12)

    def test_online_walker_metra_and_dino_smoke_with_final_eval(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="walker_smoke_test_"))
        try:
            # Verify unsupported modes on walker fail fast
            parser = build_argparser()
            bad_args = parser.parse_args(
                ["--embodiment", "walker", "--guidance_mode", "framediff_additive", "--exp_dir", str(tmp)]
            )
            with self.assertRaises(ValueError):
                run_online_training(bad_args)

            # 1. Vanilla METRA smoke on real walker
            metra_args = parser.parse_args(
                [
                    "--run_group", "WalkerSmoke",
                    "--run_name", "walker_metra_s0",
                    "--exp_dir", str(tmp),
                    "--embodiment", "walker",
                    "--guidance_mode", "metra",
                    "--encoder", "0",
                    "--dim_option", "4",
                    "--max_path_length", "10",
                    "--n_epochs", "2",
                    "--traj_batch_size", "2",
                    "--trans_minibatch_size", "8",
                    "--trans_optimization_epochs", "2",
                    "--sac_min_buffer_size", "12",
                    "--sac_max_buffer_size", "200",
                    "--model_master_dim", "32",
                    "--model_master_num_layers", "2",
                    "--n_epochs_per_eval", "10",
                    "--n_epochs_per_log", "1",
                    "--n_epochs_per_save", "10",
                    "--n_epochs_per_pt_save", "10",
                    "--num_random_trajectories", "2",
                    "--use_gpu", "0",
                    "--local_sampler",
                    "--seed", "0",
                ]
            )
            m_metra = run_online_training(metra_args)
            self.assertEqual(m_metra["embodiment"], "walker")
            self.assertEqual(m_metra["embodiment_spec"]["domain"], "walker")
            self.assertFalse(m_metra["execution_env"]["replay_has_rgb"])
            self.assertTrue(m_metra["execution_env"]["sac_updates_ran"])
            ev_metra = evaluate_behavior_checkpoint(
                Path(m_metra["log_dir"]) / "option_policy_final.pt",
                target_name="walker",
                expected_sha256=m_metra["latest_checkpoint_sha256"],
                steps=8,
                num_skills=2,
            )
            self.assertEqual(ev_metra["protocol_version"], EVAL_PROTOCOL_VERSION)
            self.assertEqual(ev_metra["target_name"], "walker")

            # 2. DINO additive smoke on real walker (using tiny real DINOv2ViTSmall weights? Too slow on CPU -> patch load_dinov2_backbone via monkeypatch!)
            bb_sha = "3" * 64
            head_bytes = _make_dummy_head_payload(bb_sha, img_size=64)
            head_path = tmp / "dino_head.pt"
            head_path.write_bytes(head_bytes)
            head_sha = sha256(head_bytes).hexdigest()
            bb_path = tmp / "mock_bb.pth"
            bb_path.write_bytes(b"mock")

            import hierarchical_dodont.online.train as train_mod
            orig_loader = train_mod.load_dino_scorer

            def _mock_load(*args, **kwargs):
                kwargs["backbone_override"] = _TinyMockDINOBackbone()
                return orig_loader(*args, **kwargs)

            train_mod.load_dino_scorer = _mock_load
            try:
                # Passing --expected_ready_bundle_sha256 without --ready_bundle must fail closed
                bad_rb_args = parser.parse_args(
                    [
                        "--exp_dir", str(tmp),
                        "--embodiment", "walker",
                        "--guidance_mode", "dino_additive",
                        "--dino_checkpoint", str(head_path),
                        "--expected_dino_sha256", head_sha,
                        "--dino_backbone_weights", str(bb_path),
                        "--expected_dino_backbone_sha256", bb_sha,
                        "--behavior_lambda", "0.07457626",
                        "--expected_ready_bundle_sha256", "4" * 64,
                        "--use_gpu", "0",
                        "--local_sampler",
                    ]
                )
                with self.assertRaises(ValueError):
                    run_online_training(bad_rb_args)

                dino_args = parser.parse_args(
                    [
                        "--run_group", "WalkerSmoke",
                        "--run_name", "walker_dino_s0",
                        "--exp_dir", str(tmp),
                        "--embodiment", "walker",
                        "--guidance_mode", "dino_additive",
                        "--dino_checkpoint", str(head_path),
                        "--expected_dino_sha256", head_sha,
                        "--dino_backbone_weights", str(bb_path),
                        "--expected_dino_backbone_sha256", bb_sha,
                        "--behavior_lambda", "0.07457626",
                        "--encoder", "0",
                        "--dim_option", "4",
                        "--max_path_length", "10",
                        "--n_epochs", "2",
                        "--traj_batch_size", "2",
                        "--trans_minibatch_size", "8",
                        "--trans_optimization_epochs", "2",
                        "--sac_min_buffer_size", "12",
                        "--sac_max_buffer_size", "200",
                        "--model_master_dim", "32",
                        "--model_master_num_layers", "2",
                        "--n_epochs_per_eval", "10",
                        "--n_epochs_per_log", "1",
                        "--n_epochs_per_save", "10",
                        "--n_epochs_per_pt_save", "10",
                        "--num_random_trajectories", "2",
                        "--use_gpu", "0",
                        "--local_sampler",
                        "--seed", "0",
                    ]
                )
                m_dino = run_online_training(dino_args)
            finally:
                train_mod.load_dino_scorer = orig_loader

            self.assertEqual(m_dino["dino_scorer_sha256"], head_sha)
            self.assertEqual(m_dino["dino_backbone_sha256"], bb_sha)
            self.assertEqual(m_dino["ready_bundle_sha256"], "")
            self.assertEqual(m_dino["execution_env"]["dino_batch_size"], 256)
            self.assertFalse(m_dino["execution_env"]["replay_has_rgb"])
            self.assertTrue(m_dino["execution_env"]["sac_updates_ran"])
            self.assertGreater(m_dino["measured_behavior_scored_transitions"], m_dino["measured_behavior_warmup_transitions"])
            ev_dino = evaluate_behavior_checkpoint(
                Path(m_dino["log_dir"]) / "option_policy_final.pt",
                target_name="walker",
                expected_sha256=m_dino["latest_checkpoint_sha256"],
                steps=8,
                num_skills=2,
            )
            self.assertEqual(ev_dino["target_name"], "walker")
        finally:
            dowel.logger.remove_all()
            shutil.rmtree(tmp, ignore_errors=True)

    def test_dino_ready_bundle_validation_and_negative_tamper_cases(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="dino_rb_test_"))
        try:
            bb_path = tmp / "dinov2.pth"
            bb_path.write_bytes(b"fake_dinov2_weights")
            bb_sha = sha256(bb_path.read_bytes()).hexdigest()

            bdir = tmp / "bundle_test"
            bdir.mkdir()
            head_bytes = _make_dummy_head_payload(bb_sha, img_size=224)
            (bdir / "dino_head.pt").write_bytes(head_bytes)
            head_sha = sha256(head_bytes).hexdigest()
            (bdir / "dino_head.meta.json").write_text('{"cv": 0.95}\n', encoding="utf-8")
            meta_sha = sha256((bdir / "dino_head.meta.json").read_bytes()).hexdigest()

            def _pf_entry(**overrides):
                e = {
                    "preflight_protocol_version": 1,
                    "dino_scorer_sha256": head_sha,
                    "dino_backbone_sha256": bb_sha,
                    "behavior_lambda": 0.07457626,
                    "device": "cuda",
                    "n_parallel": 4,
                    "local_sampler": False,
                    "start_method": "spawn",
                    "mujoco_gl": "egl",
                    "replay_has_rgb": False,
                    "sac_updates_ran": True,
                    "dino_batch_size": 256,
                    "traj_batch_size": 8,
                    "max_path_length": 200,
                    "sac_min_buffer_size": 1000,
                    "measured_train_transitions": 3200,
                    "non_warmup_scored_transitions": 3184,
                    "post_warmup_abs_raw_reward_mean": 0.5,
                }
                e.update(overrides)
                return e

            good_pf = {
                "quad_target_long_light": _pf_entry(),
                "cheetah": _pf_entry(),
                "walker": _pf_entry(),
            }
            cal_sha = "a" * 64
            # Mismatched expected_meta_sha256 must fail closed
            with self.assertRaises(DinoScorerIntegrityError):
                write_dino_ready_bundle_descriptor(
                    bdir,
                    backbone_path=bb_path,
                    behavior_lambda=0.07457626,
                    calibration_manifest_sha256=cal_sha,
                    preflight_report=good_pf,
                    expected_meta_sha256="0" * 64,
                    baseline_audited=True,
                )

            desc_path = write_dino_ready_bundle_descriptor(
                bdir,
                backbone_path=bb_path,
                behavior_lambda=0.07457626,
                calibration_manifest_sha256=cal_sha,
                preflight_report=good_pf,
                expected_meta_sha256=meta_sha,
                baseline_audited=True,
            )
            validated = validate_dino_ready_bundle_descriptor(desc_path)
            self.assertEqual(validated["head_sha256"], head_sha)
            self.assertEqual(validated["backbone_sha256"], bb_sha)

            # Negative: wrong execution setup (forkserver, cpu, local_sampler, rgb in replay, wrong dino_batch_size)
            for bad_kw in (
                {"start_method": "forkserver"},
                {"device": "cpu"},
                {"local_sampler": True},
                {"replay_has_rgb": True},
                {"sac_updates_ran": False},
                {"dino_batch_size": 128},
                {"traj_batch_size": 4},
                {"max_path_length": 50},
                {"dino_backbone_sha256": "f" * 64},
                {"behavior_lambda": 0.05},
            ):
                bad_pf = dict(good_pf)
                bad_pf["walker"] = _pf_entry(**bad_kw)
                with self.assertRaises(DinoScorerIntegrityError):
                    write_dino_ready_bundle_descriptor(
                        bdir,
                        backbone_path=bb_path,
                        behavior_lambda=0.07457626,
                        calibration_manifest_sha256=cal_sha,
                        preflight_report=bad_pf,
                        baseline_audited=True,
                    )

            # Negative: aliased filename must fail
            alias = bdir / "ready_bundle_alias.json"
            shutil.copyfile(desc_path, alias)
            with self.assertRaises(DinoScorerIntegrityError):
                validate_dino_ready_bundle_descriptor(alias)

            # Negative: tampering metadata sidecar invalidates ready bundle
            (bdir / "dino_head.meta.json").write_text('{"cv": 0.99}\n', encoding="utf-8")
            with self.assertRaises(DinoScorerIntegrityError):
                validate_dino_ready_bundle_descriptor(desc_path)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_mixed_source_summarize_sweep_and_legacy_unchanged(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="dino_sum_test_"))
        try:
            bl_dir = tmp / "BehaviorTransfer-1M"
            dn_dir = tmp / "DINOv2Transfer-1M"
            bl_dir.mkdir()
            dn_dir.mkdir()

            head_sha = "a" * 64
            bb_sha = "b" * 64
            rb_sha = "c" * 64

            def _write_fake_run(root: Path, name: str, target: str, mode: str, seed: int, primary: float, d_bb: str = bb_sha, sac_ran: bool = True, include_ex: bool = True):
                rd = root / name
                rd.mkdir()
                ckpt = rd / "option_policy_final.pt"
                ckpt.write_bytes(f"{name}_{seed}".encode("utf-8"))
                csha = sha256(ckpt.read_bytes()).hexdigest()
                manifest = {
                    "embodiment": target,
                    "guidance_mode": mode,
                    "seed": seed,
                    "dim_option": 4,
                    "measured_train_transitions": 1000,
                    "latest_checkpoint_sha256": csha,
                    "checkpoint_sha256s": {"option_policy_final.pt": csha},
                    "digest_pinned": True,
                    "dino_scorer_sha256": head_sha if mode == "dino_additive" else "",
                    "dino_backbone_sha256": d_bb if mode == "dino_additive" else "",
                    "ready_bundle_sha256": rb_sha if mode == "dino_additive" else "",
                    "behavior_lambda": 0.07457626 if mode == "dino_additive" else 0.0,
                }
                if include_ex:
                    manifest["execution_env"] = {
                        "device": "cuda",
                        "n_parallel": 4,
                        "local_sampler": False,
                        "start_method": "spawn",
                        "mujoco_gl": "egl",
                        "replay_has_rgb": False,
                        "sac_updates_ran": sac_ran,
                        "dino_batch_size": 256 if mode == "dino_additive" else None,
                    }
                ev = {
                    "protocol_version": EVAL_PROTOCOL_VERSION,
                    "target_name": target,
                    "checkpoint_sha256": csha,
                    "dim_option": 4,
                    "steps": 200,
                    "num_skills": 32,
                    "skill_seed": 2026,
                    "reset_seeds": [101, 102, 103],
                    "action_repeat": 2,
                    "num_rollouts": 96,
                    "primary_locomotion_mean": primary,
                    "upright_gated_score_mean": primary,
                    "native_dmc_reward_mean": primary,
                    "upright_final_half_frac": 0.9,
                    "upright_mean": 0.9,
                    "net_displacement_m": 1.0,
                    "endpoint_spread_median": 1.0,
                }
                (rd / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                (rd / "behavior_eval.json").write_text(json.dumps(ev), encoding="utf-8")

            for sd in (0, 1, 2):
                _write_fake_run(bl_dir, f"quad_m_{sd}", "quad_target_long_light", "metra", sd, 0.30)
                _write_fake_run(bl_dir, f"ch_m_{sd}", "cheetah", "metra", sd, 0.02)
                _write_fake_run(dn_dir, f"wk_m_{sd}", "walker", "metra", sd, 0.10)
                _write_fake_run(dn_dir, f"quad_d_{sd}", "quad_target_long_light", "dino_additive", sd, 0.45)
                _write_fake_run(dn_dir, f"ch_d_{sd}", "cheetah", "dino_additive", sd, 0.12)
                _write_fake_run(dn_dir, f"wk_d_{sd}", "walker", "dino_additive", sd, 0.25)

            res = summarize_sweep(
                dn_dir,
                baseline_exp_dir=bl_dir,
                guided_mode="dino_additive",
                expected_targets=("quad_target_long_light", "cheetah", "walker"),
                local_baseline_targets=("walker",),
                expected_dino_sha256=head_sha,
                expected_dino_backbone_sha256=bb_sha,
                expected_ready_bundle_sha256=rb_sha,
                expected_behavior_lambda=0.07457626,
                expected_transitions=1000,
            )
            self.assertTrue(res["matrix_complete"], res)
            self.assertTrue(res["all_targets_met_criterion"], res)

            # Wrong-root baseline: putting a walker baseline inside bl_dir must be rejected!
            _write_fake_run(bl_dir, "wk_wrong_root", "walker", "metra", 0, 0.10)
            res_bad_root = summarize_sweep(
                dn_dir,
                baseline_exp_dir=bl_dir,
                guided_mode="dino_additive",
                expected_targets=("quad_target_long_light", "cheetah", "walker"),
                local_baseline_targets=("walker",),
                expected_dino_sha256=head_sha,
                expected_dino_backbone_sha256=bb_sha,
                expected_ready_bundle_sha256=rb_sha,
                expected_behavior_lambda=0.07457626,
                expected_transitions=1000,
            )
            self.assertFalse(res_bad_root["matrix_complete"])
            self.assertTrue(any("wrong_root_baseline" in str(r) for r in res_bad_root["invalid_runs"]))
            shutil.rmtree(bl_dir / "wk_wrong_root")

            # Swapped backbone SHA must fail
            res_bad_bb = summarize_sweep(
                dn_dir,
                baseline_exp_dir=bl_dir,
                guided_mode="dino_additive",
                expected_targets=("quad_target_long_light", "cheetah", "walker"),
                local_baseline_targets=("walker",),
                expected_dino_sha256=head_sha,
                expected_dino_backbone_sha256="e" * 64,
                expected_ready_bundle_sha256=rb_sha,
                expected_behavior_lambda=0.07457626,
                expected_transitions=1000,
            )
            self.assertFalse(res_bad_bb["matrix_complete"])

            # Omitting expected_ready_bundle_sha256 in strict two-dir dino_additive must fail
            res_no_rb = summarize_sweep(
                dn_dir,
                baseline_exp_dir=bl_dir,
                guided_mode="dino_additive",
                expected_targets=("quad_target_long_light", "cheetah", "walker"),
                local_baseline_targets=("walker",),
                expected_dino_sha256=head_sha,
                expected_dino_backbone_sha256=bb_sha,
                expected_behavior_lambda=0.07457626,
                expected_transitions=1000,
            )
            self.assertFalse(res_no_rb["matrix_complete"])

            # Missing execution_env or sac_updates_ran=False must fail
            shutil.rmtree(dn_dir / "wk_d_0")
            _write_fake_run(dn_dir, "wk_d_0", "walker", "dino_additive", 0, 0.25, sac_ran=False)
            res_no_sac = summarize_sweep(
                dn_dir,
                baseline_exp_dir=bl_dir,
                guided_mode="dino_additive",
                expected_targets=("quad_target_long_light", "cheetah", "walker"),
                local_baseline_targets=("walker",),
                expected_dino_sha256=head_sha,
                expected_dino_backbone_sha256=bb_sha,
                expected_ready_bundle_sha256=rb_sha,
                expected_behavior_lambda=0.07457626,
                expected_transitions=1000,
            )
            self.assertFalse(res_no_sac["matrix_complete"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_oscar_dino_scripts_syntax_and_dry_run(self) -> None:
        bash_exe = shutil.which("bash")
        if bash_exe is None:
            self.skipTest("bash not available on PATH")
        scripts_dir = _PKG_DIR / "scripts"
        build_sh = scripts_dir / "build_dino_scorer_l40s.sbatch"
        run_sh = scripts_dir / "dino_transfer_12runs_l40s.sbatch"
        sum_sh = scripts_dir / "summarize_dino_transfer_oscar.sh"

        for sh in (build_sh, run_sh, sum_sh):
            proc = subprocess.run([bash_exe, "-n", str(sh.name)], cwd=str(scripts_dir), capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"bash -n failed for {sh.name}: {proc.stderr}")

        proc_b = subprocess.run(
            [bash_exe, "-c", f"DRY_RUN=1 bash ./{build_sh.name}"],
            cwd=str(scripts_dir),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc_b.returncode, 0, proc_b.stderr)
        self.assertIn("DRY_RUN=1", proc_b.stdout)

        expected_map = [
            ("quad_target_long_light", "dino_additive", 0),
            ("quad_target_long_light", "dino_additive", 1),
            ("quad_target_long_light", "dino_additive", 2),
            ("cheetah", "dino_additive", 0),
            ("cheetah", "dino_additive", 1),
            ("cheetah", "dino_additive", 2),
            ("walker", "metra", 0),
            ("walker", "metra", 1),
            ("walker", "metra", 2),
            ("walker", "dino_additive", 0),
            ("walker", "dino_additive", 1),
            ("walker", "dino_additive", 2),
        ]
        for tid, (exp_emb, exp_mode, exp_seed) in enumerate(expected_map):
            proc = subprocess.run(
                [bash_exe, "-c", f"DRY_RUN=1 SLURM_ARRAY_TASK_ID={tid} bash ./{run_sh.name}"],
                cwd=str(scripts_dir),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f"DRY_RUN failed for task {tid}: {proc.stderr}")
            self.assertIn(f"Embodiment: {exp_emb}", proc.stdout)
            self.assertIn(f"Guidance mode: {exp_mode}", proc.stdout)
            self.assertIn(f"Seed: {exp_seed}", proc.stdout)

        # Missing READY_BUNDLE on non-DRY_RUN dino_additive must fail before creating .claims
        bad_script = (
            "tmp_e=/tmp/dino_claim_test_$$\n"
            'rm -rf "$tmp_e"\n'
            f'EXP_DIR="$tmp_e" SLURM_ARRAY_TASK_ID=0 bash ./{run_sh.name}\n'
            "rc=$?\n"
            "has_claims=0\n"
            'if [ -d "$tmp_e/DINOv2Transfer-1M/.claims" ]; then has_claims=1; fi\n'
            'rm -rf "$tmp_e"\n'
            'echo "RC=$rc HAS_CLAIMS=$has_claims"\n'
        )
        proc_no_rb = subprocess.run(
            [bash_exe, "-s"],
            input=bad_script.encode("utf-8"),
            cwd=str(scripts_dir),
            capture_output=True,
        )
        out = proc_no_rb.stdout.decode("utf-8", errors="replace")
        err = proc_no_rb.stderr.decode("utf-8", errors="replace")
        self.assertIn("HAS_CLAIMS=0", out, err)
        self.assertNotIn("RC=0 ", out, err)


if __name__ == "__main__":
    unittest.main()
