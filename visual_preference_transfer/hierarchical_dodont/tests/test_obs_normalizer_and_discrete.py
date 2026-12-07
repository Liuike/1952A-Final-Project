"""Unit and end-to-end smoke tests for fixed obs normalization & discrete METRA skills."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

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
import numpy as np  # noqa: E402
import torch  # noqa: E402

from hierarchical_dodont.evaluate_behavior_transfer import (  # noqa: E402
    evaluate_behavior_checkpoint,
    summarize_metra_baseline_sweep,
)
from hierarchical_dodont.obs_normalizer import (  # noqa: E402
    DEFAULT_PRESET_DIR,
    OBS_NORM_EPS,
    FrozenObsNormalizer,
    ObsNormalizerIntegrityError,
    apply_fixed_obs_normalization,
    compute_obs_normalizer_preset,
    default_preset_path,
    read_companion_sha256,
)
from hierarchical_dodont.online.train import (  # noqa: E402
    build_argparser,
    make_target_env,
    run_online_training,
)


class TestObsNormalizerAndDiscreteMetra(unittest.TestCase):
    def test_compute_save_load_and_sha_pinning(self) -> None:
        norm_serial = compute_obs_normalizer_preset(
            "cheetah",
            num_rollouts=6,
            rollout_length=5,
            action_repeat=2,
            base_seed=123,
            num_chunks=3,
            workers=1,
        )
        norm_parallel = compute_obs_normalizer_preset(
            "cheetah",
            num_rollouts=6,
            rollout_length=5,
            action_repeat=2,
            base_seed=123,
            num_chunks=3,
            workers=2,
        )
        self.assertEqual(norm_serial.obs_dim, 18)
        self.assertEqual(norm_serial.num_samples, 6 * (5 + 1))
        np.testing.assert_allclose(norm_serial.mean, norm_parallel.mean, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(norm_serial.std, norm_parallel.std, rtol=1e-12, atol=1e-12)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cheetah.json"
            digest = norm_serial.save(p)
            self.assertEqual(read_companion_sha256(p), digest)

            loaded = FrozenObsNormalizer.load(
                p,
                expected_sha256=digest,
                expected_embodiment="cheetah",
                expected_obs_dim=18,
            )
            np.testing.assert_allclose(loaded.mean, norm_serial.mean, rtol=0, atol=1e-12)
            np.testing.assert_allclose(loaded.std, norm_serial.std, rtol=0, atol=1e-12)

            with self.assertRaises(ObsNormalizerIntegrityError):
                FrozenObsNormalizer.load(p, expected_sha256="0" * 64)
            with self.assertRaises(ObsNormalizerIntegrityError):
                FrozenObsNormalizer.load(p, expected_sha256=None, allow_unpinned=False)
            with self.assertRaises(ObsNormalizerIntegrityError):
                FrozenObsNormalizer.load(
                    p, expected_sha256=digest, expected_embodiment="quad_nominal"
                )

    def test_consistent_normalize_exact_parity(self) -> None:
        norm = compute_obs_normalizer_preset(
            "quad_nominal",
            num_rollouts=4,
            rollout_length=5,
            action_repeat=2,
            base_seed=77,
            num_chunks=2,
            workers=1,
        )
        self.assertEqual(norm.obs_dim, 81)
        env_raw = make_target_env("quad_nominal", seed=5, encoder=0, normalize_obs=False)
        env_norm = make_target_env(
            "quad_nominal",
            seed=5,
            encoder=0,
            normalize_obs=True,
            obs_mean=norm.mean,
            obs_std=norm.std,
        )
        try:
            raw_obs = env_raw.reset()
            norm_obs = env_norm.reset()
            expected = apply_fixed_obs_normalization(
                raw_obs, norm.mean, norm.std, eps=OBS_NORM_EPS
            )
            np.testing.assert_allclose(norm_obs, expected, rtol=1e-5, atol=1e-5)

            act = np.zeros(env_raw.action_space.shape, dtype=np.float32)
            raw_next, _, _, _ = env_raw.step(act)
            norm_next, _, _, _ = env_norm.step(act)
            expected_next = apply_fixed_obs_normalization(
                raw_next, norm.mean, norm.std, eps=OBS_NORM_EPS
            )
            np.testing.assert_allclose(norm_next, expected_next, rtol=1e-5, atol=1e-5)
        finally:
            env_raw.close()
            env_norm.close()

    def test_committed_presets_exist_and_verify(self) -> None:
        expected_dims = {
            "quad_nominal": 81,
            "quad_target_long_light": 81,
            "cheetah": 18,
        }
        for emb, exp_dim in expected_dims.items():
            preset_path = default_preset_path(emb, preset_dir=DEFAULT_PRESET_DIR)
            if not preset_path.is_file():
                self.skipTest("Preset not yet generated: {}".format(preset_path))
            sha = read_companion_sha256(preset_path)
            norm = FrozenObsNormalizer.load(
                preset_path,
                expected_sha256=sha,
                expected_embodiment=emb,
                expected_obs_dim=exp_dim,
            )
            self.assertEqual(norm.num_rollouts, 10000)
            self.assertEqual(norm.rollout_length, 50)
            self.assertEqual(norm.action_repeat, 2)
            self.assertGreater(float(np.max(norm.std)), 1.0)

    def test_end_to_end_smoke_normalized_quad_and_cheetah_continuous_and_discrete(self) -> None:
        tmp_dir = Path(tempfile.mkdtemp(prefix="test_obs_norm_"))
        try:
            preset_dir = tmp_dir / "presets"
            exp_dir = tmp_dir / "exp"

            presets = {}
            for emb in ("quad_nominal", "quad_target_long_light", "cheetah"):
                norm = compute_obs_normalizer_preset(
                    emb,
                    num_rollouts=4,
                    rollout_length=5,
                    action_repeat=2,
                    base_seed=42,
                    num_chunks=2,
                    workers=1,
                )
                ppath = preset_dir / "{}.json".format(emb)
                sha = norm.save(ppath)
                presets[emb] = (ppath, sha, norm)

            parser = build_argparser()
            cases = [
                ("quad_nominal_cont_d4", "quad_nominal", 4, 0, 1, 4),
                ("quad_target_long_light_cont_d4", "quad_target_long_light", 4, 0, 1, 4),
                ("cheetah_cont_d4", "cheetah", 4, 0, 1, 4),
                ("cheetah_disc_d16", "cheetah", 16, 1, 0, 16),
            ]
            for cname, emb, dim_opt, disc, unit_len, eval_skills in cases:
                ppath, sha, norm = presets[emb]
                args = parser.parse_args(
                    [
                        "--run_group", "SmokeNorm",
                        "--run_name", "{}__seed0".format(cname),
                        "--exp_dir", str(exp_dir),
                        "--embodiment", emb,
                        "--guidance_mode", "metra",
                        "--encoder", "0",
                        "--normalizer_type", "preset",
                        "--obs_normalizer_preset", str(ppath),
                        "--expected_obs_normalizer_sha256", sha,
                        "--dim_option", str(dim_opt),
                        "--discrete", str(disc),
                        "--unit_length", str(unit_len),
                        "--max_path_length", "10",
                        "--n_epochs", "2",
                        "--traj_batch_size", "2",
                        "--trans_minibatch_size", "8",
                        "--trans_optimization_epochs", "2",
                        "--sac_min_buffer_size", "10",
                        "--sac_max_buffer_size", "1000",
                        "--model_master_dim", "32",
                        "--model_master_num_layers", "2",
                        "--n_epochs_per_eval", "2",
                        "--n_epochs_per_log", "2",
                        "--n_epochs_per_save", "2",
                        "--n_epochs_per_pt_save", "2",
                        "--num_random_trajectories", "4",
                        "--use_gpu", "0",
                        "--local_sampler",
                        "--n_thread", "1",
                        "--seed", "0",
                    ]
                )
                manifest = run_online_training(args)
                run_dir = Path(manifest["log_dir"])
                self.assertTrue(manifest["normalize_obs"])
                self.assertEqual(manifest["obs_normalizer_sha256"], sha)
                self.assertEqual(manifest["discrete"], disc)
                self.assertEqual(manifest["unit_length"], unit_len)
                self.assertEqual(manifest["dim_option"], dim_opt)
                self.assertEqual(manifest["measured_train_transitions"], 40)

                ckpt_path = run_dir / "option_policy_final.pt"
                self.assertTrue(ckpt_path.is_file())
                ev = evaluate_behavior_checkpoint(
                    ckpt_path,
                    emb,
                    expected_sha256=manifest["checkpoint_sha256s"]["option_policy_final.pt"],
                    manifest=manifest,
                    steps=5,
                    num_skills=eval_skills,
                    reset_seeds=(101,),
                )
                self.assertTrue(ev["normalize_obs"])
                self.assertEqual(ev["obs_normalizer_sha256"], sha)
                self.assertEqual(ev["discrete"], bool(disc))
                self.assertEqual(ev["num_skills"], eval_skills)
                self.assertTrue(np.isfinite(ev["primary_locomotion_mean"]))
                self.assertTrue(np.isfinite(ev["endpoint_spread_median"]))

                (run_dir / "behavior_eval.json").write_text(
                    json.dumps(ev, indent=2), encoding="utf-8"
                )

                # Fail-closed check: contradictory manifest normalize_obs must raise
                bad_manifest = dict(manifest, normalize_obs=False)
                with self.assertRaises(RuntimeError):
                    evaluate_behavior_checkpoint(
                        ckpt_path,
                        emb,
                        expected_sha256=manifest["checkpoint_sha256s"]["option_policy_final.pt"],
                        manifest=bad_manifest,
                        steps=2,
                        num_skills=2,
                        reset_seeds=(101,),
                    )

                # B2 fail-closed checks: explicit discrete, explicit mismatched stats, non-positive eps
                with self.assertRaises(RuntimeError):
                    evaluate_behavior_checkpoint(
                        ckpt_path,
                        emb,
                        expected_sha256=manifest["checkpoint_sha256s"]["option_policy_final.pt"],
                        manifest=manifest,
                        discrete=(not bool(disc)),
                        steps=2,
                        num_skills=2,
                        reset_seeds=(101,),
                    )
                with self.assertRaises(RuntimeError):
                    evaluate_behavior_checkpoint(
                        ckpt_path,
                        emb,
                        expected_sha256=manifest["checkpoint_sha256s"]["option_policy_final.pt"],
                        manifest=manifest,
                        obs_mean=norm.mean + 1.0,
                        obs_std=norm.std,
                        steps=2,
                        num_skills=2,
                        reset_seeds=(101,),
                    )
                with self.assertRaises(RuntimeError):
                    evaluate_behavior_checkpoint(
                        ckpt_path,
                        emb,
                        expected_sha256=manifest["checkpoint_sha256s"]["option_policy_final.pt"],
                        manifest=manifest,
                        obs_norm_eps=0.0,
                        steps=2,
                        num_skills=2,
                        reset_seeds=(101,),
                    )

            # B2 regression: negative recorded std within tolerance of explicit 0.0 must still fail
            from hierarchical_dodont.evaluate_behavior_transfer import _resolve_eval_policy_context
            with self.assertRaises(RuntimeError):
                _resolve_eval_policy_context(
                    ckpt_meta={
                        "discrete": False,
                        "normalize_obs": True,
                        "obs_mean": np.zeros(4, dtype=np.float64),
                        "obs_std": np.array([-1e-10, 1.0, 1.0, 1.0], dtype=np.float64),
                        "obs_norm_eps": 1e-10,
                        "obs_normalizer_sha256": "a" * 64,
                    },
                    manifest=None,
                    obs_mean=np.zeros(4, dtype=np.float64),
                    obs_std=np.array([0.0, 1.0, 1.0, 1.0], dtype=np.float64),
                    obs_norm_eps=1e-10,
                    discrete=None,
                )

            # B1 fail-closed check: swapping quad_nominal preset onto quad_target_long_light must fail
            nom_path, nom_sha, _ = presets["quad_nominal"]
            swap_args = parser.parse_args(
                [
                    "--run_group", "SmokeNormSwap",
                    "--run_name", "swap_test",
                    "--exp_dir", str(exp_dir),
                    "--embodiment", "quad_target_long_light",
                    "--guidance_mode", "metra",
                    "--encoder", "0",
                    "--normalizer_type", "preset",
                    "--obs_normalizer_preset", str(nom_path),
                    "--expected_obs_normalizer_sha256", nom_sha,
                    "--n_epochs", "1",
                    "--local_sampler",
                ]
            )
            with self.assertRaises(ObsNormalizerIntegrityError):
                run_online_training(swap_args)

            expected_sha_map = {emb: presets[emb][1] for emb in ("quad_nominal", "quad_target_long_light", "cheetah")}
            summary = summarize_metra_baseline_sweep(
                exp_dir / "SmokeNorm",
                expected_seeds=(0,),
                expected_transitions=40,
                expected_trans_opt_epochs=2,
                expected_steps=5,
                expected_action_repeat=2,
                expected_continuous_num_skills=4,
                expected_reset_seeds=(101,),
                expected_obs_normalizer_sha256_by_embodiment=expected_sha_map,
                require_normalize_obs=True,
            )
            self.assertTrue(summary["matrix_complete"], msg=json.dumps(summary, indent=2))
            self.assertEqual(len(summary["per_condition"]), 4)

            # B3 check: partial pin map raises ValueError, wrong expected preset digest rejects sweep
            partial_map = {k: v for k, v in expected_sha_map.items() if k != "cheetah"}
            with self.assertRaises(ValueError):
                summarize_metra_baseline_sweep(
                    exp_dir / "SmokeNorm",
                    expected_seeds=(0,),
                    expected_transitions=40,
                    expected_trans_opt_epochs=2,
                    expected_steps=5,
                    expected_action_repeat=2,
                    expected_continuous_num_skills=4,
                    expected_reset_seeds=(101,),
                    expected_obs_normalizer_sha256_by_embodiment=partial_map,
                    require_normalize_obs=True,
                )

            bad_sha_map = dict(expected_sha_map, cheetah="0" * 64)
            bad_sha_summary = summarize_metra_baseline_sweep(
                exp_dir / "SmokeNorm",
                expected_seeds=(0,),
                expected_transitions=40,
                expected_trans_opt_epochs=2,
                expected_steps=5,
                expected_action_repeat=2,
                expected_continuous_num_skills=4,
                expected_reset_seeds=(101,),
                expected_obs_normalizer_sha256_by_embodiment=bad_sha_map,
                require_normalize_obs=True,
            )
            self.assertFalse(bad_sha_summary["matrix_complete"])
            self.assertTrue(
                any("obs_normalizer_sha256_not_pinned_expected" in r["reasons"] for r in bad_sha_summary["invalid_runs"])
            )

            # B4 check: continuous skill_seed mismatch rejects run
            seed_mismatch_summary = summarize_metra_baseline_sweep(
                exp_dir / "SmokeNorm",
                expected_seeds=(0,),
                expected_transitions=40,
                expected_trans_opt_epochs=2,
                expected_steps=5,
                expected_action_repeat=2,
                expected_continuous_num_skills=4,
                expected_skill_seed=999,
                expected_reset_seeds=(101,),
                expected_obs_normalizer_sha256_by_embodiment=expected_sha_map,
                require_normalize_obs=True,
            )
            self.assertFalse(seed_mismatch_summary["matrix_complete"])
            self.assertTrue(
                any("eval_skill_seed_mismatch" in r["reasons"] for r in seed_mismatch_summary["invalid_runs"])
            )

            # B4 check: stale checkpoint_sha256 in behavior_eval.json rejects run
            eval_file = exp_dir / "SmokeNorm" / "cheetah_cont_d4__seed0" / "behavior_eval.json"
            ev_doc = json.loads(eval_file.read_text(encoding="utf-8"))
            ev_doc["checkpoint_sha256"] = "f" * 64
            eval_file.write_text(json.dumps(ev_doc, indent=2), encoding="utf-8")
            stale_summary = summarize_metra_baseline_sweep(
                exp_dir / "SmokeNorm",
                expected_seeds=(0,),
                expected_transitions=40,
                expected_trans_opt_epochs=2,
                expected_steps=5,
                expected_action_repeat=2,
                expected_continuous_num_skills=4,
                expected_reset_seeds=(101,),
                expected_obs_normalizer_sha256_by_embodiment=expected_sha_map,
                require_normalize_obs=True,
            )
            self.assertFalse(stale_summary["matrix_complete"])
            self.assertTrue(
                any("eval_checkpoint_sha256_mismatch" in r["reasons"] for r in stale_summary["invalid_runs"])
            )
        finally:
            dowel.logger.remove_all()
            shutil.rmtree(str(tmp_dir), ignore_errors=True)

    def test_sbatch_script_dry_run_all_conditions(self) -> None:
        bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        if not bash.is_file():
            which_bash = shutil.which("bash")
            if not which_bash:
                self.skipTest("bash not available on host")
            bash = Path(which_bash)

        sbatch_path = _PKG_DIR / "scripts" / "metra_state_normalized_12runs_l40s.sbatch"
        submit_path = _PKG_DIR / "scripts" / "submit_metra_state_normalized_oscar.sh"
        summ_path = _PKG_DIR / "scripts" / "summarize_metra_state_normalized_oscar.sh"
        for sp in (sbatch_path, submit_path, summ_path):
            self.assertTrue(sp.is_file(), msg="Missing script {}".format(sp))
            self.assertNotIn(b"\r\n", sp.read_bytes(), "Script must use Unix LF: {}".format(sp))
            chk = subprocess.run([str(bash), "-n", str(sp)], capture_output=True, text=True, check=False)
            self.assertEqual(chk.returncode, 0, msg=chk.stderr)

        sub_env = dict(os.environ)
        sub_env["DRY_RUN"] = "1"
        sub_env["LOG_DIR"] = "/tmp/custom_oscar_logs"
        sub_proc = subprocess.run(
            [str(bash), str(submit_path)],
            capture_output=True,
            text=True,
            env=sub_env,
            check=False,
        )
        self.assertEqual(sub_proc.returncode, 0, msg=sub_proc.stderr)
        self.assertIn("--output=/tmp/custom_oscar_logs/%x_%A_%a.out", sub_proc.stdout)
        self.assertIn("--error=/tmp/custom_oscar_logs/%x_%A_%a.err", sub_proc.stdout)

        expected = {
            "0": ("quad_nominal_cont_d4", "quad_nominal", "4", "0", "0"),
            "3": ("quad_target_long_light_cont_d4", "quad_target_long_light", "4", "0", "0"),
            "6": ("cheetah_cont_d4", "cheetah", "4", "0", "0"),
            "9": ("cheetah_disc_d16", "cheetah", "16", "1", "0"),
            "11": ("cheetah_disc_d16", "cheetah", "16", "1", "2"),
        }
        for tid, (cond, emb, dim, disc, seed) in expected.items():
            env = dict(os.environ)
            env["DRY_RUN"] = "1"
            env["SLURM_ARRAY_TASK_ID"] = tid
            proc = subprocess.run(
                [str(bash), str(sbatch_path)],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            out = proc.stdout
            self.assertIn("Condition: {}".format(cond), out)
            self.assertIn("Embodiment: {}".format(emb), out)
            self.assertIn("dim_option={} discrete={}".format(dim, disc), out)
            self.assertIn("Seed: {}".format(seed), out)
            self.assertIn("--normalizer_type preset", out)
            self.assertIn("--n_epochs 1250", out)
            self.assertIn("--trans_optimization_epochs 100", out)
            self.assertIn("--num_random_trajectories 48", out)


if __name__ == "__main__":
    unittest.main()
