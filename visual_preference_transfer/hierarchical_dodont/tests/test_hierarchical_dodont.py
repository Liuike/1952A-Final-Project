"""Comprehensive unit, compatibility, equivalence, and integration tests for M1-M6 & Gates 1-4."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

_TESTS_DIR = Path(__file__).resolve().parent
_PKG_DIR = _TESTS_DIR.parent
_PROJECT_DIR = _PKG_DIR.parent
_METRA_DIR = _PROJECT_DIR / "METRA"
for _p in (_PROJECT_DIR, _METRA_DIR, _METRA_DIR / "garaged" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dm_control.suite import common  # noqa: E402
from lxml import etree  # noqa: E402
import dowel_wrapper  # noqa: E402, F401
from garage.torch.distributions import TanhNormal  # noqa: E402
from garagei.replay_buffer.path_buffer_ex import PathBufferEx  # noqa: E402
from garagei.sampler.option_worker import OptionWorker  # noqa: E402
from garagei.torch.modules.gaussian_mlp_module_ex import (  # noqa: E402
    GaussianMLPModuleEx,
    GaussianMLPTwoHeadedModuleEx,
)
from garagei.torch.modules.parameter_module import ParameterModule  # noqa: E402
from garagei.torch.optimizers.optimizer_group_wrapper import OptimizerGroupWrapper  # noqa: E402
from garagei.torch.policies.policy_ex import PolicyEx  # noqa: E402
from garagei.torch.q_functions.continuous_mlp_q_function_ex import (  # noqa: E402
    ContinuousMLPQFunctionEx,
)
from envs.custom_dmc_tasks import quadruped  # noqa: E402
from iod.metra import METRA  # noqa: E402

from hierarchical_dodont.canonical import (  # noqa: E402
    CANONICAL_DIM,
    CANONICAL_SCHEMA_VERSION,
    CanonicalFKExtractor,
    CanonicalNormalizer,
    IncompatibleEmbodimentError,
    retarget_source_trajectory,
    validate_morphology,
)
from hierarchical_dodont.dataset import (  # noqa: E402
    PHASE_TO_IDX,
    PHASES,
    UNLABELED_IDX,
    PhaseRuleConfig,
    PreferencePair,
    build_locked_audit_dataset,
    build_offline_dataset,
    classify_causal_window,
)
from hierarchical_dodont.diagnostics import (  # noqa: E402
    _embodiment_leakage_probe,
    run_gate2_diagnostics,
)
from hierarchical_dodont.dodont_bridge import (  # noqa: E402
    load_dodont_scorer,
    score_rgb_pairs,
)
from hierarchical_dodont.embodiments import (  # noqa: E402
    EMBODIMENT_REGISTRY,
    ONLINE_TARGET_EMBODIMENTS,
    SOURCE_FIT_EMBODIMENTS,
    SOURCE_VAL_EMBODIMENTS,
    build_quadruped_xml,
    get_embodiment,
    make_quadruped_physics,
)
from hierarchical_dodont.eval_gates import (  # noqa: E402
    STATUS_FAILED,
    STATUS_NOT_EVALUATED,
    STATUS_PASSED,
    _count_distinct_directional_skills,
    judge_gate1,
    judge_gate2,
    judge_gate3,
    judge_gate4,
    locked_protocol_dict,
)
from hierarchical_dodont.knowledge_package import (  # noqa: E402
    FrozenKnowledgePackage,
    PackageIntegrityError,
    load_knowledge_package,
    save_knowledge_package,
)
from hierarchical_dodont.manifold import SharedSkillManifold  # noqa: E402
from hierarchical_dodont.online.guided_metra import GuidedMETRA  # noqa: E402
from hierarchical_dodont.online.replay_buffer import SequencePathBufferEx  # noqa: E402
from hierarchical_dodont.online.train import make_guided_quadruped_env  # noqa: E402
from hierarchical_dodont.preferences import (  # noqa: E402
    HierarchicalPreferenceExperts,
    QuantileCalibrator,
)
from hierarchical_dodont.router import (  # noqa: E402
    FSMConfig,
    FSMState,
    StageClassifier,
    StatefulPhaseFSM,
    SupportOODModel,
)


SOURCE_DIR = _PROJECT_DIR / "dodont-quadruped" / ".work" / "source"
DODONT_CKPT = _PROJECT_DIR / "dodont-quadruped" / "checkpoints" / "dodont_scorer.pt"


def _make_dummy_package(active_phases=None, d_hard=5.0):
    if active_phases is None:
        active_phases = {
            "idle": True,
            "startup": True,
            "steady": True,
            "transition": False,
            "stop": False,
        }
    norm = CanonicalNormalizer(
        mean=np.zeros(CANONICAL_DIM, dtype=np.float32),
        std=np.ones(CANONICAL_DIM, dtype=np.float32),
    )
    torch.manual_seed(7)
    manifold = SharedSkillManifold(input_dim=CANONICAL_DIM)
    experts = HierarchicalPreferenceExperts(latent_dim=manifold.latent_dim)
    calibrator = QuantileCalibrator(
        phase_refs={
            0: np.linspace(-1.0, 1.0, 20, dtype=np.float32),
            1: np.linspace(-1.0, 1.0, 20, dtype=np.float32),
            2: np.linspace(-1.0, 1.0, 20, dtype=np.float32),
        },
        global_ref=np.linspace(-1.0, 1.0, 20, dtype=np.float32),
    )
    clf = StageClassifier(latent_dim=manifold.latent_dim)
    ood = SupportOODModel(
        mean=np.zeros(manifold.latent_dim, dtype=np.float32),
        var=np.ones(manifold.latent_dim, dtype=np.float32),
        d_soft=2.0,
        d_hard=d_hard,
        tau_ood=2.0,
        min_mask_completeness=0.85,
    )
    return FrozenKnowledgePackage(
        canonical_schema_version=CANONICAL_SCHEMA_VERSION,
        phase_rule_config=PhaseRuleConfig(),
        normalizer=norm,
        manifold=manifold,
        experts=experts,
        calibrator=calibrator,
        active_phases=active_phases,
        stage_classifier=clf,
        ood_model=ood,
        fsm_config=FSMConfig(min_dwell_steps=3, enter_thresh=0.45, exit_thresh=0.25, unknown_margin_min=0.05),
        provenance={"preference_source": "proxy_kinematic_v1", "test": True},
        device="cpu",
    )


def _synth_window(vx_seq, upright=0.98, omega_z=0.0):
    W = len(vx_seq)
    feats = np.zeros((W, CANONICAL_DIM), dtype=np.float32)
    feats[:, 64] = upright
    feats[:, 69] = np.asarray(vx_seq, dtype=np.float32)
    feats[:, 74] = omega_z
    return feats


class TestRuntimeAndCompatibility(unittest.TestCase):
    def test_target_mjcf_wrappers_and_dodont_scorer_cpu(self):
        # Verify target MJCF + official METRA state & pixel wrappers + DoDontScorer in Py3.8/Torch2.0.1
        env_state = make_guided_quadruped_env(
            "quad_target_long_light", seed=0, encoder=0, capture_dodont_rgb=True
        )
        try:
            obs = env_state.reset()
            self.assertEqual(obs.ndim, 1)
            nxt, _, _, info = env_state.step(np.zeros(env_state.action_space.shape, dtype=np.float32))
            self.assertEqual(nxt.shape, obs.shape)
            self.assertEqual(info["canonical_next"].shape, (CANONICAL_DIM,))
            self.assertEqual(info["dodont_rgb_prev"].shape, (84, 84, 3))
            self.assertEqual(info["dodont_rgb_next"].shape, (84, 84, 3))

            scorer, digest = load_dodont_scorer(DODONT_CKPT)
            self.assertEqual(len(digest), 64)
            probs = score_rgb_pairs(scorer, info["dodont_rgb_prev"], info["dodont_rgb_next"])
            self.assertEqual(probs.shape, (1,))
            self.assertTrue(0.0 <= float(probs[0]) <= 1.0)
        finally:
            env_state.close()

        env_pix = make_guided_quadruped_env(
            "quad_target_short_heavy", seed=1, encoder=1, frame_stack=3, capture_dodont_rgb=False
        )
        try:
            obs_p = env_pix.reset()
            self.assertEqual(obs_p.shape[0], 64 * 64 * 9)
            _, _, _, info_p = env_pix.step(np.zeros(env_pix.action_space.shape, dtype=np.float32))
            self.assertEqual(info_p["canonical_next"].shape, (CANONICAL_DIM,))
            self.assertEqual(int(info_p["episode_step"]), 0)
        finally:
            env_pix.close()


class TestMorphologyAndCanonicalFK(unittest.TestCase):
    def test_validate_morphology_all_registered_and_rejects_corrupted(self):
        for name in EMBODIMENT_REGISTRY:
            phys = make_quadruped_physics(get_embodiment(name))
            meta = validate_morphology(phys)
            self.assertGreater(meta["nominal_leg_length"], 0.4)

        # Remove one leg body (and its sensors) from XML and ensure IncompatibleEmbodimentError is raised
        xml_bytes = build_quadruped_xml(get_embodiment("quad_nominal"))
        root = etree.XML(xml_bytes)
        for sensor in root.findall(".//sensor/*"):
            if "toe_front_left" in sensor.attrib.get("site", ""):
                sensor.getparent().remove(sensor)
        bad_body = root.find(".//body[@name='toe_front_left']")
        bad_body.getparent().remove(bad_body)
        bad_phys = quadruped.Physics.from_xml_string(etree.tostring(root), common.ASSETS)
        with self.assertRaises(IncompatibleEmbodimentError):
            validate_morphology(bad_phys)

    def test_canonical_yaw_and_limb_scale_invariance(self):
        nom_spec = get_embodiment("quad_nominal")
        tgt_spec = get_embodiment("quad_target_long_light")
        nom_phys = make_quadruped_physics(nom_spec)
        tgt_phys = make_quadruped_physics(tgt_spec)
        nom_ext = CanonicalFKExtractor(nom_phys)
        tgt_ext = CanonicalFKExtractor(tgt_phys)

        # Base upright pose with planar forward velocity
        nom_phys.reset()
        st = nom_phys.get_state().copy()
        st[23] = 2.0  # vx
        nom_phys.set_state(st)
        nom_phys.forward()
        f_base, _ = nom_ext.extract_from_physics(nom_phys)

        # Rotate root yaw + velocity by 90 degrees around Z
        st_rot = st.copy()
        angle = np.pi / 2.0
        st_rot[3:7] = np.array([np.cos(angle / 2.0), 0.0, 0.0, np.sin(angle / 2.0)])
        st_rot[23] = 0.0
        st_rot[24] = 2.0  # vy matches rotated heading
        nom_phys.set_state(st_rot)
        nom_phys.forward()
        f_rot, _ = nom_ext.extract_from_physics(nom_phys)
        yaw_err = float(np.max(np.abs(f_base - f_rot)))
        self.assertLess(yaw_err, 1e-4)

        # Scale limb length via retargeting (locked audit mode) and compare normalized keypoints & velocity
        retargeted = retarget_source_trajectory(
            st[None], nom_phys, tgt_phys, tgt_spec, allow_locked_audit=True
        )[0]
        tgt_phys.set_state(retargeted)
        tgt_phys.forward()
        f_scaled, _ = tgt_ext.extract_from_physics(tgt_phys)
        # Keypoint & velocity sub-blocks should remain closely aligned across limb scale 1.0 vs 1.28
        vel_err = float(np.max(np.abs(f_base[69:72] - f_scaled[69:72])))
        self.assertLess(vel_err, 0.02)
        kp_err = float(np.mean(np.abs(f_base[:48] - f_scaled[:48])))
        self.assertLess(kp_err, 0.05)


class TestDatasetSplitsAndCausalPhases(unittest.TestCase):
    def test_causal_phase_fixtures_and_zero_future_leakage(self):
        cfg = PhaseRuleConfig()
        W = cfg.window_size

        # Idle
        p_idx, sub, _ = classify_causal_window(_synth_window(np.full(W, 0.25), upright=0.98), cfg)
        self.assertEqual(p_idx, PHASE_TO_IDX["idle"])
        self.assertEqual(sub, "idle")

        # Startup
        p_idx, sub, _ = classify_causal_window(_synth_window(np.linspace(0.3, 3.8, W), upright=0.95), cfg)
        self.assertEqual(p_idx, PHASE_TO_IDX["startup"])

        # Steady
        p_idx, sub, _ = classify_causal_window(_synth_window(np.full(W, 3.6), upright=0.97), cfg)
        self.assertEqual(p_idx, PHASE_TO_IDX["steady"])

        # Transition (turning while running)
        p_idx, sub, _ = classify_causal_window(_synth_window(np.full(W, 3.0), upright=0.95, omega_z=1.0), cfg)
        self.assertEqual(p_idx, PHASE_TO_IDX["transition"])

        # Stop
        p_idx, sub, _ = classify_causal_window(_synth_window(np.linspace(3.5, 0.4, W), upright=0.95), cfg)
        self.assertEqual(p_idx, PHASE_TO_IDX["stop"])

        # Mixed-phase acceleration reversal -> unlabeled
        v_mix = np.concatenate([np.linspace(0.2, 4.0, 13), np.linspace(4.0, 0.2, 12)])
        p_idx, sub, _ = classify_causal_window(_synth_window(v_mix, upright=0.95), cfg)
        self.assertEqual(p_idx, UNLABELED_IDX)
        self.assertEqual(sub, "mixed")

        # Failed / overturned locomotion -> UNLABELED_IDX (never clean steady!)
        p_idx, sub, _ = classify_causal_window(_synth_window(np.full(W, 0.2), upright=-0.95), cfg)
        self.assertEqual(p_idx, UNLABELED_IDX)
        self.assertEqual(sub, "failed_locomotion")

        # B6 regression: overturned for first 20 frames, accelerating & upright in last 5 frames
        # MUST classify as failed_locomotion (not startup!)
        u_rec = np.concatenate([np.full(20, -0.9), np.full(5, 0.95)])
        f_rec = _synth_window(np.linspace(0.2, 3.8, W), upright=0.0)
        f_rec[:, 64] = u_rec
        p_idx, sub, _ = classify_causal_window(f_rec, cfg)
        self.assertEqual(p_idx, UNLABELED_IDX)
        self.assertEqual(sub, "failed_locomotion")

        # B6 regression: mixed-motion overturned failure -> failed_locomotion (reaches negative binary pool)
        f_mix_fail = _synth_window(v_mix, upright=-0.8)
        p_idx, sub, _ = classify_causal_window(f_mix_fail, cfg)
        self.assertEqual(p_idx, UNLABELED_IDX)
        self.assertEqual(sub, "failed_locomotion")

        # Causality check: mutating frames after t_end cannot change classify_causal_window
        long_ep = _synth_window(np.concatenate([np.linspace(0.2, 3.6, W), np.full(15, 3.6)]), upright=0.95)
        long_ep_mut = long_ep.copy()
        long_ep_mut[W:, 69] = 0.0
        long_ep_mut[W:, 64] = -1.0
        res1 = classify_causal_window(long_ep[:W], cfg)
        res2 = classify_causal_window(long_ep_mut[:W], cfg)
        self.assertEqual(res1[0], res2[0])
        self.assertEqual(res1[1], res2[1])

    def test_offline_dataset_forbids_targets_and_prevents_episode_leakage(self):
        with self.assertRaises(ValueError):
            build_offline_dataset(
                SOURCE_DIR,
                fit_embodiments=("quad_nominal", "quad_target_long_light"),
                val_embodiments=SOURCE_VAL_EMBODIMENTS,
            )

        ds = build_offline_dataset(
            SOURCE_DIR,
            fit_embodiments=("quad_nominal", "quad_compact"),
            val_embodiments=("quad_nominal", "quad_heavy_source"),
        )
        fit_eps = {w.episode_id for w in ds.fit_windows}
        val_eps = {w.episode_id for w in ds.val_windows}
        self.assertEqual(len(fit_eps & val_eps), 0)
        # Verify no target embodiments appear anywhere
        all_embs = {w.embodiment_name for w in ds.fit_windows + ds.val_windows}
        self.assertEqual(len(all_embs & set(ONLINE_TARGET_EMBODIMENTS)), 0)
        # Verify every BT pair strictly qualifies for its declared phase (no failed_locomotion in BT)
        for pair in ds.fit_bt_pairs:
            self.assertEqual(ds.fit_windows[pair.idx_a].phase_idx, pair.phase_idx)
            self.assertEqual(ds.fit_windows[pair.idx_b].phase_idx, pair.phase_idx)
            self.assertGreaterEqual(pair.phase_idx, 0)


class TestFSMFallbackAndPackageIntegrity(unittest.TestCase):
    def test_quantile_calibrator_monotonicity(self):
        cal = QuantileCalibrator(phase_refs={0: np.array([-2.0, -0.5, 0.5, 3.0], dtype=np.float32)})
        vals = [cal.calibrate(x, 0) for x in np.linspace(-5.0, 5.0, 25)]
        for a, b in zip(vals[:-1], vals[1:]):
            self.assertLessEqual(a, b + 1e-12)
            self.assertTrue(0.0 <= a <= 1.0)

    def test_fsm_dwell_hysteresis_and_hard_fallback_skips_global_blend(self):
        fsm = StatefulPhaseFSM(FSMConfig(min_dwell_steps=3, enter_thresh=0.60, exit_thresh=0.35, unknown_margin_min=0.15))
        s = FSMState()
        # Below enter threshold -> remains Unknown
        s, info = fsm.step(np.array([0.45, 0.35, 0.20, 0.0, 0.0]), False, s)
        self.assertTrue(info["is_unknown"])
        # Clear entry into phase 2
        s, info = fsm.step(np.array([0.1, 0.1, 0.75, 0.05, 0.0]), False, s)
        self.assertEqual(s.current_phase, 2)
        self.assertEqual(s.dwell_count, 1)
        # Competitor arrives before min_dwell_steps while cur >= exit_thresh -> stays in phase 2
        s, _ = fsm.step(np.array([0.0, 0.62, 0.38, 0.0, 0.0]), False, s)
        self.assertEqual(s.current_phase, 2)
        s, _ = fsm.step(np.array([0.0, 0.62, 0.38, 0.0, 0.0]), False, s)
        self.assertEqual(s.current_phase, 2)
        # After 3 dwell steps -> switches to phase 1
        s, _ = fsm.step(np.array([0.0, 0.62, 0.38, 0.0, 0.0]), False, s)
        self.assertEqual(s.current_phase, 1)
        # Hard OOD -> immediate Unknown
        s, info = fsm.step(np.array([0.0, 0.99, 0.01, 0.0, 0.0]), True, s)
        self.assertTrue(info["is_unknown"])

        # Hard fallback on missing features & inactive expert even when beta_global > 0
        pkg = _make_dummy_package(
            active_phases={"idle": False, "startup": False, "steady": False, "transition": False, "stop": False},
            d_hard=100.0,
        )
        w = np.zeros((25, CANONICAL_DIM), dtype=np.float32)
        m_full = np.ones((25, CANONICAL_DIM), dtype=np.float32)
        _, g = pkg.compute_step_guidance(w, m_full, FSMState(), eta=1.0, beta_global=0.5)
        self.assertTrue(g["is_fallback"])
        self.assertEqual(g["weight"], 1.0)
        self.assertEqual(g["p_mix"], 0.0)
        self.assertEqual(g["confidence"], 0.0)

        # Low mask completeness triggers hard OOD fallback even if phases are active
        pkg_active = _make_dummy_package(
            active_phases={"idle": True, "startup": True, "steady": True, "transition": True, "stop": True},
            d_hard=100.0,
        )
        m_sparse = np.zeros((25, CANONICAL_DIM), dtype=np.float32)
        m_sparse[:, :10] = 1.0
        _, g_ood = pkg_active.compute_step_guidance(w, m_sparse, FSMState(), eta=1.0, beta_global=0.5)
        self.assertTrue(g_ood["is_hard_ood"])
        self.assertTrue(g_ood["is_fallback"])
        self.assertEqual(g_ood["weight"], 1.0)

    def test_pre_deserialization_sha256_pinning_and_tamper_detection(self):
        pkg = _make_dummy_package()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "knowledge_package.pt"
            digest = save_knowledge_package(pkg, p)
            # Pinned load succeeds
            reloaded = load_knowledge_package(p, expected_sha256=digest)
            self.assertEqual(reloaded.package_sha256, digest)
            # Unpinned load fails closed
            with self.assertRaises(PackageIntegrityError):
                load_knowledge_package(p, expected_sha256=None, allow_unpinned=False)
            # Wrong digest fails closed
            with self.assertRaises(PackageIntegrityError):
                load_knowledge_package(p, expected_sha256="0" * 64)
            # 1-byte tamper fails closed before torch.load
            raw = bytearray(p.read_bytes())
            raw[-1] ^= 0xFF
            p.write_bytes(bytes(raw))
            with self.assertRaises(PackageIntegrityError):
                load_knowledge_package(p, expected_sha256=digest)

            # B1 TOCTOU regression: even if disk file is overwritten immediately after single
            # read_bytes(), load_knowledge_package deserializes the verified in-memory buffer.
            digest2 = save_knowledge_package(pkg, p)
            orig_read = Path.read_bytes

            def _read_then_overwrite(self_path):
                data = orig_read(self_path)
                if self_path == p:
                    self_path.write_bytes(b"CORRUPTED_AFTER_READ")
                return data

            with mock.patch.object(Path, "read_bytes", _read_then_overwrite):
                loaded_safe = load_knowledge_package(p, expected_sha256=digest2)
            self.assertEqual(loaded_safe.package_sha256, digest2)


class TestSequenceBufferFragmentAndEquivalence(unittest.TestCase):
    def test_sequence_buffer_wraparound_eviction_and_episode_padding(self):
        buf = SequencePathBufferEx(capacity_in_transitions=10, pixel_shape=None)
        # Episode 1: steps 0..5 (6 transitions -> slots 0..5)
        ep1 = {
            "obs": np.arange(6, dtype=np.float32)[:, None],
            "episode_uid": np.full((6, 1), 100, dtype=np.int64),
            "episode_step": np.arange(6, dtype=np.int64)[:, None],
            "episode_terminated": np.array([[False], [False], [False], [False], [False], [True]]),
        }
        buf.add_path(ep1)
        # Episode 2: steps 0..6 (7 transitions -> wraps around and overwrites slots 0, 1, 2!)
        ep2 = {
            "obs": (100 + np.arange(7, dtype=np.float32))[:, None],
            "episode_uid": np.full((7, 1), 200, dtype=np.int64),
            "episode_step": np.arange(7, dtype=np.int64)[:, None],
            "episode_terminated": np.array([[False], [False], [False], [False], [False], [False], [True]]),
        }
        buf.add_path(ep2)

        # Slot 3 (ep1 step 3) lost predecessor ep1 step 2 (slot 2 overwritten by ep2!) -> MUST return None!
        self.assertIsNone(buf._trace_window_slots(3, history_len=3))
        # Slot 6 (ep2 step 0) is verified episode start -> left-pads with slot 6
        self.assertEqual(buf._trace_window_slots(6, history_len=4), [6, 6, 6, 6])
        # Sampled sequences must NEVER mix episode_uids
        seq = buf.sample_sequences(batch_size=32, history_len=4, keys=["obs", "episode_uid", "episode_step"], rng=np.random.RandomState(0))
        uids = seq["episode_uid"][:, :, 0]
        for row in uids:
            self.assertEqual(len(set(row.tolist())), 1)

        # B8 regression: metadata-free fragment cannot be treated as a verified episode start / padded
        buf_nometa = SequencePathBufferEx(capacity_in_transitions=10, pixel_shape=None)
        buf_nometa.add_path({"obs": np.arange(5, dtype=np.float32)[:, None]})
        self.assertEqual(buf_nometa.n_transitions_stored, 5)
        self.assertIsNone(buf_nometa._trace_window_slots(0, history_len=3))
        with self.assertRaises(RuntimeError):
            buf_nometa.sample_sequences(batch_size=2, history_len=3, keys=["obs"])

        # B8 Round 2 regression: out-of-order fragment insertion [frag2 (steps 4..7), frag1 (steps 0..3)]
        # repairs boundary link so windows spanning step 3 -> step 4 succeed, AND wraparound invalidates!
        buf_ooo = SequencePathBufferEx(capacity_in_transitions=10, pixel_shape=None)
        f2 = {
            "obs": np.arange(4, 8, dtype=np.float32)[:, None],
            "episode_uid": np.full((4, 1), 777, dtype=np.int64),
            "episode_step": np.arange(4, 8, dtype=np.int64)[:, None],
            "episode_terminated": np.array([[False], [False], [False], [True]]),
        }
        f1 = {
            "obs": np.arange(0, 4, dtype=np.float32)[:, None],
            "episode_uid": np.full((4, 1), 777, dtype=np.int64),
            "episode_step": np.arange(0, 4, dtype=np.int64)[:, None],
            "episode_terminated": np.array([[False], [False], [False], [False]]),
        }
        buf_ooo.add_path(f2)  # slots 0..3 hold steps 4..7
        buf_ooo.add_path(f1)  # slots 4..7 hold steps 0..3 -> repairs slot 0 (step 4) -> slot 7 (step 3)!
        # Anchor at slot 2 (step 6) with history_len=5 must span steps [2, 3, 4, 5, 6]
        span_slots = buf_ooo._trace_window_slots(2, history_len=5)
        self.assertIsNotNone(span_slots)
        span_steps = [int(buf_ooo._slot_ep_step[s]) for s in span_slots]
        self.assertEqual(span_steps, [2, 3, 4, 5, 6])
        # Now overwrite slots 8, 9, 0..5 via a new 8-step episode -> slot 7 (step 3) stays or
        # slot 6 (step 2) is overwritten -> tracing across overwritten slots must fail cleanly!
        ep_new = {
            "obs": np.arange(8, dtype=np.float32)[:, None],
            "episode_uid": np.full((8, 1), 888, dtype=np.int64),
            "episode_step": np.arange(8, dtype=np.int64)[:, None],
            "episode_terminated": np.array([[False]] * 7 + [[True]]),
        }
        buf_ooo.add_path(ep_new)  # overwrites slots 8, 9, 0, 1, 2, 3, 4, 5 (destroying step 0 & 1)
        self.assertIsNone(buf_ooo._trace_window_slots(7, history_len=4))

    def _build_pair_metra_and_guided(self, obs_dim=10, act_dim=4, dim_option=4):
        import akro
        from garage.envs import EnvSpec

        env_spec = EnvSpec(
            observation_space=akro.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32),
            action_space=akro.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32),
        )

        def _make_modules():
            torch.manual_seed(123)
            pol_mod = GaussianMLPTwoHeadedModuleEx(
                input_dim=obs_dim + dim_option,
                output_dim=act_dim,
                hidden_sizes=[32, 32],
                layer_normalization=False,
                max_std=np.exp(2.0),
                normal_distribution_cls=TanhNormal,
                init_std=1.0,
            )
            pol = PolicyEx(name="option_policy", option_info={"dim_option": dim_option}, module=pol_mod)
            te = GaussianMLPModuleEx(
                input_dim=obs_dim,
                output_dim=dim_option,
                hidden_sizes=[32, 32],
                hidden_nonlinearity=torch.relu,
                learn_std=False,
                init_std=1.0,
                std_parameterization="exp",
            )
            dual = ParameterModule(torch.Tensor([np.log(30.0)]))
            qf1 = ContinuousMLPQFunctionEx(obs_dim=obs_dim + dim_option, action_dim=act_dim, hidden_sizes=[32, 32], hidden_nonlinearity=torch.relu)
            qf2 = ContinuousMLPQFunctionEx(obs_dim=obs_dim + dim_option, action_dim=act_dim, hidden_sizes=[32, 32], hidden_nonlinearity=torch.relu)
            log_alpha = ParameterModule(torch.Tensor([np.log(0.01)]))
            opts = OptimizerGroupWrapper(
                optimizers={
                    "option_policy": torch.optim.Adam([{"params": pol.parameters(), "lr": 1e-4}]),
                    "traj_encoder": torch.optim.Adam([{"params": te.parameters(), "lr": 1e-4}]),
                    "dual_lam": torch.optim.Adam([{"params": dual.parameters(), "lr": 1e-4}]),
                    "qf": torch.optim.Adam([{"params": list(qf1.parameters()) + list(qf2.parameters()), "lr": 1e-4}]),
                    "log_alpha": torch.optim.Adam([{"params": log_alpha.parameters(), "lr": 1e-4}]),
                },
                max_optimization_epochs=None,
            )
            common_kw = dict(
                env_name="test",
                algo="metra",
                env_spec=env_spec,
                option_policy=pol,
                traj_encoder=te,
                skill_dynamics=None,
                dist_predictor=None,
                dual_lam=dual,
                optimizer=opts,
                alpha=0.01,
                max_path_length=20,
                n_epochs_per_eval=10,
                n_epochs_per_log=10,
                n_epochs_per_tb=10,
                n_epochs_per_save=10,
                n_epochs_per_pt_save=10,
                n_epochs_per_pkl_update=10,
                dim_option=dim_option,
                num_random_trajectories=2,
                num_video_repeats=1,
                eval_record_video=0,
                video_skip_frames=1,
                eval_plot_axis=None,
                device=torch.device("cpu"),
                sample_cpu=True,
                trans_minibatch_size=16,
                trans_optimization_epochs=1,
                discount=0.99,
                discrete=0,
                unit_length=1,
                qf1=qf1,
                qf2=qf2,
                log_alpha=log_alpha,
                tau=5e-3,
                scale_reward=1.0,
                target_coef=1.0,
                replay_buffer=None,
                min_buffer_size=0,
                inner=1,
                num_alt_samples=10,
                split_group=64,
                dual_reg=1,
                dual_slack=1e-3,
                dual_dist="one",
            )
            return common_kw

        metra = METRA(**_make_modules())
        pkg = _make_dummy_package()
        guided = GuidedMETRA(
            guidance_mode="hierarchical_dodont",
            knowledge_package=pkg,
            **_make_modules(),
        )
        return metra, guided

    def test_exact_upstream_metra_equivalence_on_all_fallback_batch(self):
        metra, guided = self._build_pair_metra_and_guided()
        rng = np.random.RandomState(42)
        B = 16
        base_batch = {
            "obs": torch.from_numpy(rng.randn(B, 10).astype(np.float32)),
            "next_obs": torch.from_numpy(rng.randn(B, 10).astype(np.float32)),
            "actions": torch.from_numpy(np.clip(rng.randn(B, 4).astype(np.float32), -0.9, 0.9)),
            "dones": torch.zeros(B, dtype=torch.float32),
            "options": torch.from_numpy(rng.randn(B, 4).astype(np.float32)),
            "next_options": torch.from_numpy(rng.randn(B, 4).astype(np.float32)),
        }
        v_metra = {k: v.clone() for k, v in base_batch.items()}
        v_guided = {k: v.clone() for k, v in base_batch.items()}
        v_guided["guidance_weights"] = torch.ones(B, dtype=torch.float32)

        t_m = {}
        torch.manual_seed(999)
        metra._optimize_te(t_m, v_metra)
        metra._update_rewards(t_m, v_metra)
        metra._optimize_op(t_m, v_metra)

        t_g = {}
        torch.manual_seed(999)
        guided._optimize_te(t_g, v_guided)
        guided._update_rewards(t_g, v_guided)
        guided._apply_guidance_to_sac_rewards(t_g, v_guided)
        guided._optimize_op(t_g, v_guided)

        for key in ("LossTe", "LossDualLam", "LossQf1", "LossQf2", "LossSacp", "LossAlpha"):
            self.assertAlmostEqual(float(t_m[key].item()), float(t_g[key].item()), places=6)
        for pm, pg in zip(metra.qf1.parameters(), guided.qf1.parameters()):
            self.assertTrue(torch.allclose(pm, pg, atol=1e-6))
        for pm, pg in zip(metra.traj_encoder.parameters(), guided.traj_encoder.parameters()):
            self.assertTrue(torch.allclose(pm, pg, atol=1e-6))

        # B9 regression: SAC reward MUST be detached for BOTH all-one and nontrivial weights
        for w_val in (1.0, 1.65):
            raw_grad = torch.randn(B, requires_grad=True)
            v_test = {
                "rewards": raw_grad,
                "guidance_weights": torch.full((B,), w_val, dtype=torch.float32),
            }
            t_test = {}
            guided._apply_guidance_to_sac_rewards(t_test, v_test)
            self.assertFalse(v_test["rewards"].requires_grad)
            self.assertIsNone(v_test["rewards"].grad_fn)
            self.assertTrue(torch.allclose(v_test["rewards"], (raw_grad * w_val).detach()))

    def test_fragment_safe_fsm_ordering_and_sampler_integration(self):
        env = make_guided_quadruped_env("quad_target_long_light", seed=5, encoder=0)
        try:
            obs_dim = env.spec.observation_space.flat_dim
            act_dim = env.spec.action_space.flat_dim
            _, guided_full = self._build_pair_metra_and_guided(obs_dim=obs_dim, act_dim=act_dim)
            pkg_copy = copy.deepcopy(guided_full.knowledge_package)
            _, guided_frag = self._build_pair_metra_and_guided(obs_dim=obs_dim, act_dim=act_dim)
            guided_frag.knowledge_package = pkg_copy

            # Collect a real 20-step episode via official OptionWorker
            worker = OptionWorker(seed=5, max_path_length=20, worker_number=0, sampler_key="option_policy")
            worker.update_env(env)
            worker.update_agent(guided_full.option_policy)
            worker.update_worker(
                {
                    "_cur_extras": [{"option": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)}],
                    "_cur_extra_idx": -1,
                    "_deterministic_policy": True,
                }
            )
            batch = worker.rollout()
            traj = batch.to_trajectory_list()[0]
            # Split the 20-step episode into 2 mid-episode fragments (0..9 and 10..19)
            frag1 = {
                k: (
                    {ek: ev[:10] for ek, ev in v.items()}
                    if isinstance(v, dict)
                    else v[:10]
                )
                for k, v in traj.items()
            }
            frag2 = {
                k: (
                    {ek: ev[10:] for ek, ev in v.items()}
                    if isinstance(v, dict)
                    else v[10:]
                )
                for k, v in traj.items()
            }
            # Mark end of episode explicitly on frag2 & full traj (timeout reset simulation)
            traj["env_infos"]["episode_terminated"][-1] = True
            frag1["env_infos"]["episode_terminated"][-1] = False
            frag2["env_infos"]["episode_terminated"][-1] = True

            # Full episode scoring
            data_full = guided_full.process_samples([traj])
            w_full = data_full["guidance_weights"][0]

            # Out-of-order fragment delivery [frag2, frag1] must sort for scoring, preserve
            # original return order [frag2_w, frag1_w], and produce identical weights to full!
            data_frag = guided_frag.process_samples([frag2, frag1])
            w_frag = np.concatenate(
                [data_frag["guidance_weights"][1], data_frag["guidance_weights"][0]], axis=0
            )
            self.assertTrue(np.allclose(w_full, w_frag, atol=1e-6))
            # Cache must be cleanly evicted after explicit episode_terminated=True
            self.assertEqual(len(guided_frag._episode_router_cache), 0)

            # B7 regression: interleaved cutoffs from 2 concurrent live episodes across calls
            # must persist without silent eviction, and breaching max_live_episodes=1 fails fast.
            ep_a_1 = copy.deepcopy(frag1)
            ep_a_2 = copy.deepcopy(frag2)
            ep_b_1 = copy.deepcopy(frag1)
            ep_b_2 = copy.deepcopy(frag2)
            ep_a_1["env_infos"]["episode_uid"][:] = 1001
            ep_a_2["env_infos"]["episode_uid"][:] = 1001
            ep_b_1["env_infos"]["episode_uid"][:] = 2002
            ep_b_2["env_infos"]["episode_uid"][:] = 2002

            d1 = guided_frag.process_samples([ep_a_1, ep_b_1])
            self.assertEqual(len(guided_frag._episode_router_cache), 2)
            d2 = guided_frag.process_samples([ep_b_2, ep_a_2])
            self.assertEqual(len(guided_frag._episode_router_cache), 0)
            wa = np.concatenate([d1["guidance_weights"][0], d2["guidance_weights"][1]], axis=0)
            wb = np.concatenate([d1["guidance_weights"][1], d2["guidance_weights"][0]], axis=0)
            self.assertTrue(np.allclose(wa, w_full, atol=1e-6))
            self.assertTrue(np.allclose(wb, w_full, atol=1e-6))

            guided_frag.max_live_episodes = 1
            with self.assertRaises(RuntimeError):
                guided_frag.process_samples([ep_a_1, ep_b_1])
        finally:
            env.close()


class TestGateEvaluatorFixtures(unittest.TestCase):
    def test_exact_distinct_directional_skill_count_regression(self):
        # B5 regression: -40 deg (len 3), 0 deg (len 5, largest!), +40 deg (len 3).
        # Greedy picks 0 deg alone (count 1), but {-40, +40} are 80 deg >= 60 deg apart (count 2)!
        def _mk(deg, mag):
            rad = np.deg2rad(deg)
            return {
                "repeatable_directional_locomotion": True,
                "mean_end_displacement_xy_m": [mag * np.cos(rad), mag * np.sin(rad)],
            }

        summaries = [_mk(-40.0, 3.0), _mk(0.0, 5.0), _mk(40.0, 3.0)]
        movers, pairs, count = _count_distinct_directional_skills(summaries, 60.0)
        self.assertEqual(movers, [0, 1, 2])
        self.assertEqual(pairs, [[0, 2]])
        self.assertEqual(count, 2)

    def test_gate2_human_audit_path_and_invalid_metric_guards(self):
        # B3/B4/B12 regressions:
        # 1) build_locked_audit_dataset rejects nominal-only human JSONL
        # 2) build_locked_audit_dataset accepts target-involving human JSONL
        # 3) run_gate2_diagnostics preference_kendall_tau_active follows human labels even when
        #    opposing quality_score (B12)
        # 4) judge_gate2 validates split labels, target presence, digest match, probe_ran, and counts
        pkg = _make_dummy_package(
            active_phases={"idle": True, "startup": True, "steady": True, "transition": True, "stop": False}
        )
        pkg.package_sha256 = "c" * 64
        cfg = PhaseRuleConfig()
        proxy_audit = build_locked_audit_dataset(
            SOURCE_DIR, ("quad_target_long_light",), cfg
        )
        proxy_diag = run_gate2_diagnostics(
            pkg,
            proxy_audit["windows"],
            proxy_audit["bt_pairs"],
            split_label="locked_target_audit",
            preference_source=proxy_audit["preference_source"],
        )
        sv_proxy = dict(proxy_diag, split_label="source_val")
        self.assertEqual(
            judge_gate2(sv_proxy, proxy_diag)["status"], STATUS_NOT_EVALUATED
        )

        # Separate nominal vs target steady windows
        nom_steady = [
            w for w in proxy_audit["windows"]
            if w.phase_idx == PHASE_TO_IDX["steady"] and w.embodiment_name == "quad_nominal"
        ]
        tgt_steady = [
            w for w in proxy_audit["windows"]
            if w.phase_idx == PHASE_TO_IDX["steady"] and w.embodiment_name == "quad_target_long_light"
        ]
        self.assertGreaterEqual(len(nom_steady), 4)
        self.assertGreaterEqual(len(tgt_steady), 4)

        with tempfile.TemporaryDirectory() as td:
            # Nominal-only human JSONL MUST be rejected in locked_target_audit (B3)
            nom_path = Path(td) / "nominal_only.jsonl"
            nom_path.write_text(
                json.dumps(
                    {
                        "window_a_id": nom_steady[0].window_id,
                        "window_b_id": nom_steady[1].window_id,
                        "phase": "steady",
                        "label": 1.0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                build_locked_audit_dataset(
                    SOURCE_DIR,
                    ("quad_target_long_light",),
                    cfg,
                    human_audit_preferences_jsonl=nom_path,
                )

            # Target-involving human JSONL succeeds and drives Gate 2 tau from human evidence (B3 + B12)
            jpath = Path(td) / "human_audit.jsonl"
            rows = []
            # Create pairs aligned with model utilities vs inverted to verify B12 directly
            with torch.no_grad():
                from hierarchical_dodont.preferences import encode_windows_frozen
                h_all = encode_windows_frozen(pkg.manifold, proxy_audit["windows"], pkg.normalizer, torch.device("cpu"))
                u_steady = pkg.experts.window_utilities(h_all)["phase_scores"][:, PHASE_TO_IDX["steady"]].numpy()

            tgt_indices = [
                i for i, w in enumerate(proxy_audit["windows"])
                if w.phase_idx == PHASE_TO_IDX["steady"] and w.embodiment_name == "quad_target_long_light"
            ]
            # Sort by quality_score ascending, label strictly OPPOSING quality_score AND agreeing with model
            anti_pairs = []
            for a_i, b_i in zip(tgt_indices[:8:2], tgt_indices[1:8:2]):
                # Label = 1 iff model prefers a_i over b_i (so model achieves tau = +1.0)
                lbl = 1.0 if u_steady[a_i] >= u_steady[b_i] else 0.0
                rows.append(
                    json.dumps(
                        {
                            "window_a_id": proxy_audit["windows"][a_i].window_id,
                            "window_b_id": proxy_audit["windows"][b_i].window_id,
                            "phase": "steady",
                            "label": lbl,
                        }
                    )
                )
                anti_pairs.append(
                    PreferencePair(idx_a=a_i, idx_b=b_i, phase_idx=PHASE_TO_IDX["steady"], label=1.0 - lbl, preference_source="human_jsonl")
                )
            jpath.write_text("\n".join(rows) + "\n", encoding="utf-8")
            human_audit = build_locked_audit_dataset(
                SOURCE_DIR,
                ("quad_target_long_light",),
                cfg,
                human_audit_preferences_jsonl=jpath,
            )
            self.assertEqual(human_audit["preference_source"], "human_jsonl")
            human_diag = run_gate2_diagnostics(
                pkg,
                human_audit["windows"],
                human_audit["bt_pairs"],
                split_label="locked_target_audit",
                preference_source="human_jsonl",
            )
            # Flipping human labels flips preference_kendall_tau_active from +1 to -1 while
            # proxy_kinematic_kendall_tau_active stays unchanged! (B12)
            flipped_diag = run_gate2_diagnostics(
                pkg,
                human_audit["windows"],
                anti_pairs,
                split_label="locked_target_audit",
                preference_source="human_jsonl",
            )
            self.assertAlmostEqual(human_diag["preference_kendall_tau_active"], 1.0, places=6)
            self.assertAlmostEqual(flipped_diag["preference_kendall_tau_active"], -1.0, places=6)
            self.assertEqual(
                human_diag["proxy_kinematic_kendall_tau_active"],
                flipped_diag["proxy_kinematic_kendall_tau_active"],
            )

        # B4 regression: unrun embodiment probe returns probe_ran=False, probe_test_acc=None
        tiny_probe = _embodiment_leakage_probe(
            np.zeros((2, 24), dtype=np.float32),
            proxy_audit["windows"][:2],
        )
        self.assertFalse(tiny_probe["probe_ran"])
        self.assertIsNone(tiny_probe["probe_test_acc"])

        # B3/B4 judge_gate2 guards:
        good_sv = {
            "split_label": "source_val",
            "package_sha256": "c" * 64,
            "preference_source": "human_jsonl",
            "embodiments_present": ["quad_nominal", "quad_heavy_source"],
            "retrieval": {"num_queries": 100, "chance_top1": 0.33, "top1_phase_acc": 0.85},
            "frozen_phase_acc": 0.85,
            "preference_pair_acc_active": 0.82,
            "preference_kendall_tau_active": 0.60,
            "per_phase_preference": {"steady": {"active": True, "non_tie_pairs": 50}},
            "embodiment_leakage_probe": {"num_embodiments": 2, "embodiments": ["quad_nominal", "quad_heavy_source"], "probe_ran": True, "probe_test_acc": 0.55},
        }
        good_lt = copy.deepcopy(good_sv)
        good_lt["split_label"] = "locked_target_audit"
        good_lt["embodiments_present"] = ["quad_nominal", "quad_target_long_light"]
        good_lt["embodiment_leakage_probe"]["embodiments"] = ["quad_nominal", "quad_target_long_light"]

        # Valid pair passes
        self.assertEqual(judge_gate2(good_sv, good_lt, expected_package_sha256="c" * 64)["status"], STATUS_PASSED)
        # Same source_val in both slots rejected (B3)
        self.assertEqual(judge_gate2(good_sv, good_sv)["status"], STATUS_NOT_EVALUATED)
        # Digest mismatch -> FAILED (B3)
        bad_sha_lt = copy.deepcopy(good_lt)
        bad_sha_lt["package_sha256"] = "d" * 64
        self.assertEqual(judge_gate2(good_sv, bad_sha_lt, expected_package_sha256="c" * 64)["status"], STATUS_FAILED)
        # Missing num_queries, missing per_phase_preference, probe_ran=False, NaN -> NOT_EVALUATED (B4)
        no_q = copy.deepcopy(good_sv)
        del no_q["retrieval"]["num_queries"]
        self.assertEqual(judge_gate2(no_q, good_lt)["status"], STATUS_NOT_EVALUATED)
        unrun_p = copy.deepcopy(good_sv)
        unrun_p["embodiment_leakage_probe"]["probe_ran"] = False
        self.assertEqual(judge_gate2(unrun_p, good_lt)["status"], STATUS_NOT_EVALUATED)
        nan_diag = copy.deepcopy(good_sv)
        nan_diag["preference_pair_acc_active"] = float("nan")
        self.assertEqual(judge_gate2(nan_diag, good_lt)["status"], STATUS_NOT_EVALUATED)
        missing_diag = {"split_label": "source_val", "preference_source": "human_jsonl"}
        self.assertEqual(judge_gate2(missing_diag, good_lt)["status"], STATUS_NOT_EVALUATED)

    def test_gate_evaluator_passed_failed_and_not_evaluated(self):
        proto = locked_protocol_dict()
        off_proto = dict(proto, steps=40, matches_locked_protocol=False)
        short_horizon_proto = dict(proto, all_rollouts_complete_horizon=False, matches_locked_protocol=False)

        def _mk_run(seed, measured_steps, ev_dict, emb, mode, ckpt_sha=None, configured_steps=None, **extra):
            sha = ckpt_sha or ("f{:063x}".format(seed + abs(hash((emb, mode))) % 10000))
            ev = dict(ev_dict, embodiment=emb, checkpoint_sha256=sha, protocol=extra.pop("protocol_override", proto))
            return dict(
                seed=seed,
                embodiment=emb,
                guidance_mode=mode,
                configured_max_env_steps=configured_steps if configured_steps is not None else measured_steps,
                measured_train_transitions=measured_steps,
                total_env_steps=measured_steps,
                latest_checkpoint_sha256=sha,
                checkpoint_sha256s={"option_policy_last.pt": sha},
                eval=ev,
                **extra,
            )

        # Gate 1 checks (including B2 swapped eval / wrong mode / incomplete horizon & B10 short measured budget)
        smoke_m = [_mk_run(0, 1600, {"mean_upright_fraction_final_half": 0.4, "one_meter_bins_visited": 10}, "quad_nominal", "metra")]
        smoke_d = [_mk_run(0, 1600, {"mean_upright_fraction_final_half": 0.85, "one_meter_bins_visited": 10}, "quad_nominal", "dodont")]
        self.assertEqual(judge_gate1(smoke_m, smoke_d)["status"], STATUS_NOT_EVALUATED)

        full_m = [_mk_run(s, 1_000_000, {"mean_upright_fraction_final_half": 0.4, "one_meter_bins_visited": 20}, "quad_nominal", "metra") for s in (0, 1, 2)]
        full_d_pass = [_mk_run(s, 1_000_000, {"mean_upright_fraction_final_half": 0.85, "one_meter_bins_visited": 18}, "quad_nominal", "dodont") for s in (0, 1, 2)]
        full_d_fail = [_mk_run(s, 1_000_000, {"mean_upright_fraction_final_half": 0.42, "one_meter_bins_visited": 5}, "quad_nominal", "dodont") for s in (0, 1, 2)]
        dup_d = [_mk_run(0, 1_000_000, {"mean_upright_fraction_final_half": 0.85, "one_meter_bins_visited": 18}, "quad_nominal", "dodont") for _ in range(3)]
        off_d = [_mk_run(s, 1_000_000, {"mean_upright_fraction_final_half": 0.85, "one_meter_bins_visited": 18}, "quad_nominal", "dodont", protocol_override=off_proto) for s in (0, 1, 2)]
        inc_d = [_mk_run(s, 1_000_000, {"mean_upright_fraction_final_half": 0.85, "one_meter_bins_visited": 18}, "quad_nominal", "dodont", protocol_override=short_horizon_proto) for s in (0, 1, 2)]
        # B10 regression: configured=1M, measured=500k -> NOT_EVALUATED
        under_d = [_mk_run(s, 500_000, {"mean_upright_fraction_final_half": 0.85, "one_meter_bins_visited": 18}, "quad_nominal", "dodont", configured_steps=1_000_000) for s in (0, 1, 2)]

        self.assertEqual(judge_gate1(full_m, dup_d)["status"], STATUS_NOT_EVALUATED)
        self.assertEqual(judge_gate1(full_m, off_d)["status"], STATUS_NOT_EVALUATED)
        self.assertEqual(judge_gate1(full_m, inc_d)["status"], STATUS_NOT_EVALUATED)
        self.assertEqual(judge_gate1(full_m, under_d)["status"], STATUS_NOT_EVALUATED)
        self.assertEqual(judge_gate1(full_m, full_d_pass)["status"], STATUS_PASSED)
        self.assertEqual(judge_gate1(full_m, full_d_fail)["status"], STATUS_FAILED)

        # Gate 3 & Gate 4 checks (B2 swapped evals, B11 missing routing evidence)
        digest = "a" * 64
        runs_pass = {}
        runs_smoke = {}
        runs_dup = {}
        runs_bad_hash = {}
        runs_swapped_eval = {}
        runs_missing_routing = {}
        for emb in ONLINE_TARGET_EMBODIMENTS:
            m_eval = {"mean_upright_fraction_final_half": 0.50, "distinct_stable_skill_count": 1, "one_meter_bins_visited": 15, "fall_rate": 0.40, "startup_steady_attainment": 0.30, "energy_proxy": 0.50}
            h_eval = {"mean_upright_fraction_final_half": 0.85, "distinct_stable_skill_count": 3, "one_meter_bins_visited": 16, "fall_rate": 0.10, "startup_steady_attainment": 0.75, "energy_proxy": 0.55}
            runs_pass[emb] = {
                "metra": [_mk_run(s, 1_000_000, m_eval, emb, "metra") for s in (0, 1, 2)],
                "hierarchical_dodont": [_mk_run(s, 1_000_000, h_eval, emb, "hierarchical_dodont", preference_source="human_jsonl", digest_pinned=True, package_sha256=digest, measured_routed_transitions=1_000_000, measured_fallback_transitions=200_000, fallback_rate=0.2) for s in (0, 1, 2)],
            }
            runs_smoke[emb] = {
                "metra": [_mk_run(0, 1600, m_eval, emb, "metra")],
                "hierarchical_dodont": [_mk_run(0, 1600, h_eval, emb, "hierarchical_dodont", preference_source="proxy_kinematic_v1", digest_pinned=True, package_sha256=digest, measured_routed_transitions=1600, measured_fallback_transitions=320, fallback_rate=0.2)],
            }
            runs_dup[emb] = {
                "metra": [_mk_run(0, 1_000_000, m_eval, emb, "metra") for _ in range(3)],
                "hierarchical_dodont": [_mk_run(0, 1_000_000, h_eval, emb, "hierarchical_dodont", preference_source="human_jsonl", digest_pinned=True, package_sha256=digest, measured_routed_transitions=1_000_000, measured_fallback_transitions=200_000, fallback_rate=0.2) for _ in range(3)],
            }
            runs_bad_hash[emb] = {
                "metra": [_mk_run(s, 1_000_000, m_eval, emb, "metra") for s in (0, 1, 2)],
                "hierarchical_dodont": [_mk_run(s, 1_000_000, h_eval, emb, "hierarchical_dodont", preference_source="human_jsonl", digest_pinned=True, package_sha256="b" * 64, measured_routed_transitions=1_000_000, measured_fallback_transitions=200_000, fallback_rate=0.2) for s in (0, 1, 2)],
            }
            # B2 regression: attach quad_nominal eval onto target manifest -> MUST NOT PASS!
            swapped = copy.deepcopy(runs_pass[emb])
            swapped["hierarchical_dodont"][0]["eval"] = copy.deepcopy(full_d_pass[0]["eval"])
            runs_swapped_eval[emb] = swapped
            # B11 regression: missing fallback_rate / routing counts -> NOT_EVALUATED (not FAILED!)
            no_rt = copy.deepcopy(runs_pass[emb])
            for r in no_rt["hierarchical_dodont"]:
                r.pop("fallback_rate", None)
                r.pop("measured_routed_transitions", None)
                r.pop("measured_fallback_transitions", None)
            runs_missing_routing[emb] = no_rt

        self.assertEqual(judge_gate3(runs_smoke, digest)["status"], STATUS_NOT_EVALUATED)
        self.assertEqual(judge_gate3(runs_dup, digest)["status"], STATUS_NOT_EVALUATED)
        self.assertEqual(judge_gate3(runs_swapped_eval, digest)["status"], STATUS_NOT_EVALUATED)
        self.assertEqual(judge_gate3(runs_missing_routing, digest)["status"], STATUS_NOT_EVALUATED)
        self.assertEqual(judge_gate3(runs_bad_hash, digest)["status"], STATUS_FAILED)
        self.assertEqual(judge_gate3(runs_pass, digest)["status"], STATUS_PASSED)

        self.assertEqual(judge_gate4(runs_smoke)["status"], STATUS_NOT_EVALUATED)
        self.assertEqual(judge_gate4(runs_dup)["status"], STATUS_NOT_EVALUATED)
        self.assertEqual(judge_gate4(runs_swapped_eval)["status"], STATUS_NOT_EVALUATED)
        self.assertEqual(judge_gate4(runs_pass)["status"], STATUS_PASSED)


if __name__ == "__main__":
    unittest.main()
