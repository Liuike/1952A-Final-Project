"""Focused Python 3.8 contract tests for the V-JEPA scorer and its sidecar IPC."""

from pathlib import Path
import os
import struct
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_PACKAGE_PARENT = _THIS_DIR.parents[1]
_METRA_DIR = _PACKAGE_PARENT.parent.parent / "Project Idea-code" / "METRA"
for _path in (_PACKAGE_PARENT, _METRA_DIR, _METRA_DIR / "garaged" / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from hierarchical_dodont.vjepa_scorer import (  # noqa: E402
    VJEPASidecarClient,
    VJEPA_C_GRID,
    VJEPA_MODEL_ID,
    VJEPA_MODEL_REVISION,
    _fit_params,
    _select_c,
    build_causal_16frame_indices,
    build_causal_16frame_offsets,
    score_vjepa_clips,
)
from hierarchical_dodont.dino_scorer import fuse_posture_and_motion  # noqa: E402


_TEST_MODEL_SHA256 = "a" * 64


class _ArrayFeatureClient(object):
    """Deterministic stand-in whose features depend only on the submitted clip."""

    def extract(self, clips):
        batch = np.asarray(clips, dtype=np.uint8)
        signal = batch.astype(np.float32).mean(axis=(1, 2, 3, 4)) / 255.0
        z_st = np.zeros((len(batch), 1024), dtype=np.float32)
        x_mo = np.zeros((len(batch), 3076), dtype=np.float32)
        z_st[:, 0] = signal
        x_mo[:, 0] = signal
        return {
            "center_gauss": (z_st, x_mo),
            "uniform": (z_st.copy(), x_mo.copy()),
        }

    model_sha256 = _TEST_MODEL_SHA256
    max_batch = 16


class _ArrayFeatureHead(object):
    """Small duck-typed head for exercising the normal clip-scoring path."""

    model_sha256 = _TEST_MODEL_SHA256

    def score_features(self, pool, z_st, x_mo):
        del pool
        s_static = 2.0 * z_st[:, 0] - 1.0
        s_motion = 2.0 * x_mo[:, 0] - 1.0
        fused = fuse_posture_and_motion(
            s_static,
            s_motion,
            static_mean=0.0,
            static_std=1.0,
            motion_mean=0.0,
            motion_std=1.0,
            squash_temp=1.5,
            gate_mode="neg_only",
        )[0]
        return fused, s_static.astype(np.float32), s_motion.astype(np.float32)


def _write_fake_sidecar(directory, mode="good"):
    """Write a protocol-compatible child process for IPC failure-path tests."""
    script = textwrap.dedent(
        """
        import json
        import struct
        import sys
        import time

        MODE = @MODE@
        MODEL_SHA = @DIGEST@

        def read_exact(stream, size):
            chunks = []
            remaining = size
            while remaining:
                chunk = stream.read(remaining)
                if not chunk:
                    raise EOFError("short read")
                chunks.append(chunk)
                remaining -= len(chunk)
            return b"".join(chunks)

        def send(message, payload=b""):
            message["payload_nbytes"] = len(payload)
            encoded = json.dumps(message, separators=(",", ":")).encode("utf-8")
            sys.stdout.buffer.write(struct.pack("<I", len(encoded)))
            sys.stdout.buffer.write(encoded)
            sys.stdout.buffer.write(payload)
            sys.stdout.buffer.flush()

        while True:
            try:
                header_size = struct.unpack("<I", read_exact(sys.stdin.buffer, 4))[0]
                request = json.loads(read_exact(sys.stdin.buffer, header_size).decode("utf-8"))
                payload = read_exact(sys.stdin.buffer, int(request.get("payload_nbytes", 0)))
            except EOFError:
                break

            request_id = request.get("id")
            if request.get("op") == "shutdown":
                send({"id": request_id, "ok": True, "op": "shutdown"})
                break
            if request.get("op") == "ping":
                digest = "b" * 64 if MODE == "digest" else MODEL_SHA
                send({
                    "id": request_id,
                    "ok": True,
                    "op": "pong",
                    "model_sha256": digest,
                    "model_revision": "b3c1679b7c34d3255ef3547f27c7b226aefab26f",
                    "device": "cuda:0",
                    "dtype": "float16",
                    "input_shape": [16, 128, 128, 3],
                    "max_batch": 16,
                    "internal_batch": 4,
                })
                continue
            if request.get("op") != "extract":
                send({"id": request_id, "ok": False, "op": "error",
                      "error": {"type": "ValueError", "message": "unknown op"}})
                continue

            if MODE == "crash":
                sys.exit(7)
            if MODE == "timeout":
                time.sleep(5.0)

            batch_size = int(request["shape"][0])
            specs = [
                ("center_gauss.z_st", [batch_size, 1024]),
                ("center_gauss.x_mo", [batch_size, 3076]),
                ("uniform.z_st", [batch_size, 1024]),
                ("uniform.x_mo", [batch_size, 3076]),
            ]
            if MODE == "shape":
                specs[0] = (specs[0][0], [batch_size, 1023])
            values = []
            signal = (float(sum(bytearray(payload))) / max(1, len(payload))) / 255.0
            for array_index, (_name, shape) in enumerate(specs):
                count = 1
                for dimension in shape:
                    count *= dimension
                row = [signal if value_index == 0 else 0.0 for value_index in range(count)]
                if MODE == "nan" and array_index == 0:
                    row[0] = float("nan")
                values.extend(row)
            raw = b"".join(struct.pack("<f", value) for value in values)
            response_id = str(request_id) + "-wrong" if MODE == "request_id" else request_id
            send({
                "id": response_id,
                "ok": True,
                "op": "extract",
                "model_sha256": MODEL_SHA,
                "arrays": [
                    {"name": name, "shape": shape, "dtype": "<f4"}
                    for name, shape in specs
                ],
            }, raw)
        """
    ).replace("@MODE@", repr(mode)).replace("@DIGEST@", repr(_TEST_MODEL_SHA256))
    sidecar_path = Path(directory) / "fake_vjepa_sidecar.py"
    sidecar_path.write_text(script, encoding="utf-8")
    return sidecar_path


class TestCausalSampling(unittest.TestCase):
    def test_exact_offsets_at_25_and_50_hz(self):
        self.assertEqual(
            build_causal_16frame_offsets(25).tolist(),
            [38, 35, 33, 30, 28, 25, 23, 20, 18, 15, 13, 10, 8, 5, 3, 0],
        )
        self.assertEqual(
            build_causal_16frame_offsets(50).tolist(),
            [75, 70, 65, 60, 55, 50, 45, 40, 35, 30, 25, 20, 15, 10, 5, 0],
        )

    def test_nonzero_time_origin_and_first_warmup_boundary(self):
        fps_int = 25
        timestamps = 6.4 + np.arange(150, dtype=np.float64) / fps_int
        relative_anchors = np.rint((timestamps[[37, 38, 149]] - timestamps[0]) * fps_int)
        self.assertEqual(relative_anchors.tolist(), [37.0, 38.0, 149.0])
        with self.assertRaises((ValueError, IndexError)):
            build_causal_16frame_indices(150, [int(relative_anchors[0])], fps_int)
        indices = build_causal_16frame_indices(
            150, [int(relative_anchors[1]), int(relative_anchors[2])], fps_int
        )
        expected_offsets = np.asarray(build_causal_16frame_offsets(fps_int), dtype=np.int64)
        np.testing.assert_array_equal(indices[0], 38 - expected_offsets)
        np.testing.assert_array_equal(indices[1], 149 - expected_offsets)
        self.assertTrue(np.all((indices >= 0) & (indices <= np.asarray([38, 149])[:, None])))

        # The source timeline itself begins at a nonzero global frame index.
        global_origin_frame = 160
        global_indices = indices + global_origin_frame
        self.assertEqual(int(global_indices[0, 0]), global_origin_frame)
        self.assertEqual(int(global_indices[0, -1]), global_origin_frame + 38)

    def test_50_hz_anchor_and_invalid_bounds(self):
        indices = build_causal_16frame_indices(100, [75, 99], 50)
        self.assertEqual(int(indices[0, 0]), 0)
        self.assertEqual(int(indices[0, -1]), 75)
        self.assertTrue(np.all(indices[1] <= 99))
        with self.assertRaises((ValueError, IndexError)):
            build_causal_16frame_indices(100, [74], 50)
        with self.assertRaises((ValueError, IndexError)):
            build_causal_16frame_indices(100, [100], 50)


class TestNegOnlyFusion(unittest.TestCase):
    def test_scores_are_bounded_and_positive_motion_is_gated_by_posture(self):
        static = np.asarray([-100.0, -2.0, 0.0, 2.0, 100.0], dtype=np.float32)
        motion = np.asarray([100.0, 100.0, -100.0, 100.0, 100.0], dtype=np.float32)
        score, probability, u_static, u_motion, gated_motion = fuse_posture_and_motion(
            static,
            motion,
            static_mean=0.0,
            static_std=1.0,
            motion_mean=0.0,
            motion_std=1.0,
            squash_temp=1.5,
            gate_mode="neg_only",
        )
        self.assertTrue(np.all(np.isfinite(score)))
        self.assertTrue(np.all((-1.0 <= score) & (score <= 1.0)))
        self.assertTrue(np.all((0.0 <= probability) & (probability <= 1.0)))
        self.assertTrue(np.all((-1.0 <= u_static) & (u_static <= 1.0)))
        self.assertTrue(np.all((-1.0 <= u_motion) & (u_motion <= 1.0)))
        self.assertTrue(np.all((-1.0 <= gated_motion) & (gated_motion <= 1.0)))
        self.assertLessEqual(float(gated_motion[0]), 1e-6)
        self.assertLess(float(gated_motion[1]), float(u_motion[1]))
        self.assertAlmostEqual(float(gated_motion[3]), float(u_motion[3]), places=6)
        self.assertLessEqual(float(gated_motion[2]), 0.0)


class TestCausalClipScores(unittest.TestCase):
    def test_mutating_frames_after_every_anchor_preserves_indices_and_all_scores(self):
        frame_count = 160
        timeline = np.empty((frame_count, 64, 64, 3), dtype=np.uint8)
        for frame_index in range(frame_count):
            timeline[frame_index].fill(frame_index)
        anchors = [38, 90, 130]
        indices = build_causal_16frame_indices(frame_count, anchors, 25)
        clips = timeline[indices]

        changed_timeline = timeline.copy()
        changed_timeline[131:] = 255
        changed_indices = build_causal_16frame_indices(frame_count, anchors, 25)
        changed_clips = changed_timeline[changed_indices]
        np.testing.assert_array_equal(indices, changed_indices)

        client = _ArrayFeatureClient()
        head = _ArrayFeatureHead()
        scores = score_vjepa_clips(client, head, clips, batch_size=2)
        changed_scores = score_vjepa_clips(client, head, changed_clips, batch_size=2)
        expected_keys = (
            "vjepa_v2_full",
            "vjepa_v2_static",
            "vjepa_v2_motion",
            "vjepa_v2_uniform_full",
            "vjepa_v2_uniform_static",
            "vjepa_v2_uniform_motion",
        )
        self.assertEqual(set(scores), set(expected_keys))
        for key in expected_keys:
            self.assertEqual(scores[key].dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(scores[key])))
            self.assertTrue(np.all((-1.0 <= scores[key]) & (scores[key] <= 1.0)))
            np.testing.assert_array_equal(scores[key], changed_scores[key])


class TestNestedCVLeakage(unittest.TestCase):
    def test_held_pair_perturbation_does_not_change_selection_or_outer_fit(self):
        rng = np.random.RandomState(29)
        labels = np.asarray([0, 1] * 4, dtype=np.int64)
        fold_ids = np.repeat(np.arange(4, dtype=np.int64), 2)
        z_views = rng.normal(size=(6, len(labels), 1024)).astype(np.float32)
        x_mo = rng.normal(size=(len(labels), 3076)).astype(np.float32)
        held_pair = fold_ids == 0
        outer_train = ~held_pair
        eligible_folds = np.unique(fold_ids[outer_train])

        changed_labels = labels.copy()
        changed_labels[held_pair] = 1 - changed_labels[held_pair]
        changed_z_views = z_views.copy()
        changed_z_views[:, held_pair] += 1000.0
        changed_x_mo = x_mo.copy()
        changed_x_mo[held_pair] -= 1000.0

        selected_c, _ = _select_c(z_views, x_mo, labels, fold_ids, eligible_folds)
        changed_c, _ = _select_c(
            changed_z_views, changed_x_mo, changed_labels, fold_ids, eligible_folds
        )
        self.assertIn(selected_c, VJEPA_C_GRID)
        self.assertEqual(selected_c, changed_c)

        params = _fit_params(z_views, x_mo, labels, outer_train, selected_c)
        changed_params = _fit_params(
            changed_z_views, changed_x_mo, changed_labels, outer_train, changed_c
        )
        self.assertEqual(set(params), set(changed_params))
        for name, value in params.items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(value, changed_params[name])
            else:
                self.assertEqual(value, changed_params[name])


class TestSidecarIPC(unittest.TestCase):
    def _client(self, sidecar_path, timeout=2.0):
        return VJEPASidecarClient(
            vjepa_python=sys.executable,
            expected_model_sha256=_TEST_MODEL_SHA256,
            sidecar_script=sidecar_path,
            timeout=timeout,
        )

    def _sample_clips(self):
        return np.zeros((1, 16, 128, 128, 3), dtype=np.uint8)

    def test_happy_path_and_request_ids(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            client = self._client(_write_fake_sidecar(temp_dir))
            with client:
                features = client.extract(self._sample_clips())
            self.assertEqual(set(features), {"center_gauss", "uniform"})
            for pool in ("center_gauss", "uniform"):
                z_st, x_mo = features[pool]
                self.assertEqual(z_st.shape, (1, 1024))
                self.assertEqual(x_mo.shape, (1, 3076))
                self.assertEqual(z_st.dtype, np.float32)
                self.assertEqual(x_mo.dtype, np.float32)
                self.assertTrue(np.all(np.isfinite(z_st)))
                self.assertTrue(np.all(np.isfinite(x_mo)))

    def test_digest_shape_nan_request_id_crash_and_timeout_fail_closed(self):
        failing_modes = (
            ("digest", 2.0, "enter"),
            ("shape", 2.0, "extract"),
            ("nan", 2.0, "extract"),
            ("request_id", 2.0, "extract"),
            ("crash", 2.0, "extract"),
            ("timeout", 1.0, "extract"),
        )
        for mode, timeout, failure_stage in failing_modes:
            with self.subTest(mode=mode):
                with tempfile.TemporaryDirectory() as temp_dir:
                    client = self._client(_write_fake_sidecar(temp_dir, mode), timeout=timeout)
                    with self.assertRaises(Exception):
                        with client:
                            if failure_stage == "extract":
                                client.extract(self._sample_clips())

    def test_interpreter_symlink_path_is_not_dereferenced(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            target_python = root / "actual_python.exe"
            linked_python = root / "venv" / "Scripts" / "python.exe"
            target_python.write_bytes(b"python executable placeholder")
            linked_python.parent.mkdir(parents=True)
            try:
                linked_python.symlink_to(target_python)
            except (OSError, NotImplementedError) as exc:
                self.skipTest("symlink creation is unavailable: {}".format(exc))

            client = VJEPASidecarClient(
                linked_python, expected_model_sha256=_TEST_MODEL_SHA256
            )
            self.assertEqual(client._command[0], os.path.abspath(str(linked_python)))
            self.assertNotEqual(client._command[0], str(target_python.resolve()))

    def test_default_model_snapshot_uses_hf_home_when_set(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            hf_home = Path(temp_dir) / "custom_hf_home"
            interpreter = Path(temp_dir) / "venv" / "Scripts" / "python.exe"
            with mock.patch.dict(os.environ, {"HF_HOME": str(hf_home)}):
                client = VJEPASidecarClient(
                    interpreter, expected_model_sha256=_TEST_MODEL_SHA256
                )

            model_dir = Path(client._command[client._command.index("--model-dir") + 1])
            expected_model_dir = (
                hf_home / "hub"
                / ("models--" + VJEPA_MODEL_ID.replace("/", "--"))
                / "snapshots" / VJEPA_MODEL_REVISION
            )
            self.assertEqual(model_dir, expected_model_dir)


if __name__ == "__main__":
    unittest.main()
