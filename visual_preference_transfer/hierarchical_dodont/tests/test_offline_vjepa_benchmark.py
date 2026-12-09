"""Focused tests for the frozen-anchor V-JEPA offline benchmark protocol."""

from pathlib import Path
from hashlib import sha256
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

_TESTS_DIR = Path(__file__).resolve().parent
_PACKAGE_PARENT = _TESTS_DIR.parents[1]
_METRA_DIR = _PACKAGE_PARENT.parent.parent / "Project Idea-code" / "METRA"
for _path in (_PACKAGE_PARENT, _METRA_DIR, _METRA_DIR / "garaged" / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from hierarchical_dodont.offline_scorer_benchmark import (  # noqa: E402
    _exclusive_output_lock,
    _greedy_match_speed_candidates,
    _publish_report_and_figure,
    _quad_matched_anchor_grid,
    load_verified_clip_prototypes,
)
from hierarchical_dodont.benchmark_manifest import (  # noqa: E402
    resolve_published_benchmark_artifacts,
)
from hierarchical_dodont import offline_scorer_benchmark as benchmark_module  # noqa: E402
from hierarchical_dodont import generate_poster_figures as poster_module  # noqa: E402
try:
    from hierarchical_dodont import build_slide_deck as slide_module  # noqa: E402
except ModuleNotFoundError:
    slide_module = None


class TestOfflineVJEPAAnchorProtocol(unittest.TestCase):
    def test_quad_matched_anchor_grid_maps_crop_to_source_frames(self) -> None:
        crop_anchors = _quad_matched_anchor_grid()
        expected_crop = np.asarray([38, 43, 48, 53, 58, 63, 68, 73, 78, 83, 88, 93, 98])
        expected_source = np.asarray([138, 143, 148, 153, 158, 163, 168, 173, 178, 183, 188, 193, 198])

        np.testing.assert_array_equal(crop_anchors, expected_crop)
        np.testing.assert_array_equal(crop_anchors + 100, expected_source)
        self.assertEqual(len(set(crop_anchors.tolist())), 13)

    def test_speed_matching_is_deterministic_and_one_to_one(self) -> None:
        upright = [
            {"speed_mps": 2.2, "rollout_id": "up", "t": 22},
            {"speed_mps": 2.0, "rollout_id": "up", "t": 20},
            {"speed_mps": 2.1, "rollout_id": "up", "t": 21},
        ]
        flipped = [
            {"speed_mps": 2.2, "rollout_id": "down", "t": 32},
            {"speed_mps": 2.05, "rollout_id": "down", "t": 30},
            {"speed_mps": 1.9, "rollout_id": "down", "t": 29},
        ]

        matches, speed_support = _greedy_match_speed_candidates(upright, flipped)
        permuted_matches, permuted_support = _greedy_match_speed_candidates(
            list(reversed(upright)), list(reversed(flipped))
        )

        self.assertEqual(speed_support, (2.0, 2.2))
        self.assertEqual(permuted_support, speed_support)
        self.assertEqual(
            [(up["t"], down["t"]) for up, down in matches],
            [(20, 30), (21, 32)],
        )
        self.assertEqual(
            [(up["t"], down["t"]) for up, down in permuted_matches],
            [(up["t"], down["t"]) for up, down in matches],
        )
        self.assertEqual(len({down["t"] for _, down in matches}), len(matches))
        self.assertTrue(
            all(abs(up["speed_mps"] - down["speed_mps"]) <= 0.25 for up, down in matches)
        )


class TestOfflineBenchmarkPublication(unittest.TestCase):
    def _write_prototypes(self, path, offset=0.0):
        with open(str(path), "wb") as archive_file:
            np.savez(
                archive_file,
                raw_do=np.asarray([1.0 + offset, 2.0], dtype=np.float32),
                raw_dont=np.asarray([3.0, 4.0], dtype=np.float32),
                jit_do=np.asarray([5.0, 6.0], dtype=np.float32),
                jit_dont=np.asarray([7.0, 8.0], dtype=np.float32),
            )

    def test_verified_clip_prototypes_accept_expected_digest_and_reject_substitution(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            proto_path = Path(temp_dir) / "clip_prototypes.npz"
            self._write_prototypes(proto_path)
            original_digest = sha256(proto_path.read_bytes()).hexdigest()

            prototypes, actual_digest = load_verified_clip_prototypes(
                proto_path, expected_sha256=original_digest
            )
            self.assertEqual(actual_digest, original_digest)
            self.assertEqual(set(prototypes), {"clip_raw", "clip_jitter6"})
            for pair in prototypes.values():
                for values in pair:
                    self.assertEqual(values.ndim, 1)
                    self.assertEqual(values.dtype, np.float32)
                    self.assertTrue(np.all(np.isfinite(values)))

            self._write_prototypes(proto_path, offset=10.0)
            with self.assertRaises(ValueError):
                load_verified_clip_prototypes(proto_path, expected_sha256=original_digest)

    def test_exclusive_output_lock_rejects_conflict_and_releases(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            lock_path = out_dir / ".report.lock"
            with _exclusive_output_lock(out_dir, "report"):
                self.assertTrue(lock_path.is_file())
                metadata = json.loads(lock_path.read_text(encoding="utf-8"))
                self.assertIn("pid", metadata)
                self.assertIn("host", metadata)
                self.assertIn("timestamp", metadata)
                with self.assertRaises(RuntimeError):
                    with _exclusive_output_lock(out_dir, "report"):
                        pass

            self.assertFalse(lock_path.exists())
            with _exclusive_output_lock(out_dir, "report"):
                self.assertTrue(lock_path.is_file())
            self.assertFalse(lock_path.exists())

    def test_report_and_figure_publish_manifest_only_versioned_bundles(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            out_dir = root / "nested"
            report_stem = "report"
            report = {"protocol": {"run": 1}}

            def plot_fn(plot_report, output_path):
                payload = "png-{}".format(plot_report["protocol"]["run"])
                output_path.write_bytes(payload.encode("ascii"))

            manifest_path, first_json, first_fig = _publish_report_and_figure(
                report, out_dir, report_stem, plot_fn
            )
            first_json_bytes = first_json.read_bytes()
            first_fig_bytes = first_fig.read_bytes()
            second_report = {"protocol": {"run": 2}}
            manifest_path, bundle_json, bundle_fig = _publish_report_and_figure(
                second_report, out_dir, report_stem, plot_fn
            )

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest_path, out_dir / "report.manifest.json")
            self.assertEqual(manifest["json"], bundle_json.relative_to(out_dir).as_posix())
            self.assertEqual(manifest["figure"], bundle_fig.relative_to(out_dir).as_posix())
            self.assertEqual(manifest["bundle_dir"], bundle_json.parent.relative_to(out_dir).as_posix())
            self.assertTrue(manifest["json"].startswith("runs/"))
            self.assertTrue(manifest["figure"].startswith("runs/"))
            self.assertTrue(manifest["bundle_dir"].startswith("runs/"))
            resolved_json, resolved_fig = resolve_published_benchmark_artifacts(out_dir, report_stem)
            self.assertEqual((resolved_json, resolved_fig), (bundle_json, bundle_fig))
            self.assertEqual(bundle_json.name, "report.json")
            self.assertEqual(bundle_fig, bundle_json.parent / "figures" / "report.png")
            self.assertEqual(bundle_json.parent.parent, out_dir / "runs")
            self.assertEqual(json.loads(bundle_json.read_text(encoding="utf-8")), second_report)
            self.assertEqual(manifest["json_sha256"], sha256(bundle_json.read_bytes()).hexdigest())
            self.assertEqual(manifest["figure_sha256"], sha256(bundle_fig.read_bytes()).hexdigest())
            self.assertNotEqual(first_json, bundle_json)
            self.assertNotEqual(first_fig, bundle_fig)
            self.assertEqual(first_json.read_bytes(), first_json_bytes)
            self.assertEqual(first_fig.read_bytes(), first_fig_bytes)
            self.assertFalse((out_dir / "report.json").exists())
            self.assertFalse((out_dir / "figures" / "report.png").exists())
            self.assertEqual(
                [path for path in root.rglob("*") if ".staged" in path.name], []
            )

    def test_plot_failure_removes_incomplete_bundle_and_preserves_previous_manifest(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir) / "nested"
            manifest_path = out_dir / "report.manifest.json"

            def plot_fn(plot_report, output_path):
                if plot_report["run"] == "second":
                    raise RuntimeError("injected plot failure")
                payload = "png-{}".format(plot_report["run"])
                output_path.write_bytes(payload.encode("ascii"))

            _, prior_json, prior_fig = _publish_report_and_figure(
                {"run": "first"}, out_dir, "report", plot_fn
            )
            prior_json_bytes = prior_json.read_bytes()
            prior_fig_bytes = prior_fig.read_bytes()
            prior_manifest = manifest_path.read_bytes()
            prior_manifest_data = json.loads(prior_manifest.decode("utf-8"))

            with self.assertRaisesRegex(RuntimeError, "injected plot failure"):
                _publish_report_and_figure({"run": "second"}, out_dir, "report", plot_fn)

            self.assertEqual(manifest_path.read_bytes(), prior_manifest)
            self.assertEqual(
                json.loads(manifest_path.read_text(encoding="utf-8")), prior_manifest_data
            )
            self.assertEqual(prior_json.read_bytes(), prior_json_bytes)
            self.assertEqual(prior_fig.read_bytes(), prior_fig_bytes)
            self.assertEqual(
                list((out_dir / "runs").iterdir()),
                [out_dir / prior_manifest_data["bundle_dir"]],
            )
            self.assertEqual(
                [path for path in out_dir.rglob("*") if ".staged" in path.name], []
            )

    def test_manifest_replace_failure_preserves_previous_publication_and_new_bundle(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir) / "nested"
            manifest_path = out_dir / "report.manifest.json"

            def plot_fn(plot_report, output_path):
                output_path.write_bytes(("png-{}".format(plot_report["run"])).encode("ascii"))

            _, prior_json, prior_fig = _publish_report_and_figure(
                {"run": "first"}, out_dir, "report", plot_fn
            )
            prior_json_bytes = prior_json.read_bytes()
            prior_fig_bytes = prior_fig.read_bytes()
            prior_manifest = manifest_path.read_bytes()
            prior_manifest_data = json.loads(prior_manifest.decode("utf-8"))

            real_replace = benchmark_module.os.replace
            replace_calls = []

            def fail_before_manifest_replace(source, target):
                replace_calls.append((source, target))
                if target == str(manifest_path):
                    raise OSError("injected manifest replacement failure")
                return real_replace(source, target)

            with mock.patch.object(
                benchmark_module.os, "replace", side_effect=fail_before_manifest_replace
            ):
                with self.assertRaisesRegex(OSError, "injected manifest replacement failure"):
                    _publish_report_and_figure({"run": "second"}, out_dir, "report", plot_fn)

            self.assertEqual(len(replace_calls), 1)
            self.assertEqual(manifest_path.read_bytes(), prior_manifest)
            self.assertEqual(
                json.loads(manifest_path.read_text(encoding="utf-8")), prior_manifest_data
            )
            self.assertEqual(prior_json.read_bytes(), prior_json_bytes)
            self.assertEqual(prior_fig.read_bytes(), prior_fig_bytes)
            self.assertEqual(
                sha256(prior_json_bytes).hexdigest(), prior_manifest_data["json_sha256"]
            )
            self.assertEqual(
                sha256(prior_fig_bytes).hexdigest(), prior_manifest_data["figure_sha256"]
            )
            run_dirs = list((out_dir / "runs").iterdir())
            self.assertEqual(len(run_dirs), 2)
            new_bundle = next(
                path for path in run_dirs if path != out_dir / prior_manifest_data["bundle_dir"]
            )
            new_json = new_bundle / "report.json"
            new_fig = new_bundle / "figures" / "report.png"
            self.assertTrue(new_json.is_file())
            self.assertTrue(new_fig.is_file())
            self.assertEqual(
                json.loads(new_json.read_text(encoding="utf-8")), {"run": "second"}
            )
            expected_new_json = (
                json.dumps({"run": "second"}, indent=2, sort_keys=True) + "\n"
            ).encode("utf-8")
            self.assertEqual(
                sha256(new_json.read_bytes()).hexdigest(), sha256(expected_new_json).hexdigest()
            )
            self.assertEqual(new_fig.read_bytes(), b"png-second")
            self.assertEqual(
                sha256(new_fig.read_bytes()).hexdigest(), sha256(b"png-second").hexdigest()
            )
            self.assertEqual(
                [path for path in out_dir.rglob("*") if ".staged" in path.name], []
            )

    def test_exception_after_manifest_replace_keeps_published_bundle(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir) / "nested"
            manifest_path = out_dir / "report.manifest.json"

            def plot_fn(plot_report, output_path):
                output_path.write_bytes(("png-{}".format(plot_report["run"])).encode("ascii"))

            _publish_report_and_figure({"run": "first"}, out_dir, "report", plot_fn)
            real_replace = benchmark_module.os.replace
            replace_calls = []

            def replace_then_raise(source, target):
                replace_calls.append((source, target))
                real_replace(source, target)
                raise RuntimeError("injected post-replace interruption")

            with mock.patch.object(
                benchmark_module.os, "replace", side_effect=replace_then_raise
            ):
                with self.assertRaisesRegex(RuntimeError, "injected post-replace interruption"):
                    _publish_report_and_figure({"run": "second"}, out_dir, "report", plot_fn)

            self.assertEqual(len(replace_calls), 1)
            self.assertEqual(replace_calls[0][1], str(manifest_path))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(
                manifest["bundle_dir"], Path(manifest["json"]).parent.as_posix()
            )
            bundle_json = out_dir / manifest["json"]
            bundle_fig = out_dir / manifest["figure"]
            self.assertTrue(bundle_json.is_file())
            self.assertTrue(bundle_fig.is_file())
            self.assertEqual(
                json.loads(bundle_json.read_text(encoding="utf-8")), {"run": "second"}
            )
            self.assertEqual(
                sha256(bundle_json.read_bytes()).hexdigest(), manifest["json_sha256"]
            )
            self.assertEqual(
                sha256(bundle_fig.read_bytes()).hexdigest(), manifest["figure_sha256"]
            )
            self.assertEqual(
                [path for path in out_dir.rglob("*") if ".staged" in path.name], []
            )

    def test_relative_output_manifest_resolves_after_changing_working_directory(self):
        original_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                root = Path(temp_dir)
                other_dir = root / "other"
                other_dir.mkdir()
                os.chdir(str(root))
                out_dir = Path("rel_results")

                def plot_fn(plot_report, output_path):
                    output_path.write_bytes(b"relative-png")

                _publish_report_and_figure(
                    {"relative": True}, out_dir, "report", plot_fn
                )
                resolved_out_dir = out_dir.resolve()
                manifest = json.loads(
                    (resolved_out_dir / "report.manifest.json").read_text(encoding="utf-8")
                )
                self.assertEqual(manifest["bundle_dir"], Path(manifest["json"]).parent.as_posix())
                self.assertFalse(Path(manifest["json"]).is_absolute())
                self.assertFalse(Path(manifest["figure"]).is_absolute())

                os.chdir(str(other_dir))
                resolved_json, resolved_fig = resolve_published_benchmark_artifacts(
                    resolved_out_dir, "report"
                )
                self.assertEqual(json.loads(resolved_json.read_text(encoding="utf-8")), {"relative": True})
                self.assertEqual(resolved_fig.read_bytes(), b"relative-png")
                self.assertEqual(
                    sha256(resolved_json.read_bytes()).hexdigest(), manifest["json_sha256"]
                )
                self.assertEqual(
                    sha256(resolved_fig.read_bytes()).hexdigest(), manifest["figure_sha256"]
                )
            finally:
                os.chdir(str(original_cwd))

    def test_4scorer_readers_prefer_manifest_and_fall_back_to_flat_snapshot(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir) / "oscar_results"
            flat_json = out_dir / "offline_4scorer_benchmark.json"
            flat_figure = out_dir / "figures" / "offline_4scorer_benchmark.png"
            flat_json.parent.mkdir(parents=True)
            flat_figure.parent.mkdir(parents=True)
            flat_json.write_text('{"source": "stale-flat"}', encoding="utf-8")
            flat_figure.write_bytes(b"stale-flat-figure")

            resolvers = [
                resolve_published_benchmark_artifacts,
                benchmark_module.resolve_published_benchmark_artifacts,
                poster_module.resolve_published_benchmark_artifacts,
            ]
            if slide_module is not None:
                resolvers.append(slide_module.resolve_published_benchmark_artifacts)
            else:
                slide_source = (_TESTS_DIR.parent / "build_slide_deck.py").read_text(encoding="utf-8")
                self.assertIn("resolve_published_benchmark_artifacts", slide_source)
                self.assertIn('"offline_4scorer_benchmark"', slide_source)

            flat_paths = (flat_json, flat_figure)
            for resolver in resolvers:
                self.assertEqual(
                    resolver(out_dir, "offline_4scorer_benchmark"),
                    flat_paths,
                )

            def plot_fn(plot_report, output_path):
                output_path.write_bytes(b"fresh-manifest-figure")

            manifest_path, fresh_json, fresh_figure = _publish_report_and_figure(
                {"source": "fresh-manifest"},
                out_dir,
                "offline_4scorer_benchmark",
                plot_fn,
            )
            self.assertTrue(flat_json.is_file())
            self.assertTrue(flat_figure.is_file())

            expected_paths = (fresh_json, fresh_figure)
            for resolver in resolvers:
                self.assertEqual(
                    resolver(out_dir, "offline_4scorer_benchmark"), expected_paths
                )

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(
                json.loads(fresh_json.read_text(encoding="utf-8")),
                {"source": "fresh-manifest"},
            )
            self.assertEqual(fresh_figure.read_bytes(), b"fresh-manifest-figure")
            self.assertEqual(
                sha256(fresh_json.read_bytes()).hexdigest(), manifest["json_sha256"]
            )
            self.assertEqual(
                sha256(fresh_figure.read_bytes()).hexdigest(), manifest["figure_sha256"]
            )

    def test_manifest_reader_rejects_escaping_paths_and_digest_mismatches(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            out_dir = root / "oscar_results"
            out_dir.mkdir()
            outside_json = root / "outside.json"
            outside_json.write_text('{"outside": true}', encoding="utf-8")
            figure_path = out_dir / "figure.png"
            figure_path.write_bytes(b"figure")
            manifest_path = out_dir / "report.manifest.json"
            manifest = {
                "json": "../outside.json",
                "figure": "figure.png",
                "json_sha256": sha256(outside_json.read_bytes()).hexdigest(),
                "figure_sha256": sha256(figure_path.read_bytes()).hexdigest(),
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "escapes its directory"):
                resolve_published_benchmark_artifacts(out_dir, "report")

            manifest["json"] = str(outside_json)
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "relative POSIX path"):
                resolve_published_benchmark_artifacts(out_dir, "report")

            json_path = out_dir / "report.json"
            json_path.write_text('{"inside": true}', encoding="utf-8")
            manifest["json"] = "report.json"
            manifest["json_sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON SHA-256"):
                resolve_published_benchmark_artifacts(out_dir, "report")


if __name__ == "__main__":
    unittest.main()
