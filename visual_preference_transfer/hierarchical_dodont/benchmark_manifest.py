"""Small standard-library helpers for published benchmark artifacts."""

import hashlib
import json
from pathlib import Path, PureWindowsPath
from typing import Tuple


def _resolve_manifest_artifact(manifest_dir: Path, value: object, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("benchmark manifest {!r} must be a non-empty path".format(field))

    windows_path = PureWindowsPath(value)
    relative_path = Path(value)
    if (
        relative_path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.drive
        or windows_path.root
        or "\\" in value
    ):
        raise ValueError("benchmark manifest {!r} must be a relative POSIX path".format(field))

    base_dir = manifest_dir.resolve()
    resolved_path = (base_dir / relative_path).resolve()
    try:
        resolved_path.relative_to(base_dir)
    except ValueError as exc:
        raise ValueError(
            "benchmark manifest {!r} escapes its directory".format(field)
        ) from exc
    return resolved_path


def resolve_published_benchmark_artifacts(
    out_dir: Path, report_stem: str
) -> Tuple[Path, Path]:
    """Resolve and verify a manifest publication, falling back to flat snapshots."""
    out_dir = Path(out_dir)
    manifest_path = out_dir / "{}.manifest.json".format(report_stem)
    if not manifest_path.is_file():
        return (
            out_dir / "{}.json".format(report_stem),
            out_dir / "figures" / "{}.png".format(report_stem),
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("benchmark manifest must contain a JSON object")

    json_path = _resolve_manifest_artifact(manifest_path.parent, manifest.get("json"), "json")
    figure_path = _resolve_manifest_artifact(
        manifest_path.parent, manifest.get("figure"), "figure"
    )
    expected_json_sha256 = manifest.get("json_sha256")
    expected_figure_sha256 = manifest.get("figure_sha256")

    if not json_path.is_file():
        raise FileNotFoundError("benchmark JSON is missing: {}".format(json_path))
    if not figure_path.is_file():
        raise FileNotFoundError("benchmark figure is missing: {}".format(figure_path))
    actual_json_sha256 = hashlib.sha256(json_path.read_bytes()).hexdigest()
    actual_figure_sha256 = hashlib.sha256(figure_path.read_bytes()).hexdigest()
    if actual_json_sha256 != expected_json_sha256:
        raise ValueError("benchmark JSON SHA-256 does not match its manifest")
    if actual_figure_sha256 != expected_figure_sha256:
        raise ValueError("benchmark figure SHA-256 does not match its manifest")
    return json_path, figure_path
