#!/usr/bin/env python
"""Persistent GPU feature server for V-JEPA 2 ViT-L.

The process reads length-prefixed JSON headers and optional binary payloads
from stdin. It writes the same framing to stdout. Diagnostics are sent only to
stderr so stdout remains safe for binary IPC.
"""

from __future__ import print_function

import argparse
import hashlib
import json
import os
import struct
import sys
import time
import traceback

import numpy as np


MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"
MODEL_REVISION = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"
MODEL_CONFIG_SHA256 = "3dec96fe962e94e569182d3a7b9ef0dd74b6b8c89c337a428e43e10d593e70c9"
HIDDEN_SIZE = 1024
TEMPORAL_TOKENS = 8
GRID_SIZE = 16
FEATURE_MOTION_SIZE = 3076
MAX_HEADER_BYTES = 1024 * 1024
MAX_REQUEST_PAYLOAD_BYTES = 256 * 1024 * 1024
MIN_FRAME_SIZE = 64
MAX_FRAME_SIZE = 512


class ProtocolError(Exception):
    """Raised when a request cannot be safely read from the byte stream."""


def _log(message):
    print("[vjepa-sidecar] " + str(message), file=sys.stderr, flush=True)


def _read_exact(stream, size):
    parts = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            if remaining == size:
                return None
            raise ProtocolError("unexpected EOF in framed payload")
        parts.append(chunk)
        remaining -= len(chunk)
    return b"".join(parts)


def _read_request(stream, max_payload_bytes):
    prefix = _read_exact(stream, 4)
    if prefix is None:
        return None
    header_size = struct.unpack("<I", prefix)[0]
    if header_size <= 0 or header_size > MAX_HEADER_BYTES:
        raise ProtocolError("invalid request header length")
    header_bytes = _read_exact(stream, header_size)
    if header_bytes is None:
        raise ProtocolError("unexpected EOF in request header")
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ProtocolError("invalid request JSON: {}".format(exc))
    if not isinstance(header, dict):
        raise ProtocolError("request header must be a JSON object")
    payload_size = header.get("payload_nbytes", 0)
    if isinstance(payload_size, bool) or not isinstance(payload_size, int):
        raise ProtocolError("payload_nbytes must be an integer")
    if payload_size < 0 or payload_size > max_payload_bytes:
        raise ProtocolError("request payload exceeds configured limit")
    payload = _read_exact(stream, payload_size) if payload_size else b""
    if payload is None:
        raise ProtocolError("unexpected EOF in request payload")
    return header, payload


def _write_response(stream, header, payload=b""):
    response = dict(header)
    response["payload_nbytes"] = len(payload)
    encoded = json.dumps(response, separators=(",", ":"), allow_nan=False).encode("utf-8")
    stream.write(struct.pack("<I", len(encoded)))
    stream.write(encoded)
    if payload:
        stream.write(payload)
    stream.flush()


def _error_response(request_id, error):
    return {
        "id": request_id,
        "ok": False,
        "error": {
            "type": type(error).__name__,
            "message": str(error),
        },
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_expected_sha256(value):
    value = value.strip().lower()
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError("expected model SHA-256 must be 64 hexadecimal characters")
    return value


def _preprocess_rgb_batch(frames, torch, functional, device):
    """Resize RGB clips to the model's 256 crop and apply HF normalization."""
    batch, time_count, height, width, channels = frames.shape
    pixels = torch.from_numpy(np.array(frames, dtype=np.uint8, copy=True, order="C"))
    pixels = pixels.to(device=device, dtype=torch.float32).permute(0, 1, 4, 2, 3)
    pixels = pixels.reshape(batch * time_count, channels, height, width).div_(255.0)

    # The checkpoint processor resizes the shortest edge to 292 and takes a
    # centered 256 crop. This is done on GPU to avoid per-frame PIL overhead.
    scale = 292.0 / float(min(height, width))
    resized_height = max(256, int(round(height * scale)))
    resized_width = max(256, int(round(width * scale)))
    pixels = functional.interpolate(
        pixels,
        size=(resized_height, resized_width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    top = (resized_height - 256) // 2
    left = (resized_width - 256) // 2
    pixels = pixels[:, :, top:top + 256, left:left + 256]

    mean = torch.tensor((0.485, 0.456, 0.406), device=device, dtype=torch.float32)
    std = torch.tensor((0.229, 0.224, 0.225), device=device, dtype=torch.float32)
    pixels = (pixels - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
    return pixels.reshape(batch, time_count, channels, 256, 256).to(dtype=torch.float16)


def _make_spatial_weights(torch, device):
    axis = torch.arange(GRID_SIZE, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    gaussian = torch.exp(-((xx - 7.5).square() + (yy - 7.5).square()) / (2.0 * 4.5 ** 2))
    gaussian = gaussian / gaussian.sum()
    uniform = torch.full_like(gaussian, 1.0 / float(GRID_SIZE * GRID_SIZE))
    return gaussian.reshape(1, 1, GRID_SIZE * GRID_SIZE, 1), uniform.reshape(1, 1, GRID_SIZE * GRID_SIZE, 1)


def _pool_features(hidden_state, weights, torch, functional):
    batch_size = hidden_state.shape[0]
    hidden_state = hidden_state.to(dtype=torch.float32)
    expected_tokens = TEMPORAL_TOKENS * GRID_SIZE * GRID_SIZE
    if hidden_state.ndim != 3 or hidden_state.shape[1] != expected_tokens or hidden_state.shape[2] != HIDDEN_SIZE:
        raise ValueError(
            "unexpected V-JEPA encoder shape {}, expected [B, {}, {}]".format(
                tuple(hidden_state.shape), expected_tokens, HIDDEN_SIZE
            )
        )
    tokens = hidden_state.reshape(
        batch_size, TEMPORAL_TOKENS, GRID_SIZE * GRID_SIZE, HIDDEN_SIZE
    )
    pooled = (tokens * weights).sum(dim=2)

    # This is a final-token posture readout. Encoder attention is bidirectional
    # across the full 16-frame input clip, including its later frames.
    z_st = pooled[:, 6:8, :].mean(dim=1)
    z_st = functional.normalize(z_st, p=2, dim=-1, eps=1e-12)

    delta = pooled[:, 1:, :] - pooled[:, :-1, :]
    absolute_delta = delta.abs()
    vector_norm = torch.linalg.vector_norm(delta, ord=2, dim=-1)
    motion = torch.cat(
        (
            delta.mean(dim=1),
            absolute_delta.mean(dim=1),
            absolute_delta.std(dim=1, unbiased=False),
            vector_norm.mean(dim=1, keepdim=True),
            vector_norm.std(dim=1, unbiased=False, keepdim=True),
            torch.quantile(vector_norm, 0.90, dim=1, keepdim=True),
            torch.quantile(vector_norm, 0.50, dim=1, keepdim=True),
        ),
        dim=1,
    )
    if z_st.shape != (batch_size, HIDDEN_SIZE) or motion.shape != (batch_size, FEATURE_MOTION_SIZE):
        raise ValueError("internal feature dimension mismatch")
    return z_st, motion


class VJEPAFeatureServer(object):
    def __init__(self, args):
        import torch
        import torch.nn.functional as functional
        from transformers import VJEPA2Model

        self.torch = torch
        self.functional = functional
        self.device = torch.device("cuda:0")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required by the V-JEPA sidecar")
        if not hasattr(torch.nn.functional, "scaled_dot_product_attention"):
            raise RuntimeError("PyTorch SDPA is unavailable")

        model_dir = os.path.abspath(args.model_dir)
        weights_path = os.path.join(model_dir, "model.safetensors")
        if not os.path.isfile(weights_path):
            raise FileNotFoundError("missing local model weights: {}".format(weights_path))
        actual_sha256 = sha256_file(weights_path)
        expected_sha256 = _validate_expected_sha256(args.expected_model_sha256)
        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                "model SHA-256 mismatch: expected {}, got {}".format(expected_sha256, actual_sha256)
            )
        if args.revision != MODEL_REVISION:
            raise RuntimeError("model revision must be the pinned {}".format(MODEL_REVISION))
        if sha256_file(os.path.join(model_dir, "config.json")) != MODEL_CONFIG_SHA256:
            raise RuntimeError("config.json SHA-256 does not match the pinned model revision")

        _log("verified model.safetensors sha256 {}".format(actual_sha256))
        _log("loading {} from {}".format(MODEL_ID, model_dir))
        start = time.time()
        self.model = VJEPA2Model.from_pretrained(
            model_dir,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.float16,
            attn_implementation="sdpa",
        )
        self.model.to(self.device)
        self.model.eval()
        if next(self.model.parameters()).dtype != torch.float16:
            raise RuntimeError("model parameters did not load as float16")
        self.model_sha256 = actual_sha256
        self.revision = args.revision
        self.internal_batch_size = args.internal_batch_size
        self.max_batch = args.max_batch
        self.max_payload_bytes = MAX_REQUEST_PAYLOAD_BYTES
        self.gaussian_weights, self.uniform_weights = _make_spatial_weights(torch, self.device)
        self.gaussian_weights = self.gaussian_weights.to(dtype=torch.float32)
        self.uniform_weights = self.uniform_weights.to(dtype=torch.float32)
        torch.cuda.synchronize(self.device)
        _log("model ready in {:.1f}s on {} with SDPA".format(time.time() - start, self.device))

    def ping(self, request_id):
        return {
            "id": request_id,
            "ok": True,
            "op": "pong",
            "model_sha256": self.model_sha256,
            "model_revision": self.revision,
            "device": str(self.device),
            "dtype": "float16",
            "input_shape": [16, 128, 128, 3],
            "max_batch": self.max_batch,
            "internal_batch": self.internal_batch_size,
        }

    def extract(self, header, payload):
        request_id = header.get("id")
        shape = header.get("shape")
        if not isinstance(shape, list) or len(shape) != 5:
            raise ValueError("shape must be [B,16,H,W,3]")
        if any(isinstance(dim, bool) or not isinstance(dim, int) for dim in shape):
            raise ValueError("all request dimensions must be integers")
        batch, frame_count, height, width, channels = shape
        if batch < 1 or batch > self.max_batch:
            raise ValueError("batch size must be in [1, {}]".format(self.max_batch))
        if frame_count != 16 or channels != 3:
            raise ValueError("extract requires exactly 16 RGB frames per clip")
        if not (MIN_FRAME_SIZE <= height <= MAX_FRAME_SIZE and MIN_FRAME_SIZE <= width <= MAX_FRAME_SIZE):
            raise ValueError("frame dimensions must be between 64 and 512 pixels")
        if header.get("dtype") != "uint8":
            raise ValueError("request dtype must be uint8")
        expected_bytes = batch * frame_count * height * width * channels
        if header.get("payload_nbytes") != expected_bytes or len(payload) != expected_bytes:
            raise ValueError("payload_nbytes does not match shape and uint8 dtype")
        frames = np.frombuffer(payload, dtype=np.uint8).reshape(shape)

        result_arrays = []
        with self.torch.inference_mode():
            for start in range(0, batch, self.internal_batch_size):
                stop = min(batch, start + self.internal_batch_size)
                input_videos = _preprocess_rgb_batch(
                    frames[start:stop], self.torch, self.functional, self.device
                )
                output = self.model(
                    pixel_values_videos=input_videos,
                    skip_predictor=True,
                    return_dict=True,
                )
                hidden_state = output.last_hidden_state.to(dtype=self.torch.float32)
                center_z, center_x = _pool_features(
                    hidden_state, self.gaussian_weights, self.torch, self.functional
                )
                uniform_z, uniform_x = _pool_features(
                    hidden_state, self.uniform_weights, self.torch, self.functional
                )
                for array in (center_z, center_x, uniform_z, uniform_x):
                    if not self.torch.isfinite(array).all().item():
                        raise FloatingPointError("encoder produced NaN or infinite features")
                result_arrays.append(
                    (
                        center_z.cpu().numpy().astype("<f4", copy=False),
                        center_x.cpu().numpy().astype("<f4", copy=False),
                        uniform_z.cpu().numpy().astype("<f4", copy=False),
                        uniform_x.cpu().numpy().astype("<f4", copy=False),
                    )
                )

        # Reassemble batch-major outputs in the documented array ordering.
        columns = list(zip(*result_arrays))
        arrays = [np.concatenate(column, axis=0) for column in columns]
        array_specs = [
            {"name": "center_gauss.z_st", "shape": [batch, HIDDEN_SIZE], "dtype": "<f4"},
            {"name": "center_gauss.x_mo", "shape": [batch, FEATURE_MOTION_SIZE], "dtype": "<f4"},
            {"name": "uniform.z_st", "shape": [batch, HIDDEN_SIZE], "dtype": "<f4"},
            {"name": "uniform.x_mo", "shape": [batch, FEATURE_MOTION_SIZE], "dtype": "<f4"},
        ]
        payload_out = b"".join(np.ascontiguousarray(array, dtype="<f4").tobytes() for array in arrays)
        response = {
            "id": request_id,
            "ok": True,
            "op": "extract",
            "model_sha256": self.model_sha256,
            "arrays": array_specs,
        }
        return response, payload_out

    def shutdown(self, request_id):
        return {"id": request_id, "ok": True, "op": "shutdown"}


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="local Hugging Face snapshot directory")
    parser.add_argument("--expected-model-sha256", required=True, help="pinned SHA-256 for model.safetensors")
    parser.add_argument("--revision", default=MODEL_REVISION, help="pinned Hugging Face commit SHA")
    parser.add_argument("--max-batch", type=int, default=16)
    parser.add_argument("--internal-batch-size", type=int, default=4)
    args = parser.parse_args(argv)
    if not 1 <= args.max_batch <= 64:
        parser.error("--max-batch must be between 1 and 64")
    if not 1 <= args.internal_batch_size <= args.max_batch:
        parser.error("--internal-batch-size must be between 1 and --max-batch")
    try:
        args.expected_model_sha256 = _validate_expected_sha256(args.expected_model_sha256)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv=None):
    args = _parse_args(argv)
    try:
        server = VJEPAFeatureServer(args)
    except Exception as exc:
        _log("startup failed: {}: {}".format(type(exc).__name__, exc))
        traceback.print_exc(file=sys.stderr)
        return 2

    max_payload_bytes = server.max_payload_bytes
    source = sys.stdin.buffer
    sink = sys.stdout.buffer
    while True:
        try:
            request = _read_request(source, max_payload_bytes)
        except ProtocolError as exc:
            _log("protocol failure: {}".format(exc))
            return 3
        if request is None:
            return 0
        header, payload = request
        request_id = header.get("id")
        try:
            if type(request_id) not in (str, int):
                raise ValueError("request id must be a string or integer")
            if not isinstance(header.get("op"), str):
                raise ValueError("request op must be a string")
            op = header["op"]
            if op == "ping":
                if payload:
                    raise ValueError("ping must have an empty payload")
                response = server.ping(request_id)
                response["payload_nbytes"] = 0
                _write_response(sink, response)
            elif op == "extract":
                response, response_payload = server.extract(header, payload)
                _write_response(sink, response, response_payload)
            elif op == "shutdown":
                if payload:
                    raise ValueError("shutdown must have an empty payload")
                response = server.shutdown(request_id)
                response["payload_nbytes"] = 0
                _write_response(sink, response)
                return 0
            else:
                raise ValueError("unsupported op {!r}".format(op))
        except Exception as exc:
            _log("request {} failed: {}: {}".format(request_id, type(exc).__name__, exc))
            response = _error_response(request_id, exc)
            response["payload_nbytes"] = 0
            try:
                _write_response(sink, response)
            except Exception:
                return 4


if __name__ == "__main__":
    sys.exit(main())
