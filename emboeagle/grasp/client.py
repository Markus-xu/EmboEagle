# Modified for EmboEagle: HTTP client for GraspGen + SAM 3 perception server.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP client for the EmboEagle perception server (GraspGen + SAM 3).

Thin wrapper around ``requests`` with no heavy ML dependencies.
"""

from __future__ import annotations

import io
import logging
import os
from typing import Optional

import numpy as np
import requests

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 180.0


def _default_grasp_url() -> str:
    """Build perception server URL from env vars or fall back to localhost:18003."""
    host = os.environ.get("GRASP_SERVER_HOST", "localhost")
    port = os.environ.get("GRASP_SERVER_PORT", "18003")
    return f"http://{host}:{port}"


class GraspClient:
    """HTTP client for the GraspGen + SAM 3 perception server."""

    def __init__(
        self,
        url: str | None = None,
        timeout: float = _DEFAULT_TIMEOUT,
    ):
        self._url = (url or _default_grasp_url()).rstrip("/")
        self._timeout = timeout

    @staticmethod
    def _pack_npz(**arrays) -> bytes:
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        buf.seek(0)
        return buf.read()

    @staticmethod
    def _unpack_npz(content: bytes) -> dict[str, np.ndarray]:
        return dict(np.load(io.BytesIO(content), allow_pickle=True))

    def health(self) -> dict:
        """Check server health. Returns ``{"status": "ok", "models": [...]}``."""
        resp = requests.get(f"{self._url}/health", timeout=self._timeout)
        resp.raise_for_status()
        return resp.json()

    def compute_grasp(
        self,
        point_cloud: np.ndarray,
        mask: np.ndarray,
        image_hw: tuple[int, int],
        focal_length_px: float,
        *,
        fy_px: Optional[float] = None,
        cx_px: Optional[float] = None,
        cy_px: Optional[float] = None,
        topdown_gravity: Optional[np.ndarray] = None,
        topdown_threshold: Optional[float] = None,
        enable_topdown_filter: Optional[bool] = None,
    ) -> tuple[np.ndarray, float]:
        """Predict a grasp pose for the masked object."""
        arrays: dict = {
            "point_cloud": np.asarray(point_cloud, dtype=np.float32),
            "mask": np.asarray(mask, dtype=np.uint8),
            "image_hw": np.array(image_hw, dtype=np.int32),
            "focal_length_px": np.array(focal_length_px, dtype=np.float64),
        }
        if fy_px is not None:
            arrays["fy_px"] = np.array(fy_px, dtype=np.float64)
        if cx_px is not None:
            arrays["cx_px"] = np.array(cx_px, dtype=np.float64)
        if cy_px is not None:
            arrays["cy_px"] = np.array(cy_px, dtype=np.float64)
        if topdown_gravity is not None:
            arrays["topdown_gravity"] = np.asarray(topdown_gravity, dtype=np.float32)
        if topdown_threshold is not None:
            arrays["topdown_threshold"] = np.array(topdown_threshold, dtype=np.float64)
        if enable_topdown_filter is not None:
            arrays["enable_topdown_filter"] = np.array(bool(enable_topdown_filter))

        resp = requests.post(
            f"{self._url}/compute_grasp",
            data=self._pack_npz(**arrays),
            headers={"Content-Type": "application/octet-stream"},
            timeout=self._timeout,
        )
        if not resp.ok:
            try:
                detail = resp.json().get("detail", resp.text[:500])
            except Exception:
                detail = resp.text[:500]
            raise RuntimeError(f"Grasp server returned {resp.status_code}: {detail}")

        data = self._unpack_npz(resp.content)
        return data["grasp_pose"], float(data["grasp_confidence"])

    def detect_and_segment(
        self,
        image: np.ndarray,
        text_prompt: str,
    ) -> tuple[np.ndarray, float, tuple[int, int, int, int]]:
        """Detect and segment an object using SAM 3."""
        body = self._pack_npz(
            image=np.asarray(image, dtype=np.uint8),
            text_prompt=np.array(text_prompt, dtype=object),
        )
        resp = requests.post(
            f"{self._url}/detect_and_segment",
            data=body,
            headers={"Content-Type": "application/octet-stream"},
            timeout=self._timeout,
        )
        resp.raise_for_status()

        data = self._unpack_npz(resp.content)
        mask = data["mask"].astype(bool)
        score = float(data["score"])
        box = tuple(int(x) for x in data["box"])
        return mask, score, box
