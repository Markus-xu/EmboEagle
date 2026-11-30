# Modified for EmboEagle: GraspGen + SAM 3 HTTP perception server.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP perception server exposing GraspGen grasp prediction and SAM 3 segmentation.

Runs in the perception Python environment so the policy/simulation runner can
query GPU perception over HTTP without sharing CUDA/ML dependencies.

Endpoints
---------
GET /health
    Returns JSON ``{"status": "ok", "models": [...]}``.

POST /compute_grasp
    Generate a collision-free grasp pose for a masked object.
    Request:  application/octet-stream (.npz)
              Fields: point_cloud (N, 3) float32, mask (H, W) uint8/bool,
                      image_hw (2,) int32, focal_length_px (scalar) float
    Response: application/octet-stream (.npz)
              Arrays: grasp_pose (4, 4) float64, grasp_confidence (scalar)

POST /detect_and_segment
    Text-prompted object detection and segmentation using SAM 3.
    Request:  application/octet-stream (.npz)
              Fields: image (H, W, 3) uint8 RGB, text_prompt (scalar) str/bytes
    Response: application/octet-stream (.npz)
              Arrays: mask (H, W) uint8, score (scalar), box (4,) int32,
                      num_detections (scalar)

Usage
-----
::

    python -m emboeagle.grasp.server \\
        --port 18003 \\
        --gripper-config configs/graspgen.local.yml \\
        --enable-sam3 --sam3-checkpoint /path/to/sam3.pt
"""

from __future__ import annotations

import argparse
import io
import logging
import time
from typing import Optional

import numpy as np

# FastAPI types imported at module level so that `from __future__ import
# annotations` (PEP 563 deferred evaluation) doesn't break FastAPI's
# annotation-based parameter resolution in closures.
try:
    from fastapi import FastAPI, HTTPException
    from fastapi.requests import Request
    from fastapi.responses import Response
except ImportError:
    FastAPI = Request = HTTPException = Response = None  # type: ignore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy-loaded heavy deps (only imported when server actually starts)
# ---------------------------------------------------------------------------

_graspgen_sampler = None
_graspgen_cfg = None
_sam3_detector = None


def _load_graspgen(gripper_config: str):
    """Load GraspGen model (called once at startup)."""
    global _graspgen_sampler, _graspgen_cfg

    from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg

    logger.info(f"Loading GraspGen with config: {gripper_config}")
    t0 = time.time()
    _graspgen_cfg = load_grasp_cfg(gripper_config)
    _graspgen_sampler = GraspGenSampler(_graspgen_cfg)
    logger.info(f"GraspGen loaded in {time.time() - t0:.1f}s")


_KNOWN_COLORS = {
    "red", "blue", "green", "yellow", "black", "white",
    "orange", "pink", "purple", "brown", "grey", "gray",
}


def _extract_color(text: str) -> str | None:
    """Extract color word from a text prompt, if any."""
    for word in text.lower().split():
        if word in _KNOWN_COLORS:
            return word
    return None


def _prompt_variants(text_prompt: str) -> list[str]:
    """Generate fallback prompt variants for SAM3 detection.

    SAM3 was trained primarily on COCO/LVIS category names (plain nouns).
    Attribute+noun queries like "black hammer" often fail because the
    model hasn't seen that exact text during training.  We try:
      1. Just the last noun (e.g. "hammer")
      2. With article (e.g. "a hammer")
      3. Original with trailing period (GDino convention)
    """
    words = text_prompt.strip().split()
    variants = []
    if len(words) > 1:
        # Just the noun (last word)
        noun = words[-1]
        variants.append(noun)
        # With article
        variants.append(f"a {noun}")
    # With trailing period (some models expect this)
    if not text_prompt.endswith("."):
        variants.append(f"{text_prompt}.")
    # Deduplicate while preserving order
    seen = {text_prompt}
    return [v for v in variants if v not in seen and not seen.add(v)]


def _load_sam3(model_id: str = "facebook/sam3", checkpoint_path: str | None = None):
    """Load SAM3 model (called once at startup, optional).

    SAM3 unifies detection + segmentation — it replaces both GDino and SAM2
    with a single text-prompted model.  Requires ``sam3>=0.1.0`` package
    (uses native API, no transformers version requirement).

    The model is gated on HuggingFace.  Requires prior access approval at
    https://huggingface.co/facebook/sam3.
    """
    global _sam3_detector

    try:
        from emboeagle.perception.sam3 import SAM3Detector
    except ModuleNotFoundError:
        from sam3_detector import SAM3Detector

    logger.info(f"Loading SAM3 model '{model_id}'")
    t0 = time.time()
    _sam3_detector = SAM3Detector(model_id=model_id, checkpoint_path=checkpoint_path)
    _sam3_detector._ensure_loaded()  # force load now, not lazily
    logger.info(f"SAM3 loaded in {time.time() - t0:.1f}s")


# ---------------------------------------------------------------------------
# Grasp computation core (extracted from SpaceTools GraspGeneratorTool)
# ---------------------------------------------------------------------------

# Top-down filtering: prefer grasps whose z-axis aligns with gravity.
# For IsaacLab Z-up worlds the gravity vector in camera frame depends on
# camera orientation.  We use a permissive default; callers can override.
_TOPDOWN_GRAVITY_VECTOR = np.array([0, 0.7, 0.3])
_TOPDOWN_GRAVITY_VECTOR = _TOPDOWN_GRAVITY_VECTOR / np.linalg.norm(
    _TOPDOWN_GRAVITY_VECTOR
)
_TOPDOWN_SCORE_THRESHOLD = 0.3


def _project_points(
    xyz: np.ndarray,
    image_size: tuple[int, int],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    """Project 3-D points to pixel coordinates (u, v)."""
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    u = fx * x / z + cx
    v = fy * y / z + cy
    return np.stack([u, v], axis=1)


def _filter_topdown_grasps(
    grasp_poses: np.ndarray,
    grasp_confidences: np.ndarray,
    gravity_vector: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep grasps whose z-axis is roughly aligned with *gravity_vector*."""
    grasp_z_axes = grasp_poses[:, :3, 2]
    topdown_scores = np.dot(grasp_z_axes, gravity_vector)
    keep = topdown_scores >= threshold
    logger.info(
        f"Top-down filtering: {len(grasp_poses)} → {keep.sum()} grasps "
        f"(threshold={threshold:.2f}, "
        f"range=[{topdown_scores.min():.3f}, {topdown_scores.max():.3f}])"
    )
    return grasp_poses[keep], grasp_confidences[keep]


def compute_grasp_core(
    point_cloud: np.ndarray,
    mask: np.ndarray,
    image_hw: tuple[int, int],
    focal_length_px: float,
    *,
    fy_px: float | None = None,
    cx_px: float | None = None,
    cy_px: float | None = None,
    grasp_threshold: float = -1.0,
    num_grasps: int = 200,
    collision_threshold: float = 0.01,
    max_scene_points: int = 8192,
    enable_topdown_filter: bool = True,
    topdown_gravity: np.ndarray | None = None,
    topdown_threshold: float = _TOPDOWN_SCORE_THRESHOLD,
) -> tuple[np.ndarray, float]:
    """Run GraspGen inference and return ``(best_grasp_4x4, confidence)``.

    This is the server-side core.  Mirrors the logic in
    ``SpaceTools-Toolshed/toolshed/tools/grasp_generator.py``
    (``GraspGeneratorTool.compute_grasp``).
    """
    from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg
    from grasp_gen.robot import get_gripper_info

    try:
        from grasp_gen.utils.point_cloud_utils import filter_colliding_grasps
    except ImportError:
        filter_colliding_grasps = None

    assert _graspgen_sampler is not None, "GraspGen not loaded"

    pts = point_cloud.astype(np.float32)
    mask_array = mask.astype(bool)
    h, w = image_hw
    fx = focal_length_px
    fy = fy_px if fy_px is not None else fx
    cx = cx_px if cx_px is not None else w / 2.0
    cy = cy_px if cy_px is not None else h / 2.0

    # ---- mask → object points ----
    # Project 3D points to image pixels, then scale to mask resolution.
    # The mask may be lower-res than the image (e.g. 256×256 bbox mask).
    mask_h, mask_w = mask_array.shape[:2]
    pixels = _project_points(pts, (h, w), fx, fy, cx, cy)
    # Scale to mask coords
    u_mask = (pixels[:, 0] * mask_w / w).astype(int)
    v_mask = (pixels[:, 1] * mask_h / h).astype(int)
    in_bounds = (
        (u_mask >= 0) & (u_mask < mask_w)
        & (v_mask >= 0) & (v_mask < mask_h)
    )
    keep = np.zeros(len(pts), dtype=bool)
    keep[in_bounds] = mask_array[v_mask[in_bounds], u_mask[in_bounds]]
    obj_pts = pts[keep]
    if len(obj_pts) == 0:
        # Diagnostics for debugging
        n_pts = len(pts)
        n_in_bounds = int(in_bounds.sum())
        n_mask_true = int(mask_array.sum())
        z_range = (float(pts[:, 2].min()), float(pts[:, 2].max())) if n_pts > 0 else (0, 0)
        u_range = (float(pixels[:, 0].min()), float(pixels[:, 0].max())) if n_pts > 0 else (0, 0)
        v_range = (float(pixels[:, 1].min()), float(pixels[:, 1].max())) if n_pts > 0 else (0, 0)
        logger.error(
            f"0 object points! scene_pts={n_pts}, in_bounds={n_in_bounds}, "
            f"mask_true_px={n_mask_true}, mask_shape={mask_array.shape}, "
            f"image_hw=({h},{w}), fx={fx:.1f}, fy={fy:.1f}, "
            f"cx={cx:.1f}, cy={cy:.1f}, "
            f"z_range={z_range}, u_range={u_range}, v_range={v_range}"
        )
        raise RuntimeError(
            f"Mask produced 0 object points from {n_pts} scene points "
            f"(in_bounds={n_in_bounds}, mask_px={n_mask_true}, "
            f"mask={mask_array.shape}, image=({h},{w}), "
            f"z=[{z_range[0]:.3f},{z_range[1]:.3f}], "
            f"u=[{u_range[0]:.1f},{u_range[1]:.1f}], "
            f"v=[{v_range[0]:.1f},{v_range[1]:.1f}])"
        )

    # ---- Pad object points if too few (PointNet needs ≥64 points) ----
    MIN_OBJ_POINTS = 64
    if len(obj_pts) < MIN_OBJ_POINTS:
        logger.warning(
            f"Only {len(obj_pts)} object points — padding to {MIN_OBJ_POINTS} "
            f"(PointNet CUDA kernels may crash with too few points)"
        )
        pad_idx = np.random.choice(len(obj_pts), MIN_OBJ_POINTS - len(obj_pts), replace=True)
        obj_pts = np.concatenate([obj_pts, obj_pts[pad_idx]], axis=0)

    logger.info(
        f"  GraspGen input: {len(obj_pts)} object pts, "
        f"{len(pts)} scene pts, mask_px={int(mask_array.sum())}"
    )

    # ---- GraspGen inference ----
    grasps, grasp_conf = GraspGenSampler.run_inference(
        obj_pts,
        _graspgen_sampler,
        grasp_threshold=grasp_threshold,
        num_grasps=num_grasps,
        topk_num_grasps=100,
    )
    if len(grasps) == 0:
        raise RuntimeError("GraspGen produced zero grasps.")

    grasps_np = grasps.cpu().numpy()
    conf_np = grasp_conf.cpu().numpy()
    grasps_np[:, 3, 3] = 1

    # ---- top-down filtering ----
    if enable_topdown_filter:
        gvec = (
            topdown_gravity
            if topdown_gravity is not None
            else _TOPDOWN_GRAVITY_VECTOR
        )
        grasps_np, conf_np = _filter_topdown_grasps(
            grasps_np, conf_np, gvec, topdown_threshold,
        )
        if len(grasps_np) == 0:
            raise RuntimeError(
                "Top-down filtering removed all grasps."
            )

    # ---- collision filtering (optional — depends on grasp_gen version) ----
    if filter_colliding_grasps is not None:
        gripper_info = get_gripper_info(_graspgen_cfg.data.gripper_name)
        if len(pts) > max_scene_points:
            idx = np.random.choice(
                len(pts), max_scene_points, replace=False,
            )
            scene_pc = pts[idx]
        else:
            scene_pc = pts

        logger.info(
            f"Collision filter: {len(grasps_np)} grasps, "
            f"{len(scene_pc)} scene pts, threshold={collision_threshold}"
        )
        collision_free = filter_colliding_grasps(
            scene_pc=scene_pc,
            grasp_poses=grasps_np,
            gripper_collision_mesh=gripper_info.collision_mesh,
            collision_threshold=collision_threshold,
        )
        coll_free_grasps = grasps_np[collision_free]
        coll_free_conf = conf_np[collision_free]

        if len(coll_free_grasps) == 0:
            logger.warning(
                f"All {len(grasps_np)} grasps collide — "
                f"falling back to best unfiltered grasp."
            )
            coll_free_grasps = grasps_np
            coll_free_conf = conf_np
    else:
        logger.info(
            "Collision filtering unavailable — "
            "selecting best grasp without collision check"
        )
        coll_free_grasps = grasps_np
        coll_free_conf = conf_np

    # ---- best grasp ----
    best_idx = int(np.argmax(coll_free_conf))
    best_grasp = coll_free_grasps[best_idx]  # 4×4
    best_conf = float(coll_free_conf[best_idx])
    logger.info(
        f"Best grasp: confidence={best_conf:.3f}, "
        f"{len(coll_free_grasps)}/{len(grasps_np)} "
        f"{'collision-free' if filter_colliding_grasps else 'unfiltered'}"
    )
    return best_grasp, best_conf


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------


def build_app(
    gripper_config: str,
    enable_sam3: bool = False,
    sam3_model: str = "facebook/sam3",
    topdown_gravity: Optional[np.ndarray] = None,
    sam3_checkpoint: str | None = None,
):
    """Create the FastAPI app and load models."""

    _load_graspgen(gripper_config)
    if enable_sam3:
        _load_sam3(sam3_model, sam3_checkpoint)

    app = FastAPI(title="EmboEagle Perception & Grasp Server")

    # ---- helpers ----
    def _npz_response(**arrays) -> Response:
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        buf.seek(0)
        return Response(
            content=buf.read(),
            media_type="application/octet-stream",
        )

    def _load_npz(body: bytes) -> dict[str, np.ndarray]:
        return dict(np.load(io.BytesIO(body), allow_pickle=True))

    # ---- endpoints ----

    @app.get("/health")
    async def health():
        models = ["graspgen"]
        if _sam3_detector is not None:
            models.append("sam3")
        return {"status": "ok", "models": models}

    @app.post("/compute_grasp")
    async def compute_grasp(request: Request):
        """Compute a collision-free grasp pose.

        Expects an ``.npz`` body with arrays:
          - ``point_cloud``  (N, 3) float32
          - ``mask``         (H, W) bool / uint8
          - ``image_hw``     (2,) int — [height, width]
          - ``focal_length_px`` (scalar) float
        Optional:
          - ``topdown_gravity``  (3,) float — gravity vector for filtering
        """
        try:
            body = await request.body()
            data = _load_npz(body)

            point_cloud = data["point_cloud"]
            mask = data["mask"]
            image_hw = tuple(int(x) for x in data["image_hw"])
            focal_length_px = float(data["focal_length_px"])
            fy_px = float(data["fy_px"]) if "fy_px" in data else None
            cx_px = float(data["cx_px"]) if "cx_px" in data else None
            cy_px = float(data["cy_px"]) if "cy_px" in data else None

            td_grav = (
                data["topdown_gravity"]
                if "topdown_gravity" in data
                else topdown_gravity
            )
            td_threshold = (
                float(data["topdown_threshold"])
                if "topdown_threshold" in data
                else _TOPDOWN_SCORE_THRESHOLD
            )
            # Optional master toggle: when the caller sends
            # enable_topdown_filter=False (stack=False placements — drop from
            # above, grasp angle irrelevant), skip the top-down filter and
            # return GraspGen's best grasp at any approach angle.  Defaults on.
            enable_td_filter = (
                bool(data["enable_topdown_filter"])
                if "enable_topdown_filter" in data
                else True
            )

            t0 = time.time()
            grasp_pose, confidence = compute_grasp_core(
                point_cloud,
                mask,
                image_hw,
                focal_length_px,
                fy_px=fy_px,
                cx_px=cx_px,
                cy_px=cy_px,
                topdown_gravity=td_grav,
                topdown_threshold=td_threshold,
                enable_topdown_filter=enable_td_filter,
            )
            elapsed = time.time() - t0
            logger.info(f"/compute_grasp completed in {elapsed:.2f}s")

            return _npz_response(
                grasp_pose=grasp_pose,
                grasp_confidence=np.array(confidence),
            )

        except RuntimeError as e:
            raise HTTPException(status_code=422, detail=str(e))
        except Exception as e:
            logger.error(f"/compute_grasp error: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/detect_and_segment")
    async def detect_and_segment(request: Request):
        """Detect and segment an object using SAM3 (text-prompted).

        Replaces the two-step GDino detect → SAM2 segment pipeline with
        a single SAM3 call.

        Expects ``.npz`` body with:
          - ``image``         (H, W, 3) uint8 RGB
          - ``text_prompt``   (scalar) bytes/str — object description

        Returns ``.npz`` with:
          - ``mask``          (H, W) uint8 — best detection mask
          - ``score``         (scalar) float — detection confidence
          - ``box``           (4,) int — [x1, y1, x2, y2] pixel coords
          - ``num_detections`` (scalar) int — total detections found
        """
        if _sam3_detector is None:
            raise HTTPException(
                status_code=501,
                detail="SAM3 not loaded (start server with --enable-sam3)",
            )
        try:
            body = await request.body()
            data = _load_npz(body)

            image = data["image"]
            text_prompt = data["text_prompt"]
            # numpy stores strings as byte arrays
            if isinstance(text_prompt, (bytes, np.bytes_)):
                text_prompt = text_prompt.decode("utf-8")
            elif isinstance(text_prompt, np.ndarray):
                text_prompt = str(text_prompt)

            t0 = time.time()
            results = _sam3_detector.detect_and_segment(image, text_prompt)
            used_variant = False

            # If no detections, retry with prompt variants.
            # SAM3 was trained on COCO-style category names (plain nouns).
            # Attribute+noun queries like "black hammer" often score below
            # threshold, so we try progressively simpler prompts.
            if not results:
                variants = _prompt_variants(text_prompt)
                for variant in variants:
                    logger.info(
                        f"  SAM3 retry with variant: '{variant}' "
                        f"(original: '{text_prompt}')"
                    )
                    results = _sam3_detector.detect_and_segment(
                        image, variant,
                    )
                    if results:
                        logger.info(
                            f"  SAM3 variant '{variant}' found "
                            f"{len(results)} detection(s)"
                        )
                        used_variant = True
                        break

            elapsed = time.time() - t0

            if not results:
                raise RuntimeError(
                    f"SAM3 found no detections for '{text_prompt}' "
                    f"(also tried: {_prompt_variants(text_prompt)})"
                )

            # If we fell back to a generic noun and the original prompt
            # had a color, filter by color to pick the right instance.
            best = results[0]
            if used_variant and len(results) > 1:
                color = _extract_color(text_prompt)
                if color:
                    best = _sam3_detector.detect_best(
                        image, text_prompt,
                        color_filter=color,
                    ) or results[0]
                    if best not in results:
                        # detect_best returns GDino-format (no mask);
                        # match by box overlap to get the full result
                        from emboeagle.perception.sam3 import (
                            _pick_by_bbox_overlap,
                        )
                        best = _pick_by_bbox_overlap(results, best["box"])
                    logger.info(
                        f"  Color filter '{color}' selected box "
                        f"{best['box']} (score={best['score']:.3f})"
                    )
            logger.info(
                f"/detect_and_segment completed in {elapsed:.2f}s  "
                f"(score={best['score']:.3f}, "
                f"mask_sum={best['mask'].sum()}, "
                f"n_detections={len(results)})"
            )

            return _npz_response(
                mask=best["mask"].astype(np.uint8),
                score=np.array(best["score"]),
                box=np.array(best["box"], dtype=np.int32),
                num_detections=np.array(len(results)),
            )

        except RuntimeError as e:
            raise HTTPException(status_code=422, detail=str(e))
        except Exception as e:
            logger.error(
                f"/detect_and_segment error: {e}", exc_info=True,
            )
            raise HTTPException(status_code=500, detail=str(e))

    return app


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="HTTP perception server (GraspGen + SAM 3)",
    )
    parser.add_argument(
        "--port", type=int, default=18003,
        help="Port to listen on (default: 18003)",
    )
    parser.add_argument(
        "--host", default="0.0.0.0",
        help="Host to bind to (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--gripper-config", required=True,
        help="Path to GraspGen gripper YAML config "
             "(e.g. configs/graspgen.local.yml)",
    )
    parser.add_argument(
        "--enable-sam3", action="store_true",
        help="Load SAM 3 for /detect_and_segment endpoint.",
    )
    parser.add_argument(
        "--sam3-model", default="facebook/sam3",
        help="SAM 3 model ID (default: facebook/sam3)",
    )
    parser.add_argument(
        "--sam3-checkpoint", default=None,
        help="Local SAM 3 checkpoint; skips Hugging Face downloads. "
             "Also configurable through SAM3_CHECKPOINT_PATH.",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    app = build_app(
        gripper_config=args.gripper_config,
        enable_sam3=args.enable_sam3,
        sam3_model=args.sam3_model,
        sam3_checkpoint=args.sam3_checkpoint,
    )

    import uvicorn

    logger.info(f"Perception server listening on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
