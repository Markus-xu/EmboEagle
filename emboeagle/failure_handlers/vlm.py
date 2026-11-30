# Modified for EmboEagle: package/API integration and monitoring adaptations.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VLM monitoring with native diagnostic states and four executable actions."""
from __future__ import annotations

from emboeagle.private_prompts import private_text as _private_text, private_render as _private_render
import json
import logging
import time
from typing import Any, Callable

from emboeagle.monitor_protocol import (
    MonitorProtocolError, build_monitor_prompt, validate_monitor_response,
)
from .base import (
    ACTION_CONTINUE, ACTION_UPDATE, ACTION_RECOVERY, ACTION_ASSIST,
    STATUS_ONGOING, STATUS_ACHIEVED, STATUS_ABNORMAL, FailureHandler, HandlerResult,
)

logger = logging.getLogger(__name__)
_UPDATES = {ACTION_CONTINUE, ACTION_UPDATE}
_INTERVENTIONS = {ACTION_CONTINUE, ACTION_UPDATE, ACTION_RECOVERY, ACTION_ASSIST}
_ACTION_SETS = {
    'replan': _UPDATES,
    **{name: _INTERVENTIONS for name in
       ['replan_grasp', 'grasp', 'place', 'replan_place', 'tools', 'replan_tools']},
}


def _build_system_prompt(available_actions, *, use_front_camera=False, stack_mode_enabled=False):
    return build_monitor_prompt(available_actions, use_front_camera=use_front_camera,
                                stack_mode_enabled=stack_mode_enabled)


def _parse_vlm_detection(raw, available_actions):
    try:
        data = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise MonitorProtocolError('Monitor response must be a JSON object') from exc
    validate_monitor_response(data)
    if data['action'] not in available_actions:
        raise MonitorProtocolError('Action is unavailable in this monitor configuration')
    return HandlerResult(**data)


class VLMFailureHandler(FailureHandler):
    """Periodic VLM-based failure detection and action selection.

    Parameters
    ----------
    vlm_call_fn:
        Callable ``(system_prompt, user_content) -> str`` that makes
        a VLM API call.  Provided by the strategy layer.
    image_builder_fn:
        Callable ``(text, initial_image, current_image, extra_images,
        initial_extra_images) -> list[dict]`` that builds the
        multi-image user content.  Provided by the strategy layer.
    get_vlm_image_fn:
        Callable ``(obs) -> np.ndarray | None`` that extracts the VLM
        image from an observation dict.
    get_extra_images_fn:
        Callable ``(obs) -> list[np.ndarray] | None`` that extracts
        extra camera images from an observation dict.
    check_interval:
        Number of sim steps between VLM checks.  Gated by step delta
        against ``state.episode_step`` so cadence is invariant across
        VLAs whose action chunks differ in length.
    recovery_mode:
        Controls available actions: ``"replan"``, ``"replan_grasp"``,
        or ``"grasp"``.
    """

    def __init__(
        self,
        vlm_call_fn: Callable,
        image_builder_fn: Callable,
        get_vlm_image_fn: Callable,
        get_extra_images_fn: Callable,
        check_interval: int = 80,
        recovery_mode: str = "replan",
        primary_label: str = "External camera",
        extra_labels: list[str] | None = None,
        use_front_camera: bool = False,
        stack_mode_enabled: bool = False,
    ):
        self._vlm_call = vlm_call_fn
        self._build_check_message = image_builder_fn
        self._get_vlm_image = get_vlm_image_fn
        self._get_extra_images = get_extra_images_fn
        self._check_interval = check_interval
        self._primary_label = primary_label
        self._extra_labels = extra_labels

        if recovery_mode not in _ACTION_SETS:
            raise ValueError(
                f"Invalid recovery_mode {recovery_mode!r} for VLM handler, "
                f"expected one of {list(_ACTION_SETS)}"
            )
        self._available_actions = _ACTION_SETS[recovery_mode]
        self._system_prompt = _build_system_prompt(
            self._available_actions,
            use_front_camera=use_front_camera,
            stack_mode_enabled=stack_mode_enabled,
        )

        # Per-episode state — sim step at which the last VLM check
        # fired.  Cadence is gated by step delta against
        # ``state.episode_step`` so that VLA chunks of different sizes
        # produce the same wall-clock check frequency.
        self._step_at_last_check: int = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def on_episode_start(self, obs: dict, state: Any) -> None:
        self._step_at_last_check = state.episode_step

    def on_subgoal_advanced(self, obs: dict, state: Any, idx: int) -> None:
        self._step_at_last_check = state.episode_step

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def step(self, obs: dict, state: Any) -> HandlerResult | None:
        """Run periodic VLM detection.

        Returns ``None`` if it's not time to check yet.
        """
        # Not time to check yet
        if (state.episode_step - self._step_at_last_check
                < self._check_interval):
            return None

        # No subgoals to check against
        if not state.subgoals:
            logger.warning("  VLM handler: no subgoals, skipping")
            return None

        self._step_at_last_check = state.episode_step
        logger.info(
            f"  VLM handler: checking subgoal {state.current_subgoal_idx+1}/"
            f"{len(state.subgoals)} at step {state.episode_step}"
        )

        # Get current image
        current_image = self._get_vlm_image(obs)
        if current_image is None:
            logger.warning("  VLM handler: current_image is None, skipping")
            return None

        # Build context
        sg_idx = state.current_subgoal_idx
        current_sg = state.subgoals[sg_idx]
        total = len(state.subgoals)

        remaining = state.subgoals[sg_idx + 1:]
        if remaining:
            remaining_str = _private_text('emboeagle.failure_handlers.vlm:step:001') + "\n".join(
                f"  {i}. {s}"
                for i, s in enumerate(remaining, start=sg_idx + 2)
            )
        else:
            remaining_str = _private_text('emboeagle.failure_handlers.vlm:step:002')

        text = (
            _private_render('emboeagle.failure_handlers.vlm:step:003', f'{state.original_instruction}', f'{sg_idx + 1}', f'{total}', f'{current_sg}', f'{remaining_str}')
        )

        # Build message with BEFORE + NOW images
        extra_images = self._get_extra_images(obs)
        user_content = self._build_check_message(
            text,
            state.initial_image,
            current_image,
            extra_images,
            initial_extra_images=state.initial_extra_images,
            primary_label=self._primary_label,
            extra_labels=self._extra_labels,
        )

        # VLM call
        t0 = time.time()
        try:
            raw = self._vlm_call(self._system_prompt, user_content)
            elapsed = time.time() - t0
        except Exception as e:
            logger.warning(f"  VLM detection call failed: {e}; continuing")
            return None

        logger.info(f"  VLM detect raw ({elapsed:.1f}s): {raw[:500]}")

        # Parse result
        result = _parse_vlm_detection(raw, self._available_actions)
        result.extra["vlm_latency_s"] = round(elapsed, 2)
        result.extra["vlm_raw"] = raw

        # Log
        status_icon = {
            STATUS_ACHIEVED: "✓",
            STATUS_ABNORMAL: "⚠",
            STATUS_ONGOING: "…",
        }.get(result.status, "?")

        action_icon = {
            ACTION_UPDATE: "→",
            ACTION_RECOVERY: "↻",
            ACTION_CONTINUE: "…",
            ACTION_ASSIST: "🤏",
        }.get(result.action, "?")

        logger.info(
            f"  {status_icon} VLM detect [{sg_idx + 1}/{total}]: "
            f"status={result.status}, action={result.action} "
            f"{action_icon} — {result.reason} ({elapsed:.1f}s)"
        )

        # Always retain the native diagnostic status and action in state.
        self._store_check_result(state, result)
        state.log({
            "type": "vlm_detect",
            "status": result.status,
            "action": result.action,
            "reason": result.reason,
            "subgoal_idx": sg_idx,
            "subgoal": current_sg,
            "update_mode": result.update_mode,
            "repair_plan": result.repair_plan,
            "vlm_latency_s": round(elapsed, 2),
            "vlm_raw": raw[:500],
            "step_count": state.infer_count,
        })

        # Continuation is independent of the diagnostic status.
        if result.action == ACTION_CONTINUE:
            return None

        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _store_check_result(state: Any, result: HandlerResult) -> None:
        """Store check result on state for video annotation."""
        state.vlm_check_result = {
            "done": result.status == STATUS_ACHIEVED,
            "status": result.status,
            "action": result.action,
            "update_mode": result.update_mode,
            "repair_plan": result.repair_plan,
            "reason": result.reason,
        }
        state.vlm_check_infer_step = state.infer_count
