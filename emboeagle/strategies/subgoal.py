# Modified for EmboEagle: package/API integration and monitoring adaptations.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Subgoal strategy — VLM decomposes tasks and monitors progress.

Three ``check_mode`` options control subgoal transitions:

* ``"vlm"``    — VLM progress check every *check_interval* steps.
* ``"timer"``  — pure timer cycling, no VLM calls after decomposition.
* ``"hybrid"`` — VLM-gated for ordered tasks, timer for unordered.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from emboeagle.failure_handlers.vlm import (
    _ACTION_SETS,
    VLMFailureHandler,
    _build_system_prompt,
    _parse_vlm_detection,
)
from emboeagle.private_prompts import private_render as _private_render, prompt_ref as _prompt_ref

from .base import OrchestrationStrategy, SessionState, StrategyContext
from .subgoal_base import (
    CHECK_DONE_SHARED_PROMPT,
    DECOMPOSE_SHARED_PROMPT,
    MAX_RECYCLES,
    SubgoalBaseStrategy,
    _with_vla_front_cam_note,
    parse_json,
)


def _normalize_subgoals(raw_subgoals: list) -> list[str]:
    """Extract plain instruction strings from a list of subgoal entries."""
    out: list[str] = []
    for sg in raw_subgoals:
        if isinstance(sg, dict):
            out.append(sg.get("instruction", str(sg)))
        else:
            out.append(str(sg))
    return out


logger = logging.getLogger(__name__)

# ======================================================================
# Prompts
# ======================================================================

_DECOMPOSE_FORMAT_SUFFIX = _prompt_ref("emboeagle.strategies.subgoal:_DECOMPOSE_FORMAT_SUFFIX:001")
DECOMPOSE_SYSTEM_PROMPT = DECOMPOSE_SHARED_PROMPT + _DECOMPOSE_FORMAT_SUFFIX
CHECK_SYSTEM_PROMPT = _prompt_ref("emboeagle.strategies.subgoal:CHECK_SYSTEM_PROMPT")
CHECK_DONE_SYSTEM_PROMPT = CHECK_DONE_SHARED_PROMPT


# ======================================================================
# Config
# ======================================================================


@dataclass
class SubgoalConfig:
    """Configuration for the subgoal strategy."""

    check_mode: str = "vlm"
    check_interval: int = 40
    subgoal_timeout: int = 9999

    vlm_model: str = "YOUR_VLM_MODEL"
    vlm_temperature: float = 0.0
    vlm_max_tokens: int = 512
    vlm_base_url: str | None = None
    vlm_api_key: str | None = None


# ======================================================================
# Strategy
# ======================================================================


class SubgoalStrategy(SubgoalBaseStrategy):
    """Decompose instructions into subgoals with periodic VLM monitoring."""

    def __init__(
        self,
        ctx: StrategyContext,
        config: SubgoalConfig,
        initial_strategy: OrchestrationStrategy | None = None,
        failure_monitor: str | None = None,
        recovery_mode: str = "replan_tools",
        grasp_seg_mode: str = "sam3",
        place_seg_mode: str | None = None,
        use_front_camera: bool = False,
        max_grasp_attempts: int | None = None,
        stack_mode_enabled: bool = False,
    ):
        super().__init__(
            ctx,
            initial_strategy=initial_strategy,
            failure_monitor=failure_monitor,
            recovery_mode=recovery_mode,
            grasp_seg_mode=grasp_seg_mode,
            place_seg_mode=place_seg_mode,
            use_front_camera=use_front_camera,
            max_grasp_attempts=max_grasp_attempts,
            stack_mode_enabled=stack_mode_enabled,
        )
        self.config = config

    def _should_check(self, state: SessionState) -> bool:
        if self.config.check_mode == "timer":
            return False
        if self.config.check_mode == "hybrid" and not state.subgoals_ordered:
            return False
        return True

    def _get_timeout(self, state: SessionState) -> int:
        return self.config.subgoal_timeout

    # ------------------------------------------------------------------
    # Decomposition
    # ------------------------------------------------------------------

    def _decompose_and_setup(self, obs, state, instruction, image):
        extra = self.ctx.get_vlm_extra_images(obs)
        user_content = self._build_image_message(
            _private_render("emboeagle.strategies.subgoal:_decompose_and_setup:002", f"{instruction}"),
            image,
            extra,
        )
        decompose_prompt = _with_vla_front_cam_note(
            DECOMPOSE_SYSTEM_PROMPT,
            use_front_camera=bool(getattr(self.ctx, "front_image_key", None)),
        )
        t0 = time.time()
        try:
            raw = self._vlm_call(decompose_prompt, user_content)
            elapsed = time.time() - t0
        except Exception as e:
            logger.warning(f"  Decomposition VLM call failed: {e}")
            state.subgoals = [instruction]
            state.subgoals_ordered = False
            state.rewritten_instruction = instruction
            state.log({
                "type": "decompose",
                "instruction": instruction,
                "subgoals": [instruction],
                "ordered": False,
                "fallback": "vlm_call_failed",
                "error": str(e),
            })
            return

        logger.info(f"  Decompose raw ({elapsed:.1f}s): {raw[:500]}")

        parse_error: str | None = None
        try:
            data = parse_json(raw)
            subgoals = data.get("subgoals", [])
            if not isinstance(subgoals, list) or not subgoals:
                raise ValueError("empty or invalid subgoals list")
            subgoals = _normalize_subgoals(subgoals)
            ordered = bool(data.get("ordered", False))
        except (ValueError, KeyError) as e:
            logger.warning(f"  Cannot parse decomposition: {e}")
            subgoals = [instruction]
            ordered = False
            parse_error = str(e)

        state.subgoals = subgoals
        state.subgoals_ordered = ordered

        log_entry = {
            "type": "decompose",
            "instruction": instruction,
            "subgoals": list(subgoals),
            "ordered": ordered,
            "vlm_latency_s": round(elapsed, 2),
        }
        if parse_error is not None:
            log_entry["fallback"] = "parse_failed"
            log_entry["error"] = parse_error
        state.log(log_entry)

        if subgoals:
            state.rewritten_instruction = subgoals[0]
            obs = self.ctx.set_prompt(obs, subgoals[0])
            tag = "ORDERED" if ordered else "UNORDERED"
            logger.info(
                f"Episode {state.episode_id}: "
                f"{len(subgoals)} subgoal(s) [{tag}] for: \"{instruction}\""
            )
            for i, sg in enumerate(subgoals):
                logger.info(f"  [{i + 1}/{len(subgoals)}] {sg}")
        else:
            state.rewritten_instruction = instruction

    # ------------------------------------------------------------------
    # VLM check: routes to binary or full
    # ------------------------------------------------------------------

    def _check_subgoal(self, obs, state, image):
        if self.config.check_mode == "hybrid":
            return self._check_binary(obs, state, image)
        return self._check_full(obs, state, image)

    def _check_binary(self, obs, state, image):
        """Simplified binary check: done or not done."""
        current_sg = state.subgoals[state.current_subgoal_idx]
        total = len(state.subgoals)

        text = _private_render("emboeagle.strategies.subgoal:_check_binary:003", f"{current_sg}")
        extra = self.ctx.get_vlm_extra_images(obs)
        primary_label, extra_labels = self.ctx.vlm_camera_labels
        user_content = self._build_check_message(
            text,
            state.initial_image,
            image,
            extra,
            initial_extra_images=state.initial_extra_images,
            primary_label=primary_label,
            extra_labels=extra_labels,
        )

        t0 = time.time()
        try:
            raw = self._vlm_call(CHECK_DONE_SYSTEM_PROMPT, user_content)
            elapsed = time.time() - t0
        except Exception as e:
            logger.warning(f"  Check VLM call failed: {e}; continuing")
            return obs, state

        logger.info(f"  Check-done raw ({elapsed:.1f}s): {raw[:500]}")

        done = False
        try:
            data = parse_json(raw)
            done = bool(data.get("done", False))
        except ValueError:
            pass

        if done and state.current_subgoal_idx < total - 1:
            self._advance_subgoal(obs, state)
            state.log({
                "type": "check",
                "action": "update",
                "update_mode": "advance",
                "subgoal_idx": state.current_subgoal_idx,
                "instruction": state.rewritten_instruction,
                "vlm_latency_s": round(elapsed, 2),
            })
        elif done:
            if self._recycle_count < MAX_RECYCLES:
                if self._recycle(obs, state, image):
                    obs = self.ctx.set_prompt(obs, state.rewritten_instruction)
                    state.log({
                        "type": "check",
                        "action": "update",
                        "update_mode": "advance",
                        "subgoal_idx": state.current_subgoal_idx,
                        "instruction": state.rewritten_instruction,
                        "vlm_latency_s": round(elapsed, 2),
                    })
                    self._store_vlm_check(state, done=True, action="update")
                    return obs, state
            state.log({
                "type": "check",
                "action": "update",
                "update_mode": "advance",
                "subgoal_idx": state.current_subgoal_idx,
                "instruction": state.rewritten_instruction,
                "vlm_latency_s": round(elapsed, 2),
            })
        else:
            state.log({
                "type": "check",
                "action": "continue",
                "subgoal_idx": state.current_subgoal_idx,
                "vlm_latency_s": round(elapsed, 2),
            })

        self._store_vlm_check(state, done=done, action="update" if done else "continue")
        return obs, state

    def _check_full(self, obs, state, image):
        """Monitor progress using the same native result as the periodic handler."""
        current = state.subgoals[state.current_subgoal_idx]
        text = _private_render(
            "emboeagle.strategies.subgoal:_check_full:004",
            f"{state.original_instruction}",
            f"{current}",
            f"{state.subgoals[state.current_subgoal_idx + 1:]}",
        )
        primary, extras = self.ctx.vlm_camera_labels
        content = self._build_check_message(
            text,
            state.initial_image,
            image,
            self.ctx.get_vlm_extra_images(obs),
            initial_extra_images=state.initial_extra_images,
            primary_label=primary,
            extra_labels=extras,
        )
        prompt = _build_system_prompt(
            _ACTION_SETS["replan_tools"],
            use_front_camera=bool(getattr(self.ctx, "front_image_key", None)),
            stack_mode_enabled=self._stack_mode_enabled,
        )
        started = time.time()
        try:
            raw = self._vlm_call(prompt, content)
        except Exception as exc:
            logger.warning("Monitor call failed: %s", exc)
            return obs, state
        result = _parse_vlm_detection(raw, _ACTION_SETS["replan_tools"])
        VLMFailureHandler._store_check_result(state, result)
        state.log(dict(
            type="check",
            **result.as_payload(),
            subgoal_idx=state.current_subgoal_idx,
            vlm_latency_s=round(time.time() - started, 2),
        ))
        obs, state = self._execute_handler_result(obs, state, result)
        if state.rewritten_instruction:
            obs = self.ctx.set_prompt(obs, state.rewritten_instruction)
        return obs, state

    # ------------------------------------------------------------------
    # Replanning
    # ------------------------------------------------------------------

    def _apply_recycle_subgoals(self, obs, state, data):
        subgoals = _normalize_subgoals(data["subgoals"])
        state.subgoals = subgoals
        state.current_subgoal_idx = 0
        state.rewritten_instruction = subgoals[0]

        logger.info(f"  Recycle: {len(subgoals)} new subgoals")
        for i, sg in enumerate(subgoals):
            logger.info(f"    [{i + 1}] {sg}")

        state.log({
            "type": "recycle",
            "recycle_count": self._recycle_count,
            "new_subgoals": subgoals,
        })
        return True

    @staticmethod
    def _store_vlm_check(state: SessionState, *, done: bool, action: str) -> None:
        state.vlm_check_result = dict(
            done=done,
            action=action,
            status="achieved" if done else "ongoing",
            update_mode="advance" if action == "update" else None,
            repair_plan=[],
            reason="binary progress check",
        )
        state.vlm_check_infer_step = state.infer_count
