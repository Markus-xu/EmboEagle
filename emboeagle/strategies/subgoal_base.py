# Modified for EmboEagle: streamlined subgoal strategy base for closed-loop VLM monitoring.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Base class and utilities for subgoal-based orchestration strategies.

Provides shared VLM plumbing (client, message building, JSON parsing),
episode lifecycle (decomposition, periodic/gated monitoring, advancement),
and replanning infrastructure.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

import numpy as np

from emboeagle.failure_handlers.base import (
    ACTION_ASSIST,
    ACTION_CONTINUE,
    ACTION_RECOVERY,
    ACTION_UPDATE,
    HandlerResult,
)
from emboeagle.private_prompts import (
    private_render as _private_render,
    private_text as _private_text,
    prompt_ref as _prompt_ref,
)
from emboeagle.vlm import encode_image_b64, parse_json

from .base import OrchestrationStrategy, SessionState, StrategyContext

if TYPE_CHECKING:
    from emboeagle.failure_handlers.base import FailureHandler

logger = logging.getLogger(__name__)

# ======================================================================
# Shared constants & target phrase helper
# ======================================================================

MAX_RECYCLES = 3

_GRASP_VERBS = {"pick up", "grasp", "grab", "lift", "pick", "put", "place"}
_DEST_PREPS = {
    " and place ",
    " and put ",
    " and drop ",
    " into ",
    " onto ",
    " in ",
    " on ",
    " to ",
}


def _extract_target_object(instruction: str) -> str:
    """Extract the target object phrase from a pick-and-place instruction."""
    low = instruction.lower()
    verb_end = -1
    for verb in sorted(_GRASP_VERBS, key=len, reverse=True):
        idx = low.find(verb)
        if idx >= 0:
            verb_end = idx + len(verb)
            break
    if verb_end < 0:
        return instruction

    rest = instruction[verb_end:].strip()
    for article in ("the ", "a ", "an "):
        if rest.lower().startswith(article):
            rest = rest[len(article):]
            break

    rest_low = rest.lower()
    cut = len(rest)
    for prep in _DEST_PREPS:
        idx = rest_low.find(prep)
        if 0 < idx < cut:
            cut = idx

    result = rest[:cut].strip().rstrip(".,;")
    return result if result else instruction


DECOMPOSE_SHARED_PROMPT = _prompt_ref("emboeagle.strategies.subgoal_base:DECOMPOSE_SHARED_PROMPT:001")
CHECK_DONE_SHARED_PROMPT = _prompt_ref("emboeagle.strategies.subgoal_base:CHECK_DONE_SHARED_PROMPT:003")
_FRONT_CAM_NOTE = _prompt_ref("emboeagle.strategies.subgoal_base:_FRONT_CAM_NOTE:005")
RECYCLE_SYSTEM_PROMPT = _prompt_ref("emboeagle.strategies.subgoal_base:RECYCLE_SYSTEM_PROMPT:006")


def _with_vla_front_cam_note(base_prompt: str, use_front_camera: bool) -> str:
    """Append ``_FRONT_CAM_NOTE`` to a system prompt when the front camera is active."""
    if not use_front_camera:
        return base_prompt
    return base_prompt + _FRONT_CAM_NOTE


# ======================================================================
# Base strategy
# ======================================================================


class SubgoalBaseStrategy(OrchestrationStrategy):
    """Base class for strategies that decompose tasks into ordered subgoals."""

    DEFAULT_MAX_GRASP_ATTEMPTS = 2

    def __init__(
        self,
        ctx: StrategyContext,
        initial_strategy: OrchestrationStrategy | None = None,
        failure_monitor: str | None = None,
        recovery_mode: str = "replan_tools",
        grasp_seg_mode: str = "sam3",
        place_seg_mode: str | None = None,
        use_front_camera: bool = False,
        max_grasp_attempts: int | None = None,
        stack_mode_enabled: bool = False,
    ):
        super().__init__(ctx)
        self.initial_strategy = initial_strategy
        self._client = None
        self._recycle_count = 0
        self._original_subgoals: list[str] = []
        self._grasp_seg_mode = grasp_seg_mode
        self._place_seg_mode: str | None = place_seg_mode
        self._use_front_camera = use_front_camera
        self._stack_mode_enabled = bool(stack_mode_enabled)
        self._max_grasp_attempts: int = (
            max_grasp_attempts
            if max_grasp_attempts is not None
            else self.DEFAULT_MAX_GRASP_ATTEMPTS
        )
        self._recovery_mode: str = recovery_mode
        self._failure_monitor_mode = failure_monitor
        self._failure_handler: "FailureHandler | None" = None
        self._failure_retries: int = 0
        self._grasp_attempts: int = 0

        if failure_monitor == "vlm":
            logger.info(f"VLM failure handler enabled: recovery={recovery_mode}")
        elif failure_monitor is not None:
            raise ValueError(f"Unsupported failure_monitor={failure_monitor!r}; expected 'vlm' or None")

    # ------------------------------------------------------------------
    # VLM failure handler (lazy creation)
    # ------------------------------------------------------------------

    def _create_vlm_handler(self) -> None:
        from emboeagle.failure_handlers.vlm import VLMFailureHandler

        primary_label, extra_labels = self.ctx.vlm_camera_labels
        self._failure_handler = VLMFailureHandler(
            vlm_call_fn=self._vlm_call,
            image_builder_fn=self._build_check_message,
            get_vlm_image_fn=self.ctx.get_vlm_image,
            get_extra_images_fn=self.ctx.get_vlm_extra_images,
            check_interval=self.config.check_interval,
            recovery_mode=self._recovery_mode,
            primary_label=primary_label,
            extra_labels=extra_labels,
            use_front_camera=bool(getattr(self.ctx, "front_image_key", None)),
            stack_mode_enabled=self._stack_mode_enabled,
        )

    # ------------------------------------------------------------------
    # VLM client
    # ------------------------------------------------------------------

    @property
    def client(self):
        """Lazy-initialised OpenAI-compatible client."""
        if self._client is None:
            import openai
            import os

            kwargs: dict = {}
            if self.config.vlm_base_url:
                kwargs["base_url"] = self.config.vlm_base_url
            if self.config.vlm_api_key:
                kwargs["api_key"] = self.config.vlm_api_key
            elif os.environ.get("VLM_API_KEY"):
                kwargs["api_key"] = os.environ["VLM_API_KEY"]
            self._client = openai.OpenAI(**kwargs)
        return self._client

    def _vlm_call(
        self,
        system_prompt: str,
        user_content: list[dict],
        max_tokens: int | None = None,
    ) -> str:
        """Single VLM call via the OpenAI-compatible backend."""
        from emboeagle.vlm import chat_create

        response = chat_create(
            self.client,
            model=self.config.vlm_model,
            temperature=self.config.vlm_temperature,
            max_tokens=max_tokens or self.config.vlm_max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        )
        choice = response.choices[0]
        if choice.finish_reason == "length":
            logger.warning(
                "VLM response truncated by max_tokens "
                f"({max_tokens or self.config.vlm_max_tokens})"
            )
        return choice.message.content.strip()

    # ------------------------------------------------------------------
    # Message builders
    # ------------------------------------------------------------------

    @staticmethod
    def _build_image_message(
        text: str,
        image: np.ndarray,
        extra_images: list[np.ndarray] | None,
    ) -> list[dict]:
        """Build user-content list with text and image(s)."""
        has_extra = extra_images and len(extra_images) > 0
        if has_extra:
            preamble = _private_render(
                "emboeagle.strategies.subgoal_base:_build_image_message:008",
                f"{1 + len(extra_images)}",
            )
            for i in range(len(extra_images)):
                preamble += _private_render(
                    "emboeagle.strategies.subgoal_base:_build_image_message:009",
                    f"{i + 2}",
                    f"{i + 2}",
                )
            preamble += _private_text(
                "emboeagle.strategies.subgoal_base:_build_image_message:010"
            )
            text = preamble + text

        content: list[dict] = [{"type": "text", "text": text}]

        def _add(img: np.ndarray) -> None:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{encode_image_b64(img)}"},
            })

        _add(image)
        if extra_images:
            for img in extra_images:
                _add(img)
        return content

    @staticmethod
    def _build_check_message(
        text: str,
        initial_image: np.ndarray | None,
        current_image: np.ndarray,
        extra_images: list[np.ndarray] | None,
        initial_extra_images: list[np.ndarray] | None = None,
        *,
        primary_label: str = _prompt_ref("emboeagle.strategies.subgoal_base:_build_check_message:011"),
        extra_labels: list[str] | None = None,
    ) -> list[dict]:
        """Build user-content with interleaved BEFORE and NOW images."""
        if initial_image is None:
            return SubgoalBaseStrategy._build_image_message(text, current_image, extra_images)

        has_now_extra = extra_images and len(extra_images) > 0
        has_before_extra = initial_extra_images and len(initial_extra_images) > 0
        content: list[dict] = []

        def _add_text(t: str) -> None:
            content.append({"type": "text", "text": t})

        def _add_img(img: np.ndarray) -> None:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{encode_image_b64(img)}"},
            })

        _add_text(_private_render("emboeagle.strategies.subgoal_base:_build_check_message:012", f"{primary_label}"))
        _add_img(initial_image)
        if has_before_extra:
            for i, img in enumerate(initial_extra_images):
                label = (
                    extra_labels[i]
                    if extra_labels and i < len(extra_labels)
                    else _private_text("emboeagle.strategies.subgoal_base:_build_check_message:013")
                )
                _add_text(_private_render("emboeagle.strategies.subgoal_base:_build_check_message:014", f"{label}"))
                _add_img(img)

        _add_text(_private_render("emboeagle.strategies.subgoal_base:_build_check_message:015", f"{primary_label}"))
        _add_img(current_image)
        if has_now_extra:
            for i, img in enumerate(extra_images):
                label = (
                    extra_labels[i]
                    if extra_labels and i < len(extra_labels)
                    else _private_text("emboeagle.strategies.subgoal_base:_build_check_message:016")
                )
                _add_text(_private_render("emboeagle.strategies.subgoal_base:_build_check_message:017", f"{label}"))
                _add_img(img)

        _add_text(text)
        return content

    # ------------------------------------------------------------------
    # Episode lifecycle
    # ------------------------------------------------------------------

    def process(self, obs: dict, state: SessionState) -> tuple[dict, SessionState]:
        prompt = self.ctx.get_prompt(obs)
        if prompt is None:
            return obs, state

        if self._is_new_episode(obs, state):
            obs, state = self._on_new_episode(obs, state, prompt)
        else:
            obs, state = self._on_step(obs, state)

        return self._post_process(obs, state)

    def _on_new_episode(
        self, obs: dict, state: SessionState, prompt: str,
    ) -> tuple[dict, SessionState]:
        state.original_instruction = prompt
        state.subgoals = []
        state.current_subgoal_idx = 0
        state.step_at_last_check = state.episode_step
        state.step_at_subgoal_start = state.episode_step
        self._recycle_count = 0
        self._failure_retries = 0
        self._grasp_attempts = 0

        if self._failure_monitor_mode == "vlm" and self._failure_handler is None:
            self._create_vlm_handler()
        if self._failure_handler is not None:
            self._failure_handler.on_episode_start(obs, state)

        image = self.ctx.get_vlm_image(obs)
        if image is not None:
            state.initial_image = image.copy()
        extra = self.ctx.get_vlm_extra_images(obs)
        state.initial_extra_images = [e.copy() for e in extra] if extra else None

        if self.initial_strategy is not None:
            obs, state = self.initial_strategy.process(obs, state)
            prompt = self.ctx.get_prompt(obs) or prompt
            state.subgoals = []
            state.current_subgoal_idx = 0
            state.step_at_last_check = state.episode_step
            state.step_at_subgoal_start = state.episode_step

        if image is None:
            logger.warning(f"No image at '{self.ctx.image_key}', skipping decomposition")
            state.rewritten_instruction = prompt
            return obs, state

        self._decompose_and_setup(obs, state, prompt, image)
        if state.subgoals:
            self._original_subgoals = list(state.subgoals)
        if state.rewritten_instruction:
            obs = self.ctx.set_prompt(obs, state.rewritten_instruction)
        return obs, state

    def _on_step(self, obs: dict, state: SessionState) -> tuple[dict, SessionState]:
        self._on_frame(obs, state)

        if self._failure_handler is not None:
            handler_result = self._failure_handler.step(obs, state)
            if handler_result is not None:
                obs, state = self._execute_handler_result(obs, state, handler_result)
                if state.rewritten_instruction:
                    obs = self.ctx.set_prompt(obs, state.rewritten_instruction)
                if (
                    handler_result.action == ACTION_UPDATE
                    or (
                        handler_result.action in (ACTION_RECOVERY, ACTION_ASSIST)
                        and len(handler_result.repair_plan) == 1
                        and handler_result.repair_plan[0]["op"] in {"grasp", "place"}
                    )
                ):
                    return obs, state

        steps_since_check = state.episode_step - state.step_at_last_check
        steps_on_subgoal = state.episode_step - state.step_at_subgoal_start
        if (
            self._failure_handler is None
            and state.subgoals
            and self._should_check(state)
            and steps_since_check >= self.config.check_interval
        ):
            state.step_at_last_check = state.episode_step
            image = self.ctx.get_vlm_image(obs)
            if image is not None:
                obs, state = self._check_subgoal(obs, state, image)

        timeout = self._get_timeout(state)
        if state.subgoals and steps_on_subgoal >= timeout:
            if state.current_subgoal_idx < len(state.subgoals) - 1:
                self._advance_subgoal(obs, state)
                state.log({
                    "type": "subgoal_timeout",
                    "subgoal_idx": state.current_subgoal_idx,
                    "instruction": state.rewritten_instruction,
                })
            elif state.episode_step - getattr(self, "_step_at_last_recycle_attempt", -timeout) >= timeout:
                self._step_at_last_recycle_attempt = state.episode_step
                if self._recycle_count < MAX_RECYCLES:
                    image = self.ctx.get_vlm_image(obs)
                    if image is not None and self._recycle(obs, state, image):
                        obs = self.ctx.set_prompt(obs, state.rewritten_instruction)
                        state.log({
                            "type": "subgoal_timeout_recycle",
                            "subgoal_idx": state.current_subgoal_idx,
                            "instruction": state.rewritten_instruction,
                            "new_subgoals": state.subgoals,
                        })

        if state.rewritten_instruction:
            obs = self.ctx.set_prompt(obs, state.rewritten_instruction)
        return obs, state

    # ------------------------------------------------------------------
    # Native 4-way handler result dispatch
    # ------------------------------------------------------------------

    def _execute_handler_result(self, obs, state, result: HandlerResult):
        """Dispatch the four native actions without deriving a route from status."""
        sg_idx = state.current_subgoal_idx
        if (
            result.action == ACTION_RECOVERY
            or (result.action == ACTION_UPDATE and result.update_mode == "replan")
        ):
            state._last_failure_event = dict(
                reason=result.reason,
                confidence=round(result.confidence, 2),
                recovery_mode=result.action,
            )

        if result.action == ACTION_UPDATE:
            if result.update_mode == "advance":
                if sg_idx < len(state.subgoals) - 1:
                    self._advance_subgoal(obs, state)
                elif self._recycle_count < MAX_RECYCLES:
                    image = self.ctx.get_vlm_image(obs)
                    if image is not None and self._recycle(obs, state, image):
                        logger.info(f"Last subgoal done; recycled -> {len(state.subgoals)} subgoal(s)")
            elif result.update_mode == "replan":
                if self._recycle_count >= MAX_RECYCLES:
                    state.log({
                        "type": "replan_failed",
                        "reason": "max recycles reached",
                        "subgoal_idx": sg_idx,
                        "recycle_count": self._recycle_count,
                    })
                else:
                    image = self.ctx.get_vlm_image(obs)
                    if image is not None and self._recycle(obs, state, image):
                        logger.info(f"Replanned -> {len(state.subgoals)} subgoal(s)")
                    else:
                        state.log({
                            "type": "replan_failed",
                            "reason": "recycle returned False",
                            "subgoal_idx": sg_idx,
                        })
        elif result.action in (ACTION_RECOVERY, ACTION_ASSIST):
            raise ValueError("Recovery and assist actions require a configured task executor")
        elif result.action == ACTION_CONTINUE:
            if result.instruction:
                state.rewritten_instruction = result.instruction
                state.flush_actions = True

        if result.action != ACTION_CONTINUE:
            state.step_at_subgoal_start = state.episode_step
            state.step_at_last_check = state.episode_step
            if self._failure_handler is not None:
                self._failure_handler.on_subgoal_advanced(obs, state, state.current_subgoal_idx)
        return obs, state

    # ------------------------------------------------------------------
    # State transitions & replanning
    # ------------------------------------------------------------------

    def _reset_detection_state(self, obs: dict, state: SessionState) -> None:
        state.step_at_subgoal_start = state.episode_step
        state.step_at_last_check = state.episode_step
        self._failure_retries = 0
        self._grasp_attempts = 0
        if self._failure_handler is not None:
            self._failure_handler.on_subgoal_advanced(obs, state, state.current_subgoal_idx)

    def _apply_new_instruction(self, obs: dict, state: SessionState, instruction: str) -> None:
        state.rewritten_instruction = instruction
        state.flush_actions = True
        self._reset_detection_state(obs, state)

    def _apply_new_subgoals(self, obs: dict, state: SessionState, subgoals: list[str]) -> None:
        state.subgoals = subgoals
        state.subgoals_ordered = True
        state.current_subgoal_idx = 0
        state.rewritten_instruction = subgoals[0]
        state.flush_actions = True
        if not self._original_subgoals:
            self._original_subgoals = list(subgoals)
        self._reset_detection_state(obs, state)

    def _advance_subgoal(self, obs: dict, state: SessionState) -> None:
        """Move to the next subgoal. Does NOT log — caller logs."""
        state.current_subgoal_idx += 1
        new_sg = state.subgoals[state.current_subgoal_idx]
        state.rewritten_instruction = new_sg
        self._reset_detection_state(obs, state)
        logger.info(f"  -> Subgoal [{state.current_subgoal_idx + 1}/{len(state.subgoals)}]: \"{new_sg}\"")
        self._on_subgoal_advanced(obs, state, state.current_subgoal_idx)

    def _replan_vocabulary(self):
        return self._original_subgoals

    def _recycle(
        self,
        obs: dict,
        state: SessionState,
        current_image: np.ndarray,
        regression_context: str | None = None,
    ) -> bool:
        """Query the VLM for remaining subgoals and apply them via subclass hook."""
        self._recycle_count += 1
        logger.info(f"Replanning attempt {self._recycle_count}/{MAX_RECYCLES}")

        text = _private_render(
            "emboeagle.strategies.subgoal_base:_recycle:022",
            f"{state.original_instruction}",
        )
        vocabulary = self._replan_vocabulary()
        if vocabulary:
            numbered = "\n".join(f"  {i + 1}. {sg}" for i, sg in enumerate(vocabulary))
            text += _private_render("emboeagle.strategies.subgoal_base:_recycle:023", f"{numbered}")
        if regression_context:
            text += _private_render("emboeagle.strategies.subgoal_base:_recycle:024", f"{regression_context}")
        text += _private_text("emboeagle.strategies.subgoal_base:_recycle:025")

        primary_label, extra_labels = self.ctx.vlm_camera_labels
        include_wrists = getattr(self, "replan_with_wrist_views", False)
        user_content = self._build_check_message(
            text,
            state.initial_image,
            current_image,
            extra_images=self.ctx.get_vlm_extra_images(obs) if include_wrists else None,
            initial_extra_images=state.initial_extra_images if include_wrists else None,
            primary_label=primary_label,
            extra_labels=extra_labels,
        )

        recycle_prompt = _with_vla_front_cam_note(
            RECYCLE_SYSTEM_PROMPT,
            use_front_camera=bool(getattr(self.ctx, "front_image_key", None)),
        )
        t0 = time.time()
        try:
            raw = self._vlm_call(recycle_prompt, user_content, max_tokens=1024)
            elapsed = time.time() - t0
        except Exception as e:
            logger.warning(f"Replan VLM call failed: {e}")
            state.log({"type": "recycle_vlm_error", "error": str(e), "recycle_count": self._recycle_count})
            return False

        logger.info(f"Replan VLM responded in {elapsed:.1f}s: {raw[:200]}")

        try:
            data = parse_json(raw)
            if data.get("done", False) or not data.get("subgoals"):
                state.log({
                    "type": "recycle_rejected",
                    "reason": "done=true or empty subgoals",
                    "vlm_raw": raw[:500],
                    "recycle_count": self._recycle_count,
                })
                return False
            result = self._apply_recycle_subgoals(obs, state, data)
            if result:
                state.flush_actions = True
                self._reset_detection_state(obs, state)
                self._on_subgoal_advanced(obs, state, state.current_subgoal_idx)
            return result
        except (ValueError, KeyError) as e:
            state.log({
                "type": "recycle_parse_error",
                "error": str(e),
                "vlm_raw": raw[:500],
                "recycle_count": self._recycle_count,
            })
            return False

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------

    def _decompose_and_setup(
        self, obs: dict, state: SessionState, instruction: str, image: np.ndarray,
    ) -> None:
        raise NotImplementedError

    def _check_subgoal(
        self, obs: dict, state: SessionState, image: np.ndarray,
    ) -> tuple[dict, SessionState]:
        raise NotImplementedError

    def _apply_recycle_subgoals(self, obs: dict, state: SessionState, data: dict) -> bool:
        raise NotImplementedError

    def _on_frame(self, obs: dict, state: SessionState) -> None:
        pass

    def _on_subgoal_advanced(self, obs: dict, state: SessionState, idx: int) -> None:
        pass

    def _post_process(self, obs: dict, state: SessionState) -> tuple[dict, SessionState]:
        return obs, state

    def _should_check(self, state: SessionState) -> bool:
        return True

    def _get_timeout(self, state: SessionState) -> int:
        return self.config.subgoal_timeout
