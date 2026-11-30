# Modified for EmboEagle: simplified OpenAI-compatible VLM client and shared utilities.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VLM API client and shared utilities (:func:`chat_create`, :func:`encode_image_b64`, :func:`parse_json`)."""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
from abc import ABC, abstractmethod

import numpy as np
from PIL import Image

from emboeagle.private_prompts import private_render as _private_render

logger = logging.getLogger(__name__)


# Models that reject `temperature` (OpenAI reasoning models and newer Claude).
_NO_TEMPERATURE_RE = re.compile(
    r"/(gpt-5(?:\.\d+)?|o[134]|(?:bedrock-)?claude-opus-4-(?:[7-9]|\d\d))(?:[-/]|$)"
)
_OPENAI_REASONING_RE = re.compile(r"/(gpt-5(?:\.\d+)?|o[134])(?:[-/]|$)")


def is_reasoning_model(model: str) -> bool:
    """Whether *model* rejects ``temperature`` (covers gpt-5+, o-series, Claude Opus 4.7+)."""
    return bool(_NO_TEMPERATURE_RE.search(model))


def chat_create(
    client,
    *,
    model: str,
    messages,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    **extra,
):
    """Wrapper around ``client.chat.completions.create`` handling reasoning vs standard models."""
    from emboeagle.private_prompts import resolve_prompt_data

    kwargs = dict(model=model, messages=resolve_prompt_data(messages), **extra)
    if is_reasoning_model(model):
        if _OPENAI_REASONING_RE.search(model):
            if max_tokens is not None and "max_completion_tokens" not in kwargs:
                kwargs["max_completion_tokens"] = max(max_tokens * 4, 2048)
            if "reasoning_effort" not in kwargs:
                kwargs["reasoning_effort"] = "medium" if "-pro" in model else "low"
        else:
            if max_tokens is not None and "max_tokens" not in kwargs:
                kwargs["max_tokens"] = max_tokens
    else:
        kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
    return client.chat.completions.create(**kwargs)


def encode_image_b64(image: np.ndarray) -> str:
    """Encode an RGB uint8 numpy array as a base64 JPEG string."""
    pil = Image.fromarray(image.astype(np.uint8))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def parse_json(text: str) -> dict:
    """Extract and parse JSON from a VLM response (handles markdown fences and surrounding prose)."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    raise ValueError(f"Cannot parse JSON from: {text[:200]}")


class VLMBackend(ABC):
    """Base interface for vision-language model backends."""

    @abstractmethod
    def rewrite_instruction(
        self,
        instruction: str,
        image: np.ndarray,
        extra_images: list[np.ndarray] | None = None,
    ) -> str:
        """Query the VLM on the current scene image(s) and instruction."""


class OpenAIVLM(VLMBackend):
    """OpenAI-compatible vision chat client."""

    def __init__(
        self,
        model: str = "YOUR_VLM_MODEL",
        temperature: float = 0.0,
        max_tokens: int = 300,
        system_prompt: str = "",
        base_url: str | None = None,
        api_key: str | None = None,
    ):
        import openai

        kwargs: dict = {}
        if base_url:
            kwargs["base_url"] = base_url
        if api_key:
            kwargs["api_key"] = api_key
        elif os.environ.get("VLM_API_KEY"):
            kwargs["api_key"] = os.environ["VLM_API_KEY"]
        self.client = openai.OpenAI(**kwargs)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt

    def _call_vlm(
        self,
        instruction: str,
        image_b64: str,
        extra_images_b64: list[str] | None = None,
    ) -> str:
        """Single VLM API call; returns raw response text."""
        if extra_images_b64:
            n_total = 1 + len(extra_images_b64)
            text_preamble = _private_render("emboeagle.vlm.api:_call_vlm:008", f"{n_total}")
            for i in range(len(extra_images_b64)):
                text_preamble += _private_render("emboeagle.vlm.api:_call_vlm:009", f"{i + 2}", f"{i + 2}")
            text_preamble += _private_render("emboeagle.vlm.api:_call_vlm:010", f"{instruction}")
        else:
            text_preamble = _private_render("emboeagle.vlm.api:_call_vlm:011", f"{instruction}")

        user_content: list[dict] = [
            {"type": "text", "text": text_preamble},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
        ]
        if extra_images_b64:
            for extra_b64 in extra_images_b64:
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{extra_b64}"},
                })

        response = chat_create(
            self.client,
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content.strip()

    def rewrite_instruction(
        self,
        instruction: str,
        image: np.ndarray,
        extra_images: list[np.ndarray] | None = None,
    ) -> str:
        image_b64 = encode_image_b64(image)
        extra_b64 = [encode_image_b64(img) for img in extra_images] if extra_images else None
        rewritten = self._call_vlm(instruction, image_b64, extra_b64)
        if (rewritten.startswith('"') and rewritten.endswith('"')) or (
            rewritten.startswith("'") and rewritten.endswith("'")
        ):
            rewritten = rewritten[1:-1]
        return rewritten
