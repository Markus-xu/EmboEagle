# Modified for EmboEagle: simplified to VLM failure handler interface.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Failure detection and recovery handlers."""

from .base import FailureHandler, HandlerResult
from .vlm import VLMFailureHandler

__all__ = [
    "FailureHandler",
    "HandlerResult",
    "VLMFailureHandler",
]
