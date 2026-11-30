# Modified for EmboEagle: package/API integration and monitoring adaptations.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native monitoring results shared by handlers and execution strategies."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from emboeagle.monitor_protocol import validate_monitor_response

STATUS_ONGOING = 'ongoing'
STATUS_ACHIEVED = 'achieved'
STATUS_ABNORMAL = 'abnormal'
VALID_STATUSES = {STATUS_ONGOING, STATUS_ACHIEVED, STATUS_ABNORMAL}

ACTION_CONTINUE = 'continue'
ACTION_UPDATE = 'update'
ACTION_RECOVERY = 'recovery'
ACTION_ASSIST = 'assist'
VALID_ACTIONS = {ACTION_CONTINUE, ACTION_UPDATE, ACTION_RECOVERY, ACTION_ASSIST}


@dataclass
class HandlerResult:
    """The monitor decision itself, without an intermediate action encoding."""
    status: str
    action: str
    reason: str = ''
    update_mode: str | None = None
    repair_plan: list[dict[str, Any]] = field(default_factory=list)
    confidence: float = 1.0
    instruction: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        validate_monitor_response(self.as_payload())

    def as_payload(self):
        return dict(status=self.status, action=self.action, reason=self.reason,
                    update_mode=self.update_mode, repair_plan=self.repair_plan)


class FailureHandler(ABC):
    @abstractmethod
    def on_episode_start(self, obs: dict, state: Any) -> None:
        """Reset per-episode detector state."""

    @abstractmethod
    def on_subgoal_advanced(self, obs: dict, state: Any, idx: int) -> None:
        """Reset subtask-local detector state."""

    @abstractmethod
    def step(self, obs: dict, state: Any) -> HandlerResult | None:
        """Return a native decision, or None when no decision is due."""
