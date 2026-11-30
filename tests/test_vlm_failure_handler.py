# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native decision parsing, independent diagnostics and monitor cadence."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from emboeagle.failure_handlers.base import HandlerResult, VALID_ACTIONS, VALID_STATUSES
from emboeagle.failure_handlers.vlm import (
    VLMFailureHandler, _ACTION_SETS, _build_system_prompt, _parse_vlm_detection,
)
from emboeagle.monitor_protocol import MonitorProtocolError, is_monitor_prompt


def response(action='continue', status='ongoing', mode=None, plan=None):
    return dict(status=status, action=action, update_mode=mode,
                repair_plan=[] if plan is None else plan, reason='visible evidence')


@pytest.mark.parametrize('mode', list(_ACTION_SETS))
def test_prompt_uses_native_action_and_status_vocabulary(mode):
    prompt = _build_system_prompt(_ACTION_SETS[mode])
    assert is_monitor_prompt(prompt)
    assert VALID_ACTIONS == {'continue', 'update', 'recovery', 'assist'}
    assert VALID_STATUSES == {'ongoing', 'achieved', 'abnormal'}
    assert 'unit-test-template' in prompt
    for action in _ACTION_SETS[mode]:
        assert action in prompt


def test_camera_and_stack_notes_keep_their_switches():
    enabled = _build_system_prompt(_ACTION_SETS['replan_tools'], use_front_camera=True,
                                   stack_mode_enabled=True)
    disabled = _build_system_prompt(_ACTION_SETS['replan_tools'])
    assert enabled != disabled
    camera_only = _build_system_prompt(_ACTION_SETS['replan_tools'], use_front_camera=True)
    assert camera_only != disabled and camera_only != enabled
    assert _build_system_prompt(_ACTION_SETS['replan'], stack_mode_enabled=True) == _build_system_prompt(_ACTION_SETS['replan'])


@pytest.mark.parametrize('status', sorted(VALID_STATUSES))
@pytest.mark.parametrize('answer', [response(), response('update', mode='advance'),
    response('update', mode='replan'),
    response('recovery', plan=[dict(op='grasp', grasp_target='red block')]),
    response('assist', plan=[dict(op='place', place_destination='on the table', place_stack=True)])])
def test_parser_and_result_keep_native_decision_without_recoding(status, answer):
    payload = dict(answer, status=status)
    result = _parse_vlm_detection(json.dumps(payload), _ACTION_SETS['replan_tools'])
    assert isinstance(result, HandlerResult)
    assert result.as_payload() == payload


@pytest.mark.parametrize('raw', ['not json', '```json\n{}\n```', '{}',
    json.dumps(response('recovery')), json.dumps(dict(response(), extra=1))])
def test_bad_output_is_not_coerced_into_a_different_decision(raw):
    with pytest.raises(MonitorProtocolError):
        _parse_vlm_detection(raw, _ACTION_SETS['replan_tools'])


def test_unavailable_intervention_is_rejected():
    raw = json.dumps(response('assist', plan=[dict(op='lift')]))
    with pytest.raises(MonitorProtocolError):
        _parse_vlm_detection(raw, _ACTION_SETS['replan'])


def state():
    entries = []
    result = SimpleNamespace(episode_step=0, infer_count=1, current_subgoal_idx=0,
        subgoals=['Lift the block.'], original_instruction='Lift the block.',
        initial_image=None, initial_extra_images=None, log=lambda entry: entries.append(entry))
    result.entries = entries
    return result


def handler(answer, interval=8):
    calls = []
    def call(system, content):
        calls.append((system, content))
        return json.dumps(answer)
    result = VLMFailureHandler(vlm_call_fn=call,
        image_builder_fn=lambda *args, **kwargs: [],
        get_vlm_image_fn=lambda obs: np.zeros((32, 32, 3), dtype=np.uint8),
        get_extra_images_fn=lambda obs: [], check_interval=interval, recovery_mode='replan_tools')
    return result, calls


@pytest.mark.parametrize('status', sorted(VALID_STATUSES))
def test_continuation_never_dispatches_based_on_status(status):
    detector, calls = handler(response(status=status))
    current = state()
    detector.on_episode_start({}, current)
    current.episode_step = 8
    assert detector.step({}, current) is None
    assert len(calls) == 1
    assert current.vlm_check_result['status'] == status
    assert current.vlm_check_result['action'] == 'continue'


@pytest.mark.parametrize('action', ['update', 'recovery', 'assist'])
def test_noncontinuation_returns_native_result_and_logs(action):
    payload = response(action, status='achieved', mode='advance' if action == 'update' else None,
                       plan=[] if action == 'update' else [dict(op='lift', dz=0.08)])
    detector, calls = handler(payload)
    current = state()
    detector.on_episode_start({}, current)
    current.episode_step = 8
    result = detector.step({}, current)
    assert result.as_payload() == payload
    assert current.entries[-1]['action'] == action
    assert current.entries[-1]['repair_plan'] == payload['repair_plan']


def test_interval_and_reset_do_not_add_monitor_calls():
    detector, calls = handler(response('update', mode='advance'))
    current = state()
    detector.on_episode_start({}, current)
    for step in range(8):
        current.episode_step = step
        assert detector.step({}, current) is None
    assert not calls
    current.episode_step = 8
    assert detector.step({}, current).action == 'update'
    detector.on_subgoal_advanced({}, current, 0)
    current.episode_step = 15
    assert detector.step({}, current) is None
    current.episode_step = 16
    assert detector.step({}, current).action == 'update'
    assert len(calls) == 2


def test_no_plan_means_no_call():
    detector, calls = handler(response())
    current = state(); current.subgoals = []
    detector.on_episode_start({}, current); current.episode_step = 64
    assert detector.step({}, current) is None
    assert not calls


def test_invalid_monitor_configuration():
    with pytest.raises(ValueError, match='Invalid recovery_mode'):
        VLMFailureHandler(vlm_call_fn=lambda *args: '', image_builder_fn=lambda *args: [],
                          get_vlm_image_fn=lambda obs: None, get_extra_images_fn=lambda obs: [],
                          recovery_mode='unknown')
