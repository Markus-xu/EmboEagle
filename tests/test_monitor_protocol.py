"""Contract validation and execution equivalence for monitor decisions."""
from collections import deque
from copy import deepcopy
import json
from pathlib import Path
from queue import Queue
import sys
from threading import Thread
import time
from types import SimpleNamespace

import numpy as np
import pytest
from jsonschema import Draft202012Validator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import controller
import recovery_tools
from annotation_lookup import LookupStrategy
from emboeagle.failure_handlers.vlm import _ACTION_SETS, _build_system_prompt, _parse_vlm_detection
from emboeagle.failure_handlers.base import VALID_ACTIONS, VALID_STATUSES
from emboeagle.monitor_protocol import (
    MONITOR_RESPONSE_SCHEMA, MonitorProtocolError,
    is_monitor_prompt, validate_monitor_response,
)
from emboeagle.strategies.base import SessionState
from emboeagle.strategies.subgoal_base import MAX_RECYCLES
from vlm_bridge import Bridge, reply, write


def decision(action='continue', *, status='ongoing', mode=None, plan=None):
    return dict(status=status, action=action, update_mode=mode,
                repair_plan=[] if plan is None else plan, reason='visible evidence')


PLAN = [dict(op='lift', arms=['left'], dz=0.08)]
ROUTES = [decision(), decision('update', mode='advance'), decision('update', mode='replan'),
          decision('recovery', plan=PLAN), decision('assist', plan=PLAN)]


@pytest.mark.parametrize('status', ['ongoing', 'achieved', 'abnormal'])
@pytest.mark.parametrize('answer', ROUTES)
def test_status_is_descriptive_and_route_parameters_are_preserved(status, answer):
    payload = dict(answer, status=status)
    before = deepcopy(payload)
    result = _parse_vlm_detection(json.dumps(payload), _ACTION_SETS['replan_tools'])
    assert result.as_payload() == payload == before
    assert result.action == payload['action'] and result.status == status
    assert VALID_ACTIONS == {'continue', 'update', 'recovery', 'assist'}
    assert VALID_STATUSES == {'ongoing', 'achieved', 'abnormal'}


def test_schema_is_valid_and_export_matches():
    Draft202012Validator.check_schema(MONITOR_RESPONSE_SCHEMA)
    path = Path(__file__).resolve().parents[1] / 'schemas/monitor_response.schema.json'
    assert json.loads(path.read_text()) == MONITOR_RESPONSE_SCHEMA


@pytest.mark.parametrize('answer', [
    {}, decision(status='failure'), decision('next'),
    dict(decision(), extra='not permitted'),
    {key: value for key, value in decision().items() if key != 'reason'},
    dict(decision(), reason=1), dict(decision(), repair_plan=None),
    decision(mode='advance'), decision(plan=PLAN), decision('update'),
    decision('update', mode='advance', plan=PLAN),
    decision('update', mode='unknown'), decision('recovery'),
    decision('assist', mode='replan', plan=PLAN),
    decision('assist', plan=['lift']), decision('assist', plan=[{}]),
    decision('assist', plan=[dict(op='unknown')]),
    decision('assist', plan=[dict(op='lift', dz=float('nan'))]),
    decision('assist', plan=[dict(op='grasp'), *PLAN]),
    decision('assist', plan=[dict(op='place', action='next')]),
])
def test_invalid_monitor_response_is_rejected(answer):
    with pytest.raises(MonitorProtocolError):
        validate_monitor_response(answer)


class QueueBridge:
    def __init__(self, answers):
        self.answers = deque(deepcopy(answers))
        self.requests = []
        self.calls = 0
        self.context = dict(phase='monitor')
        self.fatal_error = None

    def __call__(self, system, content, max_tokens=None, *, tool=None):
        self.last_tool = tool
        self.calls += 1
        self.requests.append((system, deepcopy(content), max_tokens))
        return json.dumps(self.answers.popleft())


def task_case(single=False):
    return dict(task='press_button', seed=100000, goal='Press both buttons.',
                case_id='press_button_seed100000', annotation_sha256='test',
                stages=[dict(instruction='Press the first button.')] + (
                    [] if single else [dict(instruction='Press the second button.')]))


def observation():
    return dict(prompt='Press both buttons.', head=np.zeros((32, 32, 3), dtype=np.uint8))


def strategy_run(answer, *, single=False, extra=(), max_recycles=False, timeout=None):
    bridge = QueueBridge([answer, *extra])
    strategy = controller.StandardStrategy(task_case(single), bridge)
    state = SessionState()
    strategy.process(observation(), state)
    state.infer_count = 1
    state.episode_step = 64
    if max_recycles:
        strategy._recycle_count = MAX_RECYCLES
    if timeout is not None:
        strategy.config.subgoal_timeout = timeout
    strategy.process(observation(), state)
    return strategy, state, bridge


def execution_state(strategy, state):
    return dict(subgoals=state.subgoals, index=state.current_subgoal_idx,
                instruction=state.rewritten_instruction, flush=state.flush_actions,
                step_at_start=state.step_at_subgoal_start,
                step_at_check=state.step_at_last_check,
                pending_tool=strategy.pending_tool, pending_repair=strategy.pending_repair,
                recycles=strategy._recycle_count,
                last_failure=getattr(state, '_last_failure_event', None))


@pytest.mark.parametrize('status', ['ongoing', 'achieved', 'abnormal'])
@pytest.mark.parametrize('answer', ROUTES)
def test_real_strategy_dispatch_matches_controller_path(status, answer):
    replan = dict(remaining=['second button'], done=False,
                  subgoals=[dict(instruction='Press the second button.', target_object='second button')])
    extra = [replan] if answer['update_mode'] == 'replan' else []
    strategy, state, bridge = strategy_run(dict(answer, status=status), extra=extra)
    assert state.vlm_check_result['status'] == status
    assert state.vlm_check_result['action'] == answer['action']
    assert strategy.last_monitor_answer['status'] == status
    assert bridge.calls == 1 + len(extra)
    assert is_monitor_prompt(bridge.requests[0][0])
    if answer['action'] == 'continue':
        assert state.current_subgoal_idx == 0
        assert strategy.pending_tool is None and strategy.pending_repair is None
    elif answer['action'] == 'update':
        assert state.flush_actions
        assert strategy.pending_tool is None and strategy.pending_repair is None
        assert state.current_subgoal_idx == (1 if answer['update_mode'] == 'advance' else 0)
        assert strategy._recycle_count == (1 if extra else 0)
    else:
        assert state.current_subgoal_idx == 0 and strategy.pending_repair == PLAN
        assert strategy.pending_tool is None
    if extra:
        assert bridge.context['phase'] == 'monitor'
        assert not is_monitor_prompt(bridge.requests[1][0])
        assert '"subgoals"' in bridge.requests[1][0]


@pytest.mark.parametrize('mode', ['advance', 'replan'])
def test_end_of_plan_and_replan_bounds_are_unchanged(mode):
    answer = decision('update', mode=mode)
    done = dict(remaining=[], subgoals=[], done=True)
    for exhausted in [False, True]:
        strategy, state, bridge = strategy_run(answer, single=True, extra=[done], max_recycles=exhausted)
        assert bridge.calls == (1 if exhausted else 2)
        assert strategy._recycle_count == (MAX_RECYCLES if exhausted else 1)
        assert state.current_subgoal_idx == 0 and state.subgoals == ['Press the first button.']


@pytest.mark.parametrize('action', ['recovery', 'assist'])
@pytest.mark.parametrize('operation,arguments', [
    ('grasp', dict(grasp_target='red block')),
    ('place', dict(place_destination='empty space beside the block',
                       place_held_object='blue block', place_stack=False)),
])
def test_tool_interfaces_keep_pending_tool_and_all_arguments(action, operation, arguments):
    answer = decision(action, plan=[dict(op=operation, **arguments)])
    strategy, state, bridge = strategy_run(answer)
    assert strategy.pending_repair is None
    assert strategy.pending_tool['op'] == operation
    assert strategy.pending_tool['target'] == arguments.get('grasp_target', arguments.get('place_destination'))
    assert strategy.pending_tool['held_object'] == arguments.get('place_held_object')
    assert state.vlm_check_result['action'] == action and bridge.calls == 1


def test_invalid_response_aborts_instead_of_silently_becoming_continue():
    strategy, state, bridge = strategy_run(decision('recovery'))
    assert bridge.fatal_error.startswith('Invalid monitor response:')
    assert strategy.pending_repair is None and strategy.pending_tool is None
    assert state.current_subgoal_idx == 0
    assert bridge.calls == 1


def test_initial_annotation_selection_keeps_its_own_response_format(tmp_path):
    class LookupController(controller.StandardStrategy):
        _decompose_and_setup = LookupStrategy._decompose_and_setup

    case = task_case()
    labels = [row['instruction'] for row in case['stages']]
    case['annotation_catalog'] = dict(
        annotation_path='evaluation/annotations/press_button/language_annotation.json',
        annotation_sha256='test', variants=[dict(id=0, key='variant_0', instructions=labels)])
    # Use a task without the press-button card-count specialisation.
    case['task'] = 'observe_and_pickup'
    phases = [dict(goal='First objective', subtasks=labels[:1]),
              dict(goal='Second objective', subtasks=labels[1:])]
    bridge = QueueBridge([dict(phases=phases), decision()])
    bridge.out = tmp_path
    strategy = LookupController(case, bridge)
    state = SessionState()
    strategy.process(observation(), state)
    assert state.subgoals == labels
    assert case['initial_plan_tree'] == dict(goal=case['goal'], phases=phases)
    recorded = json.loads((tmp_path / 'annotation_lookup.json').read_text())
    assert recorded['initial_plan_tree'] == case['initial_plan_tree']
    assert recorded['selected_variant']['id'] == 0 and recorded['policy_subtasks'] == labels
    assert not is_monitor_prompt(bridge.requests[0][0])
    assert bridge.last_tool['function']['name'] == 'rmbench_initial_plan'
    assert bridge.calls == 1
    state.infer_count = 1
    state.episode_step = 64
    strategy.process(observation(), state)
    assert is_monitor_prompt(bridge.requests[1][0])
    assert bridge.last_tool is None
    assert bridge.calls == 2


@pytest.mark.parametrize('action', ['recovery', 'assist'])
@pytest.mark.parametrize('operation', ['lift', 'grasp', 'place'])
def test_episode_tool_execution_and_immediate_verification_match(monkeypatch, tmp_path, action, operation):
    events = []
    if operation == 'lift':
        plan = deepcopy(PLAN)
    elif operation == 'grasp':
        plan = [dict(op=operation, grasp_target='red block')]
    else:
        plan = [dict(op=operation, place_destination='empty space beside the block')]
    public = decision(action, plan=plan)

    class Service:
        def __init__(self):
            self._env = SimpleNamespace(take_action_cnt=0, step_lim=70, eval_success=False)
            self._episode = dict(success_latched_by=None)
            self.instruction = 'Press both buttons.'
            self.timeline, self.chunks, self.chunk_meta = [], [], []

        def _episode_over(self):
            return self._env.take_action_cnt >= self._env.step_lim

        def capture(self):
            return observation()

        def _observation(self):
            return None

        def infer(self):
            events.append(('infer', self._env.take_action_cnt, self.instruction))
            chunk = np.zeros((32, 14))
            self.chunks.append(chunk)
            return chunk

        def _step(self, action, source):
            self._env.take_action_cnt += 1
            events.append((source, self._env.take_action_cnt))

        def close(self):
            pass

    class Tools:
        def __init__(self, service, bridge, out):
            self.service = service

        def snapshot(self):
            return dict(tcp={}, finger_opening={}, held={}, references={}, last_tool=None)

        def execute_plan(self, commands, instruction):
            events.append(('execute_plan', deepcopy(commands), instruction))
            return self.advance()

        def execute(self, selected, instruction):
            events.append(('execute', deepcopy(selected), instruction))
            return self.advance()

        def advance(self):
            start = self.service._env.take_action_cnt
            for _ in range(3):
                self.service._step(np.zeros(14), 'tool')
            return dict(status='executed', start_step=start,
                        end_step=self.service._env.take_action_cnt)

    monkeypatch.setattr(recovery_tools, 'VerifiedTools', Tools)
    monkeypatch.setattr(controller, 'build_service', lambda *args, **kwargs: Service())
    bridge = QueueBridge([public, decision()])
    call = bridge.__call__

    def record_call(system, content, max_tokens=None):
        events.append(('vlm', bridge.context['phase'], bridge.context['step']))
        return call(system, content, max_tokens)

    class EpisodeBridge:
        def __call__(self, *args):
            return record_call(*args)

        def __getattr__(self, key):
            return getattr(bridge, key)

        def __setattr__(self, key, value):
            setattr(bridge, key, value)

    monkeypatch.setattr(controller, 'Bridge', lambda *args: EpisodeBridge())
    report = controller.episode(task_case(), tmp_path, adapter=None)
    assert report['complete'] and report['steps'] == 70
    calls = [row for row in events if row[0] == 'vlm']
    assert calls == [('vlm', 'monitor', 64), ('vlm', 'post_tool_verification', 67)]
    execution = [row for row in events if row[0] in {'execute', 'execute_plan'}]
    assert len(execution) == 1
    assert execution[0][0] == ('execute_plan' if operation == 'lift' else 'execute')
    if operation == 'lift':
        assert execution[0][1] == plan
    else:
        assert execution[0][1]['op'] == operation
    # Native decisions reach the lifecycle and logs without a rewritten status.
    logs = [json.loads(line) for line in (tmp_path/task_case()['case_id']/'orchestrator.jsonl').read_text().splitlines()]
    detects = [row for row in logs if row['type'] == 'vlm_detect']
    assert detects[0]['action'] == action and detects[0]['status'] == public['status']


def start_file_bridge(tmp_path, system=None):
    out = tmp_path / 'episode'
    out.mkdir()
    bridge = Bridge(tmp_path, out)
    results = Queue()

    def invoke():
        try:
            prompt = system or _build_system_prompt(_ACTION_SETS['replan_tools'])
            results.put(json.loads(bridge(prompt, [])))
        except BaseException as exc:
            results.put(exc)
    thread = Thread(target=invoke, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not (tmp_path / 'pending.json').exists():
        if time.monotonic() > deadline:
            raise AssertionError('No file-bridge request')
        time.sleep(0.01)
    return bridge, results, thread


def test_file_bridge_exposes_schema_and_reply_rejects_bad_answer_before_writing(tmp_path):
    bridge, results, thread = start_file_bridge(tmp_path)
    pending = json.loads((tmp_path / 'pending.json').read_text())
    request = json.loads(Path(pending['request']).read_text())
    assert request['response_schema'] == MONITOR_RESPONSE_SCHEMA
    try:
        with pytest.raises(MonitorProtocolError):
            reply(tmp_path, decision('recovery'))
        assert not Path(pending['response']).exists()
    finally:
        reply(tmp_path, decision())
    assert results.get(timeout=5) == decision()
    thread.join(timeout=5)
    assert bridge.calls == 1


def test_manual_response_cannot_bypass_contract_and_is_not_retried(tmp_path):
    bridge, results, thread = start_file_bridge(tmp_path)
    pending = json.loads((tmp_path / 'pending.json').read_text())
    write(Path(pending['response']), dict(request_sha256=pending['request_sha256'],
          backend='file', answer=decision('recovery')))
    assert isinstance(results.get(timeout=5), MonitorProtocolError)
    thread.join(timeout=5)
    assert bridge.fatal_error.startswith('Invalid monitor response:')
    assert bridge.calls == 1
    assert (tmp_path / 'episode/vlm/0001/protocol_error.json').exists()


def test_tool_grounding_response_does_not_receive_monitor_schema(tmp_path):
    bridge, results, thread = start_file_bridge(tmp_path, system='Choose a visible arm and pixel. Return JSON.')
    pending = json.loads((tmp_path / 'pending.json').read_text())
    packet = json.loads(Path(pending['request']).read_text())
    assert 'response_contract' not in packet and 'response_schema' not in packet
    answer = dict(arm='left', x_norm=0.5, y_norm=0.6)
    reply(tmp_path, answer)
    assert results.get(timeout=5) == answer
    thread.join(timeout=5)
    assert bridge.calls == 1


@pytest.mark.parametrize('action', ['recovery', 'assist'])
def test_geometric_plan_preserves_timeout_order(action):
    strategy, state, bridge = strategy_run(decision(action, plan=PLAN), timeout=64)
    assert strategy.pending_repair == PLAN
    assert state.current_subgoal_idx == 1
    assert bridge.calls == 1


@pytest.mark.parametrize('relation,expected', [(None, 'in'), ('on', 'on'), ('unsupported', 'in')])
def test_place_parameter_defaults_remain_operation_local(relation, expected):
    operation = dict(op='place', place_target='red bowl', place_relation=relation)
    strategy, state, bridge = strategy_run(decision('recovery', plan=[operation]))
    assert strategy.pending_tool['target'] == expected + ' the red bowl'
    assert state.vlm_check_result['action'] == 'recovery'
    assert bridge.calls == 1
