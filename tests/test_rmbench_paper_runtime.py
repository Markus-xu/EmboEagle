"""RMBench scheduling, geometry and accounting at the formal entry points."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import controller
import policy_runner
import recovery_tools
from annotation_plan import OfficialStrategy
from audit_results import audit
from emboeagle.monitor_protocol import MonitorProtocolError, validate_monitor_response
from emboeagle.strategies.base import SessionState
from recovery_tools import VerifiedTools
from vlm_bridge import write


def test_unavailable_reference_and_empty_grasp_are_recoverable(tmp_path):
    tools = VerifiedTools.__new__(VerifiedTools)
    tools.out, tools.count, tools.held, tools.references = tmp_path, 0, {}, {}
    pose = np.array([0., 0., 0., 1., 0., 0., 0.])
    tools.service = SimpleNamespace(_env=SimpleNamespace(take_action_cnt=0),
        _episode_over=lambda: False, _grip_norm=lambda arm: 0.,
        _ee_pose=lambda arm: pose.copy(), _measured=lambda: {'left_arm': np.zeros(6)})
    tools.point = lambda x, y: np.zeros(3)
    tools.move = tools.segment = lambda *args: None
    record = tools.execute_plan([dict(op='bind_reference', target='unavailable', arm='left')], 'stage')
    assert record['status'] == 'tool_failure' and tools.last_outcome is record
    record = tools.execute_plan([dict(op='grasp_point', target='cube', arm='left', x_norm=.5, y_norm=.5)], 'stage')
    assert record['status'] == 'tool_failure' and tools.last_outcome is record and tools.held == {}


def test_official_single_arm_pickup_preserves_inactive_targets(monkeypatch):
    instruction = 'Use right arm to pick up the right block and move it to the middle tray.'
    history = []
    service = SimpleNamespace(instruction=instruction, infer=lambda: None, _hold_action=lambda: np.zeros(14),
                              _step=lambda action, source: history.append(action))
    monkeypatch.setattr(policy_runner, 'build_service', lambda *args, **kwargs: service)
    controller.build_service(dict(task='swap_blocks', stages=[dict(instruction=instruction)]), None, None, None)
    service._step(np.ones(14), 'policy')
    np.testing.assert_array_equal(history[0], np.r_[np.zeros(7), np.ones(7)])


def test_replan_can_correct_the_initial_template():
    strategy = OfficialStrategy(dict(stages=[dict(instruction='front')], annotation_catalog={
        'variants': [dict(instructions=['front']), dict(instructions=['back'])]}), SimpleNamespace())
    state = SessionState()
    assert strategy._apply_recycle_subgoals({}, state, {'subgoals': ['back']})
    assert state.current_subgoal_idx == 0 and state.rewritten_instruction == 'back'


def test_formal_monitor_only_exposes_paper_primitives():
    answer = dict(action='assist', status='ongoing', update_mode=None, reason='test', repair_plan=[{'op': 'place'}])
    with pytest.raises(MonitorProtocolError):
        validate_monitor_response(answer, geometry_only=True)
    validate_monitor_response(answer)
    schema = Path(__file__).resolve().parents[1] / 'schemas/rmbench_monitor.schema.json'
    from emboeagle.monitor_protocol import RMBENCH_MONITOR_SCHEMA
    assert json.loads(schema.read_text()) == RMBENCH_MONITOR_SCHEMA


def test_adaptive_skip_and_failed_post_tool_check(monkeypatch, tmp_path):
    import invocation_gate
    steps, checks = [], []
    env = SimpleNamespace(take_action_cnt=0, step_lim=100, eval_success=False)
    service = SimpleNamespace(_env=env, _episode={'success_latched_by': None}, timeline=[], chunks=[], chunk_meta=[],
        close=lambda: None, capture=lambda: {'head': np.zeros((16, 16, 3), np.uint8), 'prompt': 'test'},
        _episode_over=lambda: env.take_action_cnt >= env.step_lim, _observation=lambda: None)
    def infer():
        steps.append(env.take_action_cnt)
        return np.zeros((32, 14))
    def step(action, source):
        env.take_action_cnt += 1
    service.infer, service._step = infer, step

    class Features:
        def __init__(self, adapter, gate): pass
        def reset(self): pass
        def close(self): pass
        def decide(self, s):
            return {'call': s._env.take_action_cnt == 64}

    class Tools:
        def __init__(self, *args): pass
        def snapshot(self): return {}
        def execute_plan(self, *args):
            step(None, 'repair')
            return {'status': 'executed'}

    class Bridge:
        def __init__(self, run, out):
            self.fatal_error, self.calls, self.out = None, 0, out
        def __call__(self, system, content, max_tokens):
            self.calls += 1
            checks.append((self.context['phase'], self.context['step']))
            if self.context['phase'] == 'post_tool_verification':
                raise OSError('simulated read failure')
            return json.dumps(dict(status='ongoing', action='assist', repair_plan=[{'op':'lift'}],
                                   update_mode=None, reason='test'))

    monkeypatch.setattr(invocation_gate, 'ChunkFeatures', Features)
    monkeypatch.setattr(recovery_tools, 'VerifiedTools', Tools)
    monkeypatch.setattr(controller, 'Bridge', Bridge)
    monkeypatch.setattr(controller, 'build_service', lambda *args, **kwargs: service)
    case = dict(task='test', goal='test', seed=0, case_id='case', annotation_sha256='test',
                stages=[dict(instruction='stage')], formal_episode=True)
    result = controller.episode(case, tmp_path, None, monitor_mode='adaptive', gate=object())
    assert checks == [('monitor', 64), ('post_tool_verification', 65)]
    assert steps == [0, 32] and result['steps'] == 65
    assert result['status'] == 'infrastructure_error' and not result['complete']


def test_monitor_counts_exclude_nonroutine_calls(tmp_path):
    import hashlib
    cases = []
    for seed, success in enumerate([True, False]):
        case = dict(case_id=str(seed), task='t', seed=seed, native_step_limit=128, annotation_catalog={'variants': []})
        cases.append(case)
        episode = tmp_path / str(seed)
        write(episode/'result.json', dict(task='t', seed=seed, steps=128, complete=True, success=success, status='done'))
        for index, phase in enumerate(['initial_annotation_lookup', 'monitor', 'replan', 'post_tool_verification']):
            request = episode/'vlm'/str(index)/'request.json'
            write(request, dict(context={'phase': phase}, response_contract='monitor' if index in (1, 3) else None))
            write(request.with_name('response.json'), dict(backend='file',
                  request_sha256=hashlib.sha256(request.read_bytes()).hexdigest()))
    write(tmp_path/'cases.json', cases)
    report = audit(tmp_path)
    assert not report['errors']
    assert report['tasks']['t']['mean_monitor_calls_per_success'] == 1
    assert [r['vlm_requests'] for r in report['episodes']] == [4, 4]
