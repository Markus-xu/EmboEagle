"""EmboEagle policy execution, visual monitoring and tool recovery.

The ALOHA embodiment uses SAM3/GraspGen and multistart IK.
"""
from __future__ import annotations

from emboeagle.private_prompts import private_text as _private_text, prompt_ref as _prompt_ref

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import logging
import os
from pathlib import Path
import time
import traceback

from policy_runner import (ROOT, SOURCE, RMBenchContext, SessionState,
                            SubgoalStrategy, SubgoalConfig, build_service)
from vlm_bridge import Bridge, write
from emboeagle.monitor_protocol import (
    MonitorProtocolError, is_monitor_prompt, validate_monitor_response, build_monitor_prompt,
)

from prepare_evaluation import MONITOR_INTERVAL

from annotation_plan import OfficialStrategy
from recovery_tools import VerifiedTools

REPAIR_CONTRACT = _prompt_ref('tools.controller:REPAIR_CONTRACT:001')

class StandardStrategy(OfficialStrategy):
    executor = None

    def __init__(self, case, bridge):
        super().__init__(case, bridge)
        self.last_monitor_answer = None


    def _vlm_call(self, system_prompt, user_content, max_tokens=None):
        extra = dict(type='text', text=_private_text('tools.controller:_vlm_call:002') +
                     json.dumps(self.executor.snapshot())) if self.executor else None
        content = list(user_content) + ([extra] if extra else [])
        try:
            contract = REPAIR_CONTRACT
            if self.case.get('formal_episode'):
                contract = _private_text('tools.controller:rmbench_repair_contract')
                if is_monitor_prompt(system_prompt):
                    system_prompt = build_monitor_prompt(geometry_only=True)
            phase = self.bridge.context.get('phase')
            replan = not is_monitor_prompt(system_prompt) and phase in ('monitor', 'post_tool_verification')
            if replan:
                self.bridge.context['phase'] = 'replan'
                content.append(dict(type='text', text=json.dumps(dict(
                    active_subtask=self.bridge.context.get('instruction'),
                    remaining_plan=self.bridge.context.get('remaining_plan'),
                    allowed_subtasks=self._replan_vocabulary()))))
            try:
                raw = super()._vlm_call(system_prompt + contract, content, max_tokens)
            finally:
                if replan:
                    self.bridge.context['phase'] = phase
            if is_monitor_prompt(system_prompt):
                answer = json.loads(raw)
                validate_monitor_response(answer, geometry_only=self.case.get('formal_episode', False))
                if getattr(self.bridge, 'out', None) is not None and getattr(self.bridge, 'calls', 0):
                    write(self.bridge.out / 'vlm' / f'{self.bridge.calls:04d}' / 'decision.json',
                          dict(**answer, call_label='SKIP' if answer['action'] == 'continue' else 'CALL'))
                self.last_monitor_answer = answer
            return raw
        except Exception as exc:
            if is_monitor_prompt(system_prompt):
                kind = 'Invalid monitor response' if isinstance(exc, (ValueError, TypeError)) else 'VLM monitor failed'
                self.bridge.fatal_error = f'{kind}: {exc}'
            raise


def build_service(case,out,run,adapter,**kwargs):
    from policy_runner import build_service as original
    service = original(case,out,run,adapter,initial_instruction=case['stages'][0]['instruction'])
    infer = service.infer
    step = service._step
    allowed = {x['instruction'] for x in case['stages']}
    def guarded_infer(request=None):
        if service.instruction not in allowed:
            raise ValueError('Non-official LongWAM instruction: '+service.instruction)
        return infer(request)
    def guarded_step(action,source):
        import numpy as np
        action = np.asarray(action).copy()
        if source == 'policy':
            hold = service._hold_action()
            instruction = service.instruction
            inactive = None
            lower = instruction.lower()
            if instruction == 'Press the button.' or 'left arm to ' in lower:
                inactive = 'right'
            elif 'right arm to ' in lower:
                inactive = 'left'
            elif case.get('task') == 'put_back_block' and instruction.startswith(('Pick up the block', 'Move the block back')):
                inactive = 'left'
            elif case.get('task') == 'rearrange_blocks' and instruction.startswith('Pick up the '):
                inactive = 'left'
            elif case.get('task') == 'blocks_ranking_try' and instruction.startswith('Swap the '):
                inactive = 'left'
            elif case.get('task') == 'press_button' and instruction in (
                    'Press the left button one time.', 'Press the middle button one time.'):
                inactive = 'right'
            if inactive:
                i = 0 if inactive == 'left' else 7
                action[i:i+7] = hold[i:i+7]
            executor = getattr(service,'verified_executor',None)
            if executor:
                for side in executor.held:
                    # A verified held object is retained until the placement
                    # recovery explicitly releases it.
                    action[6 if side == 'left' else 13] = 0.
        return step(action,source)
    service.infer,service._step = guarded_infer,guarded_step
    return service


def episode(case, run, adapter, *, monitor_mode=None, gate=None):
    from recovery_tools import VerifiedTools as ToolExecutor
    out = run/case['case_id']
    out.mkdir(exist_ok=False)
    bridge = Bridge(run, out)
    bridge.context = dict(task=case['task'], step=0, phase='initial_decomposition')
    strategy = StandardStrategy(case, bridge)
    state = SessionState(episode_log_dir=str(out))
    report = dict(task=case['task'], seed=case['seed'], status='starting', complete=False,
                  success=None, started=time.time(), vlm_backend='file')
    write(out/'result.json', report)
    service = None
    features = None
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='emboeagle-monitor')
    try:
        if monitor_mode is None:
            if case.get('formal_episode'):
                settings = json.loads((run/'settings.json').read_text())
                monitor_mode = settings.get('monitor_mode') or 'fixed' + str(settings['monitor_interval_control_steps'])
                if monitor_mode == 'adaptive' and gate is None:
                    from invocation_gate import InvocationGate
                    gate = InvocationGate(settings['gate_bundle'])
            else:
                monitor_mode = 'fixed64'
        interval = MONITOR_INTERVAL[monitor_mode]
        strategy.config.check_interval = interval
        bridge.geometry_only = case.get('formal_episode', False)
        report['monitor_mode'] = monitor_mode
        service = build_service(case, out, run, adapter, initial_instruction=case['goal'])
        if monitor_mode == 'adaptive':
            from invocation_gate import ChunkFeatures
            if gate is None:
                raise ValueError('Adaptive monitoring requires its trained gate bundle')
            features = ChunkFeatures(adapter, gate)
        executor = ToolExecutor(service, bridge, out)
        strategy.executor = executor
        service.verified_executor = executor
        report['step_limit'] = service._env.step_lim
        strategy.process(service.capture(), state)
        if bridge.fatal_error:
            raise RuntimeError(bridge.fatal_error)
        state.infer_count = 1
        service.instruction = state.rewritten_instruction
        write(out/'initial_vlm_plan.json', dict(subgoals=state.subgoals,
                                               ordered=state.subgoals_ordered))
        queue = deque()
        next_check = interval
        post_tool = False
        while not service._episode_over():
            # Advance exactly to the scheduled control step; avoid rounding to
            # the next chunk boundary (which would increase the interval).
            step = int(service._env.take_action_cnt)
            count = min(8, max(0, next_check-step))
            for _ in range(count):
                if service._episode_over():
                    break
                if not queue:
                    service._observation()
                    if features is not None:
                        features.reset()
                    queue.extend(service.infer())
                service._step(queue.popleft(), 'policy')
            if service._episode_over():
                break
            step = int(service._env.take_action_cnt)
            if step < next_check:
                continue
            state.episode_step = step
            bridge.context = dict(task=case['task'], step=step, sim_seconds=step*.06,
                phase='post_tool_verification' if post_tool else 'monitor', subgoal_index=state.current_subgoal_idx,
                instruction=state.rewritten_instruction, original_goal=case['goal'],
                remaining_plan=state.subgoals[state.current_subgoal_idx+1:],
                steps_on_current_subgoal=step-state.step_at_subgoal_start)
            bridge.recent = list(service.timeline)
            observation = service.capture()
            if features is not None and not post_tool:
                decision = features.decide(service)
                with (out/'skip_call_gate.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(step=step, subtask=service.instruction, **decision))+'\n')
                if not decision['call']:
                    next_check = step + interval
                    continue
            strategy.last_monitor_answer = None
            strategy._failure_handler._step_at_last_check = step - interval
            strategy.process(observation,state)
            if bridge.fatal_error:
                raise RuntimeError(bridge.fatal_error)
            if strategy.last_monitor_answer is None:
                raise RuntimeError('Scheduled VLM check finished without a validated monitor decision')
            state.infer_count += 1
            if state.flush_actions or service.instruction != state.rewritten_instruction:
                queue.clear()
                state.flush_actions = False
            service.instruction = state.rewritten_instruction
            used_tool = bool((strategy.pending_repair or strategy.pending_tool) and not service._episode_over())
            if used_tool:
                queue.clear()
                if strategy.pending_repair:
                    selected,strategy.pending_repair = strategy.pending_repair,None
                    outcome = executor.execute_plan(selected,state.rewritten_instruction)
                else:
                    selected,strategy.pending_tool = strategy.pending_tool,None
                    outcome = executor.execute(selected,state.rewritten_instruction)
                state.episode_step = int(service._env.take_action_cnt)
                state.log({'type':'aloha_tool_result',**outcome})
                strategy._failure_handler.on_subgoal_advanced(service.capture(),state,state.current_subgoal_idx)
            post_tool = used_tool
            next_check = int(service._env.take_action_cnt) if used_tool else step+interval
            with (out/'orchestrator.jsonl').open('a') as stream:
                for entry in state.log_entries:
                    stream.write(json.dumps(entry, ensure_ascii=False)+'\n')
                state.log_entries.clear()
            report.update(status='running', steps=int(service._env.take_action_cnt),
                subgoal_index=state.current_subgoal_idx, instruction=state.rewritten_instruction,
                vlm_calls=bridge.calls, policy_calls=len(service.chunks))
            write(out/'result.json', report)
            write(run/'status.json', dict(status='evaluating', pid=os.getpid(), current=report))
        report.update(complete=True, success=bool(service._env.eval_success),
            status='success' if service._env.eval_success else 'step_limit_failure',
            steps=int(service._env.take_action_cnt), vlm_calls=bridge.calls,
            policy_calls=len(service.chunks), success_latched_by=service._episode['success_latched_by'])
    except BaseException as exc:
        report.update(status='infrastructure_error', complete=False,
                      error=repr(exc), traceback=traceback.format_exc())
        print(traceback.format_exc(), flush=True)
    finally:
        if features is not None:
            features.close()
        pool.shutdown(wait=True, cancel_futures=True)
        if service is not None:
            try:
                report.update(steps=int(service._env.take_action_cnt),vlm_calls=bridge.calls,policy_calls=len(service.chunks))
                write(out/'policy_chunks.json', service.chunk_meta)
                service.close()
            except Exception as exc:
                report.update(status='infrastructure_error', complete=False, close_error=repr(exc))
        report.update(ended=time.time(), elapsed_seconds=time.time()-report['started'])
        write(out/'result.json', report)
        print('EPISODE_RESULT', json.dumps(report), flush=True)
    return report

