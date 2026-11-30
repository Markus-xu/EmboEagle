"""Task strategy and monitoring scheduler for EmboEagle."""
from __future__ import annotations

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
from emboeagle.failure_handlers.base import ACTION_RECOVERY, ACTION_ASSIST
from intervention_queue import schedule_intervention
from emboeagle.strategies.subgoal_base import _extract_target_object

MONITOR_CHUNKS = 2
ACTION_HORIZON = 32
MONITOR_STEPS = MONITOR_CHUNKS * ACTION_HORIZON


class StandardStrategy(SubgoalStrategy):
    def __init__(self, case, bridge):
        ctx = RMBenchContext(vlm=None, image_key='head', extra_image_keys=['left', 'right'])
        super().__init__(ctx, SubgoalConfig(check_interval=MONITOR_STEPS),
                         failure_monitor='vlm', recovery_mode='replan_tools',
                         grasp_seg_mode='sam3', place_seg_mode='vlm_point')
        self.case, self.bridge = case, bridge
        self.pending_tool = None
        self.pending_repair = None

    def _vlm_call(self, system_prompt, user_content, max_tokens=None):
        from emboeagle.private_prompts import resolve_prompt_data
        return self.bridge(str(system_prompt), resolve_prompt_data(user_content), max_tokens)

    # Initial task decomposition is provided by the task strategy.
    def _advance_subgoal(self, obs, state):
        super()._advance_subgoal(obs, state)
        state.flush_actions = True

    def _execute_handler_result(self, obs, state, result):
        if result.action in (ACTION_RECOVERY, ACTION_ASSIST):
            return schedule_intervention(self, obs, state, result)
        return super()._execute_handler_result(obs, state, result)


def episode(case, run, adapter):
    from geometry_tools import ToolExecutor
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
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='emboeagle-monitor')
    try:
        service = build_service(case, out, run, adapter, initial_instruction=case['goal'])
        executor = ToolExecutor(service, bridge, out)
        report['step_limit'] = service._env.step_lim
        strategy.process(service.capture(), state)
        if bridge.fatal_error:
            raise RuntimeError(bridge.fatal_error)
        state.infer_count = 1
        service.instruction = state.rewritten_instruction
        write(out/'initial_vlm_plan.json', dict(subgoals=state.subgoals,
                                               ordered=state.subgoals_ordered))
        queue = deque()
        next_check = MONITOR_STEPS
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
                    queue.extend(service.infer())
                service._step(queue.popleft(), 'policy')
            if service._episode_over():
                break
            step = int(service._env.take_action_cnt)
            if step < next_check:
                continue
            state.episode_step = step
            bridge.context = dict(task=case['task'], step=step, sim_seconds=step*.06,
                phase='monitor', subgoal_index=state.current_subgoal_idx,
                instruction=state.rewritten_instruction, original_goal=case['goal'],
                steps_on_current_subgoal=step-state.step_at_subgoal_start)
            bridge.recent = list(service.timeline)
            observation = service.capture()
            future = pool.submit(strategy.process, observation, state)
            # Keep the policy moving during the VLM check, with a reproducible
            # eight-action cap; then hold until the current judgment arrives.
            for _ in range(8):
                if service._episode_over():
                    break
                if not queue:
                    service._observation()
                    queue.extend(service.infer())
                service._step(queue.popleft(), 'policy')
            future.result()
            if bridge.fatal_error:
                raise RuntimeError(bridge.fatal_error)
            state.infer_count += 1
            if state.flush_actions or service.instruction != state.rewritten_instruction:
                queue.clear()
                state.flush_actions = False
            service.instruction = state.rewritten_instruction
            used_tool = bool(strategy.pending_tool and not service._episode_over())
            if used_tool:
                queue.clear()
                selected, strategy.pending_tool = strategy.pending_tool, None
                outcome = executor.execute(selected, state.rewritten_instruction)
                state.episode_step = int(service._env.take_action_cnt)
                state.log({'type': 'aloha_tool_result', **outcome})
                strategy._failure_handler.on_subgoal_advanced(
                    service.capture(), state, state.current_subgoal_idx)
            next_check = (int(service._env.take_action_cnt) if used_tool else step)+MONITOR_STEPS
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
        pool.shutdown(wait=True, cancel_futures=True)
        if service is not None:
            try:
                write(out/'policy_chunks.json', service.chunk_meta)
                service.close()
            except Exception as exc:
                report.update(status='infrastructure_error', complete=False, close_error=repr(exc))
        report.update(ended=time.time(), elapsed_seconds=time.time()-report['started'])
        write(out/'result.json', report)
        print('EPISODE_RESULT', json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--load-and-wait', action='store_true',
                        help='Load the resident model, then await start_evaluation marker')
    args = parser.parse_args()
    run = args.run_dir.resolve()
    import fcntl
    lock = (run/'worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logging.basicConfig(level=logging.INFO)
    cases = json.loads((run/'cases.json').read_text())
    assert len(cases) == len({c['task'] for c in cases}) == 6
    assert all(set(c) == {'task','seed','official_episode','goal','case_id'} for c in cases)
    settings = json.loads((run/'settings.json').read_text())
    assert settings['text_cache'] is None and not settings['annotation_inputs']
    for key in ('checkpoint', 'normalization', 'sam3_checkpoint'):
        assert Path(settings[key]).is_file(), key
    from emboeagle.grasp.client import GraspClient
    def check_tools():
        health = GraspClient('http://127.0.0.1:18003').health()
        assert 'sam3' in health['models'] and 'graspgen' in health['models'], health
        return health
    if args.preflight:
        health = check_tools()
        print(json.dumps(dict(preflight=True, tasks=6, health=health)), flush=True)
        return
    import torch
    import action_model_loader
    torch.set_num_threads(4)
    action_model_loader.HERE = run
    write(run/'status.json', dict(status='loading', pid=os.getpid()))
    adapter = action_model_loader.load_adapter()
    assert adapter.model.text_encoder is not None
    assert adapter.action_horizon == ACTION_HORIZON
    reports = []
    try:
        if args.load_and_wait:
            write(run/'status.json', dict(status='resident_waiting_for_tools', pid=os.getpid(),
                model_loaded=True, retained_resident=True, formal_episodes_started=0))
            print('MODEL_RESIDENT_WAITING_FOR_TOOLS', os.getpid(), flush=True)
            while not (run/'start_evaluation').exists():
                time.sleep(2)
        check_tools()
        for case in cases:
            result = episode(case, run, adapter)
            reports.append(result)
            write(run/'summary.json', dict(results=reports, requested_tasks=6,
                completed=sum(x['complete'] for x in reports),
                successes=sum(x.get('success') is True for x in reports)))
            gc.collect()
            torch.cuda.synchronize()
            if not result['complete']:
                break
        complete = len(reports) == 6 and all(x['complete'] for x in reports)
        write(run/'status.json', dict(status='complete' if complete else 'infrastructure_error',
            tasks_completed=sum(x['complete'] for x in reports), pid=os.getpid(),
            model_loaded=True, retained_resident=True))
    except BaseException as exc:
        write(run/'status.json', dict(status='infrastructure_error', error=repr(exc),
            traceback=traceback.format_exc(), pid=os.getpid(),
            model_loaded=True, retained_resident=True))
        print(traceback.format_exc(), flush=True)
    finally:
        print('MODEL_RETAINED_RESIDENT', os.getpid(), flush=True)
        while not (run/'shutdown').exists():
            time.sleep(2)


if __name__ == '__main__':
    main()
