"""Policy execution with the RMBench/LongWAM embodiment."""
from __future__ import annotations

from emboeagle.private_prompts import private_text as _private_text

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import logging
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'adapters'
sys.path[:0] = [str(ROOT), str(SOURCE)]

import numpy as np
from PIL import Image
from emboeagle.strategies.base import StrategyContext, SessionState
from emboeagle.strategies.subgoal import SubgoalStrategy, SubgoalConfig
from emboeagle.failure_handlers.base import ACTION_RECOVERY, ACTION_ASSIST
from intervention_queue import schedule_intervention
from emboeagle.vlm import encode_image_b64
from vlm_bridge import Bridge, write


class RMBenchContext(StrategyContext):
    @property
    def vlm_camera_labels(self):
        return 'Head camera', ['Left wrist camera', 'Right wrist camera']


class AnnotationStrategy(SubgoalStrategy):
    def __init__(self, case, bridge):
        context = RMBenchContext(vlm=None, image_key='head',
                                extra_image_keys=['left','right'])
        super().__init__(context, SubgoalConfig(check_interval=32),
                         failure_monitor='vlm', recovery_mode='replan_tools')
        self.case, self.bridge = case, bridge
        self.pending_tool = None
        self.pending_repair = None

    def _vlm_call(self, system_prompt, user_content, max_tokens=None):
        from emboeagle.private_prompts import resolve_prompt_data
        return self.bridge(str(system_prompt), resolve_prompt_data(user_content), max_tokens)

    def _decompose_and_setup(self, obs, state, instruction, image):
        self._apply_new_subgoals(obs, state, [s['instruction'] for s in self.case['stages']])
        state.log({'type':'official_annotation_plan', 'subgoals':state.subgoals,
                   'annotation_sha256':self.case['annotation_sha256']})

    def _advance_subgoal(self, obs, state):
        super()._advance_subgoal(obs, state)
        # Also flush when successive repeated press instructions are identical.
        state.flush_actions = True

    def _apply_recycle_subgoals(self, obs, state, data):
        allowed = set(self._original_subgoals)
        subgoals = data.get('subgoals', [])
        if not subgoals or any(not isinstance(s,str) or s not in allowed for s in subgoals):
            raise ValueError('Replan must retain exact official annotation wording')
        return super()._apply_recycle_subgoals(obs, state, data)

    def _execute_handler_result(self, obs, state, result):
        if result.action in (ACTION_RECOVERY, ACTION_ASSIST):
            return schedule_intervention(self, obs, state, result)
        return super()._execute_handler_result(obs, state, result)


def build_service(case, out, run, adapter, *, initial_instruction=None):
    from rmbench_adapter import RMBenchService

    class Service(RMBenchService):
        def __init__(self):
            super().__init__(case,out,run,adapter=adapter)
            # Use the native task step budget.
            native = self._episode['native_step_lim']
            self._env.step_lim = native
            self._episode.update(max_steps=native,total_chunks=int(np.ceil(native/32)))
            self.instruction = (initial_instruction if initial_instruction is not None
                                else case['stages'][0]['instruction'])
            self.timeline = deque(maxlen=6)
            self.chunk_meta = []

        def infer(self, request=None):
            import torch
            self.tensor = self.adapter._build_robotwin_image_tensor(self.obs)[0]
            self.history[-1] = self.tensor
            started = time.time()
            with torch.inference_mode():
                chunk = self.adapter._infer_action_chunk(self.obs,self.instruction,
                    image_tensor=self.tensor.unsqueeze(0),obs_frame_buffer=self.history)
            torch.cuda.synchronize()
            if chunk.shape != (32,14) or not np.isfinite(chunk).all():
                raise RuntimeError('Invalid LongWAM chunk')
            self.chunks.append(chunk.copy())
            self.chunk_meta.append({'step':int(self._env.take_action_cnt),
                'instruction':self.instruction,'seconds':time.time()-started})
            chunk_dir=self.out/'policy_chunks';chunk_dir.mkdir(exist_ok=True)
            np.save(chunk_dir/f'{len(self.chunks):05d}.npy',chunk)
            write(self.out/'policy_chunks.json',self.chunk_meta)
            return chunk

        def _step(self, action, source):
            before=int(self._env.take_action_cnt)
            super()._step(action,source)
            if int(self._env.take_action_cnt)>before:
                with (self.out/'executed_actions.jsonl').open('a') as stream:
                    stream.write(json.dumps({'step':int(self._env.take_action_cnt),
                        'source':source,'action':np.asarray(action).tolist()})+'\n')

        def capture(self):
            obs = self._observation()
            step = int(self._env.take_action_cnt)
            head = np.asarray(obs['observation']['head_camera']['rgb']).copy()
            path = self.out/'frames'/f'timeline_{step:05d}.png'
            Image.fromarray(head).save(path)
            if not self.timeline or self.timeline[-1] != path:
                self.timeline.append(path)
            return {'prompt':case['goal'], 'head':head,
                'left':np.asarray(obs['observation']['left_camera']['rgb']).copy(),
                'right':np.asarray(obs['observation']['right_camera']['rgb']).copy()}

    return Service()


def tool_recovery(service, strategy, bridge, state):
    """Embodiment port: RGB-grounded primitives, depth only inside executor."""
    selected = strategy.pending_tool
    strategy.pending_tool = None
    for segment in range(3):
        snapshot = service.public_snapshot(f'tool_{bridge.calls:04d}_{segment}')
        parts = [{'type':'text','text':json.dumps({'requested_tool':selected,
                 'current_subgoal':state.rewritten_instruction,
                 'robot':snapshot['proprioception'], 'tcp':snapshot['tcp']})}]
        for path in snapshot['images']:
            with Image.open(path) as im:
                parts += [{'type':'text','text':Path(path).name},
                    {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+encode_image_b64(np.asarray(im))}}]
        instructions = (
            _private_text('tools.policy_runner:tool_recovery:001'))
        raw = json.loads(bridge(instructions,parts))
        plan = raw.get('plan',[])
        if raw.get('done') or not plan or service._episode_over():
            break
        if len(plan)>5 or any(x.get('op') not in {'move_to','nudge','lift','gripper'} for x in plan):
            raise ValueError('Unsupported tool primitive')
        service.harness_open_action_budget(5,round_index=segment)
        result = service.execute_plan(plan,max_steps=5)
        service.harness_close_action_budget()
        state.log({'type':'rmbench_tool_segment','selected':selected,'segment':segment,
                   'plan':plan,'ok':result.get('ok'),'stop_reason':result.get('stop_reason'),
                   'step':int(service._env.take_action_cnt)})
        if service._episode_over():
            break


def episode(case,run,adapter):
    out=run/case['case_id']; out.mkdir(exist_ok=False)
    bridge=Bridge(run,out); strategy=AnnotationStrategy(case,bridge)
    state=SessionState(episode_log_dir=str(out))
    report={'task':case['task'],'seed':case['seed'],'status':'starting','complete':False,
            'success':None,'started':time.time(),'vlm_backend':'file'}
    write(out/'result.json',report)
    service=None
    pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='emboeagle-monitor')
    try:
        service=build_service(case,out,run,adapter)
        report['step_limit']=service._env.step_lim
        observation=service.capture()
        strategy.process(observation,state); state.infer_count=1
        service.instruction=state.rewritten_instruction
        queue=deque()

        def advance(count):
            for _ in range(count):
                if service._episode_over(): break
                if not queue:
                    service._observation()
                    queue.extend(service.infer())
                service._step(queue.popleft(),'policy')
                if service._env.take_action_cnt%8==0: service.capture()

        while not service._episode_over():
            advance(8)
            if service._episode_over(): break
            state.episode_step=int(service._env.take_action_cnt)
            observation=service.capture()
            bridge.context={'task':case['task'],'step':state.episode_step,
                'subgoal_index':state.current_subgoal_idx,'instruction':state.rewritten_instruction,
                'original_goal':case['goal'],'max_action_lag':8,
                'steps_on_current_subgoal':state.episode_step-state.step_at_subgoal_start}
            bridge.recent=list(service.timeline)
            due=state.episode_step-strategy._failure_handler._step_at_last_check>=strategy.config.check_interval
            if due:
                future=pool.submit(strategy.process,observation,state)
                # Fixed 8-step lag, independent of host thread scheduling.
                advance(8)
                future.result()
            else:
                strategy.process(observation,state)
            if bridge.fatal_error: raise RuntimeError(bridge.fatal_error)
            state.infer_count+=1
            if state.flush_actions or service.instruction != state.rewritten_instruction:
                queue.clear(); state.flush_actions=False
            service.instruction=state.rewritten_instruction
            if strategy.pending_tool and not service._episode_over():
                queue.clear(); tool_recovery(service,strategy,bridge,state)
            with (out/'orchestrator.jsonl').open('a') as stream:
                for entry in state.log_entries:
                    stream.write(json.dumps(entry,ensure_ascii=False)+'\n')
                state.log_entries.clear()
            report.update(status='running',steps=int(service._env.take_action_cnt),
                subgoal_index=state.current_subgoal_idx,instruction=state.rewritten_instruction,
                vlm_calls=bridge.calls,policy_calls=len(service.chunks),
                elapsed_seconds=time.time()-report['started'])
            write(out/'result.json',report)
            write(run/'status.json',{'status':'evaluating','pid':os.getpid(),**report})
        report.update(complete=True,success=bool(service._env.eval_success),
            status='success' if service._env.eval_success else 'step_limit_failure',
            steps=int(service._env.take_action_cnt),vlm_calls=bridge.calls,
            policy_calls=len(service.chunks),success_latched_by=service._episode['success_latched_by'])
    except BaseException as exc:
        report.update(status='infrastructure_error',complete=False,error=repr(exc),traceback=traceback.format_exc())
        print(traceback.format_exc(),flush=True)
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
        if service is not None:
            try:
                write(out/'policy_chunks.json',service.chunk_meta)
                service.close()
            except Exception as exc:
                report.update(status='infrastructure_error',complete=False,close_error=repr(exc))
        report.update(ended=time.time(),elapsed_seconds=time.time()-report['started'])
        write(out/'result.json',report)
        print('EPISODE_RESULT',json.dumps(report),flush=True)
    return report


def preflight(run):
    """Read-only input/import checks; do not create a scored episode."""
    import torch
    from longwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT,get_text_cache_path
    settings=json.loads((run/'settings.json').read_text())
    cases=json.loads((run/'cases.json').read_text())
    assert len(cases)==9 and len({c['task'] for c in cases})==9
    missing=[]
    for case in cases:
        for stage in case['stages']:
            path=Path(get_text_cache_path(settings['text_cache'],DEFAULT_PROMPT.format(task=stage['instruction']),128))
            if not path.is_file(): missing.append(stage['instruction'])
    assert not missing, missing
    for key in ('checkpoint','normalization'): assert Path(settings[key]).is_file(),key
    print(json.dumps({'preflight':True,'tasks':9,'missing_embeddings':missing,
                      'cuda':torch.cuda.is_available(),'formal_episodes_started':0}))


def sim_preflight(run):
    from rmbench_adapter import RMBenchService
    case=json.loads((run/'cases.json').read_text())[0]
    case={**case,'seed':0,'official_episode':0}
    out=run/'preflight';out.mkdir(exist_ok=False)
    service=RMBenchService(case,out,run,load_model=False)
    try:
        checks={}
        for arm in ('left','right'):
            pose=service._ee_pose(arm)
            sol=service._solve_ik(arm,pose)
            assert sol is not None,service._last_ik_error
            error=float(np.max(np.abs(sol-service._measured()[arm+'_arm'])))
            assert error<.02,error
            checks[arm]={'identity_ik_error':error}
        snapshot=service.public_snapshot('initial')
        assert len(snapshot['images'])==3
        write(out/'result.json',{'ok':True,'formal_episode':False,'executed_actions':0,
              'checks':checks,'snapshot':snapshot})
        print('SIM_PREFLIGHT_OK',flush=True)
    finally:service.close()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--preflight',action='store_true');parser.add_argument('--stay-resident',action='store_true')
    parser.add_argument('--sim-preflight',action='store_true')
    args=parser.parse_args();run=args.run_dir.resolve()
    # A second launch must never execute the same scheduled episode concurrently.
    import fcntl
    worker_lock=(run/'worker.lock').open('a')
    fcntl.flock(worker_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    logging.basicConfig(level=logging.INFO)
    preflight(run)
    if args.preflight:return
    if args.sim_preflight:
        sim_preflight(run);return
    import torch
    import action_model_loader
    torch.set_num_threads(4);action_model_loader.HERE=run
    write(run/'status.json',{'status':'loading','pid':os.getpid()})
    adapter=action_model_loader.load_adapter()
    reports=[]
    for case in json.loads((run/'cases.json').read_text()):
        result=episode(case,run,adapter);reports.append(result)
        write(run/'summary.json',{'results':reports,'completed':sum(x['complete'] for x in reports),
              'successes':sum(x.get('success') is True for x in reports),'requested_tasks':9})
        gc.collect();torch.cuda.synchronize()
        if not result['complete']:break
    status='complete' if len(reports)==9 and all(x['complete'] for x in reports) else 'infrastructure_error'
    write(run/'status.json',{'status':status,'pid':os.getpid(),'model_loaded':True,
                           'retained_resident':args.stay_resident,'tasks_completed':sum(x['complete'] for x in reports)})
    if args.stay_resident:
        print('MODEL_RETAINED_RESIDENT',os.getpid(),flush=True)
        while not (run/'shutdown').exists():time.sleep(2)


if __name__=='__main__':main()
