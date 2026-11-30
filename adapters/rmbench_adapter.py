"""RMBench scene, robot state and action adapter."""
from collections import deque
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(SOURCE)]
os.environ.update(RT_MOTION='servo', MAX_RESETS='0', RT_GRIPPER_STEPS='14',
                  INTERVENE_CHARGES_STEP_LIM='1')
import numpy as np
import torch
from PIL import Image
import runtime
import action_model_loader
from recovery_explore.env_service_robotwin import RobotwinEnvService
from recovery_explore.robotwin_intervention import InterventionError


class RMBenchService(RobotwinEnvService):
    _PLAN_POLICY_MAX_TOTAL = 2
    def __init__(self, case, out, run_dir, *, load_model=True, adapter=None):
        self.out = Path(out)
        self.out.mkdir(exist_ok=True, parents=True)
        super().__init__(output_dir=self.out, run_id='EmboEagle_rmbench',
                         log_path=self.out/'service.jsonl', policy_family='longwam',
                         policy_chunk_hint=32, pi0_step=32, step_budget_scale=1.8)
        self.case = case
        self.history = deque(maxlen=49)
        self.actions, self.chunks, self.action_source = [], [], []
        self.ik_models = {}
        self.adapter = adapter
        if load_model and self.adapter is None:
            action_model_loader.HERE = Path(run_dir)
            self.adapter = action_model_loader.load_adapter()
        if self.adapter is not None:
            self.adapter.seed = 0
        self._env = runtime.make_environment(case, self.out)
        self._env_live = True
        self._env_task = case['task']
        native_limit = int(self._env.step_lim)
        self._env.step_lim = int(math.ceil(native_limit * 1.8))
        self._episode = dict(task=case['task'], seed=case['seed'], robotwin_seed=case['seed'],
            episode_index=case['official_episode'], instruction=case['goal'],
            committed_timestep=0, next_query_index=0, policy_calls=0,
            success_latched_by=None, max_steps=self._env.step_lim,
            native_step_lim=native_limit, horizon=32, horizon_confirmed=True,
            total_chunks=math.ceil(self._env.step_lim/32), frames_written=0)
        self._episode_dir().mkdir(exist_ok=True, parents=True)
        self.obs = self._observation()
        head, mosaic = runtime.views(self.obs)
        Image.fromarray(mosaic).save(self.out/'initial_three_cameras.png')
        self.video = runtime.Video(self.out/'execution_three_cameras.mp4', mosaic.shape)
        self.video.write(mosaic)
        self.tensor = self.adapter._build_robotwin_image_tensor(self.obs)[0] if self.adapter else None
        if self.tensor is not None:
            self.history.append(self.tensor)
        self._source = 'policy'

    def _episode_dir(self):
        return self.out/'frames'

    def _observation(self):
        obs = self._require_env().get_obs()
        obs['endpose'] = {f'{s}_endpose': self._endpose(s).tolist() for s in ('left','right')}
        self.obs = obs
        return obs

    def _policy(self):
        return self

    def infer(self, request):
        if self.adapter is None:
            raise RuntimeError('Preflight does not load a policy')
        self.tensor = self.adapter._build_robotwin_image_tensor(self.obs)[0]
        self.history[-1] = self.tensor
        started = time.time()
        with torch.inference_mode():
            chunk = self.adapter._infer_action_chunk(self.obs, self.case['goal'],
                image_tensor=self.tensor.unsqueeze(0), obs_frame_buffer=self.history)
        torch.cuda.synchronize()
        if chunk.shape != (32,14) or not np.isfinite(chunk).all():
            raise RuntimeError('Invalid LongWAM action chunk')
        self.chunks.append(chunk.copy())
        self._log({'kind':'wam_inference', 'start':started, 'end':time.time(),
                   'step':self._env.take_action_cnt,'instruction':self.case['goal']})
        return chunk

    def _step(self, action, source):
        if self._episode_over():
            return
        runtime.take_dense_action(self._env, action, substeps=15)
        self.actions.append(np.asarray(action).copy())
        self.action_source.append(source)
        step = int(self._env.take_action_cnt)
        if step % 4 == 0 or self._episode_over():
            self.obs = self._observation()
            self.video.write(runtime.views(self.obs)[1])
            if self.adapter:
                self.tensor = self.adapter._build_robotwin_image_tensor(self.obs)[0]
        if self.tensor is not None:
            self.history.append(self.tensor)
        if self._env.eval_success and self._episode['success_latched_by'] is None:
            self._episode['success_latched_by'] = source
        self._episode['committed_timestep'] = step

    def _run_chunk(self, env, obs, actions, budget):
        before = int(env.take_action_cnt)
        for action in actions:
            if self._episode_over():
                break
            self._step(action, 'policy')
        return int(env.take_action_cnt)-before, self._observation()

    def _sim_action(self, action):
        before = int(self._env.take_action_cnt)
        self._step(action, 'repair')
        count = int(self._env.take_action_cnt)-before
        self._intervene_steps += count
        self._step_count += count

    def _capture_snapshot(self, *args, **kwargs):
        raise RuntimeError('Snapshots disabled: no episode rewind in this evaluation')

    def _apply_snapshot(self, *args, **kwargs):
        raise RuntimeError('Reset/rewind prohibited')

    def _plan_fix(self, plan):
        # Execute the judge's bounded plan unchanged; no silent heuristic repair.
        return list(plan), []

    def _plan_gate(self, plan):
        # The released RoboTwin driver adds task-specific heuristics (e.g. every
        # close must be followed by a lift). Keep the paper's primitive contract.
        for index, step in enumerate(plan):
            if not isinstance(step,dict) or step.get('op') not in self._PLAN_OPS:
                return index, 'Unknown or malformed primitive'
            if step.get('op') not in self._BIMANUAL_OPS and step.get('arm') not in ('left','right'):
                return index, 'Specify left or right arm'
        return None

    def _camera_object(self, name):
        key, cam = super()._camera_object(name)
        if hasattr(cam, 'get_picture'):
            return key, cam
        class CameraCompat:
            def get_picture(self, kind):
                return cam.get_float_texture(kind)
            def __getattr__(self, attr):
                return getattr(cam, attr)
        return key, CameraCompat()

    def _solve_ik(self, side, target_pose):
        """CPU Pinocchio IK using robot geometry only; no object state."""
        import sapien.core as sapien
        import transforms3d as t3d
        robot = self._robot()
        entity = getattr(robot, side+'_entity')
        joint = getattr(robot, side+'_ee')
        arm = getattr(robot, side+'_arm_joints')
        q0 = np.asarray(entity.get_qpos(), dtype=np.float64)
        active = entity.get_active_joints()
        indices = [active.index(j) for j in arm]
        # Undo native get_*_ee_pose's gripper offset and orientation convention.
        native = self._to_planner_pose(np.asarray(target_pose,dtype=float))
        rot = t3d.quaternions.quat2mat(native[3:7])
        offset = float(getattr(robot, side+'_gripper_bias'))-0.12
        joint_pos = native[:3] - rot @ np.array([offset,0.,0.])
        joint_rot = rot @ np.linalg.inv(getattr(robot,side+'_global_trans_matrix') @
                                       getattr(robot,side+'_delta_matrix'))
        desired_joint = sapien.Pose(joint_pos, t3d.quaternions.mat2quat(joint_rot))
        link = joint.get_child_link()
        link_offset = joint.global_pose.inv() * link.get_pose()
        target = entity.get_pose().inv() * desired_joint * link_offset
        if side not in self.ik_models:
            self.ik_models[side] = entity.create_pinocchio_model()
        model = self.ik_models[side]
        mask = np.zeros(len(q0), dtype=int)
        mask[indices] = 1
        try:
            sol, success, error = model.compute_inverse_kinematics(
                entity.get_links().index(link), target, initial_qpos=q0,
                active_qmask=mask, max_iterations=200, eps=1e-4, damp=1e-6)
            if not success or not np.isfinite(sol).all():
                self._ik_failures += 1
                self._last_ik_error = str(error)
                return None
            return np.asarray(sol)[indices]
        except Exception as exc:
            self._ik_failures += 1
            self._last_ik_error = repr(exc)
            return None

    def public_snapshot(self, label):
        obs = self._observation()
        frames = self._frames_from_obs(obs)
        paths = []
        for alias, pixels in frames.items():
            path = self.out/'frames'/f'{label}_{alias}.png'
            Image.fromarray(pixels).save(path)
            paths.append(str(path))
        state = self._proprio_state(obs)
        state.pop('recent_chunks',None)
        return {'images':paths,'proprioception':state,'control_point':'tcp',
                'tcp':{s:self._ee_pose(s).tolist() for s in ('left','right')}}

    def close(self):
        Image.fromarray(runtime.views(self._observation())[1]).save(self.out/'final_three_cameras.png')
        self.video.close()
        np.savez_compressed(self.out/'actions.npz', actions=np.asarray(self.actions),
            source=np.asarray(self.action_source), chunks=np.asarray(self.chunks))
        self._env.close_env()
