"""Native control and model; official task class is selected per case."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
import runtime_support as previous
import numpy as np
from omegaconf import OmegaConf

views = previous.views


class Video:
    """Actual rendered observations every four control steps, correct physical duration."""
    def __init__(self, path, shape):
        height, width = shape[:2]
        self.frames = 0
        self.proc = subprocess.Popen([
            'ffmpeg', '-nostdin', '-y', '-loglevel', 'error', '-f', 'rawvideo',
            '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}',
            '-framerate', str(250 / 15 / 4), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
            '-threads', '2', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)

    def write(self, pixels):
        self.proc.stdin.write(np.ascontiguousarray(pixels, dtype=np.uint8).tobytes())
        self.frames += 1

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait(timeout=60):
            raise RuntimeError('Video encoding failed')


def make_environment(case, out):
    from importlib import import_module
    import os
    import yaml
    from envs.robot.robot import Robot
    task_name = case['task']
    def no_planner(robot, scene=None):
        robot.communication_flag = False
        robot.left_planner = robot.right_planner = previous.ForbiddenPlanner()
        robot.left_mplib_planner = robot.right_mplib_planner = previous.ForbiddenPlanner()
    Robot.set_planner = no_planner
    cfg = yaml.safe_load((previous.SIM/'task_config/demo_clean.yml').read_text())
    robot_path = previous.SIM/'assets/embodiments/aloha-agilex'
    embodiment = yaml.safe_load((robot_path/'config.yml').read_text())
    cfg.update(task_name=task_name,task_config='demo_clean',eval_mode=True,is_test=True,
        seed=case['seed'],now_ep_num=case['official_episode'],save_data=False,
        save_path=str(out/'sim_data'),render_freq=0,eval_video_save_dir=None,
        dual_arm=True,dual_arm_embodied=True,left_robot_file=str(robot_path),
        right_robot_file=str(robot_path),left_embodiment_config=embodiment,right_embodiment_config=embodiment)
    previous.atomic_json(out/'simulator_config.json',cfg)
    env = getattr(import_module('envs.'+task_name),task_name)()
    cwd = os.getcwd()
    try:
        os.chdir(previous.BUNDLE/'runtime'); env.setup_demo(**cfg)
    finally:
        os.chdir(cwd)
    env.robot.left_planner.initializing = False
    env.robot.right_planner.initializing = False
    env.data_type['third_view'] = False
    env.data_type['endpose'] = False
    env.set_instruction(case['goal'])
    previous.atomic_json(out/'effective_observation.json',dict(data_type=env.data_type,
        renderer='native',physics_timestep=env.scene.get_timestep(),
        original_physics_and_success_checker=True,step_limit=env.step_lim))
    return env


def load_adapter():
    from action_model_loader import load_adapter as load_action_adapter
    return load_action_adapter()


def take_dense_action(env, action, substeps=15):
    """Same native motor targets and per-physics-step checks; render once in get_obs."""
    if env.take_action_cnt >= env.step_lim or env.eval_success:
        return bool(env.eval_success)
    robot = env.robot
    q = np.asarray(action, dtype=np.float64)
    if q.shape != (14,) or not np.isfinite(q).all() or substeps < 1:
        raise ValueError('Expected 14 finite absolute qpos and positive substeps')
    cur = np.asarray(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float64)
    denom = substeps * float(env.scene.get_timestep())
    left_vel, right_vel = (q[:6] - cur[:6]) / denom, (q[7:13] - cur[7:13]) / denom
    left_grip = np.linspace(cur[6], q[6], substeps + 1)[1:]
    right_grip = np.linspace(cur[13], q[13], substeps + 1)[1:]
    env.take_action_cnt += 1
    for s in range(substeps):
        robot.set_arm_joints(q[:6], left_vel, 'left')
        robot.set_gripper(float(left_grip[s]), 'left')
        robot.set_arm_joints(q[7:13], right_vel, 'right')
        robot.set_gripper(float(right_grip[s]), 'right')
        env.scene.step()
        if env.check_success():
            env.eval_success = True
            break
    return bool(env.eval_success)
