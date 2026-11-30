"""Construct policy scenes from the external RMBench runtime and fixed task configs."""
from importlib import import_module
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = REPO_ROOT / "evaluation_sets/rmbench_fixed"


def make_environment(case, out):
    import runtime
    root = Path(case["fixed_runtime"]).resolve()
    if not (root / "envs").is_dir():
        raise FileNotFoundError(
            f"RMBench runtime not found at {root}. Clone RMBench and configure `rmbench_source` in configs/paths.local.json."
        )
    config_path = Path(case.get("task_config_path") or (DATASET / "tasks" / case["task"] / "config.json"))
    sys.path.insert(0, str(root))
    try:
        module = import_module("envs." + case["task"])
        from envs.robot.robot import Robot
        cfg = json.loads(config_path.read_text())
        cfg.update(
            seed=case["seed"],
            now_ep_num=case["official_episode"],
            save_path=str(Path(out) / "sim_data"),
            save_data=False,
            render_freq=0,
            eval_video_save_dir=None,
            left_robot_file=str(root / "assets/embodiments/aloha-agilex"),
            right_robot_file=str(root / "assets/embodiments/aloha-agilex"),
        )

        def no_planner(robot, scene=None):
            robot.communication_flag = False
            robot.left_planner = runtime.previous.ForbiddenPlanner()
            robot.right_planner = runtime.previous.ForbiddenPlanner()
            robot.left_mplib_planner = runtime.previous.ForbiddenPlanner()
            robot.right_mplib_planner = runtime.previous.ForbiddenPlanner()

        original = Robot.set_planner
        Robot.set_planner = no_planner
        env = getattr(module, case["task"])()
        cwd = os.getcwd()
        try:
            os.chdir(root)
            env.setup_demo(**cfg)
        except BaseException:
            try:
                env.close_env()
            except Exception:
                pass
            raise
        finally:
            os.chdir(cwd)
            Robot.set_planner = original
        env.robot.left_planner.initializing = False
        env.robot.right_planner.initializing = False
        env.data_type["third_view"] = False
        env.data_type["endpose"] = False
        env.set_instruction(case["goal"])
        runtime.previous.atomic_json(Path(out) / "simulator_config.json", cfg)
        return env
    finally:
        sys.path.remove(str(root))


def build_service(case, out, run, adapter=None, *, load_model=True):
    import runtime
    from policy_runner import build_service as original_service
    from rmbench_adapter import RMBenchService
    original_factory = runtime.make_environment
    runtime.make_environment = make_environment
    try:
        if load_model:
            return original_service(case, out, run, adapter, initial_instruction=case["goal"])
        service = RMBenchService(case, out, run, load_model=False)
        service._env.step_lim = service._episode["native_step_lim"]
        return service
    finally:
        runtime.make_environment = original_factory
