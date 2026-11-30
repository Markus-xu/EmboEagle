"""RMBench image layouts and initialization utilities."""
import json
import os
from pathlib import Path
import cv2
import numpy as np

def atomic_json(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)

class ForbiddenPlanner:
    def __init__(self):self.initializing=True;self.reset_calls=0
    def plan_grippers(self,now_val,target_val):
        # Native reset opens the grippers before the first observation. Preserve exactly
        # its 200-point initialization; this method is disabled before policy execution.
        if not self.initializing:raise RuntimeError('Gripper planner called during WAM execution')
        self.reset_calls+=1
        return {'num_step':200,'per_step':(target_val-now_val)/200,
                'result':np.linspace(now_val,target_val,200)}
    def __getattr__(self,name):
        raise RuntimeError('Traditional controller access forbidden: '+name)

def views(observation):
    images = observation["observation"]
    head = images["head_camera"]["rgb"]
    h, w = head.shape[:2]
    wrists = [cv2.resize(images[name]["rgb"], (w // 2, h // 2))
              for name in ("left_camera", "right_camera")]
    return head, np.concatenate([head, np.concatenate(wrists, axis=1)], axis=0)


# Default runtime paths; fixed scenes use fixed_environment.
SIM = Path(os.environ.get("EMBOEAGLE_RMBENCH_SOURCE", Path(__file__).resolve().parents[1] / "external/RMBench"))
BUNDLE = Path(__file__).resolve().parents[1] / "configs/longwam"
