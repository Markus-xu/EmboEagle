"""Check configured local resources without loading models or starting simulation."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys

from release_config import ROOT, load_paths
sys.path.insert(0, str(ROOT))


def inspect_environment(paths, *, adaptive=True):
    checks = []
    from emboeagle.private_prompts import PrivatePromptError, validate_prompt_bundle
    try:
        count = validate_prompt_bundle()
        checks.append(dict(resource='private_prompt_bundle', ok=True, templates=count))
    except PrivatePromptError as exc:
        checks.append(dict(resource='private_prompt_bundle', ok=False, detail=str(exc)))
    files = ['python', 'perception_python', 'checkpoint', 'normalization', 'sam3_checkpoint', 'sam3_bpe',
             'graspgen_checkpoint', 'graspgen_discriminator_checkpoint']
    if adaptive:
        files.append('gate_bundle')
    for key in files:
        checks.append(dict(resource=key, ok=bool(paths.get(key)) and Path(paths[key]).is_file(), path=paths.get(key)))
    for key in ['longwam_source', 'rmbench_source', 'graspgen_source', 'sam3_source', 'robot_assets', 'objects', 'background_texture']:
        if key == 'sam3_source' and key not in paths:
            continue
        checks.append(dict(resource=key, ok=Path(paths[key]).is_dir(), path=paths[key]))
    config = Path(paths['policy_bundle']) / 'config.yaml'
    checks.append(dict(resource='policy_config', ok=config.is_file(), path=str(config)))
    for name in ['urdf', 'srdf', 'meshes']:
        p = Path(paths['robot_assets']) / name
        checks.append(dict(resource='robot_' + name, ok=p.is_dir(), path=str(p)))
    for name in ['config/grippers/franka_panda.yaml', 'config/grippers/franka_panda.py',
                 'assets/panda_gripper/hand.stl', 'assets/panda_gripper/finger.stl']:
        p = Path(paths['graspgen_source']) / name
        checks.append(dict(resource='graspgen:' + name, ok=p.is_file(), path=str(p)))
    for name in ['torch', 'sapien', 'mplib', 'transforms3d', 'hydra', 'omegaconf']:
        checks.append(dict(resource='python_module:' + name, ok=importlib.util.find_spec(name) is not None))
    checks.append(dict(resource='ffmpeg', ok=shutil.which('ffmpeg') is not None))
    return dict(ready=all(c['ok'] for c in checks), checks=checks,
                scope='Paths and module availability in this interpreter only; not a GPU, perception, model compatibility or evaluation check.',
                model_loaded=False, evaluation_started=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths', type=Path)
    parser.add_argument('--monitor-mode', choices=['adaptive', 'fixed32', 'fixed64'], default='adaptive')
    args = parser.parse_args()
    result = inspect_environment(load_paths(args.paths), adaptive=args.monitor_mode == 'adaptive')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['ready'] else 1)


if __name__ == '__main__':
    main()
