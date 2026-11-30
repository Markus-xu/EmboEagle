"""Resolve packaged configuration without importing a model or simulator."""
import argparse
import json
import os
from pathlib import Path
import shlex

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'evaluation_sets/rmbench_fixed'


def load_paths(path=None):
    path = path or os.environ.get('EMBOEAGLE_PATHS_CONFIG')
    if path is None:
        local = ROOT / 'configs/paths.local.json'
        path = local if local.exists() else ROOT / 'configs/paths.example.json'
    path = Path(path).expanduser().resolve()
    data = json.loads(path.read_text())
    for key, value in data.items():
        if isinstance(value, str):
            candidate = Path(value).expanduser()
            # Preserve venv interpreter symlinks: resolving bin/python would
            # select the base interpreter and lose the virtual environment.
            data[key] = os.path.abspath(ROOT / candidate)
        elif key in {'additional_pythonpath', 'additional_perception_pythonpath'}:
            data[key] = [os.path.abspath(ROOT / Path(item).expanduser()) for item in value]
    data.setdefault('rmbench_source', os.path.abspath(ROOT / 'external/RMBench'))
    return data


def model_settings(paths):
    settings = {key: paths[key] for key in ('checkpoint', 'policy_bundle', 'normalization')}
    settings.update(checkpoint_step=30000, text_cache=None)
    return settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--paths', type=Path)
    parser.add_argument('--shell', action='store_true')
    args = parser.parse_args()
    paths = load_paths(args.paths)
    if args.shell:
        values = {'EMBOEAGLE_LONGWAM_WORKSPACE': paths['longwam_workspace'],
                  'EMBOEAGLE_LONGWAM_SOURCE': paths['longwam_source'],
                  'EMBOEAGLE_RMBENCH_SOURCE': paths['rmbench_source'],
                  'EMBOEAGLE_PYTHON': paths['python'],
                  'EMBOEAGLE_EXTRA_PYTHONPATH': os.pathsep.join(paths['additional_pythonpath']),
                  'EMBOEAGLE_GRASPGEN_SOURCE': paths['graspgen_source'],
                  'EMBOEAGLE_SAM3_SOURCE': paths.get('sam3_source', os.path.abspath(ROOT / 'external/sam3')),
                  'SAM3_CHECKPOINT_PATH': paths['sam3_checkpoint'],
                  'SAM3_BPE_PATH': paths['sam3_bpe'],
                  'EMBOEAGLE_PERCEPTION_PYTHON': paths['perception_python'],
                  'EMBOEAGLE_PERCEPTION_PYTHONPATH': os.pathsep.join(paths['additional_perception_pythonpath'])}
        for key, value in values.items():
            print('export ' + key + '=' + shlex.quote(value))
    else:
        print(json.dumps(paths, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
