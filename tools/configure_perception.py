"""Write a local GraspGen config pointing to installed weights; no inference."""
import argparse
from pathlib import Path

from release_config import ROOT, load_paths


def main():
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths', type=Path)
    args = parser.parse_args()
    paths = load_paths(args.paths)
    target = ROOT / 'configs/graspgen.local.yml'
    if target.exists():
        raise FileExistsError('Existing settings are preserved: ' + str(target))
    config = yaml.safe_load((ROOT / 'configs/graspgen_franka_panda.yml').read_text())
    config['eval']['checkpoint'] = paths['graspgen_checkpoint']
    config['discriminator']['checkpoint'] = paths['graspgen_discriminator_checkpoint']
    config['discriminator']['checkpoint_object_encoder_pretrained'] = paths['graspgen_checkpoint']
    target.write_text(yaml.safe_dump(config, sort_keys=False))
    print(target)


if __name__ == '__main__':
    main()
