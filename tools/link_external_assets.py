"""Link installed simulation assets into the external RMBench checkout; no inference."""
import argparse
import json
from pathlib import Path

from release_config import load_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths', type=Path)
    args = parser.parse_args()
    paths = load_paths(args.paths)
    assets = Path(paths['rmbench_source']) / 'assets'
    links = [
        (assets / 'objects', Path(paths['objects'])),
        (assets / 'background_texture', Path(paths['background_texture'])),
    ]
    for name in ['urdf', 'srdf', 'meshes']:
        links.append((assets / 'embodiments/aloha-agilex' / name, Path(paths['robot_assets']) / name))
    # Validate the complete operation before creating any links.
    for destination, source in links:
        if not source.exists():
            raise FileNotFoundError(source)
        if destination.exists() or destination.is_symlink():
            if destination.resolve() != source.resolve():
                raise FileExistsError('Existing asset path differs: ' + str(destination))
    created = 0
    for destination, source in links:
        if not destination.exists() and not destination.is_symlink():
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.symlink_to(source, target_is_directory=True)
            created += 1
    print(json.dumps(dict(created_links=created, existing_links=len(links) - created, inference_started=False)))


if __name__ == '__main__':
    main()
