"""Fail closed on incomplete/changed data; calibrate using the training sampler.

Large immutable HDF5/model assets use completed SHA-verified download receipts
plus their size. Small annotations and all text caches are hashed on each check.
No downloads, data rewriting or GPU allocation take place here.
"""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path

import numpy as np

from prepare import sha256

ORIGINAL_MODEL_SHA256 = '2596885d07af089e83ebaf2e1cfc6cee9dc4001e5cfd90b279e60d02a32aaf17'


def calibrate(manifest):
    """Uniform tasks -> uniform TRAIN episodes -> uniform starts, tails included."""
    means = defaultdict(list)
    for ep in manifest['episodes']:
        if ep['split'] != 'train':
            continue
        total, previous = 0, 0
        for phase in ep['phases']:
            start, end = phase['start_frame'], phase['end_frame_exclusive']
            assert start == previous and end > start
            length = end-start
            k = min(length, 32)
            total += k*(k+1)//2 + max(length-32, 0)*32
            previous = end
        assert previous == ep['length']
        means[int(ep['task_id'])].append(total/ep['length'])
    assert set(means) == set(range(1, 11))
    per_task = {str(k): math.fsum(v)/len(v) for k,v in sorted(means.items())}
    expected = math.fsum(per_task.values())/len(per_task)
    return dict(horizon=32, correction=32/expected,
                expected_valid_actions=expected, reduction='sum_valid_steps_divide_horizon',
                timestep_weight='native_unchanged', sampling='uniform_task_episode_frame',
                terminal_frames_included=True, per_task_expected_valid_actions=per_task)


def training_contract(root, expected_hashes=None):
    root = Path(root)
    manifest = json.loads((root/'manifest.json').read_text())
    calibration = calibrate(manifest)
    audit = json.loads((root/'data_audit.json').read_text())
    assert math.isclose(calibration['correction'], audit['hypothetical_fixed_denominator_correction'], rel_tol=1e-14)
    if expected_hashes is None:
        expected_hashes = json.loads((root/'validation_summary.json').read_text())['artifact_sha256']
    hashes = {name:sha256(root/name) for name in expected_hashes}
    assert hashes == expected_hashes, 'Prepared annotation artifacts changed'
    return dict(version=1, experiment='LIBERO-Mem/full_instruction_subtask',
                original_model_sha256=ORIGINAL_MODEL_SHA256, artifact_sha256=hashes,
                input=manifest['input_contract'], boundary=manifest['boundary_contract'],
                future_video_mask='any_invalid_input_masks_entire_future_latent_group',
                history='P48, stride4, may cross subtask boundaries',
                terminal=manifest['terminal_contract'], action_loss=calibration)


def verify_ready(root, expected_hashes=None):
    import h5py
    import torch
    from annotations import SubtaskAnnotations
    from longwam.datasets.lerobot.robot_video_dataset import get_text_cache_path
    root = Path(root)
    contract = training_contract(root, expected_hashes)
    model_dir = Path(os.environ['LONGWAM_CHECKPOINT_ROOT']) / 'libero_idm'
    manifest = json.loads((root/'manifest.json').read_text())
    from prepare_split import check_sources
    baseline = Path(os.environ['LIBEROMEM_DATA_ROOT']) / 'longwam_full_instruction_v1/manifest.json'
    check_sources(json.loads(baseline.read_text()))
    model = model_dir/'model.pt'
    assets = json.loads(Path(__file__).with_name('source_assets.json').read_text())
    row = next(item for item in assets if item['kind'] == 'models' and item['name'] == 'model.pt')
    assert row['sha256'] == ORIGINAL_MODEL_SHA256
    from prepare_split import verify_asset
    verify_asset(model, row)
    assert sha256(baseline) == manifest['baseline_manifest_sha256']
    assert sha256(root/'dataset_stats.json') == sha256(model_dir/'dataset_stats.json')
    annotations = SubtaskAnnotations(root)
    assert len(annotations.episodes) == 961 and len(annotations.prompts) == 193
    split_counts = defaultdict(int)
    by_file = defaultdict(list)
    for ep in annotations.episodes.values():
        split_counts[ep['split']] += 1
        by_file[ep['file']].append(ep)
        start = ep['frame_offset']
        frames = annotations.frames
        sl = slice(start, start+ep['length'])
        assert np.array_equal(frames['frame_index'][sl], np.arange(ep['length']))
        assert (frames['episode_id'][sl] == ep['episode_id']).all()
        for phase in ep['phases']:
            s, e = phase['start_frame'], phase['end_frame_exclusive']
            sl = slice(start+s,start+e)
            assert (frames['phase_index'][sl] == phase['phase_index']).all()
            assert (frames['prompt_id'][sl] == phase['prompt_id']).all()
            assert np.array_equal(frames['valid_action_steps'][sl], np.minimum(32,e-np.arange(s,e)))
    assert dict(split_counts) == {'train':864, 'val':97}
    for filename, episodes in by_file.items():
        with h5py.File(Path(manifest['data_root'])/filename,'r') as f:
            for ep in episodes:
                group = f[f"data/{ep['demo']}"]
                assert group['actions'].shape == (ep['length'],7)
                assert group['obs/ee_states'].shape == (ep['length'],6)
                assert group['obs/gripper_states'].shape == (ep['length'],2)
                for key in ('agentview_rgb','eye_in_hand_rgb'):
                    assert group[f'obs/{key}'].shape == (ep['length'],256,256,3)
    cache = json.loads((root/'text_cache_audit.json').read_text())
    assert cache['no_prompt_truncated'] and cache['prompts'] == len(annotations.prompts)
    for row in cache['records']:
        path = root/row['path']
        prompt = annotations.prompts[row['prompt_id']]['prompt']
        assert path == Path(get_text_cache_path(root/'text_cache', prompt, 128))
        assert sha256(path) == row['sha256'], path
        item = torch.load(path, map_location='cpu', weights_only=True)
        assert item['context'].shape == (128,4096) and item['context'].dtype == torch.bfloat16
        assert torch.isfinite(item['context']).all()
        assert item['mask'].shape == (128,) and 0 < int(item['mask'].sum()) == row['tokens'] < 128
    return dict(passed=True, episodes=dict(split_counts), prompts=len(annotations.prompts),
                all_assets_prepared=True, contract=contract)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=os.environ.get('LIBEROMEM_ARTIFACTS'))
    p.add_argument('--output',type=Path)
    p.add_argument('--seal', action='store_true', help='Record hashes after preparing and testing the annotations.')
    args=p.parse_args()
    hashes = None
    if args.seal:
        from prepare import save_json
        names = ('manifest.json', 'prompts.json', 'segments.jsonl', 'frame_index.npz',
                 'data_audit.json', 'dataset_stats.json', 'text_cache_audit.json')
        hashes = {name: sha256(args.root/name) for name in names}
        summary = args.root/'validation_summary.json'
        if summary.exists():
            if json.loads(summary.read_text())['artifact_sha256'] != hashes:
                raise ValueError('Prepared data differs from the existing validation summary')
    report = verify_ready(args.root, hashes)
    if args.seal and not summary.exists():
        save_json(summary, {'artifact_sha256': hashes})
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='contract'},indent=2))
