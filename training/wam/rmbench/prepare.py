"""Read-only source data; independent nine-task split, normalization and C."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from cache_text import cache_text

import numpy as np
from longwam.datasets.lerobot.rmbench_v3 import read_inventory, file_sha256, TASK_NAMES
from rmbench_multitask_subtasks import load_subtasks, episode_segments

EXCLUDED = 'place_block_mat'


def manifest_digest(value):
    encoded = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    return hashlib.sha256(encoded.encode()).hexdigest()


def save_or_verify(path, value, check_only):
    value = json.loads(json.dumps(value))
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f'Immutable artifact differs: {path}')
    elif check_only:
        raise FileNotFoundError(path)
    else:
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
        temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    root = Path(os.environ['RMBENCH_DATA_ROOT'])
    out = Path(os.environ['RMBENCH_ARTIFACTS'])
    out.mkdir(parents=True, exist_ok=True)
    _, arrays, episodes, tasks = read_inventory(root)
    rng = np.random.default_rng(42)
    train, val = [], []
    for tid in sorted(tasks):
        ids = np.array([e["episode_index"] for e in episodes if e["task_index"] == tid])
        if len(ids) != 50:
            raise ValueError("Expected 50 demonstrations per task")
        rng.shuffle(ids)
        train.extend(sorted(ids[5:].tolist()))
        val.extend(sorted(ids[:5].tolist()))
    sources = [root / "meta/info.json", root / "meta/tasks.parquet"]
    sources += sorted((root / "data").rglob("*.parquet")) + sorted((root / "meta/episodes").rglob("*.parquet"))
    manifest = {"version": 1, "seed": 42, "source_sha256": {str(p.relative_to(root)): file_sha256(p) for p in sources},
                "task_names": dict(enumerate(TASK_NAMES)), "splits": {"train": train, "val": val},
                "protocol": "45 train / 5 validation episodes per task; closed-loop seeds are independent"}
    original_hash = manifest_digest(manifest)
    manifest["source_sha256"]["meta/subtasks.parquet"] = file_sha256(root / "meta/subtasks.parquet")
    manifest.update(version=2, protocol="Original 45/5 split per task; current source subtask text; contiguous-run-bounded targets.",
                    parent_all_task_manifest_sha256=original_hash, language="source_subtask_only")
    parent_hash = manifest_digest(manifest)
    labels, ids = load_subtasks(root, arrays)
    by_id = {int(e['episode_index']): e for e in episodes}
    excluded_id = TASK_NAMES.index(EXCLUDED)
    manifest['splits'] = {s: [eid for eid in chosen if by_id[eid]['task_index'] != excluded_id]
                          for s, chosen in manifest['splits'].items()}
    manifest.update(version=3, excluded_tasks=[EXCLUDED],
        task_names={i: name for i, name in enumerate(TASK_NAMES) if name != EXCLUDED},
        parent_ten_task_split_sha256=parent_hash,
        protocol='Nine tasks; original 45/5 episodes per retained task; all frame starts; unchanged subtask boundaries.')
    assert len(manifest['splits']['train']) == 405 and len(manifest['splits']['val']) == 45
    assert not set(manifest['splits']['train']) & set(manifest['splits']['val'])
    report = {'excluded_task': EXCLUDED, 'tasks': list(manifest['task_names'].values()),
              'sampling': 'dataset_uniform: equal task quotas, frame-uniform within each task',
              'normalization': 'Recomputed using only the 405 nine-task training episodes, no validation frames',
              'boundary_policy': 'Unchanged: all starts retained; exclusive action end; inclusive terminal observation; preserve cross-subtask history',
              'splits': {}, 'episode_segments': {}}
    for split, chosen in manifest['splits'].items():
        per_task = {name: {'episodes': 0, 'frames': 0, 'segments': 0, 'valid_action_sum': 0,
                           'valid_count_histogram': [0] * 33, 'subtask_frame_counts': Counter()}
                    for name in report['tasks']}
        for eid in chosen:
            ep = by_id[eid]; name = TASK_NAMES[ep['task_index']]
            d = per_task[name]; d['episodes'] += 1; d['frames'] += int(ep['length'])
            segments = episode_segments(ep, ids); report['episode_segments'][str(eid)] = segments
            for start, end, sid in segments:
                size = end - start; d['segments'] += 1; d['subtask_frame_counts'][sid] += size
                n = min(32, size)
                d['valid_action_sum'] += n * (n + 1) // 2 + max(0, size - 32) * 32
                for count in range(1, min(31, size) + 1): d['valid_count_histogram'][count] += 1
                d['valid_count_histogram'][32] += max(0, size - 31)
        assert all(d['episodes'] == (45 if split == 'train' else 5) for d in per_task.values())
        for d in per_task.values():
            assert sum(d['valid_count_histogram']) == d['frames']
            assert sum(n * c for n, c in enumerate(d['valid_count_histogram'])) == d['valid_action_sum']
        report['splits'][split] = {'episodes': len(chosen), 'frames': sum(d['frames'] for d in per_task.values()),
                                  'per_task': per_task}
    assert report['splits']['train']['frames'] == 251083
    assert report['splits']['val']['frames'] == 26267
    # Preserve the established normalizer formulas, restricted to nine-task train rows.
    keep = np.isin(arrays['episode_index'], manifest['splits']['train'])
    assert int(keep.sum()) == 251083
    stats = {}
    for category, field in [('action', 'action'), ('state', 'observation.state')]:
        values = arrays[field][keep].astype(np.float64)
        stats[category] = {'default': {'global_mean': values.mean(0).tolist(),
            'global_std': values.std(0).tolist(), 'global_min': values.min(0).tolist(),
            'global_max': values.max(0).tolist(), 'global_q01': np.quantile(values, .01, axis=0).tolist(),
            'global_q99': np.quantile(values, .99, axis=0).tolist()}}
    for name, value in [('split.json', manifest), ('data_audit.json', report), ('dataset_stats.json', stats)]:
        save_or_verify(out / name, value, args.check_only)
    per_task = report['splits']['train']['per_task']
    total = report['splits']['train']['frames']; quota, remainder = divmod(total, len(per_task))
    weights, means = {}, {}
    for i, (name, d) in enumerate(per_task.items()):
        weights[name] = quota + int(i < remainder)
        means[name] = d['valid_action_sum'] / d['frames']
    expected = sum(weights[name] * means[name] for name in per_task) / total
    calibration = {'normalization': 'fixed_horizon_global_correction', 'horizon': 32,
        'expected_valid_actions': expected, 'correction': 32. / expected,
        'distribution': 'Analytic expectation under actual dataset_uniform integer task quotas and uniform frame starts; not a batch estimate',
        'task_quotas_per_epoch': weights, 'task_expected_valid_actions': means,
        'candidate_windows': total, 'train_episodes': 405, 'validation_used': False,
        'split_sha256': file_sha256(out / 'split.json'),
        'normalization_sha256': file_sha256(out / 'dataset_stats.json')}
    assert abs(calibration['correction'] - 1.1369318482961819) < 1e-12
    save_or_verify(out / 'action_loss_calibration.json', calibration, args.check_only)
    used = sorted({sid for eid in manifest['splits']['train'] for _, _, sid in report['episode_segments'][str(eid)]})
    assert len(used) == 37 and not set(used) & {16, 17, 18}
    save_or_verify(out / 'active_subtask_labels.json', {sid: labels[sid] for sid in used}, args.check_only)
    if not args.check_only:
        cache_text({sid: labels[sid] for sid in used}, out)
    else:
        from longwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
        from longwam.inference import TextCache
        reader = TextCache(out / 'text_cache', 128)
        for sid in used:
            reader(DEFAULT_PROMPT.format(task=labels[sid]))
    print(json.dumps({'passed': True, 'tasks': report['tasks'], 'train_episodes': 405,
        'val_episodes': 45, 'candidate_windows': total, 'active_subtasks': len(used),
        'expected_valid_actions': expected, 'correction': calibration['correction'],
        'normalization': report['normalization']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
