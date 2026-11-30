"""Build immutable, source-audited LIBERO-Mem subtask sidecars, not a training job."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import os
import re
import shutil

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = Path(os.environ.get('LIBEROMEM_DATA_ROOT', 'data/LIBERO-Mem'))
COUNTS = {1: 1, 2: 1, 3: 3, 4: 3, 5: 5, 6: 7, 7: 3, 8: 4, 9: 2, 10: 2}
WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven']
TERMINAL = 'Leave the objects in their completed arrangement and finish the task.'
PROMPT_TEMPLATE = "A video recorded from a robot's point of view executing the following instruction: {task}"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2) + '\n'
    path = Path(path)
    if path.exists() and path.read_text() != text:
        raise FileExistsError(f'Existing artifact differs: {path}; use a new output version.')
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(text)
    temp.replace(path)


def parse_bddl(text):
    tokens = re.findall(r'\(|\)|[^\s()]+', re.sub(r';[^\n]*', '', text))
    stack, roots = [], []
    for token in tokens:
        if token == '(':
            node = []
            (stack[-1] if stack else roots).append(node)
            stack.append(node)
        elif token == ')':
            stack.pop()
        else:
            stack[-1].append(token)
    if stack or len(roots) != 1:
        raise ValueError('Malformed BDDL')
    sections = {x[0]: x[1:] for x in roots[0] if isinstance(x, list) and x[0].startswith(':')}
    goal = sections[':goal'][0]
    sequences = goal[1:] if goal[0].lower() == 'or' else [goal]
    plans = []
    for seq in sequences:
        assert seq[0].lower() == 'sequence'
        plan = []
        for conjunction in seq[1:]:
            assert conjunction[0].lower() == 'and' and len(conjunction) == 2
            predicate, obj, target = conjunction[1]
            plan.append(dict(predicate=predicate.lower(), object_native=obj, target_native=target))
        plans.append(plan)
    return dict(instruction=' '.join(sections[':language']), plans=plans,
                initial_support={x[1]: x[2] for x in sections[':init'] if x[0].lower() == 'on'})


def display_name(native):
    return native.replace('akita_black_bowl_', 'bowl ').replace('wine_bottle_', 'bottle ').replace('cream_cheese_', 'cream cheese ').replace('plate_', 'plate ').replace('basket_', 'basket ')


def spatial_descriptions(boxes, prefix):
    """Separate objects by largest visible gap; no hidden instance IDs in prompts.

    Source boxes are x_min/y_min/w/h (the public README incorrectly calls them
    centers). Convert x to the horizontally flipped LongWAM front-camera view.
    A hierarchical descriptor also handles plates with almost identical x.
    """
    centers = {k: np.array([1 - v[1][0] - v[1][2] / 2, v[1][1] + v[1][3] / 2])
               for k, v in boxes.items() if k.startswith(prefix + ' ')}
    out, margins = {}, []
    names = list(centers)

    def ranked_description(target, group, axis):
        order = sorted(group, key=lambda k: (centers[k][axis], k))
        rank = order.index(target)
        margin = min(abs(centers[target][axis] - centers[other][axis]) for other in group if other != target)
        if rank == 0:
            label = 'leftmost' if axis == 0 else 'uppermost'
            text = f'the {label} {prefix}'
        elif rank == len(group)-1:
            label = 'rightmost' if axis == 0 else 'lowermost'
            text = f'the {label} {prefix}'
        else:
            # Groups have at most four elements, so an internal item is second
            # from one end. Do not use an ambiguous unqualified "middle".
            side = ('left' if axis == 0 else 'top') if rank == 1 else ('right' if axis == 0 else 'bottom')
            text = f'the second {prefix} from the {side}'
        return text, float(margin)

    for target in names:
        candidates = []
        for axis in [0, 1]:
            text, gap = ranked_description(target, names, axis)
            candidates.append((text, gap))
            order = sorted(names, key=lambda k: (centers[k][axis], k))
            for count in range(2, len(names)):
                for reverse in [False, True]:
                    subset = order[-count:] if reverse else order[:count]
                    if target not in subset:
                        continue
                    i = len(names)-count if reverse else count
                    separation = float(centers[order[i]][axis] - centers[order[i-1]][axis])
                    side = (('rightmost' if reverse else 'leftmost') if axis == 0 else ('lowermost' if reverse else 'uppermost'))
                    for inner_axis in [0, 1]:
                        text, gap = ranked_description(target, subset, inner_axis)
                        candidates.append((f'{text} among the {WORDS[count]} {side} {prefix}s', min(gap, separation)))
        readable = [(text, gap) for text, gap in candidates if gap >= 0.03]
        if not readable:
            raise ValueError(f'No unambiguous short visual description for {target}: {centers}')
        text, gap = min(readable, key=lambda v: (len(v[0].split()), -v[1], v[0]))
        out[target] = text
        margins.append(gap)
    return out, centers, min(margins)


def extract_events(record, n, expected):
    exo, ego = record['exo_boxes'], record['ego_boxes']
    assert len(exo) == len(ego) == n and record['success']
    events, last = [], '0'
    for t, (a, b) in enumerate(zip(exo, ego)):
        label = str(a['robot'][2])
        assert label == str(b['robot'][2]), (t, label, b['robot'])
        if label == last:
            continue
        ordinal = len(events) + 1
        assert label.startswith(WORDS[ordinal] + ':'), (t, label, ordinal)
        # Contact-linked instance names preserve physical identities. Free text
        # in the completion label instead renumbers by order of encounter.
        actors = sorted({obj for view in [a, b] for obj, v in view.items()
                         if obj != 'robot' and str(v[2]) == label})
        events.append(dict(frame=t, raw_completion_text=label, contact_objects=actors))
        last = label
    assert len(events) == expected and 0 < events[0]['frame'] < events[-1]['frame'] + 1 <= n
    return events


def choose_plan(bddl, events):
    candidates = []
    for index, plan in enumerate(bddl['plans']):
        if len(plan) == len(events) and all(
            not event['contact_objects'] or event['contact_objects'] == [display_name(step['object_native'])]
            for event, step in zip(events, plan)
        ):
            candidates.append((index, plan))
    if len(candidates) != 1:
        raise ValueError(f'Cannot resolve BDDL branch from contact evidence: {events}')
    return candidates[0]


def build_instructions(tid, plan, initial_boxes, initial_support):
    grounding = {}
    for kind in ['plate' if tid < 9 else 'basket']:
        names, centers, gap = spatial_descriptions(initial_boxes, kind)
        grounding[kind] = dict(descriptions=names, centers_longwam_front={k: v.tolist() for k, v in centers.items()},
                               minimum_partition_gap=gap, reference='initial front-camera image after LongWAM horizontal flip')
    instructions, supports = [], initial_support.copy()
    for step in plan:
        obj, target = step['object_native'], step['target_native']
        source = supports.get(obj)
        if tid <= 6:
            noun = 'bottle' if tid in [2, 4] else 'bowl'
            text = f'Lift the {noun} once and place it back on its original plate.'
        elif tid in [7, 8]:
            descriptors = grounding['plate']['descriptions']
            src, dst = descriptors[display_name(source)], descriptors[display_name(target)]
            text = f'Using plate positions in the initial front-camera image, move the bowl from {src} to {dst}.'
        elif obj == 'cream_cheese_1':
            text = 'Pick up the cream cheese and put it inside the basket nearest to it.'
        elif tid == 9:
            text = 'Move the basket containing the cream cheese to the center of the table.'
        else:
            text = 'Move the empty basket, leaving the basket containing the cream cheese in place, to the center of the table.'
        instructions.append(dict(subtask_instruction=text, object_native=obj, source_native=source,
                                 target_native=target, predicate=step['predicate']))
        supports[obj] = target
    return instructions, grounding


def prepare(root, out):
    base_path = root / 'longwam_full_instruction_v1/manifest.json'
    baseline = json.loads(base_path.read_text())
    sources = Path(os.environ['LIBEROMEM_TASK_SOURCE'])
    provenance = json.loads((HERE / 'task_sources.json').read_text())
    for row in provenance['files']:
        assert sha256(sources / row['path']) == row['sha256']
    print('Reading source metadata', flush=True)
    metadata_path = root / 'metainfo.json'
    metadata = json.loads(metadata_path.read_text())
    output_episodes, prompts, prompt_ids, segments = [], [], {}, []
    arrays = {k: [] for k in ['episode_id', 'task_id', 'frame_index', 'phase_index', 'prompt_id',
                              'phase_end_exclusive', 'valid_action_steps', 'is_terminal', 'is_train']}
    tasks = {}
    position_margins = []
    expected_valid = []
    handles = {}
    frame_offset = 0
    for ep in baseline['episodes']:
        tid, n = ep['task_id'], ep['length']
        task_name = ep['file'].removesuffix('_demo.hdf5')
        record = metadata[task_name][ep['demo']]
        assert record['task_description'].strip() == ep['instruction']
        bddl_path = sources / 'libero/libero/bddl_files/libero_mem' / (task_name + '.bddl')
        bddl = parse_bddl(bddl_path.read_text())
        assert bddl['instruction'] == ep['instruction']
        events = extract_events(record, n, COUNTS[tid])
        branch, plan = choose_plan(bddl, events)
        instructions, grounding = build_instructions(tid, plan, record['exo_boxes'][0], bddl['initial_support'])
        position_margins.extend(g['minimum_partition_gap'] for g in grounding.values())
        if ep['file'] not in handles:
            handles[ep['file']] = h5py.File(root / ep['file'], 'r')
        group = handles[ep['file']][f"data/{ep['demo']}"]
        assert group['actions'].shape == (n, 7)
        assert group['obs/ee_states'].shape == (n, 6)
        assert group['obs/agentview_rgb'].shape == (n, 256, 256, 3)
        assert group['obs/eye_in_hand_rgb'].shape == (n, 256, 256, 3)
        ends = [e['frame'] for e in events] + [n]
        starts = [0] + ends[:-1]
        phases = []
        full_instruction = ep['instruction'].rstrip('.') + '.'
        frame_phases = np.empty(n, np.int16)
        frame_prompts = np.empty(n, np.int32)
        frame_ends = np.empty(n, np.int32)
        for index, (start, end) in enumerate(zip(starts, ends)):
            assert 0 <= start < end <= n
            terminal = index == len(events)
            phase = dict(phase_index=index, subtask_index=-1 if terminal else index,
                         start_frame=start, end_frame_exclusive=end, length=end-start,
                         is_terminal=terminal, completed_subtasks=index,
                         subtask_count=len(events), video_end_inclusive=min(end, n-1))
            if terminal:
                phase.update(subtask_instruction=TERMINAL, object_native=None, source_native=None, target_native=None, predicate=None)
                current = f'Current phase: task completed. {TERMINAL}'
            else:
                phase.update(instructions[index], completion_event=events[index])
                current = f"Current subtask ({index+1}/{len(events)}): {phase['subtask_instruction']}"
            condition = f'Full task: {full_instruction} {current}'
            if condition not in prompt_ids:
                pid = len(prompts)
                prompt_ids[condition] = pid
                prompts.append(dict(prompt_id=pid, task_id=tid, is_terminal=terminal, condition=condition,
                                    full_instruction=ep['instruction'], subtask_instruction=phase['subtask_instruction'],
                                    prompt=PROMPT_TEMPLATE.format(task=condition)))
            phase['prompt_id'] = prompt_ids[condition]
            phases.append(phase)
            frame_phases[start:end] = index
            frame_prompts[start:end] = phase['prompt_id']
            frame_ends[start:end] = end
            segments.append(dict(episode_id=ep['episode_id'], task_id=tid, split=ep['split'], file=ep['file'], demo=ep['demo'], **phase))
        row = dict(ep, frame_offset=frame_offset, subtask_count=len(events), bddl_branch=branch,
                   object_grounding=grounding, phases=phases)
        output_episodes.append(row)
        frame_offset += n
        valid = np.minimum(32, frame_ends - np.arange(n))
        values = dict(episode_id=np.full(n, ep['episode_id'], np.int32), task_id=np.full(n, tid, np.int16),
                      frame_index=np.arange(n, dtype=np.int32), phase_index=frame_phases, prompt_id=frame_prompts,
                      phase_end_exclusive=frame_ends, valid_action_steps=valid.astype(np.int16),
                      is_terminal=frame_phases == len(events), is_train=np.full(n, ep['split'] == 'train', bool))
        for key in arrays:
            arrays[key].append(values[key])
        if ep['split'] == 'train':
            expected_valid.append((tid, float(valid.mean())))
        tasks.setdefault(tid, dict(instruction=ep['instruction'], subtask_count=len(events), episodes=0, train=0, val=0,
                                  active_segments=0, terminal_segments=0, frames=0, terminal_frames=0, branches=Counter()))
        task = tasks[tid]
        task['episodes'] += 1; task[ep['split']] += 1; task['active_segments'] += len(events)
        task['terminal_segments'] += 1; task['frames'] += n; task['terminal_frames'] += n-events[-1]['frame']; task['branches'][branch] += 1
    for handle in handles.values():
        handle.close()
    del metadata
    merged = {k: np.concatenate(v) for k, v in arrays.items()}
    expected = float(np.mean([np.mean([v for task, v in expected_valid if task == tid]) for tid in sorted(tasks)]))
    for task in tasks.values():
        task['branches'] = dict(task['branches'])
    assert len(output_episodes) == 961 and sum(e['split'] == 'train' for e in output_episodes) == 864
    audit = dict(episodes=len(output_episodes), train_episodes=864, val_episodes=97,
                 frames=frame_offset, train_frames=int(merged['is_train'].sum()), val_frames=int((~merged['is_train']).sum()),
                 active_segments=sum(COUNTS[e['task_id']] for e in output_episodes), terminal_segments=len(output_episodes),
                 terminal_frames=int(merged['is_terminal'].sum()), unique_prompts=len(prompts),
                 all_source_frames_retained=True, splits_identical_to_baseline=True, counter_monotone=True,
                 exo_ego_completion_records_equal=True, unambiguous_bddl_branches=len(output_episodes),
                 minimum_spatial_partition_gap=float(min(position_margins)), tasks=tasks,
                 valid_action_steps_histogram=dict(sorted(Counter(merged['valid_action_steps'].tolist()).items())),
                 training_sampler_expected_valid_actions=expected,
                 hypothetical_fixed_denominator_correction=32/expected,
                 correction_applied=False, loss_implementation_changed=False,
                 sampling_distribution='uniform task -> uniform train episode -> uniform frame; terminal frames included',
                 limitations=['All frames structurally audited; visual review is a sample, not all videos.',
                              'Recorded completion is evaluator-confirmed progress, not exact grasp/release onset.',
                              'Source-instance mapping comes from BDDL plus contact labels; simplified event nouns are not IDs.',
                              'Planner must produce stage/counter and visual grounding at inference; this does not train a planner.',
                              'Training adapter must apply both action and future-video masks; no trainer is modified here.'])
    out.mkdir(parents=True, exist_ok=True)
    baseline_stats = root / 'longwam_full_instruction_v1/dataset_stats.json'
    manifest = dict(version=1, data_root=str(root.resolve()), annotation_root=str(out.resolve()),
                    baseline_manifest_sha256=sha256(base_path), metadata_sha256=sha256(metadata_path),
                    source_provenance=provenance,
                    split_protocol=baseline['split_protocol'], sampler=baseline['sampler'],
                    input_contract='full instruction + current subtask and progress + P48 RGB + current proprio',
                    frame_contract='obs[t], actions[t], completed_count[t] are aligned BEFORE actions[t]; phase changes at t',
                    boundary_contract='phase [s,e): valid actions t..e-1, valid future observations through min(e,T-1); past history crosses phases',
                    terminal_contract='last completion through episode end is a separate terminal phase; subtask_index=-1; all source actions retained',
                    grounding_contract='metadata instance IDs are audit-only; prompts use visual plate positions or semantic basket relations',
                    preparation_only=True, tasks=baseline['tasks'], counts=tasks, episodes=output_episodes)
    save_json(out / 'manifest.json', manifest)
    save_json(out / 'prompts.json', prompts)
    save_json(out / 'data_audit.json', audit)
    lines = ''.join(json.dumps(s, ensure_ascii=False) + '\n' for s in segments)
    path = out / 'segments.jsonl'
    if path.exists() and path.read_text() != lines:
        raise FileExistsError(path)
    path.write_text(lines)
    target = out / 'frame_index.npz'
    if target.exists():
        with np.load(target, allow_pickle=False) as previous:
            assert set(previous.files) == set(merged) and all(np.array_equal(previous[k], v) for k, v in merged.items())
    else:
        np.savez_compressed(target, **merged)
    if (out / 'dataset_stats.json').exists():
        assert sha256(out / 'dataset_stats.json') == sha256(baseline_stats)
    else:
        shutil.copyfile(baseline_stats, out / 'dataset_stats.json')
    print(json.dumps({k: v for k, v in audit.items() if k not in ['tasks', 'valid_action_steps_histogram']}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    prepare(args.data_root, args.out or args.data_root / 'longwam_full_instruction_subtask_v1')
