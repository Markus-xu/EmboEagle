"""Prepare fixed-scene evaluation cases without starting inference."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

from release_config import DATASET, ROOT, load_paths, model_settings


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


REFERENCE_TARGETS = {
    'swap_T': ['red T-shaped block', 'blue T-shaped block'],
    'cover_blocks': ['red cube', 'green cube', 'blue cube'],
    'put_back_block': ['block'],
    'blocks_ranking_try': ['slot_0', 'slot_1', 'slot_2'],
}
MONITOR_INTERVAL = {'adaptive': 32, 'fixed32': 32, 'fixed64': 64}


def prepare(out, tasks=None, count=100, start_index=1, paths=None, monitor_mode='adaptive'):
    interval = MONITOR_INTERVAL[monitor_mode]
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError('Use a new run directory: ' + str(out))
    seeds = json.loads((DATASET / 'seeds.json').read_text())
    tasks = list(seeds) if tasks is None else tasks
    if not tasks or len(set(tasks)) != len(tasks) or any(task not in seeds for task in tasks):
        raise ValueError('Specify distinct tasks from seeds.json')
    if count < 1 or start_index < 1 or start_index + count - 1 > 100:
        raise ValueError('Seed positions must be within 1..100')
    episodes = {(row['task'], row['seed']): row for row in
                (json.loads(line) for line in (DATASET / 'episodes.jsonl').read_text().splitlines())}
    catalog = json.loads((ROOT / 'evaluation/catalog.json').read_text())
    paths = load_paths(paths)
    rmbench_root = paths['rmbench_source']
    cases = []
    for task in tasks:
        cat = copy.deepcopy(catalog[task])
        for key, hash_key in [('annotation_path', 'annotation_sha256'),
                              ('description_path', 'description_sha256')]:
            cat[key] = str(ROOT / cat[key])
            if sha(cat[key]) != cat[hash_key]:
                raise ValueError('Annotation source changed: ' + cat[key])
        task_config = DATASET / 'tasks' / task / 'config.json'
        if not task_config.is_file():
            raise FileNotFoundError(task_config)
        for seed in seeds[task][start_index - 1:start_index - 1 + count]:
            ep = episodes[task, seed]
            if cat['goal'] != ep['instruction']:
                raise ValueError('Catalog/fixed full-instruction mismatch')
            cases.append(dict(
                task=task, seed=seed, official_episode=ep['index'],
                case_id=f'{task}_seed{seed}', goal=ep['instruction'], annotation_catalog=cat,
                stages=[dict(instruction=text) for text in cat['variants'][0]['instructions']],
                annotation_sha256=cat['annotation_sha256'], visual_reference_targets=REFERENCE_TARGETS.get(task, []),
                fixed_runtime=rmbench_root,
                task_config_path=str(task_config),
                native_step_limit=ep['native_step_limit'], formal_episode=True,
            ))
    settings = model_settings(paths)
    settings.update(
        project='EmboEagle',
        dataset=str(DATASET),
        rmbench_source=rmbench_root,
        sam3_checkpoint=paths['sam3_checkpoint'],
        robot_assets=paths['robot_assets'],
        vlm_backend='file', action_horizon=32,
        monitor_mode=monitor_mode, monitor_interval_control_steps=interval, max_actions_during_vlm_check=0,
        event_driven_post_tool_verification=True, native_task_step_limits=True,
        action_masking=True, persistent_gripper_clamp=True, expert_refilter=False,
        recovery_module='controller + recovery_tools',
        recovery_error_handling='Existing SAM3 HTTP422 -> recoverable ToolFailure guard',
        initial_plan='Full instruction + initial RGB -> goal tree -> ordered annotation leaves',
        output_protocol='monitor', monitor_response_schema='schemas/rmbench_monitor.schema.json',
        monitor_status_role='descriptive_only', monitor_action_routing='native',
        visual_context_isolated=False,
        previous_answers_replayed=False, formal_episode=True, prepared_unix=time.time(),
        task_counts={task: count for task in tasks}, seed_start_index=start_index,
    )
    if monitor_mode == 'adaptive':
        settings['gate_bundle'] = paths.get('gate_bundle', str(ROOT / 'models/gate/rmbench_gate.npz'))
    out.mkdir(parents=True, exist_ok=False)
    for name, value in [('settings.json', settings), ('cases.json', cases)]:
        (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    sources = set()
    for directory in ['tools', 'adapters', 'emboeagle', 'evaluation', 'configs', 'schemas']:
        sources.update(path for path in (ROOT / directory).rglob('*')
                       if path.is_file() and path.suffix in {'.py', '.json', '.yaml', '.yml'}
                       and '__pycache__' not in path.parts)
    sources.update(DATASET / name for name in ['contract.json', 'seeds.json', 'tasks.json', 'episodes.jsonl'])
    sources.update(out / name for name in ['settings.json', 'cases.json'])
    rows = [dict(path=str(path), sha256=sha(path)) for path in sorted(sources)]
    (out / 'run_manifest.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    (out / 'protocol.txt').write_text(
        'EmboEagle controller/tools; native fixed-set scenes and budgets; no expert refilter.\n'
        'The VLM groups an admissible annotation sequence into phases rooted at the full task goal.\n'
        f'{monitor_mode}: evaluate scheduling every {interval} controls; pause while waiting; immediate post-tool verification.\n'
        'Monitor output fields; SAM3 HTTP422 ToolFailure guard enabled.\n'
        'File bridge requires a fresh bound response for each request. Preparation is not evaluation.\n')
    return dict(run=str(out), episodes=len(cases), submitted=False, model_loaded=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tasks', nargs='+')
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--start-index', type=int, default=1, help='1-based position in each task seed list')
    parser.add_argument('--paths', type=Path)
    parser.add_argument('--monitor-mode', choices=MONITOR_INTERVAL, default='adaptive')
    args = parser.parse_args()
    print(json.dumps(prepare(args.out, args.tasks, args.count, args.start_index, args.paths, args.monitor_mode), ensure_ascii=False))


if __name__ == '__main__':
    main()
