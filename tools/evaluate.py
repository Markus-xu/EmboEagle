"""Evaluate EmboEagle on fixed scenes with annotation retrieval."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def module_from(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def episode(case, run, adapter, *, monitor_mode=None, gate=None):
    # Bind the initial goal tree to the checked annotation catalog for this scene.
    import annotation_lookup as lookup
    import controller
    import recovery_tools
    import runtime
    from segmentation_guard import install
    from fixed_environment import make_environment
    from vlm_bridge import write

    case = copy.deepcopy(case)
    catalog = case['annotation_catalog']
    for key, digest in [('annotation_path', 'annotation_sha256'), ('description_path', 'description_sha256')]:
        assert hashlib.sha256(Path(catalog[key]).read_bytes()).hexdigest() == catalog[digest]
    # The controller captures its vocabulary at service creation. Include all existing
    # templates before the initial RGB lookup selects the actual sequence.
    case['stages'] = [dict(instruction=s) for s in dict.fromkeys(
        s for variant in catalog['variants'] for s in variant['instructions'])]
    original_strategy, original_service = controller.StandardStrategy, controller.build_service
    original_environment = runtime.make_environment

    class LookupStrategy(original_strategy):
        _decompose_and_setup = lookup.LookupStrategy._decompose_and_setup

    def service_factory(case, out, run, adapter, **kwargs):
        service = original_service(case, out, run, adapter, **kwargs)
        # No policy inference occurs until the lookup installs an exact subtask.
        service.instruction = case['goal']
        assert service._env.step_lim == case['native_step_limit']
        original_step = service._step
        def audited_step(action, source):
            before = int(service._env.take_action_cnt)
            requested = list(map(float, action))
            original_step(action, source)
            if int(service._env.take_action_cnt) > before:
                with (out / 'requested_actions.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(step=int(service._env.take_action_cnt),
                        source=source, instruction=service.instruction, action=requested)) + '\n')
        service._step = audited_step
        return service

    controller.StandardStrategy, controller.build_service = LookupStrategy, service_factory
    runtime.make_environment = make_environment
    restore = install(recovery_tools)
    try:
        report = controller.episode(case, run, adapter, monitor_mode=monitor_mode, gate=gate)
    finally:
        restore()
        controller.StandardStrategy, controller.build_service = original_strategy, original_service
        runtime.make_environment = original_environment
    report.update(version='EmboEagle', formal_episode=True,
                  max_actions_during_vlm_check=0)
    write(run / case['case_id'] / 'result.json', report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true', help='Skip complete cases; never silently retry interrupted cases')
    args = parser.parse_args()
    from emboeagle.private_prompts import validate_prompt_bundle
    validate_prompt_bundle()
    run = args.run_dir.resolve()
    for row in json.loads((run / 'run_manifest.json').read_text()):
        if hashlib.sha256(Path(row['path']).read_bytes()).hexdigest() != row['sha256']:
            raise RuntimeError('Source changed after preparation: ' + row['path'])
    loader = module_from(ROOT / 'adapters/action_model_loader.py', 'action_model_loader')
    loader.HERE = run
    settings = json.loads((run / 'settings.json').read_text())
    # Older manifests explicitly recorded a fixed interval without a mode name.
    mode = settings.get('monitor_mode', 'fixed' + str(settings['monitor_interval_control_steps']))
    gate = None
    if mode == 'adaptive':
        from invocation_gate import InvocationGate
        gate = InvocationGate(settings['gate_bundle'])
    adapter = loader.load_adapter()
    reports = []
    for case in json.loads((run / 'cases.json').read_text()):
        result_path = run / case['case_id'] / 'result.json'
        if args.resume and result_path.exists():
            previous = json.loads(result_path.read_text())
            if not previous.get('complete'):
                raise RuntimeError('Interrupted case requires explicit review before a new attempt: ' + str(result_path))
            reports.append(previous)
            continue
        reports.append(episode(case, run, adapter, monitor_mode=mode, gate=gate))
        (run / 'summary.json').write_text(json.dumps(reports, ensure_ascii=False, indent=2))
        if not reports[-1]['complete']:
            break


if __name__ == '__main__':
    main()
