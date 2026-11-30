"""Summarize fixed-set results and check identity, budgets and VLM bindings."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def audit(run):
    cases = read(run / 'cases.json')
    rows, errors = [], []
    for case in cases:
        out = run / case['case_id']
        result_path = out / 'result.json'
        if not result_path.exists():
            rows.append(dict(task=case['task'], seed=case['seed'], complete=False, status='not_started'))
            continue
        result = read(result_path)
        for key in ['task', 'seed']:
            if result[key] != case[key]:
                errors.append(f'{case["case_id"]}: mismatched {key}')
        steps = result.get('steps', 0)
        if steps > case['native_step_limit']:
            errors.append(case['case_id'] + ': exceeded native budget')
        if result.get('complete') and not result.get('success') and steps != case['native_step_limit']:
            errors.append(case['case_id'] + ': completed failure without exhausting native budget')
        allowed = {text for variant in case['annotation_catalog']['variants'] for text in variant['instructions']}
        metadata = out / 'policy_chunks.json'
        if metadata.exists() and any(row['instruction'] not in allowed for row in read(metadata)):
            errors.append(case['case_id'] + ': policy text outside annotation allowlist')
        requests = sorted((out / 'vlm').glob('*/request.json'))
        monitor_calls = 0
        for request in requests:
            packet = read(request)
            if (packet.get('context', {}).get('phase') == 'monitor'
                    and packet.get('response_contract') == 'monitor'):
                monitor_calls += 1
            response = request.with_name('response.json')
            if not response.exists():
                if result.get('complete'):
                    errors.append(str(request.relative_to(run)) + ': missing response')
                continue
            reply = read(response)
            digest = hashlib.sha256(request.read_bytes()).hexdigest()
            if reply.get('request_sha256') != digest or reply.get('backend') != 'file':
                errors.append(str(response.relative_to(run)) + ': invalid request binding')
        rows.append(dict(task=case['task'], seed=case['seed'], complete=bool(result.get('complete')),
                         success=result.get('success'), status=result['status'], steps=steps,
                         vlm_requests=len(requests), monitor_calls=monitor_calls))
    tasks = {}
    for task in dict.fromkeys(case['task'] for case in cases):
        selected = [row for row in rows if row['task'] == task]
        complete = [row for row in selected if row['complete']]
        successes = sum(bool(row.get('success')) for row in complete)
        calls = sum(r['monitor_calls'] for r in complete if r.get('success'))
        tasks[task] = dict(mean_monitor_calls_per_success=calls/successes if successes else None,
                           planned=len(selected), completed=len(complete), successes=successes,
                           success_rate=successes/len(complete) if complete else None)
    successful = [r for r in rows if r['complete'] and r.get('success')]
    return dict(mean_monitor_calls_per_success=(
                    sum(r['monitor_calls'] for r in successful)/len(successful) if successful else None),
                planned=len(cases), completed=sum(row['complete'] for row in rows),
                successes=sum(bool(row.get('success')) for row in rows if row['complete']),
                states=dict(Counter(row['status'] for row in rows)), tasks=tasks,
                episodes=rows, errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = audit(args.run_dir.resolve())
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'episodes'}, ensure_ascii=False, indent=2))
    if report['errors']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
