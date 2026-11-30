import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from emboeagle.initial_plan import TOOL_NAME, build_initial_tree, policy_subtasks, resolve_initial_plan, tool_definition

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from serve_vlm import answer_once
from vlm_bridge import write

CATALOG = json.loads((ROOT / 'evaluation/catalog.json').read_text())


@pytest.mark.parametrize('task', CATALOG)
def test_catalog_lists(task):
    variants = CATALOG[task]['variants']
    for candidate in variants:
        args = dict(variant_id=candidate['id'])
        labels = candidate['instructions']
        phases = [dict(goal='First objective', subtasks=labels[:1]),
                  dict(goal='Second objective', subtasks=labels[1:])]
        goal = CATALOG[task]['goal']
        if task == 'press_button':
            for left in range(1, 10):
                for middle in range(1, 10):
                    selected, plan = resolve_initial_plan(
                        task, variants, dict(args, left_count=left, middle_count=middle))
                    assert selected == candidate
                    assert plan == [labels[0]] * left + [labels[1]] * middle + labels[2:]
                    tree, matched = build_initial_tree(goal, task, variants, dict(
                        phases=phases, left_count=left, middle_count=middle))
                    assert matched == selected and policy_subtasks(tree) == plan
                    assert tree['phases'][0]['subtasks'] == [labels[0]] * left
                    assert tree['phases'][1]['subtasks'] == [labels[1]] * middle + labels[2:]
        else:
            assert resolve_initial_plan(task, variants, args) == (candidate, labels)
            tree, matched = build_initial_tree(goal, task, variants, dict(phases=phases))
            assert tree == dict(goal=goal, phases=phases)
            assert matched == candidate and policy_subtasks(tree) == labels


@pytest.mark.parametrize('args', [
    {'variant_id': -1}, {'variant_id': 0}, {'variant_id': 0, 'left_count': True, 'middle_count': 1},
    {'variant_id': 0, 'left_count': 1, 'middle_count': 10},
])
def test_invalid_selection(args):
    with pytest.raises(ValueError):
        resolve_initial_plan('press_button', CATALOG['press_button']['variants'], args)


def test_live_tree_requires_valid_phases_and_an_admissible_leaf_order():
    entry = CATALOG['put_back_block']
    labels = entry['variants'][0]['instructions']
    for answer in [
        {'variant_id': 0}, {'phases': []}, {'phases': [{'goal': ' ', 'subtasks': labels}]},
        {'phases': [{'goal': 'Return', 'subtasks': []}]},
        {'phases': [{'goal': 'Return', 'subtasks': ['Move somewhere else.']}]},
        {'phases': [{'goal': 'Return', 'subtasks': labels[::-1]}]},
    ]:
        with pytest.raises(ValueError):
            build_initial_tree(entry['goal'], entry['task'], entry['variants'], answer)


@pytest.mark.parametrize('legacy_json', [False, True])
def test_worker_initial_skill(tmp_path, legacy_json):
    catalog = CATALOG['put_back_block']
    tool = tool_definition(catalog['task'], catalog['variants'])
    request = tmp_path / 'vlm/0001/request.json'
    write(request, dict(backend='file', system='test', content=[], tool=tool))
    destination = request.with_name('response.json')
    write(tmp_path / 'pending.json', dict(request=str(request), response=str(destination),
          request_sha256=hashlib.sha256(request.read_bytes()).hexdigest()))
    labels = catalog['variants'][2]['instructions']
    arguments = json.dumps({'phases': [dict(goal='Move and signal', subtasks=labels[:2]),
                                       dict(goal='Restore the block', subtasks=labels[2:])]})

    def create(**options):
        if legacy_json:
            assert 'tools' not in options and options['response_format']['type'] == 'json_object'
            choice = SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content=arguments))
        else:
            assert options['tools'] == [tool] and 'response_format' not in options
            assert options['tool_choice'] == {'type': 'function', 'function': {'name': TOOL_NAME}}
            call = SimpleNamespace(type='function', function=SimpleNamespace(name=TOOL_NAME, arguments=arguments))
            choice = SimpleNamespace(finish_reason='tool_calls', message=SimpleNamespace(tool_calls=[call]))
        return SimpleNamespace(choices=[choice])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert answer_once(tmp_path, client, 'vision-test', initial_plan_json=legacy_json)
    bound = json.loads(destination.read_text())
    tree, selected = build_initial_tree(catalog['goal'], catalog['task'], catalog['variants'], bound['answer'])
    assert selected['id'] == 2 and policy_subtasks(tree) == labels
