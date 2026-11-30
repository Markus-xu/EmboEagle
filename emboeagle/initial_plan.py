"""Build the initial RMBench goal tree and project its leaves to WAM instructions."""
import argparse
import json
from pathlib import Path

from jsonschema import Draft202012Validator


TOOL_NAME = 'rmbench_initial_plan'


def tool_definition(task, variants):
    vocabulary = list(dict.fromkeys(s for v in variants for s in v['instructions']))
    phase = {
        'type': 'object', 'additionalProperties': False, 'required': ['goal', 'subtasks'],
        'properties': {
            'goal': {'type': 'string', 'pattern': r'\S', 'description': 'Intermediate objective of this phase.'},
            'subtasks': {'type': 'array', 'minItems': 1, 'items': {'type': 'string', 'enum': vocabulary}},
        },
    }
    properties = {
        'phases': {'type': 'array', 'minItems': 1, 'items': phase,
                   'description': 'Ordered phases of the global goal. Their leaves follow one allowed leaf order.'},
        'reason': {'type': 'string'},
    }
    required = ['phases']
    if task == 'press_button':
        for key in ('left_count', 'middle_count'):
            properties[key] = {'type': 'integer', 'minimum': 1, 'maximum': 9,
                               'description': 'Count on the corresponding visible card, expanded by the executor.'}
            required.append(key)
    return {
        'type': 'function',
        'function': {
            'name': TOOL_NAME,
            'description': 'Decompose the global goal into ordered intermediate objectives and executable leaves grounded in the initial camera views.',
            'parameters': {'type': 'object', 'properties': properties, 'required': required,
                           'additionalProperties': False},
        },
    }


def policy_subtasks(tree):
    """Visit the executable leaves in phase order, preserving repeated occurrences."""
    return [label for phase in tree['phases'] for label in phase['subtasks']]


def build_initial_tree(goal, task, variants, answer):
    schema = tool_definition(task, variants)['function']['parameters']
    error = next(Draft202012Validator(schema).iter_errors(answer), None)
    if error:
        raise ValueError(f'Invalid initial plan at {error.json_path}: {error.message}')
    tree = {'goal': goal, 'phases': [{'goal': phase['goal'], 'subtasks': list(phase['subtasks'])}
                                     for phase in answer['phases']]}
    leaves = policy_subtasks(tree)
    variant = next((v for v in variants if v['instructions'] == leaves), None)
    if variant is None:
        raise ValueError('Initial tree does not match an allowed leaf order')
    if task == 'press_button':
        left, middle = answer['left_count'], answer['middle_count']
        if type(left) is not int or type(middle) is not int:
            raise ValueError('Invalid visible card counts')
        counts = {leaves[0]: left, leaves[1]: middle}
        for phase in tree['phases']:
            phase['subtasks'] = [label for label in phase['subtasks'] for _ in range(counts.get(label, 1))]
    return tree, variant


def resolve_initial_plan(task, variants, answer):
    """Replay the older variant-ID interface for archived decisions and CLI callers."""
    variant_id = answer.get('variant_id')
    selected = next((v for v in variants if v['id'] == variant_id), None)
    if type(variant_id) is not int or selected is None:
        raise ValueError('Invalid annotation variant id')
    replay = {'phases': [{'goal': task, 'subtasks': selected['instructions']}]}
    if task == 'press_button':
        replay.update(left_count=answer.get('left_count'), middle_count=answer.get('middle_count'))
    tree, _ = build_initial_tree(task, task, variants, replay)
    return selected, policy_subtasks(tree)


def main():
    catalog_path = Path(__file__).resolve().parents[1] / 'evaluation/catalog.json'
    catalog = json.loads(catalog_path.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=catalog)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--plan-file', type=Path, help='JSON tool arguments with ordered phases and subtasks')
    inputs.add_argument('variant_id', type=int, nargs='?', help='Replay an archived selection')
    parser.add_argument('--left-count', type=int)
    parser.add_argument('--middle-count', type=int)
    args = parser.parse_args()
    entry = catalog[args.task]
    try:
        if args.plan_file:
            answer = json.loads(args.plan_file.read_text())
            tree, _ = build_initial_tree(entry['goal'], args.task, entry['variants'], answer)
            labels = policy_subtasks(tree)
        else:
            _, labels = resolve_initial_plan(args.task, entry['variants'], vars(args))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(labels, ensure_ascii=False))


if __name__ == '__main__':
    main()
