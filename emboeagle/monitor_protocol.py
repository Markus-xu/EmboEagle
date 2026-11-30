"""Native monitor decision schema, validation and prompt."""
from __future__ import annotations

from emboeagle.private_prompts import private_text as _private_text, private_render as _private_render

from copy import deepcopy
import math

from jsonschema import Draft202012Validator

MONITOR_MARKER = '[EMBOEAGLE_MONITOR_RESPONSE]'
GEOMETRIC_OPERATIONS = (
    'lift', 'home', 'bind', 'bind_reference', 'grasp_point',
    'place_ref', 'place_point', 'release', 'press_point',
)
TOOL_ARGUMENTS = {
    'grasp': ('grasp_target',),
    'place': ('place_destination', 'place_target', 'place_relation',
                   'place_held_object', 'place_stack'),
}

_tool_schemas = []
for _op, _arguments in TOOL_ARGUMENTS.items():
    _tool_schemas.append({
        'type': 'object', 'required': ['op'], 'additionalProperties': False,
        'properties': {'op': {'const': _op}, **{
            key: {'type': 'boolean'} if key == 'place_stack'
            else {'type': ['string', 'null']}
            for key in _arguments}},
    })

MONITOR_RESPONSE_SCHEMA = {
    '$schema': 'https://json-schema.org/draft/2020-12/schema',
    'title': 'EmboEagleMonitorResponse',
    'type': 'object', 'additionalProperties': False,
    'required': ['status', 'action', 'update_mode', 'repair_plan', 'reason'],
    'properties': {
        'status': {'enum': ['ongoing', 'achieved', 'abnormal']},
        'action': {'enum': ['continue', 'update', 'recovery', 'assist']},
        'update_mode': {'enum': [None, 'advance', 'replan']},
        'reason': {'type': 'string'},
        'repair_plan': {
            'type': 'array',
            'items': {'oneOf': [
                {'type': 'object', 'required': ['op'],
                 'properties': {'op': {'enum': list(GEOMETRIC_OPERATIONS)}},
                 'additionalProperties': True},
                *_tool_schemas,
            ]},
        },
    },
    'allOf': [
        {'if': {'properties': {'action': {'const': 'update'}}},
         'then': {'properties': {'update_mode': {'enum': ['advance', 'replan']},
                                 'repair_plan': {'maxItems': 0}}},
         'else': {'properties': {'update_mode': {'type': 'null'}}}},
        {'if': {'properties': {'action': {'const': 'continue'}}},
         'then': {'properties': {'repair_plan': {'maxItems': 0}}}},
        {'if': {'properties': {'action': {'enum': ['recovery', 'assist']}}},
         'then': {'properties': {'repair_plan': {'minItems': 1}}}},
        {'if': {'properties': {'repair_plan': {'contains': {
            'type': 'object', 'required': ['op'],
            'properties': {'op': {'enum': list(TOOL_ARGUMENTS)}}}}}},
         'then': {'properties': {'repair_plan': {'maxItems': 1}}}},
    ],
}
RMBENCH_MONITOR_SCHEMA = deepcopy(MONITOR_RESPONSE_SCHEMA)
RMBENCH_MONITOR_SCHEMA['title'] = 'EmboEagleRMBenchMonitorResponse'
items = RMBENCH_MONITOR_SCHEMA['properties']['repair_plan']['items']
RMBENCH_MONITOR_SCHEMA['properties']['repair_plan']['items'] = items['oneOf'][0]
RMBENCH_MONITOR_SCHEMA['allOf'].pop()  # Single-item constraint applies only to delegated tools.
_RMBENCH_VALIDATOR = Draft202012Validator(RMBENCH_MONITOR_SCHEMA)
_VALIDATOR = Draft202012Validator(MONITOR_RESPONSE_SCHEMA)


class MonitorProtocolError(ValueError):
    """A monitor response violates its declared output contract."""


def validate_monitor_response(answer, *, geometry_only=False):
    validator = _RMBENCH_VALIDATOR if geometry_only else _VALIDATOR
    error = next(validator.iter_errors(answer), None)
    if error is not None:
        path = '.'.join(map(str, error.absolute_path)) or 'answer'
        raise MonitorProtocolError(f'{path}: {error.message}')

    def finite_numbers(value):
        if isinstance(value, float) and not math.isfinite(value):
            raise MonitorProtocolError('Non-finite numbers are not valid JSON parameters')
        if isinstance(value, dict):
            for item in value.values():
                finite_numbers(item)
        elif isinstance(value, list):
            for item in value:
                finite_numbers(item)
    finite_numbers(answer)




def is_monitor_prompt(system_prompt):
    return system_prompt.startswith(MONITOR_MARKER + '\n')


def build_monitor_prompt(available_actions=None, *, use_front_camera=False, stack_mode_enabled=False, geometry_only=False):
    """Build the native monitoring contract directly."""
    allowed = {'continue', 'update', 'recovery', 'assist'}
    actions = allowed if available_actions is None else set(available_actions)
    if not actions <= allowed:
        raise ValueError('Monitor actions must use the four native decision categories')
    camera_note = ''
    if use_front_camera:
        camera_note = (
            _private_text('emboeagle.monitor_protocol:build_monitor_prompt:001'))
    tool_note = ''
    if not geometry_only and actions & {'recovery', 'assist'}:
        tool_note = _private_text('emboeagle.monitor_protocol:build_monitor_prompt:002')
        if stack_mode_enabled:
            tool_note += (_private_text('emboeagle.monitor_protocol:build_monitor_prompt:003'))
    return MONITOR_MARKER + '\n' + _private_render('emboeagle.monitor_protocol:build_monitor_prompt:004', f'{camera_note}', f"{', '.join(sorted(actions))}", f'{tool_note}')




