"""Unit tests use arbitrary synthetic templates, never private research text."""
import json
import os
from pathlib import Path
import tempfile

_temporary = None
_previous = None


def pytest_configure(config):
    global _temporary, _previous
    _previous = os.environ.get('EMBOEAGLE_PROMPTS_FILE')
    _temporary = tempfile.TemporaryDirectory(prefix='emboeagle-unit-templates-')
    requirements = json.loads((Path(__file__).resolve().parents[1] / 'schemas/prompt_requirements.json').read_text())
    prompts = {}
    for key, spec in requirements['templates'].items():
        label = 'unit-test-template ' + key
        if spec['kind'] == 'segments':
            parts = [label + ' ']
            for index in range(spec['slots']):
                if spec['scope'] in {'_decompose_and_setup', '_recycle'}:
                    parts.extend(['"', index, '" '])
                else:
                    parts.extend([index, ' '])
            prompts[key] = parts
        else:
            if 'DECOMPOSE' in spec['scope'] or 'RECYCLE_SYSTEM_PROMPT' in spec['scope']:
                label += ' "subgoals"'
            if 'CHECK_DONE_' in spec['scope']:
                label += ' {"done": true}'
            prompts[key] = label
    path = Path(_temporary.name) / 'synthetic.json'
    path.write_text(json.dumps({'version': 1, 'prompts': prompts}))
    os.environ['EMBOEAGLE_PROMPTS_FILE'] = str(path)


def pytest_unconfigure(config):
    if _previous is None:
        os.environ.pop('EMBOEAGLE_PROMPTS_FILE', None)
    else:
        os.environ['EMBOEAGLE_PROMPTS_FILE'] = _previous
    if _temporary is not None:
        _temporary.cleanup()
