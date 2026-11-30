"""Load private language templates from an external, user-supplied bundle.

Importing the source tree does not require a bundle. Resolving a template does;
there are no built-in prompt fallbacks. Response schemas remain public.
"""
from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT_VARIABLE = 'EMBOEAGLE_PROMPTS_FILE'


class PrivatePromptError(RuntimeError):
    """Private templates are absent or do not satisfy the bundle interface."""


@lru_cache(maxsize=4)
def _read_bundle(path, modified_ns, size):
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise PrivatePromptError('Cannot read the external prompt bundle') from exc
    if (not isinstance(data, dict) or type(data.get('version')) is not int
            or data['version'] != 1 or not isinstance(data.get('prompts'), dict)):
        raise PrivatePromptError('Expected a version=1 bundle with a prompts object')
    return data['prompts']


@lru_cache(maxsize=8)
def _bundle_path(configured):
    path = Path(configured).expanduser().resolve()
    if path.is_relative_to(ROOT):
        raise PrivatePromptError('The prompt bundle must be outside the source directory')
    return path


@lru_cache(maxsize=4)
def _configured_bundle(configured):
    path = _bundle_path(configured)
    try:
        stat = path.stat()
    except OSError as exc:
        raise PrivatePromptError('External prompt bundle is unavailable') from exc
    return _read_bundle(str(path), stat.st_mtime_ns, stat.st_size)


def _entry(key):
    configured = os.environ.get(ENVIRONMENT_VARIABLE)
    if not configured:
        raise PrivatePromptError('Private prompts are not distributed. Set ' + ENVIRONMENT_VARIABLE
                                 + ' to a bundle outside the source directory before running VLM operations.')
    prompts = _configured_bundle(configured)
    if key not in prompts:
        raise PrivatePromptError('External prompt bundle is missing key: ' + key)
    return prompts[key]


def validate_prompt_bundle():
    """Check completeness without revealing template text or invoking a model."""
    requirements = json.loads((ROOT / 'schemas/prompt_requirements.json').read_text())['templates']
    for key, spec in requirements.items():
        if spec['kind'] == 'text':
            private_text(key)
        else:
            private_render(key, *['' for _ in range(spec['slots'])])
    return len(requirements)


def private_text(key):
    value = _entry(key)
    if not isinstance(value, str):
        raise PrivatePromptError('Expected a text template at key: ' + key)
    return value


def private_render(key, *slots):
    """Interleave private text and preformatted runtime slots without eval."""
    parts = _entry(key)
    if not isinstance(parts, list):
        raise PrivatePromptError('Expected a segmented template at key: ' + key)
    result = []
    used = set()
    for part in parts:
        if isinstance(part, str):
            result.append(part)
        elif type(part) is int and 0 <= part < len(slots):
            result.append(str(slots[part]))
            used.add(part)
        else:
            raise PrivatePromptError('Invalid segmented template at key: ' + key)
    if used != set(range(len(slots))):
        raise PrivatePromptError('Template slot count differs at key: ' + key)
    return ''.join(result)


class PromptRef:
    """A lazy module-level template or concatenation, resolved only when used."""
    __slots__ = ('_key', '_parts')

    def __init__(self, key=None, *, parts=None):
        self._key, self._parts = key, parts

    def __str__(self):
        return private_text(self._key) if self._parts is None else ''.join(map(str, self._parts))

    def __repr__(self):
        return 'PromptRef(<external>)'

    def __format__(self, spec):
        return format(str(self), spec)

    def __add__(self, other):
        if not isinstance(other, (str, PromptRef)):
            return NotImplemented
        return PromptRef(parts=(self, other))

    def __radd__(self, other):
        if not isinstance(other, (str, PromptRef)):
            return NotImplemented
        return PromptRef(parts=(other, self))

    def __contains__(self, value):
        return value in str(self)

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return getattr(str(self), name)

    def __deepcopy__(self, memo):
        return self


def prompt_ref(key):
    return PromptRef(key)


def resolve_prompt_data(value):
    """Materialize lazy templates before transport or callback invocation."""
    if isinstance(value, PromptRef):
        return str(value)
    if isinstance(value, dict):
        return {k: resolve_prompt_data(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [resolve_prompt_data(v) for v in value]
    return value
