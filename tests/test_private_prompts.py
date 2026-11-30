"""External-template loading and missing-resource failure tests."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from emboeagle import private_prompts as prompts


def bundle(tmp_path, monkeypatch, values):
    path = tmp_path / 'synthetic.json'
    path.write_text(json.dumps({'version': 1, 'prompts': values}))
    monkeypatch.setenv(prompts.ENVIRONMENT_VARIABLE, str(path))


def test_missing_bundle_raises_without_a_fallback(monkeypatch):
    monkeypatch.delenv(prompts.ENVIRONMENT_VARIABLE, raising=False)
    reference = prompts.prompt_ref('arbitrary')
    assert repr(reference) == 'PromptRef(<external>)'
    with pytest.raises(prompts.PrivatePromptError, match='EMBOEAGLE_PROMPTS_FILE'):
        str(reference)


def test_bundle_inside_source_directory_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(prompts, 'ROOT', tmp_path)
    bundle(tmp_path, monkeypatch, {'test': 'synthetic'})
    with pytest.raises(prompts.PrivatePromptError, match='outside the source'):
        prompts.private_text('test')


def test_lazy_composition_and_message_serialization(tmp_path, monkeypatch):
    bundle(tmp_path, monkeypatch, {'first': 'synthetic-{value}', 'second': 'tail'})
    reference = prompts.prompt_ref('first')
    assert reference.format(value=3) == 'synthetic-3'
    joined = '[' + reference + ']' + prompts.prompt_ref('second')
    data = prompts.resolve_prompt_data([{'role': 'system', 'content': joined}])
    assert json.loads(json.dumps(data))[0]['content'] == '[synthetic-{value}]tail'


def test_runtime_slots_do_not_execute_template_code(tmp_path, monkeypatch):
    bundle(tmp_path, monkeypatch, {'layout': ['prefix:', 0, '|', 1, ':suffix']})
    assert prompts.private_render('layout', '{unsafe expression}', 'café') == 'prefix:{unsafe expression}|café:suffix'
    with pytest.raises(prompts.PrivatePromptError, match='slot count'):
        prompts.private_render('layout', 'a', 'b', 'unused')


@pytest.mark.parametrize('value', [['text', True], ['text', 4], {'bad': 'shape'}])
def test_invalid_segment_layout_is_rejected(tmp_path, monkeypatch, value):
    bundle(tmp_path, monkeypatch, {'layout': value})
    with pytest.raises(prompts.PrivatePromptError):
        prompts.private_render('layout', 'slot')


def test_source_and_protocol_import_without_private_files():
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.pop(prompts.ENVIRONMENT_VARIABLE, None)
    env['PYTHONPATH'] = str(root) + os.pathsep + str(root / 'tools')
    result = subprocess.run([sys.executable, '-c',
        'import emboeagle.vlm; import controller; from emboeagle.monitor_protocol import MONITOR_RESPONSE_SCHEMA'],
        env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_evaluation_requires_private_bundle_before_loading_model(tmp_path, monkeypatch):
    import evaluate
    monkeypatch.delenv(prompts.ENVIRONMENT_VARIABLE, raising=False)
    monkeypatch.setattr(sys, 'argv', ['evaluate.py', '--run-dir', str(tmp_path)])

    def forbidden_loader(*args):
        raise AssertionError('Model loading must not start')

    monkeypatch.setattr(evaluate, 'module_from', forbidden_loader)
    with pytest.raises(prompts.PrivatePromptError, match='EMBOEAGLE_PROMPTS_FILE'):
        evaluate.main()
