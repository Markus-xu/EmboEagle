"""VLM bridge worker and perception configuration tests."""
import base64
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from serve_vlm import answer_once, api_messages
from vlm_bridge import write
from emboeagle.monitor_protocol import MONITOR_RESPONSE_SCHEMA, MonitorProtocolError


def pending_request(root):
    frame = root / 'frame.jpg'
    frame.write_bytes(b'current-rendered-observation')
    past = root / 'past.jpg'
    past.write_bytes(b'past-rendered-observation')
    request = root / 'vlm/0001/request.json'
    packet = dict(
        backend='file', system='Return JSON.', max_tokens=123, context={'step': 64},
        content=[{'type': 'text', 'text': 'visible task context'}, {'type': 'image', 'path': str(frame),
                  'sha256': hashlib.sha256(frame.read_bytes()).hexdigest()}], timeline=[str(past)],
        response_contract='monitor', response_schema=MONITOR_RESPONSE_SCHEMA,
    )
    write(request, packet)
    write(root / 'pending.json', dict(
        request=str(request), response=str(request.with_name('response.json')),
        request_sha256=hashlib.sha256(request.read_bytes()).hexdigest(),
    ))
    return request, packet


@pytest.mark.parametrize('token_field,json_mode', [('max_tokens', False), ('max_completion_tokens', True)])
def test_api_response_preserves_visual_context_and_validates_binding(tmp_path, token_field, json_mode):
    request, packet = pending_request(tmp_path)
    answer = dict(status='ongoing', action='continue', update_mode=None, repair_plan=[], reason='visible evidence')
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content=json.dumps(answer)))],
            model='vision-model', id='test-id', usage=None,
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert answer_once(tmp_path, client, 'vision-model', token_field=token_field, json_mode=json_mode)
    assert not answer_once(tmp_path, client, 'vision-model')
    assert len(calls) == 1 and calls[0][token_field] == 123
    assert ('response_format' in calls[0]) == json_mode
    texts = [p['text'] for p in calls[0]['messages'][1]['content'] if p['type'] == 'text']
    assert any('tools.serve_vlm:api_messages:002' in text and '64' in text for text in texts)
    assert any('tools.serve_vlm:api_messages:003' in text for text in texts)
    images = [p['image_url']['url'] for p in calls[0]['messages'][1]['content'] if p['type'] == 'image_url']
    assert [base64.b64decode(i.split(',')[1]) for i in images] == [b'current-rendered-observation', b'past-rendered-observation']
    bound = json.loads(request.with_name('response.json').read_text())
    assert bound['request_sha256'] == hashlib.sha256(request.read_bytes()).hexdigest()
    assert bound['answer'] == answer and bound['backend'] == 'file'


def test_invalid_api_monitor_answer_is_not_submitted_or_retried(tmp_path):
    request, _ = pending_request(tmp_path)
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content='{"action":"bad"}'))],
            usage=None,
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with pytest.raises(MonitorProtocolError):
        answer_once(tmp_path, client, 'vision-model')
    assert len(calls) == 1 and not request.with_name('response.json').exists()


def test_changed_observation_is_rejected_before_api_call(tmp_path):
    _, packet = pending_request(tmp_path)
    Path(packet['content'][1]['path']).write_bytes(b'replaced')
    with pytest.raises(ValueError, match='observation changed'):
        api_messages(packet)


def test_graspgen_configuration_resolves_both_external_weights(tmp_path, monkeypatch):
    import configure_perception
    import yaml
    template = Path(__file__).resolve().parents[1] / 'configs/graspgen_franka_panda.yml'
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/graspgen_franka_panda.yml').write_bytes(template.read_bytes())
    monkeypatch.setattr(configure_perception, 'ROOT', tmp_path)
    generator = str(tmp_path / 'models/generator.pth')
    discriminator = str(tmp_path / 'models/discriminator.pth')
    monkeypatch.setattr(configure_perception, 'load_paths', lambda _: {
        'graspgen_checkpoint': generator, 'graspgen_discriminator_checkpoint': discriminator})
    monkeypatch.setattr(sys, 'argv', ['configure_perception.py'])
    configure_perception.main()
    result = yaml.safe_load((tmp_path / 'configs/graspgen.local.yml').read_text())
    assert result['eval']['checkpoint'] == generator
    assert result['discriminator']['checkpoint'] == discriminator
