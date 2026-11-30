"""Answer the existing file bridge through a configured vision chat API.

This worker changes transport only: it consumes one pending request, makes one
API call, and submits one bound answer through the same validation as manual replies.
"""

from emboeagle.private_prompts import private_text as _private_text, private_render as _private_render
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import time

from vlm_bridge import reply, write
from jsonschema import Draft202012Validator


def image_url(data):
    mime = 'image/png' if data.startswith(b'\x89PNG\r\n\x1a\n') else 'image/jpeg'
    return 'data:' + mime + ';base64,' + base64.b64encode(data).decode()


def api_messages(packet):
    content = []
    for part in packet['content']:
        if part.get('type') == 'image':
            path = Path(part['path'])
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != part['sha256']:
                raise ValueError('Rendered observation changed')
            content.append({'type': 'image_url', 'image_url': {
                'url': image_url(data)}})
        else:
            content.append(part)
    # The manual bridge displays these same past frames on the contact sheet.
    for index, name in enumerate(packet.get('timeline', [])):
        content.append({'type': 'text', 'text': _private_render('tools.serve_vlm:api_messages:001', f'{index}')})
        content.append({'type': 'image_url', 'image_url': {
            'url': image_url(Path(name).read_bytes())}})
    if packet.get('context'):
        content.append({'type': 'text', 'text': _private_text('tools.serve_vlm:api_messages:002') + json.dumps(packet['context'], ensure_ascii=False)})
    if packet.get('response_schema'):
        content.append({'type': 'text', 'text': _private_text('tools.serve_vlm:api_messages:003') + json.dumps(packet['response_schema'])})
    return [{'role': 'system', 'content': packet['system']}, {'role': 'user', 'content': content}]


def answer_once(run, client, model, *, token_field='max_completion_tokens', json_mode=True,
                initial_plan_json=False):
    run = Path(run)
    pending_path = run / 'pending.json'
    if not pending_path.exists():
        return False
    pending = json.loads(pending_path.read_text())
    if pending.get('status') == 'answered' or Path(pending['response']).exists():
        return False
    request = Path(pending['request'])
    if hashlib.sha256(request.read_bytes()).hexdigest() != pending['request_sha256']:
        raise ValueError('Pending request changed')
    packet = json.loads(request.read_text())
    options = dict(model=model, messages=api_messages(packet))
    if token_field not in {'max_tokens', 'max_completion_tokens'}:
        raise ValueError('Unsupported token field')
    if packet.get('max_tokens') is not None:
        options[token_field] = packet['max_tokens']
    tool = packet.get('tool') if not initial_plan_json else None
    if tool:
        name = tool['function']['name']
        options.update(tools=[tool], tool_choice={'type': 'function', 'function': {'name': name}})
    elif json_mode:
        options['response_format'] = {'type': 'json_object'}
    response = client.chat.completions.create(**options)
    choice = response.choices[0]
    if tool:
        calls = choice.message.tool_calls or []
        if (choice.finish_reason != 'tool_calls' or len(calls) != 1
                or calls[0].type != 'function' or calls[0].function.name != name):
            raise ValueError(f'Expected one completed {name} tool call')
        answer = json.loads(calls[0].function.arguments)
        Draft202012Validator(tool['function']['parameters']).validate(answer)
    else:
        if choice.finish_reason != 'stop':
            raise ValueError('VLM response did not finish normally: ' + str(choice.finish_reason))
        answer = json.loads(choice.message.content)
    if not isinstance(answer, dict):
        raise ValueError('VLM must return a JSON object')
    # Record provider metadata only; credentials and SDK objects are never written.
    usage = getattr(response, 'usage', None)
    metadata = dict(model=getattr(response, 'model', model),
                    response_id=getattr(response, 'id', None),
                    usage=usage.model_dump() if usage is not None else None)
    write(request.parent / 'provider.json', metadata)
    # Never submit an answer after the pending request has moved to another call.
    current = json.loads(pending_path.read_text())
    if current.get('request_sha256') != pending['request_sha256']:
        raise RuntimeError('Pending VLM request changed while answering')
    reply(run, answer)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--model', default=os.environ.get('EMBOEAGLE_VLM_MODEL'))
    parser.add_argument('--base-url', default=os.environ.get('EMBOEAGLE_VLM_BASE_URL'))
    parser.add_argument('--api-key-env', default='EMBOEAGLE_VLM_API_KEY')
    parser.add_argument('--token-field', choices=['max_tokens', 'max_completion_tokens'], default='max_completion_tokens')
    parser.add_argument('--no-json-mode', action='store_true')
    parser.add_argument('--initial-plan-json', action='store_true',
                        help='Use JSON arguments for vision endpoints without function calling')
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if not args.model or not args.base_url or not os.environ.get(args.api_key_env):
        parser.error('Set model, base URL, and the named API key environment variable')
    from openai import OpenAI
    client = OpenAI(api_key=os.environ[args.api_key_env], base_url=args.base_url,
                    timeout=args.timeout, max_retries=0)
    # Only one worker may answer a run at a time.
    import fcntl
    args.run_dir = args.run_dir.resolve()
    with (args.run_dir / 'vlm_worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            answered = answer_once(args.run_dir, client, args.model,
                                   token_field=args.token_field, json_mode=not args.no_json_mode,
                                   initial_plan_json=args.initial_plan_json)
            if answered:
                print('VLM response submitted', flush=True)
            if args.once:
                return
            time.sleep(.25)


if __name__ == '__main__':
    main()
