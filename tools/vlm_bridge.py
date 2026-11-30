"""File transport for fresh, request-bound VLM responses."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import time

from PIL import Image, ImageDraw
from emboeagle.private_prompts import resolve_prompt_data
from emboeagle.monitor_protocol import (
    MONITOR_RESPONSE_SCHEMA, RMBENCH_MONITOR_SCHEMA, MonitorProtocolError,
    is_monitor_prompt, validate_monitor_response,
)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


class Bridge:
    def __init__(self, run, out):
        self.run, self.out = Path(run), Path(out)
        self.geometry_only = False
        self.calls = 0
        self.context = {}
        self.recent = []
        self.last_answer = None
        self.fatal_error = None

    def __call__(self, system, content, max_tokens=None, *, tool=None):
        system, content = str(system), resolve_prompt_data(content)
        self.calls += 1
        folder = self.out / 'vlm' / f'{self.calls:04d}'
        folder.mkdir(parents=True, exist_ok=False)
        parts, images = [], []
        for part in content:
            if part.get('type') == 'image_url':
                url = part['image_url']['url']
                if not url.startswith('data:image/'):
                    raise ValueError('Only local rendered image data is accepted')
                path = folder / f'image_{len(images):02d}.jpg'
                path.write_bytes(base64.b64decode(url.split(',', 1)[1]))
                images.append(str(path))
                parts.append({'type': 'image', 'path': str(path),
                              'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
            else:
                parts.append(part)
        # Contact sheet is a view of actual rendered observations, no labels from GT.
        all_images = images + [str(p) for p in self.recent[-5:]]
        if all_images:
            cols = min(3, len(all_images))
            sheet = Image.new('RGB', (cols * 384, ((len(all_images)+cols-1)//cols)*310), 'white')
            draw = ImageDraw.Draw(sheet)
            for i, path in enumerate(all_images):
                with Image.open(path) as src:
                    im = src.convert('RGB'); im.thumbnail((384, 280))
                    x, y = (i % cols)*384, (i//cols)*310
                    sheet.paste(im, (x, y+24))
                    draw.text((x+3,y+4), Path(path).name if i>=len(images) else f'upstream image {i}', fill='black')
            sheet.save(folder/'contact_sheet.jpg', quality=95)
        packet = {'backend': 'file', 'system': system,
                  'content': parts, 'context': self.context,
                  'timeline': [str(p) for p in self.recent[-5:]],
                  'created_unix': time.time(), 'call': self.calls, 'max_tokens': max_tokens,
                  'contact_sheet': str(folder/'contact_sheet.jpg')}
        if tool is not None:
            packet['tool'] = tool
        if is_monitor_prompt(system):
            packet['response_contract'] = 'monitor'
            packet['response_schema'] = RMBENCH_MONITOR_SCHEMA if self.geometry_only else MONITOR_RESPONSE_SCHEMA
        write(folder/'request.json', packet)
        digest = hashlib.sha256((folder/'request.json').read_bytes()).hexdigest()
        write(self.run/'pending.json', {'request': str(folder/'request.json'),
              'response': str(folder/'response.json'), 'request_sha256': digest,
              'task': self.context.get('task'), 'step': self.context.get('step'),
              'contact_sheet': str(folder/'contact_sheet.jpg')})
        print('VLM_REQUEST', str(folder/'request.json'), flush=True)
        while not (folder/'response.json').exists():
            time.sleep(.25)
        reply = json.loads((folder/'response.json').read_text())
        if reply.get('request_sha256') != digest or reply.get('backend') != 'file':
            self.fatal_error = 'Reply is not bound to the current request'
            raise RuntimeError(self.fatal_error)
        answer = reply['answer']
        if not isinstance(answer, dict):
            self.fatal_error = 'VLM answer must be a JSON object'
            raise ValueError(self.fatal_error)
        if is_monitor_prompt(system):
            try:
                validate_monitor_response(answer, geometry_only=self.geometry_only)
            except MonitorProtocolError as exc:
                self.fatal_error = 'Invalid monitor response: ' + str(exc)
                write(folder/'protocol_error.json', dict(error=self.fatal_error, answer=answer))
                raise
        self.last_answer = answer
        write(self.run/'pending.json', {'status': 'answered', 'request': str(folder/'request.json')})
        return json.dumps(answer, ensure_ascii=False)


def reply(run, answer):
    pending = json.loads((Path(run)/'pending.json').read_text())
    path = Path(pending['request'])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != pending['request_sha256']:
        raise ValueError('Request changed')
    destination = Path(pending['response'])
    if destination.exists():
        raise FileExistsError('A judgment already exists')
    packet = json.loads(path.read_text())
    if packet.get('response_contract') == 'monitor':
        validate_monitor_response(answer, geometry_only=packet.get('response_schema') == RMBENCH_MONITOR_SCHEMA)
    write(destination, {'request_sha256': digest, 'backend': packet['backend'],
                        'judged_unix': time.time(), 'answer': answer})

