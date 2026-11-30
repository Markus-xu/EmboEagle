"""RMBench Action Expert boundary gate. All model parameters come from the deployment bundle."""
from collections import deque
from contextlib import contextmanager
import random

import numpy as np

THRESHOLD = -4.7052741050720215
BLOCKS = ('a_last_delta', 'subtask_text')


class InvocationGate:
    def __init__(self, path):
        import torch
        from torch import nn
        with np.load(path, allow_pickle=False) as bundle:
            self.params = {k: bundle[k] for k in bundle.files}
        p = self.params
        self.texts = dict(zip(p.pop('texts').tolist(), p.pop('vectors'), strict=True))
        with torch.random.fork_rng(devices=[]):
            self.net = nn.Sequential(nn.Linear(1536, 128), nn.ReLU(), nn.Dropout(.2), nn.Linear(128, 1))
        self.net.load_state_dict({
            key.removeprefix('net.'): torch.from_numpy(p.pop(key))
            for key in list(p) if key.startswith('net.')
        })
        self.net.eval().requires_grad_(False)

    def logits(self, delta, text):
        import torch
        blocks = []
        p = self.params
        for key, values, dim in zip(BLOCKS, (delta, text), (1024, 512)):
            values = np.asarray(values, dtype=np.float32)
            if values.ndim != 2 or values.shape[1] != dim or not np.isfinite(values).all():
                raise ValueError('Invalid gate feature: ' + key)
            cols = p[key + '_cols']
            z = (values[:, cols] - p[key + '_mean'][cols]) / np.maximum(p[key + '_std'][cols], .01)
            z = np.clip(z, -10, 10)
            blocks.append(z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12))
        x = np.concatenate(blocks, axis=1).astype(np.float32) / np.sqrt(2.)
        x = (x[:, p['selected']] - p['post_mean']) / np.maximum(p['post_std'], 1e-6)
        x = np.ascontiguousarray(np.clip(x, -10, 10) / np.sqrt(2.), dtype=np.float32)
        with torch.inference_mode():
            scores = self.net(torch.from_numpy(x)).squeeze(-1).numpy()
        if not np.isfinite(scores).all():
            raise ValueError('Non-finite invocation logit')
        return scores


@contextmanager
def probe_state(adapter):
    """Isolate the extra post-chunk forward from the policy's RNG and cached state."""
    import torch
    text, vae = adapter.text, adapter.model.vae.model
    contexts, seed = text._contexts, adapter.seed
    names = ('_conv_num', '_conv_idx', '_feat_map', '_enc_conv_num', '_enc_conv_idx', '_enc_feat_map')
    saved = {name: getattr(vae, name) for name in names if hasattr(vae, name)}
    py_rng, np_rng = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(), torch.inference_mode():
        try:
            text._contexts = contexts.copy()
            for name, value in saved.items():
                if isinstance(value, list):
                    setattr(vae, name, value.copy())
            yield
        finally:
            text._contexts, adapter.seed = contexts, seed
            for name, value in saved.items():
                setattr(vae, name, value)
            random.setstate(py_rng)
            np.random.set_state(np_rng)


class ChunkFeatures:
    def __init__(self, adapter, gate):
        self.adapter, self.gate = adapter, gate
        if any(v for k, v in vars(adapter.model).items() if 'cache' in k and k.endswith('_enabled')):
            raise ValueError('Unsupported persistent WAM cache for post-chunk probe')
        self.handle = adapter.model.action_expert.head.register_forward_pre_hook(self._tap)
        self.reset()

    def reset(self):
        self.token = None
        self.count = 0

    def _tap(self, module, args):
        self.count += 1
        # Keep just the final denoising step, avoiding a per-step CPU synchronization.
        self.token = args[0][:, -1, :].detach()

    def take(self):
        if self.count != self.adapter.num_inference_steps or self.token is None or self.token.shape != (1, 1024):
            raise ValueError('Missing final Action Expert token')
        return self.token.float().cpu().numpy().copy()

    def decide(self, service):
        try:
            before = self.take()
            a = self.adapter
            with probe_state(a):
                tensor = a._build_robotwin_image_tensor(service.obs)[0]
                history = deque(service.history, maxlen=service.history.maxlen)
                history[-1] = tensor
                self.reset()
                a._infer_action_chunk(service.obs, service.instruction,
                                      image_tensor=tensor.unsqueeze(0), obs_frame_buffer=history)
                after = self.take()
            text = self.gate.texts[service.instruction][None]
            logit = float(self.gate.logits(after - before, text)[0])
            return dict(call=logit >= THRESHOLD, logit=logit, threshold=THRESHOLD)
        except (KeyError, ValueError, RuntimeError) as exc:
            return dict(call=True, logit=None, threshold=THRESHOLD, fallback_reason=str(exc))

    def close(self):
        self.handle.remove()
        self.reset()
