"""Verify Eq. (7) and its gradients for both recovered implementations on CPU."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import torch


def check(benchmark, action_dim, correction):
    source = Path(__file__).resolve().parent / benchmark / 'action_loss.py'
    spec = spec_from_file_location('action_loss', source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    lengths = torch.tensor([0, 1, 4, 8, 16, 31, 32])
    padded = torch.arange(32)[None] >= lengths[:, None]
    weights = torch.tensor([2., 1., .5, 2., 4., 3., 1.])
    pred = torch.ones(len(lengths), 32, action_dim, requires_grad=True)
    model = SimpleNamespace(fixed_action_loss={'horizon': 32, 'correction': correction},
                            train_action_scheduler=SimpleNamespace(training_weight=lambda t: t))
    loss = module.fixed_horizon_action_loss(model, pred, torch.zeros_like(pred), padded, weights)
    torch.testing.assert_close(loss, (lengths * weights).mean() * correction / 32)
    loss.backward()
    gradient = ((~padded) * weights[:, None]).unsqueeze(-1).expand_as(pred)
    torch.testing.assert_close(pred.grad, gradient * (2 * correction / pred.numel()))
    print(f'{benchmark}: fixed-horizon loss and masked gradients passed')


if __name__ == '__main__':
    check('rmbench', 14, 1.1369318482961819)
    check('libero_mem', 7, 1.2255796309302316)
