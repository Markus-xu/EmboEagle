"""FP32 per-step loss with phase masks and calibrated fixed-horizon reduction."""
import torch
import torch.nn.functional as F


def fixed_horizon_action_loss(self, pred_action, target_action, action_is_pad, timestep_action):
    horizon = int(self.fixed_action_loss['horizon'])
    if pred_action.ndim != 3 or pred_action.shape[1] != horizon or pred_action.shape != target_action.shape:
        raise ValueError('Fixed-horizon objective requires matching [B, 32, action_dim] tensors')
    per_step = F.mse_loss(pred_action.float(), target_action.float(), reduction='none').mean(dim=2)
    if action_is_pad is None:
        valid = torch.ones_like(per_step)
    else:
        if action_is_pad.shape != per_step.shape or action_is_pad.dtype != torch.bool:
            raise ValueError('Expected a boolean [B, 32] padding mask')
        valid = (~action_is_pad).to(device=per_step.device, dtype=per_step.dtype)
    per_sample = (per_step * valid).sum(dim=1) / horizon
    per_sample = per_sample * float(self.fixed_action_loss['correction'])
    weight = self.train_action_scheduler.training_weight(timestep_action).to(
        device=per_sample.device, dtype=per_sample.dtype)
    # A zero-valid sample contributes zero and remains in the batch mean.
    return (per_sample * weight).mean()
