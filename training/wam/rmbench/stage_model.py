# SPDX-License-Identifier: Apache-2.0
# Adapted from Long-WAM longwam_base.py / mot.py; see their original notices.
"""Stage-specific losses, retaining the released causal masks and noise recipe."""
from types import MethodType

import torch

from longwam.models.wan22.wan_video_dit import RMSNorm


def rms_norm_fp32(self, x):
    # FP32 learned scales must not promote attention Q/K to FP32 while V is BF16.
    # Normalize/scale in FP32, then restore the activation dtype (gradient flows
    # through the cast to the original FP32 Parameter).
    return (self.norm(x.float()) * self.weight.float()).to(x.dtype)


def install_action_norms(model):
    for module in model.action_expert.modules():
        if isinstance(module, RMSNorm):
            module.forward = MethodType(rms_norm_fp32, module)


def video_tokens_only(model, pre):
    """The video rows of MoT; video->action is masked out in sequential IDM."""
    mot, expert = model.mot, model.video_expert
    x = pre["tokens"]
    mask = model._build_mot_attention_mask(
        video_seq_len=x.shape[1], action_seq_len=0,
        video_tokens_per_frame=int(pre["meta"]["tokens_per_frame"]),
        device=x.device, num_imagine_frames=0,
    )
    context = {"context": pre["context"], "mask": pre["context_mask"]}
    for block in expert.blocks:
        q, k, v, residual, gate, shift_ff, scale_ff, gate_ff, ckpt = mot._build_expert_attention_io(
            expert=expert, block=block, x=x, freqs=pre["freqs"], t_mod=pre["t_mod"],
        )
        mixed = mot._mixed_attention(q_cat=q, k_cat=k, v_cat=v, attention_mask=mask)
        x = mot._apply_post_with_optional_checkpoint(
            block=block, residual_x=residual, gate_msa=gate,
            shift_mlp=shift_ff, scale_mlp=scale_ff, gate_mlp=gate_ff,
            use_gradient_checkpointing=ckpt, mixed_slice=mixed, context_payload=context,
        )
    return x


def stage_training_loss(self, sample, tiled=False):
    # VAE, text and proprio are frozen in BOTH stages.
    with torch.no_grad():
        inputs = self.build_inputs(sample, tiled=tiled)
    clean = inputs["input_latents"]
    action = inputs["action"]
    batch = clean.shape[0]
    context, context_mask = inputs["context"], inputs["context_mask"]
    if self.joint_denoise or self.num_imagine_frames <= 0 or inputs["first_frame_latents"] is None:
        raise ValueError("Staged training requires sequential IDM with clean history and future latents")

    # Preserve the old recipe's random-number ordering for paired loss checks.
    noise_video = torch.randn_like(clean)
    t_video = self.train_video_scheduler.sample_training_t(
        batch_size=batch, device=self.device, dtype=clean.dtype)
    noise_action = torch.randn_like(action)
    t_action = self.train_action_scheduler.sample_training_t(
        batch_size=batch, device=self.device, dtype=action.dtype)

    if self.training_stage == "video":
        latents = self.train_video_scheduler.add_noise(clean, noise_video, t_video)
        target = self.train_video_scheduler.training_target(clean, noise_video, t_video)
        latents[:, :, :self.num_clean_frames] = inputs["first_frame_latents"]
        pre = self.video_expert.pre_dit(
            x=latents, timestep=t_video, context=context, context_mask=context_mask,
            action=action, fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
            num_clean_frames=self.num_clean_frames)
        prediction = self.video_expert.post_dit(video_tokens_only(self, pre), pre)
        per_sample = self._compute_video_loss_per_sample(
            pred_video=prediction[:, :, self.num_clean_frames:],
            target_video=target[:, :, self.num_clean_frames:],
            image_is_pad=inputs["image_is_pad"], include_initial_video_step=False,
            num_clean_frames=self.num_clean_frames)
        weight = self.train_video_scheduler.training_weight(t_video).to(per_sample)
        loss = (per_sample * weight).mean()
        return loss, {"loss_video": float(loss.detach()), "loss_action": 0.0}

    if self.training_stage != "action":
        raise ValueError(self.training_stage)
    # Exactly the former PASS B: GT future + independent noise at fixed sigma .9.
    # Inference still generates future latents; this experiment does not change
    # the existing training/inference conditioning distribution difference.
    with torch.no_grad():
        t_hi = torch.full((batch,), float(self.imagine_timestep), device=self.device, dtype=clean.dtype)
        noisy_video = self.train_video_scheduler.add_noise(clean, torch.randn_like(clean), t_hi)
        noisy_video[:, :, :self.num_clean_frames] = inputs["first_frame_latents"]
        pre = self.video_expert.pre_dit(
            x=noisy_video, timestep=t_hi, context=context, context_mask=context_mask,
            action=None, fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
            num_clean_frames=self.num_clean_frames)
        video_len = pre["tokens"].shape[1]
        mask = self._build_mot_attention_mask(
            video_seq_len=video_len, action_seq_len=action.shape[1],
            video_tokens_per_frame=int(pre["meta"]["tokens_per_frame"]),
            device=pre["tokens"].device, num_imagine_frames=self.num_imagine_frames)
        cache = self.mot.prefill_video_cache(
            video_tokens=pre["tokens"], video_freqs=pre["freqs"], video_t_mod=pre["t_mod"],
            video_context_payload={"context": pre["context"], "mask": pre["context_mask"]},
            video_attention_mask=mask[:video_len, :video_len])
        cache = [{"k": layer["k"].detach(), "v": layer["v"].detach()} for layer in cache]

    noisy_action = self.train_action_scheduler.add_noise(action, noise_action, t_action)
    target = self.train_action_scheduler.training_target(action, noise_action, t_action)
    action_pre = self.action_expert.pre_dit(
        action_tokens=noisy_action, timestep=t_action, context=context, context_mask=context_mask)
    tokens = self.mot.forward_action_with_video_cache(
        action_tokens=action_pre["tokens"], action_freqs=action_pre["freqs"],
        action_t_mod=action_pre["t_mod"],
        action_context_payload={"context": action_pre["context"], "mask": action_pre["context_mask"]},
        video_kv_cache=cache, attention_mask=mask, video_seq_len=video_len)
    prediction = self.action_expert.post_dit(tokens, action_pre)
    loss = self._action_flow_matching_loss(
        pred_action=prediction, target_action=target,
        action_is_pad=inputs["action_is_pad"], timestep_action=t_action)
    return loss, {"loss_video": 0.0, "loss_action": float(loss.detach())}
