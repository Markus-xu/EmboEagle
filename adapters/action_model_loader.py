"""Load the Long-WAM action-30k checkpoint without rounding its FP32 action/LoRA parameters."""
import json
import os
from pathlib import Path
from types import MethodType

import torch

HERE = Path(__file__).resolve().parent


def rms_norm_fp32(self, x):
    # Keep RMSNorm arithmetic consistent with FP32 training parameters.
    return (self.norm(x.float()) * self.weight.float()).to(x.dtype)


def load_action_model(cfg, checkpoint, *, device="cuda", load_text_encoder=False):
    from hydra.utils import instantiate
    from longwam.inference import model_config_for_inference
    from longwam.paths import setup_model_paths
    from longwam.runtime import _mixed_precision_to_model_dtype
    from longwam.models.wan22.video_lora import inject_video_lora
    from longwam.models.wan22.wan_video_dit import RMSNorm

    setup_model_paths()
    model = instantiate(
        model_config_for_inference(cfg, load_text_encoder=load_text_encoder),
        model_dtype=_mixed_precision_to_model_dtype("bf16"),
        device=device,
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    assert payload["step"] == 30000
    assert payload["staged_training"]["stage"] == "action"
    assert payload["staged_training"]["combined_step"] == 40000
    assert payload["staged_training"]["completed"]
    inject_video_lora(model, payload["video_lora_config"])
    model.action_expert.float()
    for name, parameter in model.video_expert.named_parameters():
        if name.endswith(("lora_A", "lora_B")):
            parameter.data = parameter.data.float()
    for module in model.action_expert.modules():
        if isinstance(module, RMSNorm):
            module.forward = MethodType(rms_norm_fp32, module)
    model.mot.load_state_dict(payload["mot"], strict=True)
    model.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
    counts = {}
    for section, module in (("mot", model.mot), ("proprio_encoder", model.proprio_encoder)):
        state = module.state_dict()
        assert set(state) == set(payload[section])
        for name, value in state.items():
            reference = payload[section][name]
            assert value.dtype == reference.dtype, (section, name, value.dtype, reference.dtype)
            assert torch.equal(value, reference.to(value.device)), (section, name)
            dtype = str(value.dtype)
            counts[dtype] = counts.get(dtype, 0) + 1
    audit = dict(
        checkpoint=str(checkpoint), checkpoint_step=30000, combined_step=40000,
        strict_load=True, all_tensors_bitwise_equal=True, tensors_by_dtype=counts,
        action_rmsnorm_matches_training=True, compute="BF16 autocast", pid=os.getpid(),
    )
    (HERE / "logs").mkdir(exist_ok=True)
    (HERE / "logs" / f"model_load_{os.getpid()}.json").write_text(json.dumps(audit, indent=2))
    print("ACTION_CHECKPOINT_EXACT_LOAD", json.dumps(audit), flush=True)
    del payload
    return model.to(device).eval().requires_grad_(False)


def load_adapter():
    from omegaconf import OmegaConf
    import longwam.inference as inference
    from longwam.runtime.robotwin import RobotWinInference

    settings = json.loads((HERE / "settings.json").read_text())
    cfg = inference.load_run_config(Path(settings["policy_bundle"]) / "config.yaml")
    cfg.data.train.processor.train_transforms = None
    options = OmegaConf.create(dict(
        checkpoint=settings["checkpoint"], stats=settings["normalization"],
        device="cuda", action_horizon=32, num_inference_steps=10, seed=0,
        text_cache=settings["text_cache"], policy_options=dict(
            sigma_shift=None, text_cfg_scale=1., negative_prompt="",
            rand_device="cpu", tiled=False,
        ),
    ))
    original_loader = inference.load_model
    inference.load_model = load_action_model
    try:
        adapter = RobotWinInference(cfg, options)
    finally:
        inference.load_model = original_loader
    original_infer = adapter._infer_action_chunk

    def mixed_precision_infer(*args, **kwargs):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return original_infer(*args, **kwargs)

    adapter._infer_action_chunk = mixed_precision_infer
    assert adapter.action_horizon == 32 and adapter.past_obs_size == 48
    assert adapter.model.num_imagine_frames == 2 and adapter.model.imagine_infer_steps == 4
    assert abs(adapter.model.imagine_timestep / 1000 - .9) < 1e-7
    assert adapter.model.video_lora_config["rank"] == 32
    print("VIDEO10K_ACTION30K_WAM_READY", flush=True)
    return adapter
