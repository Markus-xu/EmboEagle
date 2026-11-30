"""Isolated FP32-update trainer; no shared source or older experiment is edited."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import time
from types import MethodType

import torch
from omegaconf import OmegaConf

from longwam.models.wan22 import video_lora
from longwam.trainer import Wan22Trainer
from stage_model import install_action_norms, stage_training_loss
from action_loss import fixed_horizon_action_loss


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def parameter_groups(model, config, default_lr):
    stage = config["stage"]
    parameters = [p for p in model.parameters() if p.requires_grad]
    assert parameters and all(p.dtype == torch.float32 for p in parameters)
    return [{"name": "video_lora" if stage == "video" else "action", "params": parameters,
             "lr": float(config["video_lora_lr"] if stage == "video" else config["action_lr"])}]


def hash_modules(model):
    hashes = {name: hashlib.sha256() for name in ("video_base", "video_lora", "action", "proprio", "vae")}
    for section, module in (("video_base", model.video_expert), ("action", model.action_expert),
                            ("proprio", model.proprio_encoder), ("vae", model.vae)):
        if module is None:
            continue
        for name, p in module.named_parameters():
            key = "video_lora" if section == "video_base" and name.endswith(("lora_A", "lora_B")) else section
            h = hashes[key]
            h.update((name + str(p.dtype) + str(tuple(p.shape))).encode())
            h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return {key: value.hexdigest() for key, value in hashes.items()}


def commit_and_prune(weights_dir, state_dir, step, *, save_weights, save_state,
                     milestone_weights_keep=2):
    if type(milestone_weights_keep) is not int or milestone_weights_keep < 1:
        raise ValueError("milestone_weights_keep must be a positive integer")
    weights, states = Path(weights_dir), Path(state_dir)
    assert weights.parent == states.parent and not weights.is_symlink() and not states.is_symlink()
    tag = f"step_{step:06d}"
    if save_weights:
        assert (weights / f"{tag}.pt").stat().st_size > 0
        write_json(weights / f".{tag}.complete", {"step": step})
    if save_state:
        path = states / tag
        assert json.loads((path / "trainer_state.json").read_text())["global_step"] == step
        write_json(path / ".resume-complete", {"step": step})
    w = sorted(p for p in weights.iterdir() if re.fullmatch(r"step_\d{6}\.pt", p.name)
               and not p.is_symlink() and (weights / f".{p.stem}.complete").is_file())
    s = sorted(p for p in states.iterdir() if re.fullmatch(r"step_\d{6}", p.name)
               and not p.is_symlink() and (p / ".resume-complete").is_file())
    # Commit the new resume pointer before deleting old, fully committed files.
    result = {"last_commit_step": step, "weights": [str(p) for p in w[-milestone_weights_keep:]],
              "milestone_weights_keep": milestone_weights_keep,
              "latest_state_path": str(s[-1]) if s else None}
    write_json(weights.parent / "latest.json", result)
    for path in w[:-milestone_weights_keep]:
        path.unlink()
        (weights / f".{path.stem}.complete").unlink()
    for path in s[:-1]:
        shutil.rmtree(path)
    return result


class StageTrainer(Wan22Trainer):
    def __init__(self, *args, cfg, **kwargs):
        self.stage = str(cfg.staged.stage)
        self.timings = []
        self.gradient_audit = None
        self.optimizer_audit = None
        self.update_audit = None
        self.initialization_precision = None
        super().__init__(*args, cfg=cfg, **kwargs)
        # Full resume loads after accelerator.prepare; verify restored Adam too.
        self.check_precision(require_state=bool(self.optimizer.state))

    def _load_weight_checkpoint_before_optimizer(self):
        if not self.resume or Path(str(self.resume)).is_dir():
            return
        payload = torch.load(str(self.resume), map_location="cpu", mmap=True, weights_only=False)
        provenance = payload.get("staged_training")
        if self.stage == "action":
            if not provenance or provenance["stage"] != "video" or not provenance["completed"]:
                raise ValueError("Action must initialize from a completed staged Video checkpoint")
            if payload["step"] != int(self.cfg.staged.previous_stage_steps):
                raise ValueError("Video checkpoint step does not match previous_stage_steps")
            if "video_lora_config" not in payload:
                raise ValueError("Video checkpoint lacks its trained LoRA")
            if payload.get('subtask_contract') != OmegaConf.to_container(self.cfg.subtask_contract, resolve=True):
                raise ValueError('Video checkpoint uses different subtask data, prompts or loss calibration')
        elif "video_lora_config" in payload:
            raise ValueError("Start Video from the original LIBERO checkpoint; use a state directory to resume")

        # Crucially, create FP32 LoRA Parameters BEFORE loading FP32 source values.
        # Loading to BF16 then .float() would irreversibly round the trained LoRA.
        if "video_lora_config" in payload:
            video_lora.inject_video_lora(self.model, payload["video_lora_config"])
            for name, p in self.model.video_expert.named_parameters():
                if name.endswith(("lora_A", "lora_B")):
                    p.data = p.data.float()
        if self.stage == "action":
            self.model.action_expert.float()
        self.model.mot.load_state_dict(payload["mot"], strict=True)
        self.model.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        preserved = 0
        for name, p in self.model.mot.named_parameters():
            if name.endswith(("lora_A", "lora_B")):
                if not torch.equal(p.detach().cpu(), payload["mot"][name]):
                    raise AssertionError(f"LoRA lost precision during load: {name}")
                preserved += p.numel()
        self.initialization_precision = {"source": str(self.resume), "source_step": payload.get("step"),
                                         "lora_scalars_verified_exact": preserved,
                                         "fresh_optimizer": True}
        self._weight_checkpoint_loaded = True

    def _apply_training_policy(self, model):
        model.eval().requires_grad_(False)
        model.mot.train()  # enable activation checkpointing in the active branch
        model.video_expert.train(self.stage == "video")
        model.action_expert.train(self.stage == "action")
        for name, p in model.video_expert.named_parameters():
            if name.endswith(("lora_A", "lora_B")):
                if p.dtype != torch.float32:
                    p.data = p.data.float()
                p.requires_grad_(self.stage == "video")
        if self.stage == "action":
            model.action_expert.float().requires_grad_(True)
            install_action_norms(model)
        model.proprio_encoder.eval().requires_grad_(False)
        model.training_stage = self.stage
        model.fixed_action_loss = OmegaConf.to_container(self.cfg.fixed_action_loss, resolve=True)
        model._action_flow_matching_loss = MethodType(fixed_horizon_action_loss, model)
        model.training_loss = MethodType(stage_training_loss, model)

    def _set_dit_only_train_mode(self):
        self._apply_training_policy(self.accelerator.unwrap_model(self.model))

    def _checkpoint_if_chunk_must_stop(self):
        stop = int(self.cfg.staged.get("test_stop_after_steps", 0))
        if stop and stop <= self.global_step < self.max_steps:
            self.save_checkpoint(save_weights=False, save_state=True)
            return True
        return super()._checkpoint_if_chunk_must_stop()

    def _build_training_resume_contract(self):
        contract = super()._build_training_resume_contract()
        # Both fields also appear in finetune, which the base resume validator checks.
        contract["staged_training"] = {"stage": self.stage, "parameters": "float32",
                                       "compute": "bfloat16", "proprio": "frozen"}
        contract['subtask_contract'] = OmegaConf.to_container(self.cfg.subtask_contract, resolve=True)
        contract.pop("signature", None)
        contract["signature"] = self._json_sha256(contract)
        return contract

    def _validate_training_resume_contract(self, payload, state_file):
        if not payload or not payload.get('resume_contract', {}).get('subtask_contract'):
            raise ValueError('Subtask resumes require the saved immutable data/loss contract')
        return super()._validate_training_resume_contract(payload, state_file)

    def check_precision(self, require_state=False):
        model = self.accelerator.unwrap_model(self.model)
        assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)
        assert not any(p.requires_grad for p in model.proprio_encoder.parameters())
        trainable = {id(p) for p in model.parameters() if p.requires_grad}
        grouped = [id(p) for group in self.optimizer.param_groups for p in group["params"]]
        assert len(grouped) == len(set(grouped)) and set(grouped) == trainable
        if require_state:
            for state in self.optimizer.state.values():
                for name in ("exp_avg", "exp_avg_sq"):
                    assert state[name].dtype == torch.float32, (name, state[name].dtype)

    def _before_optimizer_prepare(self):
        self.check_precision()
        self.optimizer.register_step_pre_hook(self._before_step)
        self.optimizer.register_step_post_hook(self._after_step)

    def _before_step(self, optimizer, args, kwargs):
        if self.gradient_audit is None:
            model = self.accelerator.unwrap_model(self.model)
            assert not any(p.grad is not None for p in model.parameters() if not p.requires_grad)
            params = [p for group in optimizer.param_groups for p in group["params"]]
            assert all(p.grad is not None and p.grad.dtype == torch.float32 for p in params)
            self.gradient_audit = {"tensors": len(params), "scalars": sum(p.numel() for p in params),
                                   "dtype": "torch.float32", "frozen_gradients": 0}
        if self.update_audit is None and optimizer.param_groups[0]["lr"] > 0:
            self._update_samples = [(p, p.detach().flatten()[:128].clone())
                                    for group in optimizer.param_groups for p in group["params"]]

    def _after_step(self, optimizer, args, kwargs):
        if self.optimizer_audit is None:
            types = Counter()
            for state in optimizer.state.values():
                for name in ("exp_avg", "exp_avg_sq"):
                    assert state[name].dtype == torch.float32
                    types[f"{name}:{state[name].dtype}"] += state[name].numel()
            self.optimizer_audit = dict(types)
        if self.update_audit is None and hasattr(self, "_update_samples"):
            changed = sum(int(torch.count_nonzero(p.detach().flatten()[:128] != old))
                          for p, old in self._update_samples)
            assert changed > 0, "Positive LR produced no observed FP32 updates"
            self.update_audit = {"sampled_scalars": sum(old.numel() for _, old in self._update_samples),
                                 "changed_sampled_scalars": changed,
                                 "note": "Update smoke check, not a full-model change-fraction estimate"}
            del self._update_samples
        torch.cuda.synchronize()
        now = time.perf_counter()
        item = {"step": self.global_step + 1, "seconds": now - self._last_boundary,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
        self.timings.append(item)
        if self.accelerator.is_main_process:
            with (Path(self.output_dir) / "steps.jsonl").open("a") as f:
                f.write(json.dumps(item) + "\n")
        self._last_boundary = now
        torch.cuda.reset_peak_memory_stats()
        interval = int(self.cfg.staged.get("validation_every", 0))
        if interval and item["step"] % interval == 0:
            self.validate_windows(item["step"])
            self._last_boundary = time.perf_counter()

    def validate_windows(self, step):
        """Fixed held-out windows and noise, independent of training RNG and sampler."""
        from torch.utils.data import default_collate
        model = self.accelerator.unwrap_model(self.model)
        raw = self.val_dataset.lerobot_dataset
        indices = []
        for task_id in range(1, 11):
            row = next(i for i,e in enumerate(raw.episodes) if e["task_id"] == task_id)
            for fraction in (.2, .5, .8):
                indices.append(int(raw.starts[row]) + int(raw.episodes[row]["length"] * fraction))
        rank, world = self.accelerator.process_index, self.accelerator.num_processes
        total = torch.zeros(2, device=self.accelerator.device, dtype=torch.float64)
        # Data preprocessing also touches NumPy; preserve that RNG separately.
        import numpy as np
        numpy_state = np.random.get_state()
        model.eval()
        try:
            with torch.random.fork_rng(devices=[self.accelerator.device]), torch.no_grad():
                for position in range(rank, len(indices), world):
                    torch.manual_seed(42000 + position)
                    np.random.seed(42000 + position)
                    batch = default_collate([self.val_dataset[indices[position]]])
                    with self.accelerator.autocast():
                        loss, _ = stage_training_loss(model, batch)
                    total[0] += loss.double()
                    total[1] += 1
            if world > 1:
                torch.distributed.all_reduce(total)
            assert torch.isfinite(total).all() and int(total[1]) == len(indices)
            if self.accelerator.is_main_process:
                item = dict(stage=self.stage, step=step, windows=int(total[1]),
                            val_loss=float(total[0]/total[1]), noise_seed_base=42000,
                            scope="held-out diffusion loss, not closed-loop success")
                with (Path(self.output_dir)/"validation.jsonl").open("a") as f:
                    f.write(json.dumps(item)+"\n")
                print("[validation] "+json.dumps(item), flush=True)
        finally:
            np.random.set_state(numpy_state)
            self._set_dit_only_train_mode()

    def _save_weights_checkpoint(self, step_tag):
        model = self.accelerator.unwrap_model(self.model)
        path = Path(self.weights_dir) / f"{step_tag}.pt"
        payload = {"mot": model.mot.state_dict(), "proprio_encoder": model.proprio_encoder.state_dict(),
                   "subtask_contract": OmegaConf.to_container(self.cfg.subtask_contract, resolve=True),
                   "video_lora_config": model.video_lora_config, "torch_dtype": str(model.torch_dtype),
                   "step": self.global_step, "staged_training": {
                       "stage": self.stage, "stage_step": self.global_step,
                       "combined_step": int(self.cfg.staged.previous_stage_steps) + self.global_step,
                       "completed": self.global_step == self.max_steps,
                       "trainable_parameters_dtype": "float32", "proprio": "frozen"}}
        torch.save(payload, str(path) + ".incomplete")
        os.replace(str(path) + ".incomplete", path)
        return str(path)

    def save_checkpoint(self, *, save_weights=True, save_state=True):
        # SIGTERM between milestones should refresh the recovery state without
        # displacing a scheduled inference checkpoint.
        keep_steps = set(map(int, self.cfg.staged.keep_weight_steps))
        if save_weights and self.global_step not in keep_steps:
            save_weights, save_state = False, True
        # Completed stages need only their requested weights; rolling recovery
        # states are removed by the launcher after checking the completion audit.
        save_state = bool(save_state and self.global_step < self.max_steps)
        if save_state and self.accelerator.is_main_process:
            # A repeated save of the same step must not leave an old success
            # marker on a partially overwritten recovery state after an I/O error.
            (Path(self.state_dir) / f"step_{self.global_step:06d}" / ".resume-complete").unlink(missing_ok=True)
        result = super().save_checkpoint(save_weights=save_weights, save_state=save_state)
        error = [None]
        if self.accelerator.is_main_process:
            try:
                commit_and_prune(self.weights_dir, self.state_dir, self.global_step,
                                 save_weights=save_weights, save_state=save_state,
                                 milestone_weights_keep=self.cfg.get("milestone_weights_keep", 2))
            except Exception as exc:
                error[0] = repr(exc)
        if self.accelerator.num_processes > 1:
            torch.distributed.broadcast_object_list(error, src=0)
        if error[0]:
            raise RuntimeError(f"Checkpoint committed; retention failed: {error[0]}")
        # Keep checkpoint I/O out of subsequent training-step timing.
        torch.cuda.synchronize()
        self._last_boundary = time.perf_counter()
        return result

    def train(self):
        model = self.accelerator.unwrap_model(self.model)
        if self.cfg.staged.get("verify_reference_loss", False):
            from torch.utils.data import default_collate
            from longwam.models.wan22.longwam_base import LongWAMBase
            # Boundary windows can have zero supervised video latents. Select
            # a complete P48/F32 window so equality cannot pass as 0 == 0.
            raw = self.train_dataset.lerobot_dataset
            sample_index = next(int(raw.starts[row]) + max(48, phase['start_frame'])
                for row, ep in enumerate(raw.episodes) for phase in ep['phases']
                if min(phase['end_frame_exclusive'], ep['length']-1)
                - max(48, phase['start_frame']) >= 32)
            sample = default_collate([self.train_dataset[sample_index]])
            assert not sample['image_is_pad'].any() and not sample['action_is_pad'].any()
            model.eval()
            # Paired evaluation uses the same RNG state and the same frozen
            # modules, including the mixed-precision-safe Action RMSNorm.
            with torch.random.fork_rng(devices=[self.accelerator.device]):
                with torch.no_grad(), self.accelerator.autocast():
                    torch.manual_seed(12345)
                    reference, _ = LongWAMBase.training_loss(model, sample)
                    torch.manual_seed(12345)
                    staged, _ = stage_training_loss(model, sample)
                delta = float((reference - staged).abs())
                assert torch.isfinite(reference) and float(reference) > 0
                torch.testing.assert_close(staged.float(), reference.float(), rtol=0.005, atol=1e-6)
            if self.accelerator.is_main_process:
                write_json(Path(self.output_dir) / "reference_loss_check.json", {
                    "passed": True, "reference_loss": float(reference), "staged_loss": float(staged),
                    "absolute_difference": delta, "rtol": 0.005, "atol": 1e-6,
                    "sample_index": sample_index, "informative_nonzero_loss": True,
                    "note": "Same sample/noise and active loss vs original two-pass implementation; both use fixed-horizon Action reduction"})
            del sample, reference, staged
            # DataLoader workers fork later. Never let them inherit open PyAV
            # handles whose file offsets/decoder state were used by this check.
            self.train_dataset.lerobot_dataset.close()
            self._set_dit_only_train_mode()
        do_hash = bool(self.cfg.staged.audit_hashes) and self.accelerator.is_main_process
        before = hash_modules(model) if do_hash else None
        start_step = self.global_step
        if self.accelerator.is_main_process:
            initial_audit = {
                "stage": self.stage, "start_step": start_step, "hashes": before,
                "initialization": self.initialization_precision,
                "trainable_dtypes": dict(Counter(str(p.dtype) for p in model.parameters() if p.requires_grad))}
            write_json(Path(self.output_dir) / "initial_audit.json", initial_audit)
            write_json(Path(self.output_dir) / f"initial_audit_step_{start_step:06d}.json", initial_audit)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self._last_boundary = time.perf_counter()
        failure = None
        try:
            super().train()
        except Exception as exc:
            failure = repr(exc)
            raise
        finally:
            # Avoid hashing a failed/OOM device; retain partial resource evidence.
            after = hash_modules(model) if do_hash and failure is None else None
            unchanged = {k: before[k] == after[k] for k in before} if before and after else None
            if unchanged:
                frozen = ("video_base", "proprio", "vae", "action" if self.stage == "video" else "video_lora")
                assert all(unchanged[k] for k in frozen), ("Frozen weights changed", unchanged)
            steady = self.timings[int(self.cfg.staged.profile_warmup_steps):]
            report = {"completed": self.global_step == self.max_steps and failure is None,
                      "subtask_contract": OmegaConf.to_container(self.cfg.subtask_contract, resolve=True),
                      "stage": self.stage, "start_step": start_step, "end_step": self.global_step,
                      "error": failure, "world_size": self.accelerator.num_processes,
                      "batch_size_per_device": self.batch_size,
                      "gradient_accumulation_steps": self.gradient_accumulation_steps,
                      "gradient_audit": self.gradient_audit, "optimizer_audit": self.optimizer_audit,
                      "update_audit": self.update_audit, "module_hashes_before": before,
                      "module_hashes_after": after, "module_bitwise_unchanged": unchanged,
                      "peak_allocated_gib": max((x["peak_allocated_gib"] for x in self.timings), default=0),
                      "peak_reserved_gib": max((x["peak_reserved_gib"] for x in self.timings), default=0),
                      "measured_steps": len(steady),
                      "mean_seconds_per_step": statistics.mean(x["seconds"] for x in steady) if steady else None,
                      "timing_excludes": "model startup, parameter hashing, checkpoint save"}
            if self.accelerator.is_main_process:
                write_json(Path(self.output_dir) / "training_audit.json", report)
                write_json(Path(self.output_dir) / f"training_audit_{start_step:06d}_{self.global_step:06d}.json", report)
                print("[staged-audit] " + json.dumps(report), flush=True)


def install():
    # Process-local hooks only: old launchers and shared source remain untouched.
    import longwam.trainer as module
    video_lora.scheme_b_parameter_groups = parameter_groups
    module.Wan22Trainer = StageTrainer
