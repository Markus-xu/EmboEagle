"""Run exactly one stage, using the existing dataset/sampler/runtime."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir
from longwam.paths import repository_root
from longwam.utils.config_resolvers import register_default_resolvers

HERE = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def experiment_contract(cfg):
    return {"dataset": OmegaConf.to_container(cfg.experiment, resolve=True),
            "action_loss": OmegaConf.to_container(cfg.action_loss, resolve=True)}


def config(stage, overrides=()):
    register_default_resolvers()
    with initialize_config_dir(config_dir=str(repository_root() / "configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=["data=rmbench", "model=long_wam"])
    OmegaConf.set_struct(cfg, False)
    cfg = OmegaConf.merge(cfg, OmegaConf.load(HERE / "base.yaml"))
    artifacts = Path(os.environ["RMBENCH_ARTIFACTS"])
    calibration = json.loads((artifacts / "action_loss_calibration.json").read_text())
    manifest = json.loads((artifacts / "split.json").read_text())
    metadata = {"experiment": {
        "name": "nine_tasks_fixed_action_loss", "tasks": list(manifest["task_names"].values()),
        "excluded_tasks": manifest["excluded_tasks"], "train_episodes": 405, "val_episodes": 45,
        "train_windows": 251083, "val_windows": 26267, "active_subtasks": 37,
        "split_sha256": calibration["split_sha256"],
        "normalization_sha256": calibration["normalization_sha256"],
        "calibration_sha256": sha256(artifacts / "action_loss_calibration.json")},
        "action_loss": {"correction": calibration["correction"]}}
    cfg = OmegaConf.merge(cfg, OmegaConf.load(HERE / "config_common.yaml"), metadata,
                          OmegaConf.load(HERE / f"config_{stage}.yaml"),
                          OmegaConf.from_dotlist(list(overrides)))
    OmegaConf.resolve(cfg)
    return cfg


def validate(cfg, world_size):
    from longwam.training_contract import check_training_contract
    contract = check_training_contract(cfg, world_size=world_size)
    stage = str(cfg.staged.stage)
    assert stage in ("video", "action") and cfg.finetune.stage == stage
    assert cfg.finetune.freeze_proprio and cfg.finetune.parameter_dtype == "float32"
    assert cfg.mixed_precision == "bf16" and not cfg.model.longwam_joint_denoise
    assert cfg.model.longwam_imagine_sigma == 0.9 and cfg.model.longwam_num_imagine_frames == 2
    assert cfg.finetune.video_lora.rank == 32 and cfg.finetune.video_lora.alpha == 32
    assert (cfg.model.loss.lambda_video, cfg.model.loss.lambda_action) == (
        (1.0, 0.0) if stage == "video" else (0.0, 1.0))
    assert cfg.checkpoint_keep_last is None
    assert type(cfg.milestone_weights_keep) is int and cfg.milestone_weights_keep > 0
    assert cfg.model.load_text_encoder is False
    artifacts = Path(os.environ["RMBENCH_ARTIFACTS"])
    calibration = json.loads((artifacts / "action_loss_calibration.json").read_text())
    assert len(cfg.experiment.tasks) == 9 and "place_block_mat" not in cfg.experiment.tasks
    assert cfg.sampler.strategy == "dataset_uniform"
    for split in ("train", "val"):
        data = cfg.data[split]
        assert Path(data.manifest_path) == artifacts / "split.json"
        assert Path(data.pretrained_norm_stats) == artifacts / "dataset_stats.json"
        assert not data.skip_padding_as_possible and data.get("global_sample_stride", 1) == 1
    assert sha256(artifacts / "split.json") == cfg.experiment.split_sha256 == calibration["split_sha256"]
    assert sha256(artifacts / "dataset_stats.json") == cfg.experiment.normalization_sha256 == calibration["normalization_sha256"]
    assert sha256(artifacts / "action_loss_calibration.json") == cfg.experiment.calibration_sha256
    assert cfg.action_loss.normalization == calibration["normalization"]
    assert cfg.action_loss.horizon == calibration["horizon"] == 32
    assert math.isfinite(cfg.action_loss.correction) and cfg.action_loss.correction == calibration["correction"]
    contract.update(stage=stage, update_dtype="float32", compute_dtype="bfloat16", proprio="frozen")
    return contract


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("video", "action"), required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = config(args.stage, args.overrides)
    contract = validate(cfg, int(os.environ.get("WORLD_SIZE", "1")))
    if args.dry_run:
        print(json.dumps({"contract": contract, "resume": cfg.resume,
                          "experiment": experiment_contract(cfg),
                          "output_dir": cfg.output_dir, "max_steps": cfg.max_steps,
                          "checkpoint_policy": {key: cfg[key] for key in (
                              "save_every", "save_state_every", "milestone_weights_keep",
                              "latest_states_keep", "save_final_state", "save_final_weights")}}, indent=2))
        return
    from accelerate import PartialState
    import torch.distributed as dist
    state = PartialState()
    output = Path(cfg.output_dir)
    error = [None]
    if state.is_main_process:
        try:
            if Path(str(cfg.resume)).is_dir():
                if not (Path(cfg.resume) / ".resume-complete").is_file():
                    raise ValueError("Resume state has not been committed successfully")
                output.mkdir(parents=True, exist_ok=True)
            else:
                output.mkdir(parents=True, exist_ok=False)
        except Exception as exc:
            error[0] = repr(exc)
    if state.num_processes > 1:
        dist.broadcast_object_list(error, src=0)
    if error[0]:
        raise RuntimeError(error[0])
    state.wait_for_everyone()
    from stage_trainer import install
    install()
    from longwam.paths import setup_model_paths
    from longwam.runtime import run_training
    setup_model_paths()
    run_training(cfg)


if __name__ == "__main__":
    main()
