"""Released LIBERO architecture with the isolated full-task + subtask recipe."""
import argparse
import json
import os
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from longwam.inference import load_run_config
from longwam.paths import repository_root, setup_model_paths
from longwam.training_contract import check_training_contract
from longwam.utils.config_resolvers import register_default_resolvers

HERE = Path(__file__).resolve().parent


def config(stage, overrides=()):
    register_default_resolvers()
    with initialize_config_dir(config_dir=str(repository_root()/"configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=["data=libero", "model=long_wam"])
    OmegaConf.set_struct(cfg, False)
    released = load_run_config(Path(os.environ["LONGWAM_CHECKPOINT_ROOT"])/"libero_idm/config.yaml")
    cfg.model = OmegaConf.merge(cfg.model, released.model)
    cfg = OmegaConf.merge(cfg, OmegaConf.load(HERE/"config_common.yaml"), OmegaConf.load(HERE/f"config_{stage}.yaml"))
    from check_data import training_contract
    contract = training_contract(Path(os.environ['LIBEROMEM_ARTIFACTS']))
    cfg.subtask_contract = contract
    cfg.fixed_action_loss = contract['action_loss']
    for image in cfg.data.train.shape_meta.images:
        image.raw_shape = [3,256,256]
    cfg.data.val = OmegaConf.create(OmegaConf.to_container(cfg.data.train, resolve=False))
    cfg.data.val.split = "val"
    cfg.data.val.is_training_set = False
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    OmegaConf.resolve(cfg)
    return cfg


def validate(cfg, world):
    report = check_training_contract(cfg, world_size=world)
    assert cfg.finetune.freeze_proprio and cfg.finetune.parameter_dtype == "float32"
    assert cfg.mixed_precision == "bf16" and not cfg.model.longwam_joint_denoise
    assert cfg.model.proprio_dim == 8 and cfg.model.action_dit_config.action_dim == 7
    assert cfg.model.longwam_imagine_sigma == .9
    assert cfg.data.train.split == "train" and cfg.data.val.split == "val"
    assert cfg.data.train.get("override_instruction") is None
    assert cfg.data.train.processor.num_image_steps == 21
    assert cfg.data.val.processor.num_image_steps == 21
    assert cfg.finetune.video_lora.rank == cfg.finetune.video_lora.alpha == 32
    assert cfg.checkpoint_keep_last is None
    assert cfg.model.loss.lambda_video == (1 if cfg.staged.stage == "video" else 0)
    assert cfg.model.loss.lambda_action == (0 if cfg.staged.stage == "video" else 1)
    from check_data import training_contract
    expected = training_contract(Path(os.environ['LIBEROMEM_ARTIFACTS']))
    assert OmegaConf.to_container(cfg.subtask_contract, resolve=True) == expected
    assert OmegaConf.to_container(cfg.fixed_action_loss, resolve=True) == expected['action_loss']
    assert cfg.sampler.strategy == 'hierarchical' and cfg.sampler.domain_weights is None
    assert dict(cfg.sampler.domain_strategies) == {str(i):'group_uniform' for i in range(1, 11)}
    if int(cfg.batch_size)*world < 10:
        raise ValueError('The hierarchical sampler needs >=10 samples per global micro-batch; use batch=16 for a one-GPU smoke, or four GPUs with batch=8')
    for split in ('train', 'val'):
        data = cfg.data[split]
        assert Path(data.manifest_path) == Path(os.environ['LIBEROMEM_ARTIFACTS'])/'manifest.json'
        assert not data.skip_padding_as_possible and data.fail_on_sample_error
        assert data.global_sample_stride == 1 and data.val_set_proportion == 0
        assert data.decode_only_sampled_video_frames and data.get('override_instruction') is None
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["video","action"], required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("overrides", nargs="*")
    args = p.parse_args()
    cfg = config(args.stage, args.overrides)
    report = validate(cfg, int(os.environ.get("WORLD_SIZE","1")))
    if args.dry_run:
        print(json.dumps(dict(contract=report, resume=cfg.resume, output=cfg.output_dir,
                             keep_steps=list(cfg.staged.keep_weight_steps),
                             subtask_contract=OmegaConf.to_container(cfg.subtask_contract)),indent=2))
        return
    from accelerate import PartialState
    import torch.distributed as dist
    state = PartialState()
    error = [None]
    if state.is_main_process:
        try:
            out = Path(cfg.output_dir)
            if Path(cfg.resume).is_dir():
                assert (Path(cfg.resume)/".resume-complete").is_file()
                out.mkdir(parents=True, exist_ok=True)
            else:
                out.mkdir(parents=True, exist_ok=False)
        except Exception as exc:
            error[0] = repr(exc)
    if state.num_processes > 1:
        dist.broadcast_object_list(error, src=0)
    if error[0]:
        raise RuntimeError(error[0])
    state.wait_for_everyone()
    from stage_trainer import install
    install()
    setup_model_paths()
    from longwam.runtime import run_training
    run_training(cfg)


if __name__ == "__main__":
    main()
