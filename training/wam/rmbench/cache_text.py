"""Build frozen Wan T5 caches for the selected training instructions."""
from pathlib import Path


def cache_text(tasks, out):
    import torch
    from longwam.paths import setup_model_paths
    from longwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT, get_text_cache_path
    from longwam.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
    from longwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer
    setup_model_paths()
    cache = out / "text_cache"
    cache.mkdir(exist_ok=True)
    prompts = [DEFAULT_PROMPT.format(task=tasks[k]) for k in sorted(tasks)]
    missing = []
    for prompt in prompts:
        path = Path(get_text_cache_path(cache, prompt, 128))
        if path.exists():
            item = torch.load(path, weights_only=True)
            if item["context"].shape != (128, 4096) or item["mask"].shape != (128,) or not torch.isfinite(item["context"]).all():
                raise ValueError(f"Invalid text cache: {path}")
        else:
            missing.append(prompt)
    if not missing:
        print("All requested text embeddings are present", flush=True)
        return
    _, text_cfg, _, tok_cfg = _resolve_configs(model_id="Wan-AI/Wan2.2-TI2V-5B", tokenizer_model_id="Wan-AI/Wan2.1-T2V-1.3B", redirect_common_files=False)
    text_cfg.download_if_necessary()
    tok_cfg.download_if_necessary()
    encoder = _load_registered_model(text_cfg.path, "wan_video_text_encoder", torch_dtype=torch.bfloat16, device="cuda").eval()
    tokenizer = HuggingfaceTokenizer(name=tok_cfg.path, seq_len=128, clean="whitespace")
    with torch.inference_mode():
        for prompt in missing:
            ids, mask = tokenizer([prompt], return_mask=True, add_special_tokens=True)
            mask = mask.to("cuda", dtype=torch.bool)
            context = encoder(ids.to("cuda"), mask)[0].cpu().to(torch.bfloat16).contiguous()
            if bool(mask.all()):
                raise ValueError("Task prompt reaches the 128-token limit; inspect truncation")
            path = Path(get_text_cache_path(cache, prompt, 128))
            temp = path.with_suffix(".tmp")
            torch.save({"context": context, "mask": mask[0].cpu()}, temp)
            temp.replace(path)
            print("Cached:", prompt, flush=True)


