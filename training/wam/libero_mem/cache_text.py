"""Cache frozen Wan T5 embeddings only; no optimizer or training is created."""
import argparse
import json
from pathlib import Path

import torch

from prepare import DEFAULT_ROOT, save_json, sha256


def cache_text(root):
    from longwam.paths import setup_model_paths
    from longwam.datasets.lerobot.robot_video_dataset import get_text_cache_path
    from longwam.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
    from longwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer
    setup_model_paths()
    prompts = json.loads((root / 'prompts.json').read_text())
    cache = root / 'text_cache'
    cache.mkdir(exist_ok=True)
    _, text_cfg, _, tok_cfg = _resolve_configs(model_id='Wan-AI/Wan2.2-TI2V-5B', tokenizer_model_id='Wan-AI/Wan2.1-T2V-1.3B', redirect_common_files=False)
    text_cfg.download_if_necessary()
    tok_cfg.download_if_necessary()
    tokenizer = HuggingfaceTokenizer(name=tok_cfg.path, seq_len=128, clean='whitespace')
    tokenized, records, missing = [], [], []
    for row in prompts:
        ids, mask = tokenizer([row['prompt']], return_mask=True, add_special_tokens=True)
        if bool(mask.all()):
            raise ValueError(f"Prompt {row['prompt_id']} reaches the 128-token limit: {row['prompt']}")
        path = Path(get_text_cache_path(cache, row['prompt'], 128))
        tokenized.append((ids, mask))
        records.append(dict(prompt_id=row['prompt_id'], tokens=int(mask.sum()), path=str(path.relative_to(root))))
        if not path.exists():
            missing.append(row['prompt_id'])
    if missing:
        encoder = _load_registered_model(text_cfg.path, 'wan_video_text_encoder', torch_dtype=torch.bfloat16, device='cuda').eval()
        with torch.inference_mode():
            for index, pid in enumerate(missing):
                ids, mask = tokenized[pid]
                mask = mask.to('cuda', dtype=torch.bool)
                context = encoder(ids.to('cuda'), mask)[0].cpu().to(torch.bfloat16).contiguous()
                path = root / records[pid]['path']
                temp = path.with_suffix('.tmp')
                torch.save(dict(context=context, mask=mask[0].cpu()), temp)
                temp.replace(path)
                if (index + 1) % 20 == 0 or index + 1 == len(missing):
                    print(f'Cached {index+1}/{len(missing)} prompts', flush=True)
        del encoder
    for row in records:
        path = root / row['path']
        item = torch.load(path, weights_only=True, map_location='cpu')
        assert item['context'].shape == (128, 4096) and item['context'].dtype == torch.bfloat16
        assert item['mask'].shape == (128,) and int(item['mask'].sum()) == row['tokens']
        assert torch.isfinite(item['context']).all()
        row['sha256'] = sha256(path)
    report = dict(encoder='frozen Wan T5', context_length=128, prompts=len(records),
                  max_tokens=max(r['tokens'] for r in records), min_tokens=min(r['tokens'] for r in records),
                  no_prompt_truncated=True, training_started=False, records=records)
    save_json(root / 'text_cache_audit.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'records'}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT / 'longwam_full_instruction_subtask_v1')
    cache_text(parser.parse_args().root)
