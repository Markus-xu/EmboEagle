# Boundary-aware WAM fine-tuning (Section 4.3)

These are the two-stage training recipes for the RMBench and LIBERO-Mem executors. Both start from an IDM checkpoint, train rank-32 Video DiT LoRA for 10,000 steps, then freeze the video branch and train the full Action DiT for 30,000 steps. Each stage starts its own optimizer and cosine schedule. Trainable weights and AdamW state use FP32 with BF16 compute. The VAE, text encoder and proprioceptive encoder stay frozen.

| Setting | RMBench | LIBERO-Mem |
|---|---|---|
| Training split | 405 episodes, 45 validation | 864 episodes, 97 validation |
| Sampling | Uniform task quotas, uniform frame within task | Uniform task, episode, then frame |
| Policy condition | Active subtask | Global instruction, active subtask and stage progress |
| Horizon and history | 32 action steps, 48 past observation steps | 32 action steps, 48 past observation steps |
| Action loss correction | `1.1369` (exact in config/code) | `1.2256` (exact in config/code) |
| Video / action peak learning rates | 5e-5 / 1e-5 | 5e-5 / 1e-5 |
| Video / action warmup steps | 500 / 500 | 500 / 1,500 |
| Hardware and batch | 4 H100 80 GB, 8 samples per GPU | 4 H100 80 GB, 8 samples per GPU |

## Find the paper implementation

- **Window sampling.** RMBench builds contiguous intervals from the source frame labels. LIBERO-Mem uses evaluator completion events and task definitions to label phases. Both retain cross-stage visual history, supervise actions strictly before the phase endpoint, and allow the completion observation when available. [RMBench dataset](rmbench/rmbench_multitask_subtasks.py) · [LIBERO-Mem window indices](libero_mem/annotations.py) · [LIBERO-Mem dataset](libero_mem/dataset.py)
- **Equation (7).** Each recipe computes the squared error in FP32, averages over action dimensions, sums only valid steps and multiplies by the training-set correction divided by 32. Diffusion timestep weighting is applied per sample before taking the batch mean. [RMBench calibration](rmbench/prepare.py) · [RMBench loss](rmbench/action_loss.py) · [LIBERO-Mem calibration](libero_mem/check_data.py) · [LIBERO-Mem loss](libero_mem/action_loss.py)
- **Stage transition.** The video stage optimizes the future latent objective. The action stage loads the completed video checkpoint and uses frozen video features for action flow matching. The two trainers retain their original checkpoint and validation logic. [RMBench model](rmbench/stage_model.py) · [RMBench trainer](rmbench/stage_trainer.py) · [LIBERO-Mem model](libero_mem/stage_model.py) · [LIBERO-Mem trainer](libero_mem/stage_trainer.py)

To check the loss and padding gradients on CPU, run `python training/wam/check_loss.py` from the EmboEagle root with PyTorch installed.

## Prepare the training environment

Use a dedicated editable Long-WAM checkout. The patch recovers the original experiment's five Long-WAM changes from the recorded upstream revision, including the RMBench dataset/config, video LoRA, checkpoint handling and distributed training path. Commands below start at the EmboEagle root.

```bash
export WAM_RECIPE="$PWD/training/wam"
git clone https://github.com/NVlabs/LongLive.git external/LongLive-training
git -C external/LongLive-training checkout --detach c6a27e771e803b1c12ffa28b82ba69b42472020e
git -C external/LongLive-training apply --check "$WAM_RECIPE/longwam-training.patch"
git -C external/LongLive-training apply "$WAM_RECIPE/longwam-training.patch"
export LONGWAM_ROOT="$PWD/external/LongLive-training/Long-WAM"
python -m pip install -e "$LONGWAM_ROOT[train]"
```

Use a CUDA-enabled Long-WAM training environment. Install the upstream training dependencies and the HDF5, PyArrow and PyAV readers. Set `PYTHON` if the training interpreter differs from the active `python`. Set these paths to absolute locations on your machine.

```bash
export LONGWAM_CHECKPOINT_ROOT=/path/to/idm-checkpoints
export LONGWAM_MODEL_ROOT=/path/to/wan-models
```

The checkpoint root contains `robotwin2_idm/model.pt` for RMBench and `libero_idm/{model.pt,config.yaml,dataset_stats.json}` for LIBERO-Mem. Prepare the Wan2.2-TI2V-5B VAE and frozen T5 assets and the Wan2.1-T2V-1.3B tokenizer using Long-WAM's model setup. [Long-WAM](https://github.com/NVlabs/LongLive/tree/c6a27e771e803b1c12ffa28b82ba69b42472020e/Long-WAM) · [RoboTwin2.0-IDM](https://huggingface.co/Efficient-Large-Model/Long-WAM-RoboTwin2.0-IDM) · [LIBERO-IDM](https://huggingface.co/Efficient-Large-Model/Long-WAM-LIBERO-IDM)

## RMBench

Use the full ten-task SimpleMemVLA RMBench LeRobot v3 export at revision `270e20a97e4bf2a78191058d869d05b6bbd2b2dd`. Preparation reconstructs the seeded episode split, excludes `place_block_mat`, computes statistics and the loss correction on the nine-task training split, and caches the 37 active subtask embeddings. [RMBench training data](https://huggingface.co/datasets/yinchenghust/rmbench_lerobot)

```bash
export RMBENCH_DATA_ROOT=/path/to/rmbench_lerobot
export RMBENCH_ARTIFACTS=/path/to/prepared/rmbench
export WAM_OUTPUT=/path/to/new-run/rmbench
bash "$WAM_RECIPE/run.sh" rmbench prepare
bash "$WAM_RECIPE/run.sh" rmbench check
bash "$WAM_RECIPE/run.sh" rmbench dry-run
bash "$WAM_RECIPE/run.sh" rmbench train
```

## LIBERO-Mem

Place the ten demonstration HDF5 files and `metainfo.json` under `LIBEROMEM_DATA_ROOT`. Preparation writes the baseline episode split in `longwam_full_instruction_v1/` beneath that directory. It then derives subtask annotations, checks every phase boundary, and caches the text embeddings. The normalizer comes from the released LIBERO-IDM checkpoint. Public data file hashes and the task-definition revision are recorded alongside the recipe. [LIBERO-Mem data](https://huggingface.co/datasets/libero-mem/LIBERO-Mem/tree/6df130c05b82e09294fa9534e84a069687b72d33) · [Data identities](libero_mem/source_assets.json) · [Task source identities](libero_mem/task_sources.json)

```bash
git clone https://github.com/libero-mem/libero-mem.git external/libero-mem-training
git -C external/libero-mem-training checkout --detach 0eee0defa4024e51511b6e15a79f30e9620209de
export LIBEROMEM_TASK_SOURCE="$PWD/external/libero-mem-training"
export LIBEROMEM_DATA_ROOT=/path/to/LIBERO-Mem-data
export LIBEROMEM_ARTIFACTS=/path/to/prepared/libero_mem
export WAM_OUTPUT=/path/to/new-run/libero_mem
bash "$WAM_RECIPE/run.sh" libero_mem prepare
bash "$WAM_RECIPE/run.sh" libero_mem check
bash "$WAM_RECIPE/run.sh" libero_mem dry-run
bash "$WAM_RECIPE/run.sh" libero_mem train
```

Both datasets need the frozen text encoder during initial cache preparation. After preparation, `dry-run` composes and checks both stage configurations without starting training. `train video` and `train action` select a single stage. Action initialization reads `$WAM_OUTPUT/video/checkpoints/weights/step_010000.pt`; the final combined weights are written to `$WAM_OUTPUT/action/checkpoints/weights/step_030000.pt`. For the existing RMBench evaluation loader, configure this final checkpoint and the `dataset_stats.json` from the same RMBench preparation. Closed-loop evaluation additionally uses the resources listed in the [reproducibility guide](../../docs/REPRODUCIBILITY.md).
