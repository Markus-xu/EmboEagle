# Reproducibility Guide

This repository provides the EmboEagle closed-loop controller, 3D-memory geometric recovery tools, adaptive invocation gate runtime, Long-WAM `action-30k` loader, RMBench fixed evaluation protocol (9 tasks × 100 fixed seeds), and Section 4.3 WAM training recipes. Raw demonstration trajectories, scene snapshots, training normalization statistics, and experimental VLM prompts are kept external.

## External Resources Required for Exact Reproduction

1. **VLM prompt bundle**: Loaded from outside the repository via `EMBOEAGLE_PROMPTS_FILE`; see [External Prompt Interface](PRIVATE_PROMPTS.md) for the schema and required keys.
2. **RMBench Long-WAM `action-30k` weights & normalization stats**: Requires a matched pair of `step_030000.pt` and `dataset_stats.json`. Point `normalization` in `configs/paths.local.json` to the stats file generated from the same training split—do not substitute zero vectors, stats from another model, or test-time estimates. Network architecture and preprocessing settings are stored in `configs/longwam/config.yaml`.
   - Pretrained `action-30k` checkpoints are not bundled here; you can train a matching executor from scratch using the [Section 4.3 WAM training guide](../training/wam/README.md). Generic RoboTwin checkpoints are not drop-in replacements for this subtask-conditioned model.
   - On load, `adapters/action_model_loader.py` verifies `step=30000`, `staged_training.stage=action`, `combined_step=40000`, and `completed=true`, and checks FP32 action and LoRA tensors individually. Mismatched checkpoints fail fast.
3. **Adaptive invocation gate bundle (`rmbench_gate.npz`)**: Required only for `--monitor-mode adaptive`. Fixed-interval baselines (`fixed32`, `fixed64`) run without it.

## Installing External Components

EmboEagle uses Python 3.11 (recommended for simulation), NVIDIA CUDA/Vulkan, and FFmpeg, with separate virtual environments for the policy/simulator and the perception server. `requirements-policy.txt` lists the pinned Python packages used in our policy environment (GPU drivers and CUDA toolkits must match your machine).

### 1. Policy & Simulation Environment

Clone external repositories into `external/` (gitignored) from the EmboEagle root:

```bash
mkdir -p external
git clone --filter=blob:none --sparse https://github.com/NVlabs/LongLive.git external/LongLive
git -C external/LongLive sparse-checkout set Long-WAM
git clone https://github.com/RoboTwin-Platform/RMBench.git external/RMBench
git clone https://github.com/NVlabs/GraspGen.git external/GraspGen
git clone https://github.com/facebookresearch/sam3.git external/sam3

python3.11 -m venv .venv-policy
source .venv-policy/bin/activate
pip install -r requirements-policy.txt
pip install --no-deps -e external/LongLive/Long-WAM
pip install -e '.[dev]' -c requirements-policy.txt
```

`Long-WAM` is installed with `--no-deps` so its upstream pins do not overwrite `numpy==1.26.4` or SAPIEN dependencies. EmboEagle imports `longwam.inference`, `runtime.robotwin.RobotWinInference`, and `models.wan22.video_lora.inject_video_lora`; pin a compatible `Long-WAM` commit if upstream APIs change. For training setup, base Wan2.2/IDM weights, and the training patch, see [`training/wam/README.md`](../training/wam/README.md).

### 2. RMBench Assets

Download the simulation assets following the [RMBench asset guide](https://github.com/RoboTwin-Platform/RMBench#2-download-assets). You will need:

- `objects/`
- `background_texture/`
- ALOHA embodiment assets: `urdf/`, `srdf/`, and `meshes/`

Set `rmbench_source` in `configs/paths.local.json` to your local `external/RMBench` checkout. Record the RMBench commit and asset versions when reporting benchmark numbers.

### 3. Perception Environment (GraspGen & SAM 3)

In a separate perception virtual environment (`.venv-perception`), follow the upstream instructions for [GraspGen](https://github.com/NVlabs/GraspGen) (including native CUDA extensions and Franka Panda generator/discriminator weights) and [SAM 3](https://github.com/facebookresearch/sam3) (weights and dependencies).

- Set `graspgen_source` and `sam3_source` in `configs/paths.local.json` to your local checkouts; the launcher adds both to `PYTHONPATH`.
- Set `sam3_bpe` to the official SAM 3 BPE vocabulary file (passed via `SAM3_BPE_PATH`).
- Install this package along with `fastapi`, `uvicorn`, `python-multipart`, and `omegaconf` in the perception environment.

## Configuration, Checks & Execution

Copy the example path config and fill in your local paths (relative paths resolve from the repository root; `configs/paths.local.json` is gitignored):

```bash
cp configs/paths.example.json configs/paths.local.json
```

Run the pre-flight checks in the policy environment (none of these load model weights or launch SAPIEN):

```bash
python tools/check_environment.py
python tools/link_external_assets.py
python tools/configure_perception.py
python tools/prepare_evaluation.py --out runs/fixed900
```

`check_environment.py` reports any missing paths or Python modules and exits non-zero until everything required for the selected monitor mode is present.

### Terminal 1: Perception Server

```bash
bash tools/run_standard_tools.sh
```

### Terminal 2: VLM Bridge Worker

VLM supervision communicates over a file bridge where each request expects a matching response. You can submit responses programmatically via `tools/vlm_bridge.py` (`reply(run, answer)`) or run the OpenAI-compatible vision worker:

```bash
export EMBOEAGLE_PROMPTS_FILE="/path/outside/repo/prompts.json"
export EMBOEAGLE_VLM_BASE_URL="https://your-provider.example/v1"
export EMBOEAGLE_VLM_MODEL="your-vision-model"
read -rs -p 'VLM API key: ' EMBOEAGLE_VLM_API_KEY
export EMBOEAGLE_VLM_API_KEY
python tools/serve_vlm.py --run-dir runs/fixed900
```

The endpoint must support `image_url` inputs and JSON output (pass `--token-field max_tokens` or `--no-json-mode` if required by your provider). The worker makes a single API call per request and validates the response against the monitor schema without silent retries or auto-repair. If an API call fails or returns an invalid payload, the worker exits while the controller stays paused so the interrupted episode can be inspected rather than counted as completed.

### Terminal 3: Policy Evaluation & Auditing

```bash
bash tools/run_evaluation.sh --run-dir runs/fixed900
python tools/audit_results.py runs/fixed900 --output runs/fixed900/audit.json
```

Use `--resume` to skip completed episodes; interrupted episodes are never silently re-run.

## Evaluation Protocol & Adaptive Gate

- **Fixed benchmark**: 9 tasks × 100 fixed seeds (900 episodes), 32-step action chunks, locked instructions, task configs, and native step budgets. Seeds are never resampled, and hidden simulator state is never used to select actions.
- **Adaptive VLM gate (`--monitor-mode adaptive`)**: At chunk boundaries within the same subtask, the gate computes the last-layer Action Expert token delta (1024-d) and pairs it with the cached subtask text embedding (512-d) inside a lightweight MLP. The VLM is invoked when the raw logit reaches `-4.7053` (exact threshold in `tools/invocation_gate.py`), or whenever latent features are unavailable. Episode initialization and post-tool verification always bypass gating and require a valid VLM decision before policy execution resumes.
- **Gate bundle format**: The external `gate_bundle` NPZ stores `texts` and `vectors`, preprocessing parameters (`*_cols`, `*_mean`, `*_std`, `selected`, `post_mean`, `post_std`), and MLP weights/biases (`net.0`, `net.3`).
- **Logging & metrics**: Each episode writes boundary decisions to `skip_call_gate.jsonl`. `audit_results.py` reports total calls by stage as well as mean routine monitoring calls per successful episode (excluding initialization, standalone replanning, and post-tool verification).

When comparing or reporting results, record the VLM model/version, sampling parameters, GPU driver/CUDA version, and RMBench revision/asset version, as each can affect rollout outcomes.
