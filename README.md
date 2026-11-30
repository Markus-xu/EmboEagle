<div align="center">

# EmboEagle: An Efficient Agentic Embodied Framework for Long-horizon Robotic Manipulation

[![arXiv](https://img.shields.io/badge/arXiv-2611.31173-b31b1b.svg)](https://arxiv.org/abs/2611.31173)
[![PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](https://arxiv.org/pdf/2611.31173)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Fan Xu**\*<sup>1</sup>, **Zhongtao Wang**\*<sup>2</sup>, **Hao Wu**<sup>3</sup>, **Yitong Zhu**<sup>4</sup>, **Wenzhuo Ma**<sup>1</sup>, **Long Li**<sup>5</sup>, **Zhuohao Li**<sup>1</sup>, **Zhisheng Chen**<sup>6</sup>, **Rui Su**<sup>1</sup>, **Kun Wang**<sup>6</sup>, **Xian Wu**<sup>†7</sup>, **Wanli Ouyang**<sup>†1,8</sup>

<sup>1</sup>Shenzhen Loop Area Institute, <sup>2</sup>Sichuan University, <sup>3</sup>Tsinghua University, <sup>4</sup>HKUST (Guangzhou), <sup>5</sup>Griffith University, <sup>6</sup>Nanyang Technological University, <sup>7</sup>Tencent, <sup>8</sup>CUHK
<br>
<sub>* Equal contribution &nbsp;·&nbsp; † Corresponding author</sub>

</div>

---

## Overview

<p align="center">
  <a href="docs/figures/framework.png">
    <img src="docs/figures/framework.png" width="96%" alt="Overview of EmboEagle closed-loop control framework, execution timeline, and recovery skills">
  </a>
</p>

**Overview of EmboEagle (Figure 2 in the paper).** *Left:* A subtask-conditioned World-Action Model (WAM) executes the active subtask in 32-step action chunks, while a lightweight latent-space gate decides between chunks whether to invoke the Vision-Language Model (VLM). *Top right:* Routine chunks skip VLM supervision; detected failures trigger geometric recovery followed by mandatory visual verification. *Bottom right:* Latent-delta invocation gating and 3D-memory-guided recovery primitives.

**EmboEagle** is a closed-loop agentic framework for long-horizon robotic manipulation built around three components:

1. **Boundary-Aware Subtask-Conditioned WAM**: Two-stage flow-matching fine-tuning (Video DiT LoRA followed by full Action DiT training with a calibrated fixed-horizon loss) that predicts 32-step action chunks from 48 steps of visual history while maintaining cross-stage visual continuity.
2. **Latent-Space Adaptive VLM Gate**: A 197k-parameter MLP operating directly on the frozen Action Expert's pre-/post-chunk token transition ($\Delta f_t = f_t^+ - f_t^-$) and cached subtask embeddings ($e_t$), bypassing redundant VLM checks with no extra vision encoder while keeping initialization and post-repair verification mandatory.
3. **Decoupled VLM Orchestration & 3D-Memory Recovery**: Separates diagnostic status from discrete routing actions (`continue`, `update`, `recovery`, `assist`), backed by persistent 3D RGB-D memory (`refs`, `held`, `last_tool`) and nine parameterized geometric recovery primitives with immediate post-repair verification.

### Key Results

| Benchmark / Metric | EmboEagle (Ours) | Strongest Baseline / Reference | Improvement |
|---|---|---|---|
| **RMBench** (9 tasks, unified model) | **91.3%** | MaP-WAM (83.3%, per-task models) | **+8.0 pp** |
| **LIBERO-Mem** (10 tasks) | **90.6%** | ActMem-VLA (80.8%) | **+9.8 pp** |
| **VLM Call Efficiency** (RMBench) | **3.93 calls / success** | Dense 32-step monitoring (15.26 calls) | **−74.2% calls** |
| **End-to-End Speed** (RMBench, GPT-6-Astra) | **277 s** | 64-step VoLoAgent: 701 s (67% SR) | **2.5× faster (+25 pp)** |
| **Real-World Franka** (sorting / toasting) | **45% / 67%** | VoLoAgent: 32% / 51% | **+13 / +16 pp** |

### Paper-to-Code Map

| Paper Component | Key Files |
|---|---|
| **Boundary-Aware WAM Fine-Tuning (§4.3, Eq. 7)** | [`training/wam/`](training/wam/README.md), [`adapters/action_model_loader.py`](adapters/action_model_loader.py) |
| **Latent-Space Adaptive VLM Gate** | [`tools/invocation_gate.py`](tools/invocation_gate.py) |
| **Hierarchical Initial Planning & 4-Way Protocol** | [`emboeagle/initial_plan.py`](emboeagle/initial_plan.py), [`emboeagle/monitor_protocol.py`](emboeagle/monitor_protocol.py), [`skills/rmbench-initial-plan/SKILL.md`](skills/rmbench-initial-plan/SKILL.md) |
| **Closed-Loop Controller & 3D-Memory Recovery** | [`tools/controller.py`](tools/controller.py), [`tools/recovery_tools.py`](tools/recovery_tools.py), [`tools/geometry_tools.py`](tools/geometry_tools.py), [`tools/segmentation_guard.py`](tools/segmentation_guard.py) |
| **RMBench Fixed Evaluation Runner** | [`tools/prepare_evaluation.py`](tools/prepare_evaluation.py), [`tools/evaluate.py`](tools/evaluate.py), [`tools/audit_results.py`](tools/audit_results.py) |

---

## Repository Structure

| Path | Description |
|---|---|
| `emboeagle/` | Core orchestration strategies, monitor protocol, hierarchical initial-plan builder, VLM client, SAM 3 / GraspGen perception & 3D grounding |
| `tools/` | Closed-loop controller, geometric recovery tools, adaptive invocation gate, evaluation preparation, VLM bridge & auditing |
| `training/wam/` | Section 4.3 two-stage WAM fine-tuning recipes, boundary samplers, calibrated action loss, and Long-WAM patch (RMBench & LIBERO-Mem) |
| `skills/` | Initial-plan decomposition skill ([rmbench-initial-plan](skills/rmbench-initial-plan/SKILL.md)) |
| `adapters/` | RMBench environment adapters and exact FP32/BF16 Long-WAM `action-30k` checkpoint loader |
| `evaluation/` | Prewritten task annotation templates and catalog |
| `evaluation_sets/rmbench_fixed/` | Fixed seeds, full instructions, and per-task evaluation configs |
| `schemas/` | JSON schemas for VLM monitor responses and external prompt bundles |
| `configs/`, `scripts/` | Example configuration files and environment launcher scripts |
| `docs/` | Dependencies, reproducibility, VLM protocol, and external prompt interface documentation |
| `tests/` | Unit tests |

---

## Installation & Setup

* **Python**: `>= 3.10` (`3.11` recommended for the policy/simulation environment).
* External dependencies (`Long-WAM`, `RMBench` assets, `GraspGen`, `SAM 3`, SAPIEN 3 / CUDA) are installed separately; see [Dependencies](docs/DEPENDENCIES.md) and the [Reproducibility Guide](docs/REPRODUCIBILITY.md).

> [!NOTE]
> Pretrained `action-30k` weights and normalization stats, the adaptive gate bundle (`rmbench_gate.npz`), and experimental VLM prompt templates are configured externally rather than bundled in the repository. See [Reproducibility Guide](docs/REPRODUCIBILITY.md) for model setup (or retrain from scratch via [`training/wam/`](training/wam/README.md)) and [External Prompt Interface](docs/PRIVATE_PROMPTS.md) for the prompt bundle schema.

Copy `configs/paths.example.json` to `configs/paths.local.json` and fill in your local paths for checkpoints, external repositories, Python environments, and simulation assets (relative paths resolve from the repository root):

```bash
cp configs/paths.example.json configs/paths.local.json
pip install -e '.[dev]'
python tools/check_environment.py
python tools/link_external_assets.py
```

---

## Training (Section 4.3)

Boundary-aware two-stage WAM fine-tuning recipes (10k Video DiT LoRA + 30k full Action DiT with calibrated Eq. 7 action loss) for **RMBench** and **LIBERO-Mem** live in [`training/wam/`](training/wam/README.md):

```bash
# Quick CPU self-check for Eq. (7) fixed-horizon loss and masked gradients
python training/wam/check_loss.py

# Prepare data and launch two-stage training (configure env vars per training/wam/README.md first)
bash training/wam/run.sh rmbench prepare && bash training/wam/run.sh rmbench train
bash training/wam/run.sh libero_mem prepare && bash training/wam/run.sh libero_mem train
```

---

## Evaluation (RMBench)

Closed-loop evaluation runs three cooperating processes in separate terminals: the **perception service** (port `18003`), the **VLM bridge worker**, and the **policy evaluation runner**.

### 1. Prepare the fixed evaluation manifest

Generate the 900-episode manifest without loading models or launching simulation:

```bash
python tools/prepare_evaluation.py --out runs/fixed900
```

By default, `--monitor-mode adaptive` uses the external gate bundle at `gate_bundle`. Fixed-interval baselines can be prepared with `--monitor-mode fixed32` or `--monitor-mode fixed64`. To evaluate a subset of tasks or 1-based seed indices:

```bash
python tools/prepare_evaluation.py --out runs/selected --tasks swap_T press_button --count 5 --start-index 1
```

### 2. Start the perception service (Terminal 1)

```bash
source scripts/env.sh
"$EMBOEAGLE_PERCEPTION_PYTHON" tools/configure_perception.py
bash tools/run_standard_tools.sh
```

### 3. Start the VLM bridge worker (Terminal 2)

```bash
export EMBOEAGLE_PROMPTS_FILE="/path/outside/repo/prompts.json"
export EMBOEAGLE_VLM_BASE_URL="https://your-provider.example/v1"
export EMBOEAGLE_VLM_MODEL="your-vision-model"
read -rs -p 'VLM API key: ' EMBOEAGLE_VLM_API_KEY
export EMBOEAGLE_VLM_API_KEY
python tools/serve_vlm.py --run-dir runs/fixed900
```

At episode initialization, the [RMBench initial-plan skill](skills/rmbench-initial-plan/SKILL.md) builds a task tree rooted at the episode instruction: the VLM grounds intermediate objectives and ordered leaves in the initial views under the task's allowed annotation sequences, and the WAM executes the leaves in order. For a JSON-only vision endpoint, add `--initial-plan-json`. See [VLM Interface](docs/VLM_INTERFACE.md) and [External Prompt Interface](docs/PRIVATE_PROMPTS.md) for the full contracts.

### 4. Run closed-loop evaluation and audit results (Terminal 3)

```bash
bash tools/run_evaluation.sh --run-dir runs/fixed900
python tools/audit_results.py runs/fixed900 --output runs/fixed900/audit.json
```

Pass `--resume` to skip already-completed episodes (interrupted episodes require explicit inspection and are never silently re-run).

---

## Execution Protocol Summary

* **Chunkwise Control & Adaptive Gating**: Each action chunk spans 32 control steps. At regular chunk boundaries, the gate evaluates $\Delta f_t$ and the active subtask text embedding to decide whether to invoke the VLM; episode initialization and post-tool verification bypass gating with mandatory VLM checks.
* **Native Four-Way Routing**: VLM responses and internal controllers strictly use `status`, `action`, `update_mode`, `reason`, and `repair_plan`. Routing dispatches natively on `action` (`continue`, `update`, `recovery`, `assist`), while `status` (`ongoing`, `achieved`, `abnormal`) is descriptive only (see [VLM Interface](docs/VLM_INTERFACE.md)).
* **Memory-Guided Recovery**: Nine geometric primitives (`lift`, `home`, `bind`, `bind_reference`, `grasp_point`, `place_ref`, `place_point`, `release`, `press_point`) operate over 3D RGB-D references extracted at episode start (`refs` for `swap_T`, `cover_blocks`, `put_back_block`, and `blocks_ranking_try`), active per-arm gripper–object bindings (`held`), single-arm action masking, persistent held-object gripper closure, and recoverable SAM 3 empty-detection handling.
* **Fixed Protocol Integrity**: Seeds, full instructions, task configurations, and native step limits are fixed under `evaluation_sets/rmbench_fixed/`; final scores are determined solely by the simulator environment.

---

## Testing

```bash
python -m pytest -q tests
python training/wam/check_loss.py
```

---

## Citation

If you find EmboEagle useful in your research, please cite our paper:

```bibtex
@article{xu2026emboeagle,
  title={EmboEagle: An Efficient Agentic Embodied Framework for Long-horizon Robotic Manipulation},
  author={Xu, Fan and Wang, Zhongtao and Wu, Hao and Zhu, Yitong and Ma, Wenzhuo and Li, Long and Li, Zhuohao and Chen, Zhisheng and Su, Rui and Wang, Kun and Wu, Xian and Ouyang, Wanli},
  journal={arXiv preprint arXiv:2611.31173},
  year={2026}
}
```

---

## License & Acknowledgements

EmboEagle is released under the [Apache License 2.0](LICENSE). Third-party attributions, component licenses, and modification notices are documented in [NOTICE](NOTICE) and [LICENSES/](LICENSES/).

We thank the authors of [Long-WAM](https://github.com/NVlabs/LongLive/tree/main/Long-WAM), [RMBench](https://github.com/RoboTwin-Platform/RMBench), [VoLoAgent](https://github.com/NVlabs/VoLoAgent), [Spotter](https://github.com/zqc3117/Spotter), [GraspGen](https://github.com/NVlabs/GraspGen), and [SAM 3](https://github.com/facebookresearch/sam3) for making their code and benchmarks available. 
