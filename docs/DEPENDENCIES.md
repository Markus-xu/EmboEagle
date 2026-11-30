# Dependencies & Local Configuration

EmboEagle separates in-repo orchestration, evaluation, and training code from external model repositories, checkpoints, and simulator assets.

| Component | Included in Repository | Configured Externally |
|---|---|---|
| **Long-WAM** | Exact checkpoint loader, network/preprocessing config, and policy adapter | `Long-WAM` source, base video/text models, matched `action-30k` weights and normalization stats |
| **RMBench** | Fixed seeds, episode protocol, and per-task evaluation configs | Upstream `RMBench` checkout (`rmbench_source`), `objects/`, `background_texture/`, and ALOHA `urdf/`, `srdf/`, `meshes/` |
| **SAPIEN / CUDA** | Simulation and native control interfaces | SAPIEN `3.0.0b1`, CUDA, Vulkan rendering libraries, and GPU drivers |
| **SAM 3 / GraspGen** | Perception server/client interfaces and gripper config | Upstream sources (`sam3_source`, `graspgen_source`), weights, native extensions, and perception Python env |
| **MPlib** | Optional kinematics/runtime dependency in simulation env | Python package and native libraries |

## Path Configuration

Local paths live in `configs/paths.local.json` (gitignored), or at any path specified via `EMBOEAGLE_PATHS_CONFIG`:

- Use `additional_pythonpath` and `additional_perception_pythonpath` to add extra import roots for already-installed packages.
- Launcher scripts prioritize modules from this repository.
- If your host requires custom graphics or CUDA exports (for example `VK_ICD_FILENAMES`), point `EMBOEAGLE_ENV_SCRIPT` to a local shell script.

For full installation steps, pinned package versions, and external resource requirements, see the [Reproducibility Guide](REPRODUCIBILITY.md).

## Runtime Notes

- **Checkpoint verification**: The Long-WAM loader validates `step=30000` (action stage) and `combined_step=40000`, checking action and LoRA tensors one by one on load.
- **Split Python environments**: The policy/simulation runner and the perception service can use separate virtual environments. The perception server listens on `http://127.0.0.1:18003` by default.
- **Motion planning**: CuRobo is optional. The fixed RMBench evaluation executes via joint-position (`qpos`) and geometric recovery interfaces without invoking an expert-filtering planner.

## Helper Scripts

- `tools/link_external_assets.py` creates symlinks to external RMBench simulation assets without copying weights or modifying upstream files.
- `tools/configure_perception.py` generates the local GraspGen gripper configuration (`configs/graspgen.local.yml`).
