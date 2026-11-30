EmboEagle RMBench public evaluation protocol

9 tasks, 100 fixed seeds per task. Scenes are reconstructed from the fixed seeds using an external RMBench checkout (`rmbench_source` in configs/paths.local.json) and each `tasks/<task>/config.json`.
Full instructions and native control-step limits are defined in `episodes.jsonl`. Do not replace seeds or refilter unsuccessful policy episodes.
Only public task templates, fixed seeds, and environment parameters are included; raw trajectories, scene snapshots, and training normalization data are excluded.
Simulator assets and matched policy weights/statistics must be installed separately.
