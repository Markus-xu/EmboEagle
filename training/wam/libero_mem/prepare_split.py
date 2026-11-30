"""Audit source trajectories, seal an episode split and cache ten full prompts."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

import h5py
import numpy as np

from prepare import sha256

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["LIBEROMEM_DATA_ROOT"])
OUT = ROOT / "longwam_full_instruction_v1"
CHECKPOINT = Path(os.environ["LONGWAM_CHECKPOINT_ROOT"]) / "libero_idm"


def write_json(path, value):
    text = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f"Immutable artifact differs: {path}")
        return
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text)
    temp.replace(path)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "manifest.json").exists():
        manifest = json.loads((OUT / "manifest.json").read_text())
        check_sources(manifest)
        return manifest
    sources = json.loads((HERE / "source_assets.json").read_text())
    data_sources = [s for s in sources if s["kind"] == "datasets"]
    check_sources({"source": data_sources})
    print("Reading metadata (object annotations used only to audit success/instruction)", flush=True)
    meta = json.loads((ROOT / "metainfo.json").read_text())
    episodes, excluded, tasks = [], [], {}
    filenames = sorted(ROOT.glob("*.hdf5"), key=lambda p: int(re.search(r"SCENE1_(\d+)_", p.name)[1]))
    assert len(filenames) == 10
    for file in filenames:
        task_id = int(re.search(r"SCENE1_(\d+)_", file.name)[1])
        task_name = file.name.removesuffix("_demo.hdf5")
        task_meta = meta[task_name]
        with h5py.File(file, "r") as h5:
            for demo in sorted(h5["data"], key=lambda n: int(n.split("_")[-1])):
                if demo not in task_meta or not task_meta[demo]["success"]:
                    excluded.append(dict(file=file.name, demo=demo, reason="missing metadata or failed demonstration"))
                    continue
                record, group = task_meta[demo], h5[f"data/{demo}"]
                action = group["actions"][()]
                ee = group["obs/ee_states"][()]
                grip = group["obs/gripper_states"][()]
                n = len(action)
                assert n > 32 and action.shape == (n,7) and ee.shape == (n,6) and grip.shape == (n,2)
                assert all(np.isfinite(x).all() for x in (action,ee,grip))
                assert action[:,-1].min() >= -1.0001 and action[:,-1].max() <= 1.0001
                for camera in ("agentview_rgb", "eye_in_hand_rgb"):
                    assert group[f"obs/{camera}"].shape == (n,256,256,3)
                    assert group[f"obs/{camera}"].dtype == np.uint8
                assert len(record["exo_boxes"]) == n and len(record["ego_boxes"]) == n
                instruction = record["task_description"].strip()
                if task_id in tasks:
                    assert tasks[task_id] == instruction
                tasks[task_id] = instruction
                episodes.append(dict(episode_id=len(episodes), task_id=task_id,
                                     file=file.name, demo=demo, demo_id=int(demo.split("_")[-1]),
                                     length=n, instruction=instruction))
        print(f"AUDITED task={task_id} episodes={sum(e['task_id']==task_id for e in episodes)}", flush=True)
    del meta
    assert set(tasks) == set(range(1,11))
    rng = np.random.default_rng(42)
    counts = {}
    for task_id in sorted(tasks):
        rows = [e for e in episodes if e["task_id"] == task_id]
        assert len(rows) >= 20
        order = rng.permutation(len(rows))
        n_val = max(1, round(0.1 * len(rows)))
        val = set(order[:n_val].tolist())
        for i,e in enumerate(rows):
            e["split"] = "val" if i in val else "train"
        counts[task_id] = dict(train=len(rows)-n_val, val=n_val, total_frames=sum(e["length"] for e in rows))
    manifest = dict(version=1, seed=42, data_root=str(ROOT), source=data_sources,
                    split_protocol="Deterministic 90/10 successful episode holdout per task; not an official split",
                    condition="full instruction + P48 RGB + current 8D proprio; no subgoal or counter inputs",
                    action_conversion="first 6 native OSC components unchanged; gripper=(1-native_gripper)/2",
                    image_conversion="horizontal flip of released Mem RGB to match LongWAM rotated-180 native RGB",
                    boundary_policy="episode boundaries only; all starting frames; future windows cross subgoals",
                    sampler="uniform tasks, uniform episodes within task, uniform frames within episode",
                    tasks=tasks, episodes=episodes, counts=counts, excluded=excluded)
    # Preserve the released coordinate system, particularly for the frozen proprio encoder.
    shutil.copyfile(CHECKPOINT / "dataset_stats.json", OUT / "dataset_stats.json")
    stats = json.loads((OUT / "dataset_stats.json").read_text())
    buckets = {"action": [], "state": []}
    for file in filenames:
        with h5py.File(file, "r") as h5:
            for e in episodes:
                if e["file"] != file.name or e["split"] != "train":
                    continue
                group = h5[f"data/{e['demo']}"]
                actions = group["actions"][()].astype(np.float32)
                actions[:,-1] = (1-actions[:,-1])/2
                buckets["action"].append(actions)
                buckets["state"].append(np.concatenate([group["obs/ee_states"][()], group["obs/gripper_states"][()]],-1))
    audit = dict(counts=counts, excluded=excluded, normalization="published LIBERO statistics retained",
                 source_stats_sha256=hashlib.sha256((CHECKPOINT / "dataset_stats.json").read_bytes()).hexdigest())
    for key, blocks in buckets.items():
        values = np.concatenate(blocks)
        original = stats[key]["default"]
        lo, hi = np.array(original["global_min"]), np.array(original["global_max"])
        z = 2*(values-lo)/np.maximum(hi-lo,1e-4)-1
        audit[key] = dict(min=values.min(0).tolist(), max=values.max(0).tolist(),
                          outside_pretrain_minmax_fraction=((values<lo)|(values>hi)).mean(0).tolist(),
                          normalization_clip_fraction=(np.abs(z)>5).mean(0).tolist())
        if np.any((np.abs(z)>5).mean(0)>0.01):
            raise ValueError(f"Significant clipping in {key}; inspect coordinate conventions")
    write_json(OUT / "data_audit.json", audit)
    write_json(OUT / "manifest.json", manifest)
    print(json.dumps(dict(counts=counts, excluded=len(excluded)), indent=2), flush=True)
    return manifest


def check_sources(manifest):
    pinned = json.loads((HERE / "source_assets.json").read_text())
    expected = {s["name"]: s for s in pinned if s["kind"] == "datasets"}
    recorded = {s["name"]: s for s in manifest["source"]}
    for name, source in expected.items():
        path = ROOT / name
        if name not in recorded or recorded[name].get("sha256") != source["sha256"]:
            raise ValueError(f"Source mismatch: {name}")
        verify_asset(path, source)


def verify_asset(path, source):
    if path.stat().st_size != source["size"]:
        raise ValueError(f"Source size mismatch: {path.name}")
    receipt = path.parent / "_download" / (path.name + ".verified.json")
    if receipt.is_file():
        verified = json.loads(receipt.read_text())
        if (verified.get("complete") and verified.get("sha256") == source["sha256"]
                and all(verified.get("source", {}).get(k) == val for k, val in source.items())):
            return
    if sha256(path) != source["sha256"]:
        raise ValueError(f"Source checksum mismatch: {path.name}")


if __name__ == "__main__":
    prepare()
