"""Experiment-local subtask conditioning; original RMBench adapter is unchanged."""
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from longwam.datasets.lerobot.rmbench_v3 import CAMERAS, RMBenchV3Windows
from longwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset


EXPECTED_LABELS = {int(k): v for k, v in json.loads(
    (Path(__file__).parent / "subtask_labels.json").read_text()).items()}
TASK_LABELS = {
    0: {19, 20, 21}, 1: {32, 33, 34, 35}, 2: {14, 15},
    3: {4, 5, 6, 7}, 4: {16, 17, 18}, 5: {27, 28, 29, 30, 31},
    6: {5, 22, 23, 24, 25, 26}, 7: {8, 9, 10, 11, 12, 13},
    8: {0, 1, 2, 3}, 9: {5, 36, 37, 38, 39},
}


def load_subtasks(root, arrays):
    labels = {int(x["subtask_index"]): x["subtask"] for x in
              pq.read_table(root / "meta/subtasks.parquet").to_pylist()}
    if labels != EXPECTED_LABELS or set(labels) != set(range(40)):
        raise ValueError("Source subtask text differs from the 40-label snapshot")
    table = pa.concat_tables([pq.read_table(p, columns=["index", "episode_index", "frame_index", "subtask_index"])
                              for p in sorted((root / "data").rglob("*.parquet"))]).sort_by("index")
    for key in ("index", "episode_index", "frame_index"):
        if not np.array_equal(table[key].combine_chunks().to_numpy(), arrays[key]):
            raise ValueError(f"Subtask alignment mismatch: {key}")
    values = table["subtask_index"].combine_chunks().to_numpy()
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError("Subtask indices must be non-null integers")
    if set(np.unique(values)) != set(labels):
        raise ValueError("Frame subtask indices do not match the text table")
    return labels, values


def episode_segments(ep, subtask_ids):
    start, length = int(ep["dataset_from_index"]), int(ep["length"])
    ids = subtask_ids[start:start + length]
    edges = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, length]
    segments = [(int(a), int(b), int(ids[a])) for a, b in zip(edges[:-1], edges[1:])]
    if (len(ids) != length or length < 1 or ep["task_index"] not in TASK_LABELS or
            not set(ids.tolist()) <= TASK_LABELS[ep["task_index"]]):
        raise ValueError(f"Unexpected subtask sequence in episode {ep['episode_index']}: {segments}")
    # Preserve source contiguous runs. Some texts intentionally contain more
    # than one motion; do not invent finer boundaries or a fixed stage order.
    return segments


class RMBenchSubtaskWindows(RMBenchV3Windows):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if "meta/subtasks.parquet" not in self.manifest["source_sha256"]:
            raise ValueError("The subtask table must be covered by the immutable manifest")
        self.subtasks, self.subtask_ids = load_subtasks(self.root, self.arrays)
        self.segment_ends = []
        self.segments = []
        for ep in self.episodes:
            start, length = int(ep["dataset_from_index"]), int(ep["length"])
            if not np.array_equal(self.arrays["action"][start:start + length - 1],
                                  self.arrays["observation.state"][start + 1:start + length]):
                raise ValueError("Terminal observation policy requires exact source action/next-state alignment")
            segments = episode_segments(ep, self.subtask_ids)
            ends = np.empty(int(ep["length"]), dtype=np.int64)
            for a, b, _ in segments:
                ends[a:b] = b
            self.segment_ends.append(ends)
            self.segments.append(segments)
        contract = {"parent": self.sampling_signature, "language": "source_subtask_only",
                    "action_end": "exclusive", "observation_end": "inclusive_terminal_state",
                    "history": "preserve_episode_history", "partial_future_latent": "masked",
                    "version": 1}
        self.sampling_signature = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()

    def window_indices(self, index):
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        ep_idx = int(np.searchsorted(self.ends, index, side="right"))
        ep = self.episodes[ep_idx]
        frame = index - int(self.starts[ep_idx])
        end, length = int(self.segment_ends[ep_idx][frame]), int(ep["length"])

        def observations(offsets):
            raw = frame + offsets
            # action[end-1] reaches observation[end]. Keep that terminal state,
            # but never use the result of an action from the next subtask.
            return np.clip(raw, 0, min(end, length - 1)), (raw < 0) | (raw > end) | (raw >= length)

        act_raw = frame + self.action_offsets
        act = np.clip(act_raw, 0, end - 1)
        act_pad = (act_raw < 0) | (act_raw >= end)
        obs, obs_pad = observations(self.obs_offsets)
        imgs, img_pad = observations(self.image_offsets)
        return ep, frame, end, obs, obs_pad, act, act_pad, imgs, img_pad

    def __getitem__(self, index):
        ep, frame, end, obs, obs_pad, act, act_pad, imgs, img_pad = self.window_indices(index)
        start = int(ep["dataset_from_index"])
        sid = int(self.subtask_ids[start + frame])
        sample = {"idx": int(index), "episode_index": int(ep["episode_index"]), "frame_index": frame,
                  "subtask_index": sid, "subtask_end": end, "task": self.subtasks[sid],
                  "state": {"default": torch.from_numpy(self.arrays["observation.state"][start + obs].copy())},
                  "action": {"default": torch.from_numpy(self.arrays["action"][start + act].copy())},
                  "images": {}, "state_is_pad": torch.from_numpy(obs_pad),
                  "action_is_pad": torch.from_numpy(act_pad), "image_is_pad": torch.from_numpy(img_pad)}
        if self.return_images:
            sample["images"] = {camera: self._images(ep, camera, imgs) for camera in CAMERAS}
        return self.processor.preprocess(sample) if self.processor is not None else sample


class RMBenchSubtaskVideoDataset(RobotVideoDataset):
    def __init__(self, *, manifest_path, split, **kwargs):
        if (kwargs.get("past_obs_size") != 48 or kwargs.get("num_frames") != 81 or
                kwargs.get("action_chunk") != 32 or kwargs.get("action_video_freq_ratio") != 4 or
                kwargs.get("global_sample_stride", 1) != 1 or
                not kwargs.get("decode_only_sampled_video_frames") or kwargs.get("skip_padding_as_possible") or
                kwargs.get("override_instruction") is not None):
            raise ValueError("This experiment requires the audited 48-history / 32-action / 21-image recipe")
        super().__init__(lerobot_dataset_cls=partial(RMBenchSubtaskWindows, manifest_path=manifest_path, split=split),
                         **kwargs)

    def _get(self, idx):
        sample = super()._get(idx)
        # The model's video loss groups each four sampled future images into one
        # latent and masks it only if ALL four image flags are True. Expand any
        # partial padding to the complete latent group, without altering pixels
        # or history. Thus no latent loss mixes valid and artificial future.
        pad = sample["image_is_pad"].clone()
        if pad.shape != (21,):
            raise ValueError(f"Unexpected image mask shape: {pad.shape}")
        future = pad[13:].reshape(2, 4)
        pad[13:] = future.any(dim=1, keepdim=True).expand(-1, 4).reshape(-1)
        sample["image_is_pad"] = pad
        raw = self.lerobot_dataset
        ep_idx = int(np.searchsorted(raw.ends, int(idx), side="right"))
        ep = raw.episodes[ep_idx]
        frame = int(idx) - int(raw.starts[ep_idx])
        sample["subtask_index"] = int(raw.subtask_ids[int(ep["dataset_from_index"]) + frame])
        sample["task_index"] = int(ep["task_index"])
        return sample
