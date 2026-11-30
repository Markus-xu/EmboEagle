"""LIBERO-Mem phase-bounded targets with full instruction and P48 history."""
from collections import OrderedDict
from functools import partial
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from longwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
from annotations import SubtaskAnnotations, window_indices

CAMERAS = {"image": "agentview_rgb", "wrist_image": "eye_in_hand_rgb"}


def strict_future_latent_padding(image_is_pad):
    """A future VAE latent is supervised only if all four input frames exist.

    The shared loss uses all(padded) per group. Mark the whole group padded
    when any future input is outside this phase; leave history masks intact.
    """
    pad = image_is_pad.clone()
    if pad.shape != (21,) or pad.dtype != torch.bool:
        raise ValueError('Expected 21 boolean image masks (P48/F32, stride 4)')
    pad[13:] = pad[13:].reshape(2, 4).any(dim=1, keepdim=True).expand(-1, 4).reshape(-1)
    return pad


class MemWindows(torch.utils.data.Dataset):
    def __init__(self, *, manifest_path, split, dataset_dirs, shape_meta, obs_size,
                 past_obs_size, action_size, image_sample_indices=None,
                 global_sample_stride=1, val_set_proportion=0, is_training_set=False,
                 **kwargs):
        assert len(dataset_dirs) == 1 and global_sample_stride == 1 and val_set_proportion == 0
        self.root = Path(dataset_dirs[0]).resolve()
        self.annotations = SubtaskAnnotations(Path(manifest_path).parent)
        self.manifest = self.annotations.manifest
        self.shape_meta = shape_meta
        assert [m["key"] for m in shape_meta["images"]] == list(CAMERAS)
        assert shape_meta["action"][0]["shape"] == 7 and shape_meta["state"][0]["shape"] == 8
        assert (past_obs_size, obs_size, action_size) == (48, 81, 32)
        assert list(image_sample_indices) == list(range(0, 81, 4))
        self.episodes = [e for e in self.manifest["episodes"] if e["split"] == split]
        self.episodes.sort(key=lambda e: (e["task_id"], e["demo_id"]))
        if not self.episodes:
            raise ValueError(f"Empty split {split}")
        self.ends = np.cumsum([e["length"] for e in self.episodes])
        self.starts = np.r_[0, self.ends[:-1]]
        self.obs_offsets = np.arange(-past_obs_size, obs_size - past_obs_size)
        self.action_offsets = np.arange(action_size)
        self.image_offsets = self.obs_offsets if image_sample_indices is None else self.obs_offsets[image_sample_indices]
        self.is_training_set = is_training_set
        self.processor = None
        self.return_images = True
        self._handles = OrderedDict()
        self._arrays = OrderedDict()
        self._pid = os.getpid()
        self.domain_names = tuple(str(i) for i in sorted({e["task_id"] for e in self.episodes}))
        self.domain_indices = {name: i for i, name in enumerate(self.domain_names)}
        self.domain_ranges = OrderedDict()
        self.domain_group_ranges = OrderedDict()
        self.domain_group_names = OrderedDict()
        self.domain_sampling_signatures = OrderedDict()
        self.sampling_signature = hashlib.sha256(json.dumps(dict(
            manifest=self.manifest, split=split, history=48, horizon=32,
            prompts=self.annotations.prompts, language="full_task_and_current_subtask",
            boundaries="phase_actions_exclusive_observations_inclusive_strict_future_latents",
            terminal="all_source_actions_retained"), sort_keys=True).encode()).hexdigest()
        for name in self.domain_names:
            rows = [i for i,e in enumerate(self.episodes) if str(e["task_id"]) == name]
            self.domain_ranges[name] = (int(self.starts[rows[0]]), int(self.ends[rows[-1]]))
            self.domain_group_ranges[name] = tuple((int(self.starts[i]), int(self.ends[i])) for i in rows)
            self.domain_group_names[name] = tuple(str(self.episodes[i]["demo_id"]) for i in rows)
            self.domain_sampling_signatures[name] = self.sampling_signature
        self.dataset_frame_ranges = tuple(self.domain_ranges.values())
        self.dataset_group_names = self.domain_names

    def __len__(self):
        return int(self.ends[-1])

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_handles"] = OrderedDict()
        state["_arrays"] = OrderedDict()
        return state

    def close(self):
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()
        self._arrays.clear()

    def _set_return_images(self, flag):
        self.return_images = bool(flag)

    def set_processor(self, processor):
        self.processor = processor.train() if self.is_training_set else processor.eval()

    def _episode(self, ep):
        if os.getpid() != self._pid:
            self.close()
            self._pid = os.getpid()
        filename = ep["file"]
        if filename not in self._handles:
            if len(self._handles) >= 3:
                self._handles.popitem(last=False)[1].close()
            self._handles[filename] = h5py.File(self.root / filename, "r")
        self._handles.move_to_end(filename)
        group = self._handles[filename][f"data/{ep['demo']}"]
        key = (filename, ep["demo"])
        if key not in self._arrays:
            action = group["actions"][()].astype(np.float32)
            # Native OSC: +1 closes. Released policy: 0 closes, 1 opens.
            action[:, -1] = (1.0 - action[:, -1]) / 2.0
            state = np.concatenate([group["obs/ee_states"][()], group["obs/gripper_states"][()]], -1).astype(np.float32)
            if len(self._arrays) >= 64:
                self._arrays.popitem(last=False)
            self._arrays[key] = (action, state)
        self._arrays.move_to_end(key)
        return group, self._arrays[key]

    def __getitem__(self, index):
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = int(np.searchsorted(self.ends, index, side="right"))
        ep = self.episodes[row]
        frame = index - int(self.starts[row])
        annotation = self.annotations.get(ep['episode_id'], frame)
        phase = annotation['phase']
        obs, obs_pad = annotation['observation_indices'], annotation['observation_is_pad']
        act, act_pad = annotation['action_indices'], annotation['action_is_pad']
        imgs, img_pad = annotation['image_indices'], annotation['image_is_pad']
        group, (actions, states) = self._episode(ep)
        sample = dict(idx=index, episode_index=ep["episode_id"], frame_index=frame,
                      domain_index=self.domain_indices[str(ep["task_id"])],
                      task=annotation['prompt']['condition'],
                      subtask_index=phase['subtask_index'], phase_index=phase['phase_index'],
                      is_terminal=phase['is_terminal'], prompt_id=phase['prompt_id'],
                      state={"default": torch.from_numpy(states[obs].copy())},
                      action={"default": torch.from_numpy(actions[act].copy())}, images={},
                      state_is_pad=torch.from_numpy(obs_pad), action_is_pad=torch.from_numpy(act_pad),
                      image_is_pad=strict_future_latent_padding(torch.from_numpy(img_pad)))
        if self.return_images:
            unique, inverse = np.unique(imgs, return_inverse=True)
            for camera, source in CAMERAS.items():
                pixels = group[f"obs/{source}"][unique.tolist()][inverse]
                # Official Mem recorder applies horizontal flip then 180-degree rotation.
                # Restore the released LongWAM convention: raw simulator RGB rotated 180 degrees.
                pixels = pixels[:, :, ::-1, :].transpose(0, 3, 1, 2).copy()
                sample["images"][camera] = torch.from_numpy(pixels)
        return self.processor.preprocess(sample) if self.processor is not None else sample


class MemVideoDataset(RobotVideoDataset):
    def __init__(self, *, manifest_path, split, **kwargs):
        super().__init__(lerobot_dataset_cls=partial(MemWindows, manifest_path=manifest_path, split=split), **kwargs)
        for key in ("domain_names", "domain_ranges", "domain_group_ranges", "domain_group_names", "domain_sampling_signatures"):
            setattr(self, key, getattr(self.lerobot_dataset, key))

    def _get_cached_text_context(self, prompt):
        if not hasattr(self, "_contexts"):
            self._contexts = {}
        if prompt not in self._contexts:
            self._contexts[prompt] = super()._get_cached_text_context(prompt)
        context, mask = self._contexts[prompt]
        return context.clone(), mask.clone()
