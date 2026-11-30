"""Read frame-aligned labels without changing or duplicating source HDF5 files."""
from pathlib import Path
import json
import numpy as np

HISTORY = 48
HORIZON = 32


def window_indices(frame, length, phase_end):
    """Completion at observation e: actions < e, future observations <= e.

    Past observations can cross phase boundaries. Indices after the permitted
    future endpoint repeat the endpoint AND remain masked, not valid hold labels.
    """
    if not 0 <= frame < phase_end <= length:
        raise ValueError((frame, length, phase_end))
    actions = frame + np.arange(HORIZON)
    observations = frame + np.arange(-HISTORY, HORIZON + 1)
    video_end = min(phase_end, length - 1)
    return dict(
        action_indices=np.clip(actions, 0, phase_end - 1),
        action_is_pad=actions >= phase_end,
        observation_indices=np.clip(observations, 0, video_end),
        observation_is_pad=(observations < 0) | (observations > video_end),
        image_indices=np.clip(observations[::4], 0, video_end),
        image_is_pad=((observations < 0) | (observations > video_end))[::4],
    )


class SubtaskAnnotations:
    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads((self.root / 'manifest.json').read_text())
        self.episodes = {e['episode_id']: e for e in self.manifest['episodes']}
        self.prompts = json.loads((self.root / 'prompts.json').read_text())
        with np.load(self.root / 'frame_index.npz', allow_pickle=False) as f:
            self.frames = {k: f[k] for k in f.files}

    def get(self, episode_id, frame):
        ep = self.episodes[int(episode_id)]
        if not 0 <= frame < ep['length']:
            raise IndexError(frame)
        index = ep['frame_offset'] + int(frame)
        phase = ep['phases'][int(self.frames['phase_index'][index])]
        prompt = self.prompts[int(self.frames['prompt_id'][index])]
        return dict(episode=ep, frame_index=int(frame), phase=phase, prompt=prompt,
                    **window_indices(frame, ep['length'], phase['end_frame_exclusive']))
