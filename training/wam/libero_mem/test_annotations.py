"""Exhaustive real-data label checks and independent boundary regression tests."""
import json
import os
from pathlib import Path
import unittest
import numpy as np

from annotations import SubtaskAnnotations, window_indices
from prepare import DEFAULT_ROOT, COUNTS


class BoundaryTests(unittest.TestCase):
    def test_next_phase_observation_but_no_next_phase_action(self):
        result = window_indices(19, 100, 20)
        self.assertEqual(result['action_indices'][0], 19)
        self.assertEqual((~result['action_is_pad']).sum(), 1)
        # t+1 is the completed endpoint. t+2 is already outside the phase.
        self.assertEqual(result['observation_indices'][49], 20)
        self.assertFalse(result['observation_is_pad'][49])
        self.assertTrue(result['observation_is_pad'][50])

    def test_cross_phase_history_is_preserved(self):
        result = window_indices(100, 200, 140)
        np.testing.assert_array_equal(result['image_indices'][:13], np.arange(52, 101, 4))
        self.assertFalse(result['image_is_pad'][:13].any())

    def test_episode_end_has_no_synthetic_observation(self):
        result = window_indices(99, 100, 100)
        self.assertEqual((~result['action_is_pad']).sum(), 1)
        self.assertTrue(result['observation_is_pad'][49:].all())
        self.assertEqual(result['observation_indices'].max(), 99)

    def test_episode_start_padding(self):
        result = window_indices(0, 100, 80)
        self.assertTrue(result['observation_is_pad'][:48].all())
        self.assertFalse(result['observation_is_pad'][48:].any())


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = SubtaskAnnotations(Path(os.environ.get('LIBEROMEM_ARTIFACTS', DEFAULT_ROOT / 'longwam_full_instruction_subtask_v1')))
        cls.base = json.loads((DEFAULT_ROOT / 'longwam_full_instruction_v1/manifest.json').read_text())

    def test_all_episodes_frames_and_splits(self):
        self.assertEqual(len(self.data.episodes), 961)
        for baseline in self.base['episodes']:
            episode = self.data.episodes[baseline['episode_id']]
            for key in baseline:
                self.assertEqual(episode[key], baseline[key])
            start, end = episode['frame_offset'], episode['frame_offset'] + episode['length']
            f = self.data.frames
            np.testing.assert_array_equal(f['frame_index'][start:end], np.arange(episode['length']))
            self.assertTrue((f['episode_id'][start:end] == episode['episode_id']).all())
            self.assertTrue((f['is_train'][start:end] == (episode['split'] == 'train')).all())
            self.assertEqual(len(episode['phases']), COUNTS[episode['task_id']] + 1)
            self.assertEqual(episode['phases'][0]['start_frame'], 0)
            self.assertEqual(episode['phases'][-1]['end_frame_exclusive'], episode['length'])
            previous = 0
            for phase in episode['phases']:
                s, e = phase['start_frame'], phase['end_frame_exclusive']
                self.assertEqual(s, previous)
                previous = e
                self.assertGreater(e, s)
                idx = slice(start+s, start+e)
                self.assertTrue((f['phase_index'][idx] == phase['phase_index']).all())
                self.assertTrue((f['prompt_id'][idx] == phase['prompt_id']).all())
                np.testing.assert_array_equal(f['valid_action_steps'][idx], np.minimum(32, e-np.arange(s,e)))
                prompt = self.data.prompts[phase['prompt_id']]
                self.assertIn(baseline['instruction'], prompt['condition'])
                self.assertIn(phase['subtask_instruction'], prompt['condition'])
                if not phase['is_terminal']:
                    self.assertEqual(phase['completion_event']['frame'], e)
                    self.assertFalse(f['is_terminal'][idx].any())
                    self.assertEqual(self.data.get(episode['episode_id'], e)['phase']['phase_index'], phase['phase_index']+1)
                else:
                    self.assertEqual(phase['subtask_index'], -1)
                    self.assertTrue(f['is_terminal'][idx].all())

    def test_every_phase_boundary_window(self):
        for episode in self.data.episodes.values():
            for phase in episode['phases']:
                for frame in {phase['start_frame'], phase['end_frame_exclusive']-1}:
                    data = self.data.get(episode['episode_id'], frame)
                    valid = data['action_indices'][~data['action_is_pad']]
                    self.assertGreaterEqual(valid.min(), frame)
                    self.assertLess(valid.max(), phase['end_frame_exclusive'])
                    self.assertEqual(len(valid), min(32,phase['end_frame_exclusive']-frame))
                    self.assertLess(data['image_indices'].max(), episode['length'])
                    self.assertLessEqual(data['image_indices'].max(), phase['end_frame_exclusive'])

    def test_no_hidden_instance_ids_in_model_prompts(self):
        import re
        for prompt in self.data.prompts:
            self.assertIsNone(re.search(r'\b(bowl|plate|basket)\s+\d+\b', prompt['subtask_instruction']))
            self.assertNotIn('_native', prompt['prompt'])
        # These tasks have the same simplified final event text but opposite targets.
        for tid, required in [(9, 'basket containing'), (10, 'empty basket')]:
            for episode in self.data.episodes.values():
                if episode['task_id'] == tid:
                    self.assertIn(required, episode['phases'][1]['subtask_instruction'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
