import copy
import json
from pathlib import Path
import unittest

from audio_lab.observed_segments import player_window


class TerminalRepaintTests(unittest.TestCase):
    def test_actual_nine_second_end_with_delayed_saved_frame(self):
        value = json.loads((Path(__file__).parent / 'fixtures' /
                            'nine_second_terminal_repaint.json').read_text(encoding='utf-8'))
        rows, confirmation = value['rows'], value['confirmation']
        result = player_window(rows, 'B', end_confirmation=confirmation)
        self.assertEqual(result['end_evidence'], 'saved_end_frame_and_two_idle_samples')
        self.assertAlmostEqual(result['end_observed'], 36.35)
        with self.assertRaises(ValueError):
            player_window(rows, 'B')
        delayed = copy.deepcopy(confirmation)
        delayed['audio_seconds'] += .3
        with self.assertRaises(ValueError):
            player_window(rows, 'B', end_confirmation=delayed)
        no_near_end = copy.deepcopy(rows)
        for row in no_near_end:
            if row['readings']['B']['state'] == 'active':
                row['readings']['B']['current'] = min(row['readings']['B']['current'], 7)
        with self.assertRaises(ValueError):
            player_window(no_near_end, 'B', end_confirmation=confirmation)
