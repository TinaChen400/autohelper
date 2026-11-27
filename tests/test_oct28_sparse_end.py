import copy
import json
from pathlib import Path
import unittest
from audio_lab.observed_segments import player_window


class SparseEndTests(unittest.TestCase):
    def delayed_fixture(self):
        return json.loads((Path(__file__).parent/'fixtures/oct28_delayed_b_origin.json').read_text())

    def test_short_b_delayed_first_digit_requires_locked_origin_and_saved_end(self):
        data=self.delayed_fixture()
        result=player_window(data['rows'],'B',end_confirmation=data['confirmation'])
        self.assertEqual(result['sampling_evidence'],'locked_origin_clock_and_saved_completion')
        self.assertEqual(result['numeric_samples'],2)

    def test_delayed_first_digit_without_saved_end_still_fails(self):
        data=self.delayed_fixture()
        with self.assertRaises(ValueError):player_window(data['rows'],'B')

    def test_delayed_first_digit_without_locked_origin_still_fails(self):
        data=self.delayed_fixture()
        for row in data['rows']:
            if row.get('readings',{}).get('B',{}).get('state')=='locked':
                row['readings']['B']['state']='idle'
        with self.assertRaises(ValueError):
            player_window(data['rows'],'B',end_confirmation=data['confirmation'])

    def test_delayed_first_digit_inconsistent_clock_still_fails(self):
        data=self.delayed_fixture()
        for row in data['rows']:
            reading=row.get('readings',{}).get('B',{})
            if reading.get('state')=='active' and reading.get('current')==8:reading['current']=6
        with self.assertRaises(ValueError):
            player_window(data['rows'],'B',end_confirmation=data['confirmation'])

    def fixture(self):
        return json.loads((Path(__file__).parent/'fixtures/oct28_sparse_b_end.json').read_text())

    def test_recorded_missing_digits_keep_bounded_active_to_idle_chain(self):
        data=self.fixture()
        result=player_window(data['rows'],'B',end_confirmation=data['confirmation'])
        self.assertEqual(result['end_evidence'],'saved_end_frame_and_two_idle_samples')

    def test_missing_saved_completion_still_fails(self):
        data=self.fixture()
        with self.assertRaises(ValueError):player_window(data['rows'],'B')

    def test_partial_pause_does_not_become_a_completed_player(self):
        data=self.fixture()
        for row in reversed(data['rows']):
            if row['readings'].get('B',{}).get('state')=='active':
                row['readings']['B'].update(current=5,total=9);break
        with self.assertRaises(ValueError):
            player_window(data['rows'],'B',end_confirmation=data['confirmation'])

    def test_long_unobserved_gap_does_not_extend_last_numeric_sample(self):
        data=self.fixture()
        for row in reversed(data['rows']):
            if row['readings'].get('B',{}).get('state')=='active':
                row['audio_seconds']+=2;break
        with self.assertRaises(ValueError):
            player_window(data['rows'],'B',end_confirmation=data['confirmation'])
