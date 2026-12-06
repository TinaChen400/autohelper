import unittest
from v2_fast_start import entry_kind

class EntryTests(unittest.TestCase):
    def players(self):return {n:{'control':'play '+n.lower(),'timer':(0,59 if n=='A' else 49)} for n in 'AB'}
    def test_start_button_requires_actual_initial_state(self):
        p=self.players();self.assertEqual(entry_kind(p,(1,2,3,4)),'start_listening')
        p['A']['timer']=(10,59);self.assertIsNone(entry_kind(p,(1,2,3,4)))
    def test_play_state_does_not_require_start_or_fake_zero(self):
        p=self.players();p['A']['timer']=(59,59);p['B']['timer']=(49,49)
        self.assertEqual(entry_kind(p,None),'play_controls')
        p['A'].update(control='resume',timer=(57,59));p['B'].update(control='pause',timer=(13,49))
        self.assertEqual(entry_kind(p,None),'play_controls')
    def test_missing_mislabelled_or_invalid_controls_never_become_cached_clicks(self):
        p=self.players();del p['B'];self.assertIsNone(entry_kind(p,None))
        for bad in ({'control':'play a','timer':(0,49)},{'control':'play b','timer':(-1,49)},
                    {'control':'play b','timer':(50,49)}):
            p=self.players();p['B']=bad;self.assertIsNone(entry_kind(p,None))
