import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
from v2_fill import acknowledge_choice
import numpy as np

def row(choice=None,state=None):
    return {'selection_state':state or ('selected' if choice else 'none'),'selected':choice}

class ChoiceAcknowledgementTests(unittest.TestCase):
    def run_frames(self,frames,wanted='A',previous='B',clock=None):
        mouse=SimpleNamespace(wait_observation=Mock())
        with patch('v2_fill.current_row',side_effect=frames),patch('v2_fill.time.monotonic',side_effect=clock or range(100)):
            result=acknowledge_choice(None,Mock(return_value='actual pixels'),mouse,None,wanted,previous)
        return result,mouse

    def test_delayed_b_to_a_does_not_acknowledge_old_b(self):
        result,mouse=self.run_frames([row('Response B'),row('Response B'),row('Response A')])
        self.assertTrue(result[2]);self.assertEqual(result[1]['selected'],'Response A')
        self.assertEqual(mouse.wait_observation.call_count,2)

    def test_delayed_a_to_b(self):
        result,mouse=self.run_frames([row('Response A'),row('Response B')],wanted='B',previous='A')
        self.assertTrue(result[2]);self.assertEqual(mouse.wait_observation.call_count,1)

    def test_empty_then_target_or_tie(self):
        for wanted in ('A','B','Both Good','Both Bad'):
            result,_=self.run_frames([row(),row(wanted)],wanted=wanted,previous=None)
            self.assertTrue(result[2])

    def test_unchanged_old_choice_waits_full_deadline(self):
        result,mouse=self.run_frames([row('Response B')]*3,clock=[0,1,4,5])
        self.assertFalse(result[2]);self.assertEqual(mouse.wait_observation.call_count,2)

    def test_unexpected_manual_selection_stops(self):
        with self.assertRaisesRegex(RuntimeError,'其他选择'):
            self.run_frames([row('Both Bad')])

    def test_unknown_state_cannot_confirm(self):
        result,_=self.run_frames([row(state='unknown')],clock=[0,5])
        self.assertFalse(result[2])

    def fill_case(self,acknowledgements):
        from v2_fill import fill
        image=np.zeros((100,200,3),dtype=np.uint8)
        empty={**row(),'key':'overall','options':{'Response A':(10,10,20,10),'Response B':(40,10,20,10),
               'Both Good':(70,10,20,10),'Both Bad':(100,10,20,10)}}
        selected={**empty,**row('Response A')};mouse=Mock()
        def click(*args,**kwargs):kwargs['before_press']()
        mouse.click_box.side_effect=click
        ready=Mock(return_value=None)
        with patch('v2_fill.fresh_form',return_value={'rows':[empty]}),patch('v2_fill.refresh_selections',return_value=[empty]),\
             patch('v2_fill.current_row',side_effect=[empty]*len(acknowledgements)+[selected]),\
             patch('v2_fill.acknowledge_choice',side_effect=[(image,{**empty,**r},ok) for r,ok in acknowledgements]),\
             patch('v2_fill.record'),patch('v2_retest_ownership.prior_choice',return_value=None):
            try:
                result=fill(None,lambda:image,mouse,(image,{}),{'overall':'A'},Mock(),submit=False,
                            before_ready=ready,diagnostics=None)
            except RuntimeError as exc:result=exc
        return result,mouse,ready

    def test_verified_unchanged_state_gets_only_one_additional_press(self):
        # Two acknowledgements consume two presses; the final read sees A.
        result,mouse,ready=self.fill_case([(row(),False),(row('Response A'),True)])
        self.assertEqual(mouse.click_box.call_count,2)
        self.assertIsInstance(result,str);ready.assert_called_once()

    def test_unknown_timeout_never_retries_or_types(self):
        result,mouse,ready=self.fill_case([(row(state='unknown'),False)])
        self.assertIsInstance(result,RuntimeError);self.assertEqual(mouse.click_box.call_count,1)
        ready.assert_not_called()

    def test_two_unresponsive_presses_stop_without_typing(self):
        result,mouse,ready=self.fill_case([(row(),False),(row(),False)])
        self.assertIsInstance(result,RuntimeError);self.assertEqual(mouse.click_box.call_count,2)
        ready.assert_not_called()
