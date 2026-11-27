import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
from conversation_form import fill_and_submit
from tests.offline_conversation_backend import OfflineBackend


class FastRecoveryTests(unittest.TestCase):
    def backend(self,folder,scenario):
        backend=OfflineBackend(Path(folder)/'case',scenario,1)
        answers={key:value['judgment'] for key,value in json.loads(
            (backend.source()/'conversation_review.json').read_text(encoding='utf-8'))['judgments'].items()}
        before=backend.picture();screen=backend.screen(None,before)
        return backend,answers,(before,screen)

    def test_dropped_choice_is_retried_once_after_two_empty_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            backend,answers,bound=self.backend(folder,'lost_click');journal=Mock()
            fill_and_submit(None,backend.picture,backend.Mouse(backend),bound,answers,journal,fast=True,diagnostics=backend.folder)
            clicks=[a for a in backend.actions if a.get('key')=='naturalness']
            self.assertEqual(len(clicks),2)
            self.assertTrue(clicks[0]['dropped']);self.assertFalse(clicks[1]['dropped'])
            journal.assert_called_once()
            self.assertEqual(sum(a['kind']=='submit' for a in backend.actions),1)

    def test_manual_input_after_lost_click_blocks_automatic_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            backend,answers,bound=self.backend(folder,'lost_click')
            class Mouse(backend.Mouse):
                def click_box(self,*args,**kwargs):
                    super().click_box(*args,**kwargs)
                    if backend.actions[-1].get('dropped'):self.interference_count+=1
            journal=Mock()
            with self.assertRaises(RuntimeError):
                fill_and_submit(None,backend.picture,Mouse(backend),bound,answers,journal,fast=True)
            self.assertEqual(len([a for a in backend.actions if a.get('key')=='naturalness']),1)
            journal.assert_not_called()

    def test_delayed_paint_is_verified_without_a_second_click(self):
        with tempfile.TemporaryDirectory() as folder:
            backend,answers,bound=self.backend(folder,'normal')
            delayed=[None,0];original_picture=backend.picture
            def picture():
                if delayed[1]:
                    delayed[1]-=1
                    if not delayed[1]:backend.choices['naturalness']=delayed[0]
                return original_picture()
            class Mouse(backend.Mouse):
                def click_box(self,*args,**kwargs):
                    super().click_box(*args,**kwargs)
                    if backend.actions[-1].get('key')=='naturalness':
                        delayed[:]=[backend.choices.pop('naturalness'),2]
            journal=Mock()
            fill_and_submit(None,picture,Mouse(backend),bound,answers,journal,fast=True)
            self.assertEqual(len([a for a in backend.actions if a.get('key')=='naturalness']),1)
            journal.assert_called_once()

    def test_late_manual_selection_is_not_overwritten_before_press(self):
        with tempfile.TemporaryDirectory() as folder:
            backend,answers,bound=self.backend(folder,'normal')
            original_picture=backend.picture;calls=[0]
            def picture():
                calls[0]+=1
                if calls[0]==2:backend.choices['responsiveness']='A'
                return original_picture()
            journal=Mock()
            with self.assertRaises(RuntimeError):
                fill_and_submit(None,picture,backend.Mouse(backend),bound,answers,journal,fast=True)
            self.assertEqual(backend.choices['responsiveness'],'A')
            self.assertEqual(backend.actions,[])
            journal.assert_not_called()


if __name__=='__main__':unittest.main()
