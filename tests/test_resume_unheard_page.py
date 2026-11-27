import json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch
import numpy as np
from conversation_auto import ConversationAuto

ROOT=Path(__file__).resolve().parents[1]
FIX=ROOT/'tests/fixtures/nov27_resume_unheard_page'
SOURCE=ROOT/'artifacts/conversation_auto/20261127_225538_196807'

class ResumeUnheardPageTests(unittest.TestCase):
    def flow(self,folder):
        flow=ConversationAuto.__new__(ConversationAuto)
        flow.folder=folder;flow.identity=tuple(map(tuple,json.loads((FIX/'identity.json').read_text())))
        flow.durations={};flow.status=Mock();flow.ensure_listening_started=Mock()
        flow.mouse=Mock(interference_count=0)
        flow.replay_driver=None;flow.stop_capture=Mock();flow.save_capture_recovery_plan=Mock()
        flow.submit=False;flow.mark_phase=Mock();flow.bind_identity_pixels=Mock()
        flow.pin_saved_identity_pixels=lambda image,identity:identity
        flow.detector=Mock();flow.detector.read_question_marker=None
        flow.resume_source=SOURCE;flow.fast_reference_start=False
        flow.analyze_and_fill=Mock();flow.record=Mock()
        rows=[json.loads(s) for s in (FIX/'playback_journal.jsonl').read_text().splitlines()]
        last=next(r for r in reversed(rows) if r['player']=='B')
        self.assertEqual((last['current'],last['total'],last['control']),(30,37,'resume'))
        self.image=np.zeros((20,20,3),np.uint8)
        a={'name':'A','timer':(39,39),'control':'play a','heard_full':True}
        b={'name':'B','timer':(last['current'],last['total']),'control':last['control'],'heard_full':False}
        ended={**b,'timer':(37,37),'control':'play b','heard_full':True}
        self.order=[]
        def find(name):
            self.order.append('find_'+name)
            return self.image,(a if name=='A' else ended if 'wait_B' in self.order else b)
        flow.find=Mock(side_effect=find)
        flow.read_player=Mock(return_value=(self.image,b))
        flow.wait_end=Mock(side_effect=lambda player:self.order.append('wait_'+player['name']))
        def click(image,player,before_press):before_press();self.order.append('resume_'+player['name'])
        flow.click_player=Mock(side_effect=click)
        text='Tts Multiturn Conversation Elo Prompt #18692128 Run #33568 '
        text+='two versions same conversation Speaker 1 Speaker 2 no transcript judge only what you hear'
        self.view=(self.image,[(np.zeros((4,2)),text,1.)],{'A':a,'B':b})
        flow.top=Mock(return_value=self.view)
        return flow

    def test_real_archive_is_restored_only_after_page_B_finishes(self):
        from conversation_resume import restore
        with tempfile.TemporaryDirectory() as temp:
            f=self.flow(Path(temp))
            def restore_after(*args):
                self.assertIn('wait_B',self.order)
                return restore(*args)
            with patch('audio_lab.runtime_health.require_cuda'),patch('conversation_resume.restore',side_effect=restore_after),patch('conversation_form_prefetch.restore_template'):
                f.run()
            self.assertEqual(f.durations,{'A':39,'B':37})
            f.click_player.assert_called_once() # Resume B, no duplicate A/B start.
            self.assertEqual(self.order,['find_A','find_B','resume_B','wait_B','find_B'])
            f.record.assert_not_called()
            f.analyze_and_fill.assert_called_once_with(resume=SOURCE)
            self.assertTrue((f.folder/'restored_evidence.json').exists())

    def test_invalid_archive_falls_back_to_fresh_recording_after_page_completion(self):
        with tempfile.TemporaryDirectory() as temp:
            f=self.flow(Path(temp))
            with patch('audio_lab.runtime_health.require_cuda'),patch('conversation_resume.restore',side_effect=RuntimeError('hash mismatch')):
                f.run()
            self.assertIn('wait_B',self.order)
            self.assertEqual([c.args for c in f.record.call_args_list],[('A',),('B',)])
            f.analyze_and_fill.assert_called_once_with(resume=None)
            self.assertIsNone(f.capture_resume_source)

    def test_B_automatic_start_during_resume_check_is_not_toggled_again(self):
        with tempfile.TemporaryDirectory() as temp:
            f=self.flow(Path(temp))
            f.read_player.return_value=(self.image,{'name':'B','timer':(31,37),'control':'pause'})
            f.complete_resume_page_playback(self.view)
            self.assertEqual(self.order,['find_A','find_B','wait_B','find_B'])
            self.assertNotIn('resume_B',self.order)

    def test_other_question_archive_is_never_reused(self):
        with tempfile.TemporaryDirectory() as temp:
            f=self.flow(Path(temp));other=Path(temp)/'other';other.mkdir()
            (other/'identity.json').write_text(json.dumps([['prompt','99999999'],['run','33568']]))
            f.resume_source=other
            with patch('audio_lab.runtime_health.require_cuda'),patch('conversation_resume.same_question_recording_sources',return_value=[]),patch('conversation_resume.restore') as restore:
                f.run()
            restore.assert_not_called()
            self.assertEqual([c.args for c in f.record.call_args_list],[('A',),('B',)])

if __name__=='__main__':unittest.main()
