import unittest
import tempfile
import json
import wave
from pathlib import Path
from conversation_auto import ConversationAuto
from conversation_capture_evidence import capture_duration, recovery_plan

ID=(('prompt','13471385'),('run','27117'))
def row(t,clock=None,**extra):
    value=dict(identity=ID,player='A',total=10,capture_folder='capture_A',control='pause',current=t,monotonic=t if clock is None else clock)
    value.update(extra);return value
class CoverageTests(unittest.TestCase):
    def test_long_reference_can_discount_only_digital_silence_before_signal(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'whole.wav'
            with wave.open(str(path),'wb') as audio:
                audio.setparams((2,2,100,0,'NONE','not compressed'))
                audio.writeframes(b'\0'*4*634+b'\0\0\1\0'*(3150-634))
            self.assertEqual(capture_duration(path,'Reference2',19),(31.5,6.34))
            self.assertEqual(capture_duration(path,'A',19),(31.5,0.0))

    def plan(self,rows):return recovery_plan(rows,identity=ID,player='A',total=10,capture_folder='capture_A')
    def test_complete_page_clock_never_approves_audio(self):
        plan=self.plan([row(i) for i in range(11)])
        self.assertEqual(plan['unverified_page_intervals'],[])
        self.assertFalse(plan['ready_for_inference']);self.assertFalse(plan['pcm_alignment_verified'])
    def test_only_missing_tail_is_requested_with_overlap(self):
        plan=self.plan([row(i) for i in range(7)])
        self.assertEqual(plan['unverified_page_intervals'],[[6.,10.]])
        self.assertEqual(plan['proposed_replay_intervals'],[[4.,10.]])
    def test_front_middle_and_end_gaps(self):
        plan=self.plan([row(2),row(3),row(7),row(8)])
        self.assertEqual(plan['unverified_page_intervals'],[[0.,2.],[3.,7.],[8.,10.]])
    def test_other_capture_and_question_cannot_fill_gap(self):
        for changed in [dict(capture_folder='other'),dict(identity=(('prompt','999'),('run','27117'))),dict(player='B'),dict(total=99),dict(control='resume')]:
            plan=self.plan([row(0),row(1,**changed),row(2)])
            self.assertEqual(plan['observed_page_intervals'],[])
    def test_clock_reset_and_jump_do_not_bridge(self):
        self.assertEqual(self.plan([row(0,2),row(5,3)])['observed_page_intervals'],[])
        self.assertEqual(self.plan([row(0,2),row(1,1)])['observed_page_intervals'],[])
    def test_missing_and_nonfinite_data_fail_closed(self):
        plan=self.plan([row(0),{},row(float('nan')),row(2)])
        self.assertEqual(plan['observed_page_intervals'],[])
    def test_valid_json_scalars_break_coverage_instead_of_crashing(self):
        for malformed in (None,False,7,'text',[]):
            plan=self.plan([row(0),malformed,row(2)])
            self.assertEqual(plan['observed_page_intervals'],[])
            self.assertEqual(plan['rejected_observations'],1)
    def test_unknown_player_cannot_generate_replay_plan(self):
        with self.assertRaises(ValueError):
            recovery_plan([],identity=ID,player='C',total=10,capture_folder='x')
    def test_no_identity_does_not_authorize_reuse(self):
        with self.assertRaises(ValueError):recovery_plan([],identity=(),player='A',total=10,capture_folder='x')
    def test_invalid_overlap_rejected(self):
        for overlap in (-1,float('nan')):
            with self.assertRaises(ValueError):recovery_plan([],identity=ID,player='A',total=10,capture_folder='x',overlap=overlap)
    def test_manifest_preserves_audio_and_breaks_at_corrupt_journal(self):
        with tempfile.TemporaryDirectory() as temporary:
            flow=ConversationAuto.__new__(ConversationAuto)
            flow.folder=Path(temporary);flow.current_capture_folder=flow.folder/'capture_A'
            flow.current_capture_folder.mkdir();flow.identity=ID;flow.durations={'A':10}
            audio=flow.current_capture_folder/'whole.wav';audio.write_bytes(b'original evidence')
            a=row(0,capture_folder=str(flow.current_capture_folder))
            b=row(2,capture_folder=str(flow.current_capture_folder))
            (flow.folder/'playback_journal.jsonl').write_text(json.dumps(a)+'\n{broken\n'+json.dumps(b)+'\n',encoding='utf-8')
            flow.save_capture_recovery_plan()
            manifest=json.loads((flow.current_capture_folder/'recovery_plan.json').read_text(encoding='utf-8'))
            self.assertTrue(manifest['audio_preserved'])
            self.assertEqual(manifest['observed_page_intervals'],[])
            self.assertEqual(audio.read_bytes(),b'original evidence')
if __name__=='__main__':unittest.main()
