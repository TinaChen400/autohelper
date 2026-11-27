import json,tempfile,unittest
from pathlib import Path
from audio_lab.paired_delivery_review import packet,reconcile,eligible
from audio_lab.prosody_comment_cues import cues


class PairedDeliveryTests(unittest.TestCase):
    def report(self,choice):
        return {'judgments':{k:{'judgment':choice,'reason':'local contours and phrase timing','uncertainty':'medium'}
                            for k in ('responsiveness','naturalness','overall')}}

    def test_order_reversal_required_and_identical_audio_cannot_win(self):
        hashes={'A':'one','B':'two'}
        self.assertEqual(reconcile(self.report('A'),self.report('B'),hashes)['naturalness']['judgment'],'A')
        self.assertEqual(reconcile(self.report('A'),self.report('A'),hashes)['naturalness']['judgment'],'Unknown')
        self.assertEqual(reconcile(self.report('A'),self.report('B'),{'A':'same','B':'same'})['naturalness']['judgment'],'Unknown')

    def test_packet_swaps_real_evidence_and_excludes_fidelity_and_vote(self):
        evidence={'durations':{'A':10,'B':12},'conversation_context':{
            'A':{'transcription':{'text':'question'},'delivery_measurements':{'turns':[{'prosody':{'pitch_contour_semitones':[0,1,0]}}]}},
            'B':{'transcription':{'text':'reply'}}},'quality':{'A':99},'human_choice':'B'}
        data=packet(evidence,('B','A'))
        self.assertEqual(data['recordings']['A']['asr_text_unverified'],'reply')
        self.assertEqual(data['recordings']['B']['delivery_turns'][0]['prosody']['pitch_contour_semitones'],[0,1,0])
        self.assertNotIn('human_choice',data);self.assertNotIn('quality',data)

    def test_unknown_page_does_not_silently_change_old_overall_criterion(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            self.assertFalse(eligible(folder))
            (folder/'rationale_transcript_observation.json').write_text(json.dumps({'lines':[
                {'text':'Tts Multiturn Conversation Elo Conversation A Conversation B Compare the two conversations Rationale for Overall Preference','score':.99}]}))
            self.assertFalse(eligible(folder))
            p=folder/'rationale_transcript_observation.json'
            data=json.loads(p.read_text());data['lines'][0]['text']+=' NOT which voices you like or the audio quality'
            p.write_text(json.dumps(data))
            self.assertTrue(eligible(folder))

    def test_prosody_cue_reverses_with_recordings_and_never_labels_emotion(self):
        def turn(flat,spread):
            return {'start':0,'end':8,'pitch_frame_fraction':.8,'estimated_pitch_iqr_semitones':spread,
                    'prosody':{'flat_local_window_fraction':flat}}
        e={'durations':{'A':30,'B':30},'conversation_context':{
            'A':{'delivery_measurements':{'turns':[turn(.1,6)]}},
            'B':{'delivery_measurements':{'turns':[turn(.8,2)]}}}}
        row=cues(e)[0]
        self.assertIn('rise and fall',row['facts']['A'])
        self.assertNotIn('happy',json.dumps(row))
        e['conversation_context']['A'],e['conversation_context']['B']=e['conversation_context']['B'],e['conversation_context']['A']
        self.assertIn('rise and fall',cues(e)[0]['facts']['B'])
