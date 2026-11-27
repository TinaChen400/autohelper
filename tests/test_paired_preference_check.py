"""Direct audio tie gate: order bias must never become a supported tie."""
import copy,hashlib,json,tempfile,unittest,wave
from pathlib import Path
from unittest.mock import Mock,patch
from audio_lab.paired_preference_check import build,assess

class PairedPreferenceCheckTests(unittest.TestCase):
    profile={'scope':'spoken_delivery','speaker_mode':'two_speaker','required_answers':['overall']}

    def test_failed_recheck_clears_old_tie_without_mutating_saved_candidate(self):
        from audio_lab.overall_delivery_review import finalize
        with tempfile.TemporaryDirectory() as tmp:
            original={'state':'candidate_ready','judgments':{'overall':{'judgment':'Both Good','reason':'old generic rationale'}}}
            with patch('audio_lab.overall_delivery_review.evaluate',return_value={'state':'unresolved','error':'unsupported tie'}):
                revised=finalize(Path(tmp),original)
            self.assertEqual(revised['state'],'uncertain')
            self.assertEqual(revised['judgments']['overall']['judgment'],'Unknown')
            self.assertNotIn('old generic rationale',revised['judgments']['overall']['reason'])
            self.assertEqual(original['judgments']['overall']['judgment'],'Both Good')

    def fixture(self,folder,choices=('Both Good','Both Good')):
        for index,n in enumerate('AB'):
            with wave.open(str(folder/(n+'.wav')),'wb') as wav:
                wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(100)
                wav.writeframes(bytes([index+1,0])*200)
        replies=[{'choice':choice,'coverage':{n:[{'start':0.,'end':2.}] for n in 'AB'}} for choice in choices]
        reviewer=Mock();reviewer.ask.side_effect=replies
        row=build(folder,reviewer)
        return row

    def test_only_consistent_direct_audio_tie_can_support_note_tie(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);row=self.fixture(folder)
            self.assertTrue(assess(folder,self.profile,row['audio_sha256'],'Both Good')['supported'])
            self.assertFalse(assess(folder,self.profile,row['audio_sha256'],'Both Bad')['supported'])
            self.assertIsNone(assess(folder,self.profile,row['audio_sha256'],'A'))

    def test_actual_first_position_bias_is_unknown_not_tie_or_forced_winner(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);row=self.fixture(folder,('A','A'))
            audit=assess(folder,self.profile,row['audio_sha256'],'Both Good')
            self.assertFalse(audit['supported']);self.assertEqual(audit['consistent_choice'],'Unknown')

    def test_directional_audio_evidence_does_not_get_replaced_with_a_tie(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);row=self.fixture(folder,('B','A'))
            audit=assess(folder,self.profile,row['audio_sha256'],'Both Good')
            self.assertFalse(audit['supported']);self.assertEqual(audit['consistent_choice'],'B')

    def test_partial_or_changed_evidence_cannot_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);row=self.fixture(folder)
            broken=copy.deepcopy(row);broken['order_checks']['BA']['coverage']['A'][0]['start']=1.
            (folder/'paired_audio_tie_check.json').write_text(json.dumps(broken))
            self.assertFalse(assess(folder,self.profile,row['audio_sha256'],'Both Good')['supported'])
            (folder/'paired_audio_tie_check.json').write_text(json.dumps(row))
            (folder/'A.wav').write_bytes(b'changed')
            self.assertFalse(assess(folder,self.profile,row['audio_sha256'],'Both Good')['supported'])

    def test_other_rubrics_do_not_gain_a_delivery_only_gate(self):
        for profile in ({**self.profile,'scope':'voice_identity'},
                        {'required_answers':['speaker']}):
            self.assertIsNone(assess(Path('missing'),profile,{},'Both Good'))

    def test_text_agreement_cannot_bypass_missing_direct_audio_support(self):
        from tests.test_overall_delivery_bridge import OverallDeliveryBridgeTests
        from audio_lab.overall_delivery_review import evaluate
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=OverallDeliveryBridgeTests().fixture(folder)
            def call(path,data=None,**kwargs):
                if path=='/api/tags':return {'models':[{'name':'qwen2.5:14b','digest':'fixture'}]}
                if path=='/api/ps':return {'models':[]}
                if path=='/api/generate':return {}
                if 'text' in data['format']['properties']:raise AssertionError('Unsupported tie must not get a rationale')
                return {'message':{'content':json.dumps({'comparison':'The two recordings both have coherent phrasing in these supplied notes.',
                    'choice':'Both Good','uncertainty':'low','evidence':{n:{'fact_id':0} for n in 'AB'}})}}
            with patch('audio_lab.overall_delivery_review.request',side_effect=call):
                row=evaluate(folder,result)
            self.assertEqual(row['state'],'unresolved');self.assertEqual(row['choice'],'Unknown')
            self.assertIsNone(row['text']);self.assertFalse(row['tie_audio_check']['supported'])
