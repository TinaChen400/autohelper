import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock
import numpy as np
from style_rationale import build_style_reason
from audio_lab.independent_style import annotate_single
from audio_lab.anyaudio_delivery_probe import rubric_messages


class StyleBiasAndTextTests(unittest.TestCase):
    def prepare(self,folder):
        for n in 'AB':(folder/(n+'.wav')).write_bytes(n.encode())
        identity=[['prompt','12345'],['run','67890']]
        hashes={n:hashlib.sha256(n.encode()).hexdigest() for n in 'AB'}
        (folder/'identity.json').write_text(json.dumps(identity))
        (folder/'task_context.json').write_text(json.dumps({'target_text':'Voice design prompt: Slow and deadpan, indignant in tone. Speech content: Nobody wears denim here.'}))
        evidence={'protocol':'verified-style-observations-v1','qualified_for_comments':True,
                  'instructions_sha256':hashlib.sha256('Slow and deadpan, indignant in tone.'.encode()).hexdigest(),
                  'question_identity':identity,'audio_sha256':hashes,'observations':[
                      {'preferred':'B','verified':True,'authority':'explicit_user_listening_review',
                       'kind':'pitch_level','basis':'deadpan'}]}
        return identity,hashes,evidence

    def save(self,folder,evidence):
        (folder/'verified_style_observations.json').write_text(json.dumps(evidence))

    def test_silence_never_reaches_a_style_model_or_gets_a_high_score(self):
        engine=Mock()
        for audio in [np.zeros(16000,dtype=np.float32),np.ones(20,dtype=np.float32),np.full(16000,np.nan)]:
            self.assertIsNone(annotate_single(engine,audio,'Speak slowly.')['score'])
        engine.generate_content.assert_not_called()

    def test_short_reason_keeps_verified_style_fact_and_avoids_recent_repetition(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);identity,hashes,evidence=self.prepare(p);self.save(p,evidence)
            first=build_style_reason(p,'B',identity)
            second=build_style_reason(p,'B',identity,recent=[first['text']])
            self.assertNotEqual(first['text'],second['text'])
            self.assertLessEqual(len(first['text']),100)
            self.assertEqual(first['criterion'],'instruction_following')
            self.assertNotRegex(first['text'].lower(),r'model|score|overall delivery|nuanced|algorithm')
            self.assertEqual(first['audio_sha256'],hashes)

    def test_emotion_requires_its_own_verified_observation(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);identity,_,evidence=self.prepare(p)
            evidence['observations'][0].update(kind='emotion_indignant',basis='indignant')
            self.save(p,evidence)
            self.assertRegex(build_style_reason(p,'B',identity)['text'],r'irritation|annoyed')
            evidence['observations'][0]['verified']=False;self.save(p,evidence)
            with self.assertRaises(ValueError):build_style_reason(p,'B',identity)

    def test_model_candidate_wrong_identity_changed_audio_and_wrong_choice_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);identity,_,evidence=self.prepare(p);self.save(p,evidence)
            with self.assertRaises(ValueError):build_style_reason(p,'A',identity)
            with self.assertRaises(ValueError):build_style_reason(p,'B',[])
            evidence['observations'][0]['authority']='unverified_model_candidate';self.save(p,evidence)
            with self.assertRaises(ValueError):build_style_reason(p,'B',identity)
            evidence['observations'][0]['authority']='explicit_user_listening_review';self.save(p,evidence)
            (p/'A.wav').write_bytes(b'changed')
            with self.assertRaises(ValueError):build_style_reason(p,'B',identity)

    def test_rubric_protocol_does_not_include_a_pair_position_or_a_preferred_answer(self):
        messages=rubric_messages('说话的语速偏慢吗？','atomic_zh','语速')
        text=messages[1]['content'][1]['text']
        self.assertIn('语速',text)
        self.assertNotIn('Recording A',text)
        with self.assertRaises(ValueError):rubric_messages('question','unknown')

    def test_writer_integration_requires_matching_model_audio_and_qualification(self):
        from conversation_comment_writer import generate
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);identity,hashes,evidence=self.prepare(p);self.save(p,evidence)
            result={'task_profile':{'scope':'voice_style'},'audio_sha256':hashes}
            text=generate(p,result,{'instruction_following':'B'})
            self.assertIn('B',text)
            result['audio_sha256']={'A':'wrong','B':'wrong'}
            with self.assertRaises(ValueError):generate(p,result,{'instruction_following':'B'})
            result['audio_sha256']=hashes;evidence['qualified_for_comments']=False;self.save(p,evidence)
            with self.assertRaises(ValueError):generate(p,result,{'instruction_following':'B'})


    def test_plain_drafts_vary_structure_without_changing_the_sound_facts(self):
        from conversation_comment_writer import plain_drafts,validate
        cue={'phrase':'The sample line','facts':{'A':'takes more time over this line','B':'gets through the same line faster'},
             'location':'in the opening section','naturalness_preference':'B'}
        texts=[t for t in plain_drafts(cue,'B') if validate(t,cue,'B')]
        self.assertGreaterEqual(len(set(texts)),12)
        self.assertTrue(all('A '+cue['facts']['A'] in t and 'B '+cue['facts']['B'] in t for t in texts))


if __name__=='__main__':unittest.main()
