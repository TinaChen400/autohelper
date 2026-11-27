import json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock
import numpy as np
from audio_lab.task_context import normalize_voice_design,context_from_lines
from audio_lab.style_review import review_pair,tempo_evidence
from rating_reader import dimension_key
from remote_ratings import judgments_for_form,ReviewPending,choose_action,rating_completion
from form_schema_memory import remember_verified_form


class AdaptiveStyleTests(unittest.TestCase):
    def test_explicit_design_and_spoken_words_stay_separate(self):
        original={'target_text':'Voice design prompt: Speak slowly and deadpan. Speech content: Nobody wears denim here.','source':'visible_page_ocr'}
        result=normalize_voice_design(original)
        self.assertEqual(result['target_text'],'Nobody wears denim here.')
        self.assertEqual(result['voice_style_instructions'],'Speak slowly and deadpan.')
        self.assertEqual(normalize_voice_design(result),result)
        self.assertIn('Voice design',original['target_text'])
        box=np.array([[0,0],[900,0],[900,20],[0,20]])
        self.assertEqual(context_from_lines([(box,original['target_text'],.99)],allow_plain=True)['target_text'],result['target_text'])

    def test_plain_speech_does_not_invent_a_style_requirement(self):
        context={'target_text':'Speak slowly is something my teacher used to say.'}
        self.assertEqual(normalize_voice_design(context),context)
        self.assertIsNone(dimension_key('Emotional suitability for a new task'))

    def test_known_rephrasings_have_one_canonical_meaning(self):
        for name in ['Voice & Style Instruction Following *','Voice and Style Instruction Following ✓','Speaking Style Instruction Following']:
            self.assertEqual(dimension_key(name),'instruction_following')

    def schema(self):
        return {'required_keys':['instruction_following','quality','naturalness','overall'],'factor_keys':[],
                'option_values':{'instruction_following':['A','B'],'quality':['A','B','Both Good','Both Bad'],
                                 'naturalness':['A','B'],'overall':['A','B']},'basis':'complete_bordered_instruction_form'}

    def test_new_style_form_accepts_actual_tie_options_without_phantom_factor(self):
        schema=self.schema()
        votes={k:{'judgment':'A'} for k in schema['required_keys']}
        votes['quality']['judgment']='Both Good'
        votes['overall']['dominant_factor']='naturalness'
        adapted=judgments_for_form(votes,schema)
        self.assertNotIn('dominant_factor',adapted['overall'])
        record=Mock(data={'form_schema':schema,'form_judgments':adapted})
        record.data['remote_ratings']={k:{'judgment':v['judgment']} for k,v in adapted.items()}
        self.assertEqual(rating_completion(record,{'rows':[]})['missing'],[])
        row={'key':'instruction_following','selection_state':'none','options':{'Response A':(1,2,3,4),'Response B':(5,6,3,4)}}
        self.assertEqual(choose_action(row,adapted,set())[1],'A')

    def test_naturalness_is_never_substituted_for_instruction_compliance(self):
        votes={k:{'judgment':'A'} for k in ('quality','naturalness','overall')}
        with self.assertRaisesRegex(ReviewPending,'instruction_following'):judgments_for_form(votes,self.schema())

    def test_memory_contains_structure_not_answers_or_old_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            first=remember_verified_form(tmp,self.schema(),('A','B'))
            second=remember_verified_form(tmp,self.schema(),('Input','A','B'))
            self.assertNotEqual(first,second)
            d=json.loads((Path(tmp)/'artifacts/form_schema_memory'/f'{first}.json').read_text())
            self.assertTrue(d['requires_fresh_two_frame_confirmation'])
            self.assertFalse(d['contains_answers_or_coordinates'])
            self.assertEqual(remember_verified_form(tmp,self.schema(),('A','B')),first)
            self.assertIsNone(remember_verified_form(tmp,{'basis':'guessed'}))

    def test_swapped_audios_and_measured_pace_are_remapped_together(self):
        engine=Mock();engine.ask.side_effect=['CHOICE: A\nEVIDENCE: slower','CHOICE: B\nEVIDENCE: slower']
        x=np.ones(16000,dtype=np.float32);y=np.ones(32000,dtype=np.float32)
        result=review_pair(engine,{'A':x,'B':y},'Speak quickly.',measurements=tempo_evidence({'A':x,'B':y}))
        self.assertEqual(result['judgment'],'A')
        self.assertFalse(result['automatic_submission_qualified'])
        self.assertIn('60.0',engine.ask.call_args_list[0].args[2])
        self.assertIs(engine.ask.call_args_list[1].args[1][0],y)
        engine.ask.side_effect=['CHOICE: A','CHOICE: A']
        self.assertEqual(review_pair(engine,{'A':x,'B':y},'Speak quickly.')['judgment'],'Unknown')


if __name__=='__main__':unittest.main()
