import copy,unittest
from audio_lab.label_free_conversation_review import reconcile_preference
from conversation_comment_writer import validate


class PreferenceAlignmentTests(unittest.TestCase):
    def test_real_good_tie_can_use_verified_similar_passage_without_inventing_difference(self):
        import json
        from pathlib import Path
        from audio_lab.conversation_passage_evidence import review
        folder=Path(__file__).resolve().parents[1]/'artifacts/conversation_auto/20261112_210657_310938'
        evidence=json.loads((folder/'acoustic_evidence.json').read_text(encoding='utf-8'))
        cues=review(folder,evidence)['observations']
        self.assertEqual(cues[0]['kind'],'passage_similar_pace')
        measured=cues[0]['measurements']
        self.assertLess(abs(measured['A']['duration']-measured['B']['duration']),.1)
        self.assertEqual(review(folder,evidence)['additional_ASR_passes'],0)

    def test_live_compressed_gray_choice_is_selected_but_before_click_is_not(self):
        import json,cv2
        from pathlib import Path
        from rating_reader import selected_state
        folder=Path(__file__).resolve().parents[1]/'artifacts/conversation_auto/20261112_205630_231772'
        failure=json.loads((folder/'choice_verification_failure.json').read_text(encoding='utf-8'))
        options=failure['observed']['options']
        selected,state,_=selected_state(cv2.imread(str(folder/'choice_verification_failure.png')),options)
        self.assertEqual((selected,state),('Both Good','selected'))
        selected,state,_=selected_state(cv2.imread(str(folder/'before_fill.png')),options)
        self.assertEqual((selected,state),(None,'none'))

    def test_capitalized_location_is_valid(self):
        cue={'phrase':'a verified passage from the recording','location':'in the opening section',
             'facts':{'A':'keeps the volume more even','B':'changes volume more through this section'}}
        text='In the opening section, A keeps the volume more even, while B changes volume more through this section. Both work for me; I have no clear preference.'
        self.assertTrue(validate(text,cue,'Both Good'))
    def rows(self):
        return {'overall':{'judgment':'Both Good'},
            'responsiveness':{'judgment':'Both Good'},
            'naturalness':{'judgment':'B','evidence':[
                {'score':2,'uncertainty':'low'}, {'score':3,'uncertainty':'low'}]},
            'human_b':{'judgment':'真人'}}

    def test_supported_naturalness_breaks_good_tie_in_either_position(self):
        j=self.rows();reconcile_preference(j,{'A':'a','B':'b'})
        self.assertEqual(j['overall']['judgment'],'B')
        self.assertFalse(j['overall']['preference_resolution']['source_detector_used'])
        j=self.rows();j['naturalness']['judgment']='A';j['naturalness']['evidence'].reverse()
        reconcile_preference(j,{'A':'b','B':'a'})
        self.assertEqual(j['overall']['judgment'],'A')

    def test_source_label_alone_never_forces_preference(self):
        for change in ('tie','opposing_response','uncertain','identical','existing'):
            j=self.rows();hashes={'A':'a','B':'b'}
            if change=='tie':j['naturalness']['judgment']='Both Good'
            if change=='opposing_response':j['responsiveness']['judgment']='A'
            if change=='uncertain':j['naturalness']['evidence'][1]['uncertainty']='high'
            if change=='identical':hashes['B']='a'
            if change=='existing':j['overall']['judgment']='A'
            before=copy.deepcopy(j);reconcile_preference(j,hashes)
            self.assertEqual(j,before,change)

    def test_adequate_tie_can_use_supported_naturalness_but_not_missing_or_high_uncertainty(self):
        j=self.rows();j['overall']={'judgment':'Unknown','evidence':[
            {'score':2,'uncertainty':'low'},{'score':2,'uncertainty':'low'}]}
        reconcile_preference(j,{'A':'a','B':'b'})
        self.assertEqual(j['overall']['judgment'],'B')
        j=self.rows();j['overall']={'judgment':'Unknown','evidence':[
            {'score':2,'uncertainty':'high'},{'score':2,'uncertainty':'low'}]}
        reconcile_preference(j,{'A':'a','B':'b'})
        self.assertEqual(j['overall']['judgment'],'Unknown')

    def test_everyday_speech_comment_needs_matching_naturalness_and_concrete_facts(self):
        cue={'phrase':'I actually feel so much lighter now',
            'facts':{'A':'takes more time over this line','B':'gets through the same line faster'},
            'naturalness_preference':'B'}
        text='On "'+cue['phrase']+'", A takes more time over this line, while B gets through the same line faster. B sounds more like everyday speech to me here.'
        self.assertTrue(validate(text,cue,'B'))
        self.assertFalse(validate(text+' B sounds more like everyday speech to me here.',cue,'B'))
        self.assertFalse(validate(text,{**cue,'naturalness_preference':'Both Good'},'B'))
        self.assertFalse(validate(text.replace('B gets through the same line faster','B is definitely human'),cue,'B'))

    def test_measured_location_can_replace_quote_without_inventing_turn_number(self):
        cue={'phrase':'a verified passage from the recording','location':'near the end',
            'facts':{'A':'takes more time over this section','B':'gets through the same section faster'},
            'naturalness_preference':'B'}
        text='A takes more time over this section near the end, while B gets through the same section faster. B sounds more like everyday speech to me here.'
        self.assertTrue(validate(text,cue,'B'))
        self.assertFalse(validate(text.replace('near the end','in turn 4'),cue,'B'))


if __name__=='__main__':unittest.main()
