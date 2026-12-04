import copy,json,tempfile,unittest
from pathlib import Path
from audio_lab.direct_overall_resolution import original_comparisons,resolve,load
from tests.test_direct_overall_resolution import DirectOverallResolutionTests

FIX=Path(__file__).parent/'fixtures/dec03_rationale_order_mapping/direct_overall_resolution.json'


class RationaleOrderMappingTests(unittest.TestCase):
    def test_quoted_spoken_letters_are_not_changed(self):
        checks=[{'order':['B','A'],'choice':'B','text':'Recording B stresses "A". A sounds flat.'}]
        self.assertEqual(original_comparisons(checks)[0]['text'],'Recording A stresses "A". B sounds flat.')

    def test_actual_swapped_comparisons_are_normalized_before_writing(self):
        row=json.loads(FIX.read_text(encoding='utf-8'))
        original=original_comparisons(row['order_checks'])
        self.assertEqual([r['original_choice'] for r in original],['A','A'])
        self.assertIn('Recording A has a more consistent',original[1]['text'])
        self.assertIn('than Recording B',original[1]['text'])
        self.assertNotIn('order',original[1])

    def test_actual_opposite_rationale_is_rejected_and_not_cached(self):
        saved=json.loads(FIX.read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            result,reviewer,_,_=DirectOverallResolutionTests().fixture(folder)
            reviewer.ask.side_effect=[{'choice':r['choice'],'text':r['text'],
                'coverage':{n:[{'start':0.,'end':4.}] for n in 'AB'}} for r in saved['order_checks']]
            good='A gives the lines a smoother flow, while B sounds a little rushed.'
            generated=[]
            def call(path,data=None,**kwargs):
                if path=='/api/generate':return {}
                if 'supported_choice' in data['format']['properties']:
                    wrong=generated[-1]==saved['text']
                    return {'message':{'content':json.dumps({'supported_choice':'B' if wrong else 'A','grounded':not wrong})}}
                original=json.loads(data['messages'][1]['content'])['original_audio_comparisons']
                self.assertEqual([c['original_choice'] for c in original],['A','A'])
                generated.append(saved['text'] if not generated else good)
                return {'message':{'content':json.dumps({'text':generated[-1]})}}
            row=resolve(folder,result,reviewer_factory=lambda:reviewer,call=call)
            self.assertEqual(row['state'],'ready');self.assertEqual(row['text'],good)
            self.assertFalse(row['rationale_attempts'][0]['accepted'])
            result['overall_delivery_review']=row
            self.assertIsNotNone(load(folder,result,row))
            tampered=copy.deepcopy(row);tampered['text']=saved['text']
            result['overall_delivery_review']=tampered
            self.assertIsNone(load(folder,result,tampered))
