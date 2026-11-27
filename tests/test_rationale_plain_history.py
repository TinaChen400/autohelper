import json,tempfile,unittest
from pathlib import Path
from conversation_comment_writer import recent_comments
from audio_lab.overall_delivery_review import concise_rationale_valid,concise_rationale


class PlainRationaleHistoryTests(unittest.TestCase):
    def test_actual_shared_emphasis_boilerplate_is_rejected(self):
        for text in ('Both recordings use strong emphasis and pauses to highlight important points clearly.',
                     'Both recordings use pauses and changes in pitch to emphasize important points clearly.'):
            self.assertFalse(concise_rationale_valid(text,'Both Good',{}))

    def test_rewording_the_same_traits_does_not_bypass_history(self):
        old='The reflective tone and gentle pauses make both versions sound thoughtful.'
        new='Both sound thoughtful, with slight hesitations and a reflective tone.'
        self.assertFalse(concise_rationale_valid(new,'Both Good',{},[old]))
        self.assertTrue(concise_rationale_valid('A sounds skeptical at the objection, while B answers in a teasing tone.',
            'Both Good',{},[old]))

    def test_same_bound_question_retry_is_not_other_question_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);current=root/'retry';previous=root/'original'
            current.mkdir();previous.mkdir()
            identity=[['prompt','16841917'],['run','31289']]
            for folder in (current,previous):
                (folder/'identity.json').write_text(json.dumps(identity))
            (previous/'grounded_comment.json').write_text(json.dumps({'text':'Same question wording'}))
            self.assertEqual(recent_comments(current),[])
            (previous/'identity.json').write_text(json.dumps([['prompt','16841917'],['run','31290']]))
            self.assertEqual(recent_comments(current),['Same question wording'])

    def test_incomplete_identity_cannot_bypass_other_question_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);current=root/'retry';previous=root/'original'
            current.mkdir();previous.mkdir()
            for folder in (current,previous):
                (folder/'identity.json').write_text(json.dumps([['prompt','16841917']]))
            (previous/'grounded_comment.json').write_text(json.dumps({'text':'Previous question wording'}))
            self.assertEqual(recent_comments(current),['Previous question wording'])

    def test_empty_adverb_does_not_require_another_model_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            packet={'recordings':{n:{'facts':[{'id':0,'text':'Pauses highlight the jokes','source':'direct_audio_note'}]} for n in 'AB'}}
            calls=[]
            def call(*args,**kwargs):
                calls.append(True)
                return {'message':{'content':json.dumps({'text':'Both recordings use pauses effectively for emphasis and humor, making them engaging.'})}}
            text=concise_rationale(Path(tmp),'Both Good',{n:{'fact_id':0} for n in 'AB'},packet,call)
            self.assertEqual(len(calls),1)
            self.assertEqual(text,'Both recordings use pauses for emphasis and humor.')

    def test_measured_facts_cannot_become_invented_shared_strength(self):
        with tempfile.TemporaryDirectory() as tmp:
            packet={'recordings':{n:{'facts':[{'id':0,'text':text,'source':'measured_audio_feature'}]}
                for n,text in {'A':'changes volume more through this section','B':'keeps the volume more even'}.items()}}
            drafts=iter(['Both keep the volume consistent, making the conversation easy to follow.',
                         "B stays steadier in volume, but that alone doesn't give it an edge over A."])
            def call(*args,**kwargs):return {'message':{'content':json.dumps({'text':next(drafts)})}}
            text=concise_rationale(Path(tmp),'Both Good',{n:{'fact_id':0} for n in 'AB'},packet,call)
            self.assertIn('B stays steadier',text)
            audit=json.loads((Path(tmp)/'rationale_wording_attempts.json').read_text())
            self.assertEqual([r['accepted'] for r in audit['attempts']],[False,True])

    def test_reads_all_paths_once_per_question(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);current=root/'current';current.mkdir()
            for i,name in enumerate(('grounded_comment.json','overall_rationale.json','five_field_review.json','overall_delivery_review.json')):
                p=root/str(i);p.mkdir();(p/name).write_text(json.dumps({'text':f'Comment {i}'}))
                if i==0:(p/'overall_delivery_review.json').write_text(json.dumps({'text':'Duplicate source'}))
            texts=recent_comments(current)
            self.assertEqual(len(texts),4)
            self.assertIn('Comment 1',texts);self.assertNotIn('Duplicate source',texts)

    def test_recent_boilerplate_is_rejected(self):
        for text in ('Both versions use clear, direct tones with effective pauses to emphasize key points.',
                     'Both versions effectively convey their messages with a clear emphasis on urgency and directness.',
                     'Both versions use an enthusiastic tone and pitch variation to maintain engagement.'):
            self.assertFalse(concise_rationale_valid(text,'Both Good',{}))

    def test_same_opening_with_new_adjectives_is_not_new_wording(self):
        old='Both versions use a welcoming tone when the guest joins the chat.'
        new='Both versions use a worried tone as they try to find a way out.'
        self.assertFalse(concise_rationale_valid(new,'Both Good',{},[old]))
        self.assertTrue(concise_rationale_valid('The worried replies sound believable as they try to find a way out.','Both Good',{},[old]))
