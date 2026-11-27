import json,unittest
from pathlib import Path
import cv2,numpy as np
from conversation_rationale import locate,reason

ROOT=Path(__file__).resolve().parents[1]
class RationaleTests(unittest.TestCase):
    def test_nov25_real_cursor_is_not_placeholder_text(self):
        from conversation_rationale import preinput_text_frame,field_text,unchanged_field_text
        from vision import Detector
        fixture=ROOT/'tests/fixtures/nov25_rationale_cursor'
        data=json.loads((fixture/'rationale_preinput_check.json').read_text(encoding='utf-8'))
        before=cv2.imread(str(fixture/'rationale_preinput_reference.png'))
        after=cv2.imread(str(fixture/'rationale_preinput_repaint.png'))
        clean=preinput_text_frame(before,after,data['field'],placeholder=True)
        detector=Detector()
        observed=field_text(detector,clean,data['field'])
        self.assertTrue(unchanged_field_text(data['expected'],observed),observed)
        # A real user edit replaces the placeholder. It must remain detectable.
        edited=after.copy();x,y,w,h=data['field']
        edited[y+3:y+h-3,x+3:x+w-3]=255
        cv2.putText(edited,'My own comment 1',(x+12,y+28),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),1)
        observed=field_text(detector,preinput_text_frame(before,edited,data['field'],placeholder=True),data['field'])
        self.assertFalse(unchanged_field_text(data['expected'],observed))

    def test_pointer_mask_never_erases_existing_text_or_unknown_state(self):
        from conversation_rationale import preinput_text_frame
        before=np.full((150,200,3),255,np.uint8);after=before.copy()
        field=(10,10,170,110)
        self.assertIs(preinput_text_frame(before,after,field),after)
        before[90,125]=0
        self.assertIs(preinput_text_frame(before,after,field,placeholder=True),after)

    def test_preinput_repaint_requires_same_nonempty_text(self):
        from conversation_rationale import unchanged_field_text
        self.assertTrue(unchanged_field_text('Required. In 1-2 sentences, explain why.',
                                           'Required. In 1-2 sentences explain why.'))
        self.assertFalse(unchanged_field_text('Required. In 1-2 sentences, explain why.',''))
        self.assertFalse(unchanged_field_text('',''))
        self.assertFalse(unchanged_field_text('A works better for me.','B works better for me.'))
        self.assertFalse(unchanged_field_text('Required. In 1-2 sentences, explain why.','My own comment.'))
    def test_actual_live_readback_pronoun_one_is_bounded_to_comment_I(self):
        from conversation_rationale import readback_matches
        p=ROOT/'artifacts/conversation_auto/20261112_195516_369023'
        data=json.loads((p/'rationale_readback.json').read_text(encoding='utf-8'))
        self.assertTrue(all(readback_matches(data['expected'],s) for s in data['observed']))
        self.assertFalse(readback_matches('A takes 1 second.','A takes I second.'))
        self.assertFalse(readback_matches('I heard 10 words.','1 heard I0 words.'))
        self.assertFalse(readback_matches('I have no clear preference.','1 have a clear preference.'))
        self.assertFalse(readback_matches('A works better for me.','B works better for me.'))

    def test_remote_keyboard_safe_quotes_preserve_all_words(self):
        from conversation_rationale import keyboard_safe_comment,normalized
        text='On "Right, here\'s what we do", A takes more time.'
        safe=keyboard_safe_comment(text)
        self.assertNotIn('"',safe);self.assertNotIn('@',safe)
        self.assertEqual(normalized(text),normalized(safe))

    def test_real_filled_form_reflow_reuses_each_original_row_without_ocr(self):
        from conversation_form_tracking import after_verified_input
        p=ROOT/'artifacts/conversation_auto/20261112_141129_661743'
        q=ROOT/'artifacts/conversation_auto/20261112_141621_676501'
        before=cv2.imread(str(p/'rating_form_cache.png'));after=cv2.imread(str(q/'rating_form_cache.png'))
        screen=json.loads((p/'rating_form_cache.json').read_text(encoding='utf-8'))
        tracked=after_verified_input(before,screen,after)
        self.assertIsNotNone(tracked)
        self.assertEqual([r['selected'] for r in tracked['rows']],['Response B']*3+['Human recording']*2)
        damaged=after.copy();x,y,w,h=tracked['rows'][0]['options']['Response A'];damaged[y:y+h,x:x+w]=255
        self.assertIsNone(after_verified_input(before,screen,damaged))

    def test_actual_failed_form_has_one_textarea_and_observed_minimum(self):
        p=ROOT/'artifacts/conversation_auto/20261112_133914_222178'
        image=cv2.imread(str(p/'submit_validation_failure.png'))
        raw=json.loads((ROOT/'artifacts/real_archive_acceptance/rationale_lines.json').read_text(encoding='utf-8'))
        lines=[(np.array(r['box']),r['text'],r['score']) for r in raw]
        self.assertEqual(locate(lines,image),(637,633,767,78))
    def test_reason_requires_canonical_order_consistent_choice(self):
        result={'judgments':{'overall':{'reason':'consistent_local_evidence_review','evidence':[
            'B has fewer long gaps and clearer delivery, making the conversation easier to follow.',
            'A has clearer delivery in the reversed presentation.']}}}
        self.assertTrue(reason(result,{'overall':'B'}).startswith('B has'))
        with self.assertRaises(RuntimeError):reason(result,{'overall':'A'})
        result['judgments']['overall']['reason']='unresolved_order_conflict'
        with self.assertRaises(RuntimeError):reason(result,{'overall':'B'})

    def test_tie_explanations_do_not_invent_a_winner_or_unprovided_audio_details(self):
        for choice in ('Both Good','Both Bad'):
            result={'judgments':{'overall':{'judgment':choice}}}
            text=reason(result,{'overall':choice})
            self.assertGreaterEqual(len(text),50)
            self.assertNotIn('Conversation A',text);self.assertNotIn('Conversation B',text)

    def test_saved_comment_loses_summary_boilerplate_but_keeps_its_evidence(self):
        from conversation_rationale import plain_evidence
        text='B has better signal quality, fewer interruptions, and more natural flow, making it the stronger recording overall.'
        short=plain_evidence(text,'B')
        self.assertEqual(short,'B sounds clearer, with fewer interruptions and smoother phrasing.')
        self.assertGreaterEqual(len(short),50)
        self.assertLess(len(short),len(text))
if __name__=='__main__':unittest.main()
