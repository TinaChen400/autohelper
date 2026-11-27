import unittest
from unittest.mock import patch
import numpy as np
from rating_reader import dimensions_from_lines, judgment_name
from conversation_form import checked_screen, check_bound, KEYS

class ConversationFormTests(unittest.TestCase):
    def test_saved_live_playback_scroll_does_not_invalidate_rating_card(self):
        from pathlib import Path
        import cv2
        from vision import Detector
        folder=Path(__file__).resolve().parents[1]/'artifacts/conversation_auto/20261104_104654_908299'
        before=cv2.imread(str(folder/'before_fill.png'))
        after=cv2.imread(str(folder/'fill_validation_failure.png'))
        detector=Detector()
        old=checked_screen(detector,before);new=checked_screen(detector,after)
        check_bound((before,old),after,new)
        changed=after.copy();changed[600:990,480:990]=0
        with self.assertRaises(RuntimeError):check_bound((before,old),changed,new)

    def test_observed_hover_border_size_change_with_same_center_is_not_motion(self):
        image=np.full((900,1600,3),255,np.uint8)
        screen={'rows':[{'key':'responsiveness','options':{'Both Good':(1310,630,70,16)}}],'submit_boxes':[]}
        with patch('conversation_form.control_box',side_effect=[None,(1306,622,82,35),(1308,624,78,30)]):
            check_bound((image,screen),image,screen)
        with patch('conversation_form.control_box',side_effect=[None,(1306,622,82,35),(1328,624,78,30)]):
            shifted={'rows':[{'key':'responsiveness','options':{'Both Good':(1330,630,70,16)}}]}
            with self.assertRaises(RuntimeError):check_bound((image,screen),image,shifted)
    def test_control_label_spacing_does_not_change_its_semantic_identity(self):
        image=np.full((400,600,3),255,np.uint8)
        old={'rows':[{'key':'overall','options':{'Response A':(100,100,86,23)}}],'submit_boxes':[]}
        new={'rows':[{'key':'overall','options':{'A':(100,100,86,23)}}]}
        check_bound((image,old),image,new)
    def test_selected_glyph_extent_change_is_not_control_motion(self):
        image=np.full((400,600,3),255,np.uint8)
        before={'rows':[{'key':'overall','options':{'Both Good':(100,100,86,23)}}],'submit_boxes':[]}
        after={'rows':[{'key':'overall','options':{'Both Good':(103,102,82,18)}}]}
        check_bound((image,before),image,after)
        after['rows'][0]['options']['Both Good']=(125,102,82,18)
        with self.assertRaises(RuntimeError):check_bound((image,before),image,after)

    def test_video_labels_and_independent_source_rows(self):
        labels=['Responsiveness to the Other Speaker ✓','Conversational Naturalness ✓','Overall Preference ✓','Conversation A: human or Al? *','Conversation B: human or Al? *']
        lines=[]
        def add(text,x,y,w=130):
            lines.append((np.array([[x,y],[x+w,y],[x+w,y+18],[x,y+18]]),text,.99))
        for i,label in enumerate(labels):
            y=100+i*80
            add(label,20,y,320)
            options=['Conversation A','Conversation B','Both Good','Both Bad'] if i<3 else ['Human recording','Al-generated']
            for j,option in enumerate(options): add(option,500+j*150,y)
        rows=dimensions_from_lines(lines,(800,1200,3))
        self.assertEqual([r['key'] for r in rows],list(KEYS))
        self.assertEqual({judgment_name(n) for n in rows[-1]['options']},{'真人','AI'})
        screen={'rows':rows,'submit_boxes':[(900,600,100,20)]}
        image=np.full((800,1200,3),255,np.uint8)
        with patch('conversation_form.read_rating_screen',return_value=screen):
            self.assertEqual(checked_screen(None,image),screen)
            incomplete={**screen,'rows':rows[:-1]}
            with patch('conversation_form.read_rating_screen',return_value=incomplete):
                with self.assertRaises(RuntimeError): checked_screen(None,image)
        changed=image.copy(); changed[10:90,10:500]=0
        with self.assertRaises(RuntimeError): check_bound((image,screen),changed,screen)

class FillWorkflowTests(unittest.TestCase):
    def test_all_answers_are_validated_before_any_snapshot_or_click(self):
        from conversation_form import fill_and_submit
        from unittest.mock import Mock
        snapshot=Mock();mouse=Mock()
        for answers in ({},dict(responsiveness='A',naturalness='B',overall='Both Good',human_a='AI',human_b='Unknown')):
            with self.assertRaises(ValueError):fill_and_submit(None,snapshot,mouse,None,answers,Mock())
        snapshot.assert_not_called();mouse.click_box.assert_not_called()
    def run_flow(self, failure=None, manual=False, partial=False, narrator=False):
        from copy import deepcopy
        from conversation_form import fill_and_submit
        image=np.full((800,1200,3),255,np.uint8)
        rows=[]
        for i,key in enumerate(KEYS):
            names=['Human recording','AI-generated'] if key.startswith('human_') else ['Response A','Response B','Both Good','Both Bad']
            rows.append(dict(key=key,options={n:(500+j*150,100+i*80,120,20) for j,n in enumerate(names)},label_box=(20,100+i*80,320,20),selection_state='none',selected=None))
        screen=dict(rows=rows,submit_boxes=[(900,600,100,20)],submit_enabled=True)
        if narrator:
            screen['rows']=rows=rows[1:]
            screen['single_narrator']=True
        bound=(image,deepcopy(screen)); clicks=[]; attempts=[]
        answers=dict(responsiveness='A',naturalness='B',overall='Both Good',human_a='真人',human_b='AI')
        if partial:answers.pop('human_b')
        if failure=='conflict': rows[0].update(selection_state='selected',selected='Response B')
        if failure=='disabled': screen['submit_enabled']=False
        class Mouse:
            def wait(self,t): pass
            def move(self,*args,**kwargs):pass
            def click_box(self,box,shape,before_press):
                before_press(); clicks.append(box)
                for row in rows:
                    for name,position in row['options'].items():
                        px,py,pw,ph=position;cx,cy=box[0]+box[2]/2,box[1]+box[3]/2
                        if px<=cx<=px+pw and py<=cy<=py+ph and failure!='lost_click': row.update(selection_state='selected',selected=name)
        with patch('conversation_form.checked_screen',side_effect=lambda *a,**kw:deepcopy(screen)):
            if failure and not manual:
                with self.assertRaises(RuntimeError):
                    fill_and_submit(None,lambda:image,Mouse(),bound,answers,lambda:attempts.append(True))
            else:
                fill_and_submit(None,lambda:image,Mouse(),bound,answers,lambda:attempts.append(True),submit=not manual,allow_partial=partial)
        return clicks,attempts

    def test_all_five_verified_before_single_submit(self):
        clicks,attempts=self.run_flow()
        self.assertEqual(len(clicks),6)
        self.assertEqual(attempts,[True])

    def test_existing_conflict_is_preserved(self):
        self.assertEqual(self.run_flow('conflict'),([],[]))

    def test_unverified_click_blocks_submission(self):
        clicks,attempts=self.run_flow('lost_click')
        self.assertEqual(len(clicks),1); self.assertEqual(attempts,[])

    def test_disabled_submit_never_clicked(self):
        clicks,attempts=self.run_flow('disabled')
        self.assertEqual(len(clicks),5); self.assertEqual(attempts,[])

    def test_manual_review_fills_five_but_never_clicks_submit(self):
        clicks,attempts=self.run_flow(manual=True)
        self.assertEqual(len(clicks),5);self.assertEqual(attempts,[])

    def test_manual_review_can_fill_only_valid_recommendations(self):
        clicks,attempts=self.run_flow(manual=True,partial=True)
        self.assertEqual(len(clicks),4);self.assertEqual(attempts,[])

    def test_manual_review_preserves_user_edits(self):
        clicks,attempts=self.run_flow('conflict',manual=True)
        self.assertEqual(len(clicks),4);self.assertEqual(attempts,[])

    def test_disabled_submit_does_not_stop_manual_review(self):
        clicks,attempts=self.run_flow('disabled',manual=True)
        self.assertEqual(len(clicks),5);self.assertEqual(attempts,[])


class NarratorSchemaTests(unittest.TestCase):
    def test_explicit_narrator_requires_all_four_rows_and_submit(self):
        from conversation_form import NARRATOR_KEYS
        image=np.full((800,1200,3),255,np.uint8)
        rows=[{'key':key,'options':dict.fromkeys(
            ['Human recording','AI-generated'] if key.startswith('human_') else
            ['Response A','Response B','Both Good','Both Bad'],(1,1,20,20))}
            for key in NARRATOR_KEYS]
        screen=dict(rows=rows,submit_boxes=[(900,700,100,20)],single_narrator=True)
        with patch('conversation_form.read_rating_screen',return_value=screen):
            self.assertEqual(checked_screen(None,image),screen)
            screen['single_narrator']=False
            with self.assertRaises(RuntimeError):checked_screen(None,image)
            screen['single_narrator']=True
            screen['rows']=rows[:-1]
            with self.assertRaises(RuntimeError):checked_screen(None,image)
            screen['rows']=rows
            screen['submit_boxes']=[]
            with self.assertRaises(RuntimeError):checked_screen(None,image)

    def test_narrator_fills_four_then_submits_once(self):
        clicks,attempts=FillWorkflowTests().run_flow(narrator=True)
        self.assertEqual(len(clicks),5)
        self.assertEqual(attempts,[True])

    def test_narrator_manual_fills_four_without_submitting(self):
        clicks,attempts=FillWorkflowTests().run_flow(narrator=True,manual=True)
        self.assertEqual(len(clicks),4)
        self.assertEqual(attempts,[])
