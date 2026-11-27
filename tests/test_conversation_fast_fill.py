import json
from pathlib import Path
import unittest
from unittest.mock import Mock,patch
import cv2
from conversation_form import fill_and_submit
from rating_reader import refresh_selections


class FastFillTests(unittest.TestCase):
    def test_second_click_waits_for_lagged_ack_and_stays_inside_text(self):
        from copy import deepcopy
        import numpy as np
        image=np.zeros((100,300,3),np.uint8)
        base={'rows':[{'key':'speaker','options':{'A':(10,10,40,20),'B':(80,10,40,20)},
                      'selection_state':'none','selected':None}],
              'submit_boxes':[(200,60,60,20)],'submit_enabled':False}
        mouse=Mock();mouse.interference_count=0
        counts={'clicks':0,'polls':0}
        def scan(*args,**kwargs):
            result=deepcopy(base)
            if counts['clicks']==2:
                counts['polls']+=1
                if counts['polls']>=3:result['rows'][0].update(selection_state='selected',selected='B')
            return result
        def click(box,shape,before_press,**kwargs):
            before_press()
            self.assertGreaterEqual(box[0],80);self.assertLessEqual(box[0]+box[2],120)
            self.assertGreaterEqual(box[1],10);self.assertLessEqual(box[1]+box[3],30)
            counts['clicks']+=1
        mouse.click_box.side_effect=click
        with patch('remote_ratings.same_layout',return_value=False), \
             patch('conversation_form.checked_screen',side_effect=scan), \
             patch('conversation_form.check_bound'):
            fill_and_submit(None,lambda:image,mouse,(image,base),{'speaker':'B'},Mock(),
                            submit=False,fast=True,keys=('speaker',))
        self.assertEqual(counts['clicks'],2);self.assertGreaterEqual(counts['polls'],3)

    def test_nov11_first_selection_compression_keeps_verified_form(self):
        import numpy as np
        from conversation_form import check_bound
        from remote_ratings import same_layout
        folder=Path(__file__).parent/'fixtures'
        before=cv2.imread(str(folder/'nov11_both_good_before.png'))
        after=cv2.imread(str(folder/'nov11_both_good_after.png'))
        screen=json.loads((folder/'nov11_both_good_form.json').read_text(encoding='utf-8'))
        self.assertTrue(same_layout(before,after,screen['rows'],label_limit=6))
        rows=refresh_selections(after,screen['rows'])
        self.assertEqual(rows[0]['selected'],'Both Good')
        self.assertTrue(all(row['selection_state']=='none' for row in rows[1:]))
        check_bound((before,screen),after,{**screen,'rows':rows})
        changed=after.copy();x,y,w,h=screen['rows'][1]['label_box'];changed[y:y+h,x:x+w]=0
        self.assertFalse(same_layout(before,changed,screen['rows'],label_limit=6))

    def test_complete_observation_binds_form_without_a_second_ocr_pass(self):
        from conversation_form import observed_screen
        from vision import Detector
        import time
        image=cv2.imread(str(Path(__file__).parent/'fixtures/nov11_conversation_empty_form.png'))
        detector=Detector()
        lines=detector.ui_lines(image,max_aspect=24)
        screen=observed_screen(image,lines)
        self.assertIsNotNone(screen)
        self.assertEqual({row['key'] for row in screen['rows']},
                         {'responsiveness','naturalness','overall','human_a','human_b'})
        self.assertTrue(all(row['selection_state']=='none' for row in screen['rows']))
        self.assertIsNone(observed_screen(image,[entry for entry in lines if 'Submit' not in entry[1]]))

    def test_nov11_empty_neighbor_does_not_hide_real_selected_a(self):
        folder=Path(__file__).parent/'fixtures'
        screen=json.loads((folder/'nov11_conversation_bound_form.json').read_text(encoding='utf-8'))
        empty=cv2.imread(str(folder/'nov11_conversation_empty_form.png'))
        selected=cv2.imread(str(folder/'nov11_conversation_selected_form.png'))
        self.assertTrue(all(row['selection_state']=='none' for row in refresh_selections(empty,screen['rows'])))
        rows=refresh_selections(selected,screen['rows'])
        self.assertEqual([row['selected'] for row in rows],
                         ['Response A','Response A','Response A','Human recording','Human recording'])
        self.assertTrue(all(row['selection_state']=='selected' for row in rows))

    def test_delayed_b_selection_is_observed_without_second_click(self):
        from copy import deepcopy
        import numpy as np
        image=np.zeros((100,300,3),np.uint8)
        base={'rows':[{'key':'speaker','options':{'A':(10,10,40,20),'B':(80,10,40,20)},
                       'selection_state':'none','selected':None}],
              'submit_boxes':[(200,60,60,20)],'submit_enabled':True}
        mouse=Mock();mouse.interference_count=0
        frames=[0]
        def scan(*args,**kwargs):
            screen=deepcopy(base)
            if mouse.click_box.call_count:
                frames[0]+=1
                if frames[0]>=3:screen['rows'][0].update(selection_state='selected',selected='B')
            return screen
        mouse.click_box.side_effect=lambda *args,before_press,**kwargs:before_press()
        with patch('remote_ratings.same_layout',return_value=False), \
                patch('conversation_form.checked_screen',side_effect=scan), \
                patch('conversation_form.check_bound'):
            fill_and_submit(None,lambda:image,mouse,(image,base),{'speaker':'B'},Mock(),
                            submit=False,fast=True,keys=('speaker',))
        self.assertEqual(mouse.click_box.call_count,1)
        self.assertGreaterEqual(frames[0],3)

    def test_real_selected_form_and_pointer_over_submit_need_no_repeat_ocr(self):
        folder=Path(__file__).parent/'fixtures'
        before=cv2.imread(str(folder/'nov4_conversation_before.png'))
        after=cv2.imread(str(folder/'nov4_submit_pointer.png'))
        screen=json.loads((folder/'nov4_conversation_form.json').read_text())
        screen['rows']=refresh_selections(before,screen['rows'])
        answers=dict(responsiveness='Both Good',naturalness='A',overall='Both Good',human_a='AI',human_b='AI')
        mouse=Mock();commit=Mock()
        mouse.click_box.side_effect=lambda box,shape,before_press:before_press()
        with patch('conversation_form.checked_screen',side_effect=AssertionError('repeated OCR')):
            fill_and_submit(None,lambda:after,mouse,(before,screen),answers,commit,fast=True)
        commit.assert_called_once()
        mouse.click_box.assert_called_once()
        box=mouse.click_box.call_args.args[0]
        self.assertGreaterEqual(box[1],screen['submit_boxes'][0][1]+screen['submit_boxes'][0][3]-1)

    def test_changed_label_cannot_use_the_cached_controls(self):
        folder=Path(__file__).parent/'fixtures'
        before=cv2.imread(str(folder/'nov4_conversation_before.png'))
        after=cv2.imread(str(folder/'nov4_submit_pointer.png'))
        screen=json.loads((folder/'nov4_conversation_form.json').read_text())
        screen['rows']=refresh_selections(before,screen['rows'])
        x,y,w,h=screen['rows'][0]['label_box'];after[y:y+h,x:x+w]=0
        mouse=Mock()
        answers=dict(responsiveness='Both Good',naturalness='A',overall='Both Good',human_a='AI',human_b='AI')
        with patch('conversation_form.checked_screen',side_effect=RuntimeError('changed page')):
            with self.assertRaises(RuntimeError):
                fill_and_submit(None,lambda:after,mouse,(before,screen),answers,Mock(),fast=True)
        mouse.click_box.assert_not_called()


if __name__=='__main__':unittest.main()
