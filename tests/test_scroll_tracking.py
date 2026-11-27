import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
import cv2
import numpy as np
from conversation_form_tracking import relocate
from conversation_form_prefetch import reuse


class ScrollTrackingTests(unittest.TestCase):
    def frame(self):
        image=np.full((700,900,3),255,np.uint8);rng=np.random.default_rng(34)
        rows=[]
        for i,y in enumerate((270,380)):
            boxes={'Response A':(480,y,80,24),'Response B':(600,y,80,24)}
            rows.append({'key':('overall','naturalness')[i],'label_box':(100,y,200,24),'options':boxes})
            for x,a,w,h in [(100,y,200,24),*boxes.values()]:
                image[a:a+h,x:x+w]=rng.integers(0,240,(h,w,3),dtype=np.uint8)
        image[640:664,600:700]=rng.integers(0,240,(24,100,3),dtype=np.uint8)
        return image,{'rows':rows,'submit_boxes':[(600,640,100,24)]}

    def shifted(self,image,dy):
        result=image.copy()
        result[100:600]=cv2.warpAffine(image[100:600],np.float32([[1,0,0],[0,1,dy]]),(900,500),borderValue=(255,255,255))
        return result

    def test_scroll_updates_every_option_but_keeps_fixed_submit(self):
        image,screen=self.frame()
        for dy in (-70,70):
            result=relocate((image,screen),self.shifted(image,dy))
            self.assertIsNotNone(result)
            bound,offset=result
            self.assertEqual(offset['dy'],dy)
            for old,new in zip(screen['rows'],bound[1]['rows']):
                for name,b in old['options'].items():self.assertEqual(new['options'][name],(b[0],b[1]+dy,b[2],b[3]))
            self.assertEqual(bound[1]['submit_boxes'],screen['submit_boxes'])

    def test_changed_option_glyphs_refuse_cached_semantics(self):
        image,screen=self.frame();changed=self.shifted(image,70)
        changed[340:364,480:560]=255
        self.assertIsNone(relocate((image,screen),changed))

    def test_inconsistent_row_motion_is_not_treated_as_uniform_scroll(self):
        image,screen=self.frame();changed=self.shifted(image,70)
        changed[450:474,100:300]=255
        self.assertIsNone(relocate((image,screen),changed))

    def test_reuse_returns_relocated_bound_and_never_clicks(self):
        image,screen=self.frame();new=self.shifted(image,70)
        flow=SimpleNamespace(prefetched_form=(image,screen),grab=lambda h:(new,None),hwnd=1,status=Mock(),mouse=Mock())
        # Exercise the cache fallback; selection extraction is independent.
        with patch('conversation_form_prefetch.check_bound',side_effect=[RuntimeError('scroll'),None]), \
                patch('conversation_form_prefetch.refresh_selections',side_effect=lambda im,rows:rows), \
                patch('conversation_form_prefetch.submit_enabled',return_value=True):
            result=reuse(flow)
        self.assertIsNotNone(result);self.assertEqual(flow.form_tracked_offset['dy'],70)
        flow.mouse.click_box.assert_not_called()

    def test_return_after_scrolling_out_of_view_recovers_original_template(self):
        image,screen=self.frame();current=[self.shifted(image,350)]
        flow=SimpleNamespace(prefetched_form=(image,screen),grab=lambda h:(current[0],None),hwnd=1,status=Mock())
        self.assertIsNone(reuse(flow))
        self.assertIsNotNone(flow.prefetch_template)
        current[0]=image
        self.assertIsNotNone(reuse(flow))

    def test_zoom_does_not_reuse_unscaled_coordinates(self):
        image,screen=self.frame()
        zoomed=cv2.resize(image,None,fx=1.08,fy=1.08)[:image.shape[0],:image.shape[1]]
        self.assertIsNone(relocate((image,screen),zoomed))
