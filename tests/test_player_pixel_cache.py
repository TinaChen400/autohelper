import unittest
import json,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from player_pixel_cache import remember,lookup


class PlayerCacheTests(unittest.TestCase):
    def setup(self):
        return SimpleNamespace(identity=(('prompt','15563185'),('run','29214'))),np.zeros((300,400,3),np.uint8),{
            'name':'A','header':(20,80,100,20),'button':(20,110,60,20),'timer':(0,76),'control':'play a'}

    def test_layout_read_alone_cannot_replace_independent_timer_verification(self):
        f,image,p=self.setup();remember(f,image,p)
        self.assertIsNone(lookup(f,image,p))
        self.assertEqual(lookup(f,image,p,require_state=False),p)

    def test_identical_verified_row_is_reused_but_one_changed_timer_pixel_is_not(self):
        f,image,p=self.setup();remember(f,image,p,state_verified=True)
        self.assertEqual(lookup(f,image.copy(),p),p)
        changed=image.copy();changed[120,200]=255
        self.assertIsNone(lookup(f,changed,p))

    def test_outside_player_animation_does_not_repeat_local_ocr(self):
        f,image,p=self.setup();remember(f,image,p,state_verified=True)
        changed=image.copy();changed[299,399]=255
        self.assertEqual(lookup(f,changed,p),p)

    def test_new_identity_or_moved_anchor_cannot_use_the_cached_player(self):
        f,image,p=self.setup();remember(f,image,p,state_verified=True)
        self.assertIsNone(lookup(f,image,{**p,'header':(20,81,100,20)}))
        f.identity=(('prompt','15563186'),('run','29214'))
        self.assertIsNone(lookup(f,image,p))

    def test_returned_player_cannot_modify_cached_state(self):
        f,image,p=self.setup();remember(f,image,p,state_verified=True)
        value=lookup(f,image,p);value['timer']=(76,76)
        self.assertEqual(lookup(f,image,p)['timer'],(0,76))

    def test_seek_back_reuses_verified_state_but_unseen_pixels_require_ocr(self):
        f,image,p=self.setup();remember(f,image,p,state_verified=True)
        playing=image.copy();playing[120,200]=127
        remember(f,playing,{**p,'timer':(4,76),'control':'pause'},state_verified=True)
        self.assertEqual(lookup(f,image,p)['timer'],(0,76))
        self.assertEqual(lookup(f,playing,p)['timer'],(4,76))
        unknown=image.copy();unknown[120,200]=80
        self.assertIsNone(lookup(f,unknown,p))

    def test_layout_discovery_does_not_erase_verified_state_history(self):
        f,image,p=self.setup();remember(f,image,p,state_verified=True)
        changed=image.copy();changed[120,200]=127
        remember(f,changed,{**p,'timer':(4,76)})
        self.assertIsNone(lookup(f,changed,p))
        self.assertEqual(lookup(f,image,p)['timer'],(0,76))
        f.identity=(('prompt','999'),)
        self.assertIsNone(lookup(f,image,p))

    def test_production_cache_read_persists_observation_without_ocr(self):
        from conversation_auto import ConversationAuto
        f,image,p=self.setup();flow=object.__new__(ConversationAuto)
        flow.identity=f.identity;flow.mouse=Mock();flow.grab=Mock(return_value=(image,None));flow.hwnd=0
        flow.detector=Mock();flow.detector.ui_lines.side_effect=AssertionError('unexpected OCR')
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'artifacts') as folder:
            flow.folder=Path(folder);remember(flow,image,p,state_verified=True)
            self.assertEqual(flow.read_player(p)[1]['timer'],(0,76))
            row=json.loads((flow.folder/'playback_journal.jsonl').read_text())
            self.assertTrue(row['unchanged_pixels_cache_hit']);self.assertEqual(row['current'],0)
        flow.detector.ui_lines.assert_not_called()
