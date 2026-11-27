"""Archived Nov27 startup and A-to-B regressions; all input is virtual."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import cv2
from conversation_auto import ConversationAuto
from conversation_fast_start import reference_start_view,completed_a_unchanged,prepare_successor,locate_successor

FIXTURE=Path(__file__).parent/'fixtures/nov27_reference_speed'


class StartupSpeedTests(unittest.TestCase):
    def test_registered_rubric_cache_rejects_any_changed_pixels(self):
        from conversation_fast_start import known_rule_text
        image=cv2.imread(str(FIXTURE/'header.png'))
        box=(666,382,2396,566)
        self.assertIsNotNone(known_rule_text(image,box))
        changed=image.copy();changed[400,700,0]^=1
        self.assertIsNone(known_rule_text(changed,box))

    def test_live_compressed_badge_uses_local_rescue_not_generic_page_search(self):
        from vision import Detector
        from conversation_auto import read_start_identity
        image=cv2.imread(str(FIXTURE/'header.png'))
        detector=Detector();lines=detector.ui_lines(image,max_aspect=18)
        with patch.object(detector,'read_question_marker',side_effect=AssertionError('no broad badge search')):
            identity,_=read_start_identity(detector,image,lines)
        self.assertEqual(dict(identity),{'prompt':'15897899','run':'31462'})

    def test_badge_batch_keeps_all_three_independent_scale_votes(self):
        import numpy as np
        from vision import Detector
        from tests.test_conversation_reference import line
        engine=Mock()
        same=('Prompt #15097899 Run #31462',.99)
        engine.text_rec.return_value=([same,same,same],0.)
        detector=Detector(ocr=engine)
        image=np.full((70,300,3),255,np.uint8)
        lines=[line(same[0],10,10,200,20)]
        self.assertIsNotNone(detector.marker_consensus(image,lines))
        sizes=[im.shape[:2] for im in engine.text_rec.call_args.args[0]]
        self.assertEqual(len(set(sizes)),3)
        engine.text_rec.return_value=([same,same,('Prompt #15097900 Run #31462',.99)],0.)
        self.assertIsNone(detector.marker_consensus(image,lines))
        engine.assert_not_called()

    def test_prewarm_does_not_capture_audio_or_access_the_page(self):
        from conversation_fast_start import prewarm
        app=SimpleNamespace(root=Mock())
        with patch('threading.Thread') as thread,patch('isolated_ocr.shared_ocr') as ocr, \
             patch('subprocess.run',return_value=SimpleNamespace(returncode=0)) as probe, \
             patch('audio_lab.durable_io.write_json') as save:
            prewarm(app)
            callback=app.root.after.call_args.args[1];callback()
            thread.call_args.kwargs['target']()
            ocr.return_value.ui_lines.assert_called_once()
            command=probe.call_args.args[0]
            self.assertIn('default_speaker()',command[-1])
            self.assertNotIn('recorder',command[-1])
            self.assertFalse(save.call_args.args[1]['recording_started'])
            self.assertEqual(app.conversation_prewarm_state,'ready')

    def test_conversation_start_waits_for_visible_resource_prewarm(self):
        from integrated_app import IntegratedApp
        from task_modes import CONVERSATION
        app=SimpleNamespace(task_mode=Mock(),conversation_prewarm_state='warming',status=Mock())
        app.task_mode.get.return_value=CONVERSATION
        IntegratedApp.confirmed_start(app)
        app.status.set.assert_called_once()


    def scope(self):
        identity=(('prompt','15097899'),('run','31462'))
        return SimpleNamespace(identity=identity,persona_fast_path=True,
            mouse=SimpleNamespace(interference_count=2),player_action_revisions={'A':4,'B':1},
            completed_player_epochs={'A':2},
            completed_a_scope={'identity':identity,'epoch':2,'revision':4})

    def test_completed_a_is_not_found_or_paused_again(self):
        flow=self.scope();flow.find=Mock(side_effect=AssertionError('A must not be rediscovered'))
        ConversationAuto.pause_other_player(flow,'B')
        flow.find.assert_not_called()
        for mutation in ('manual','question','replay','missing_completion'):
            f=copy.deepcopy(flow)
            if mutation=='manual':f.mouse.interference_count+=1
            if mutation=='question':f.identity=(('prompt','15097900'),('run','31462'))
            if mutation=='replay':f.player_action_revisions['A']+=1
            if mutation=='missing_completion':f.completed_player_epochs.clear()
            self.assertFalse(completed_a_unchanged(f),mutation)

    def test_prepared_b_uses_fresh_state_and_no_a_lookup(self):
        from vision import Detector
        image=cv2.imread(str(FIXTURE/'handover.png'))
        with tempfile.TemporaryDirectory() as tmp:
            flow=self.scope();flow.folder=Path(tmp)
            flow.detector=Detector();flow.hwnd=1;flow.grab=Mock(return_value=(image,None))
            flow.mouse.check=Mock();flow.scroll_page=Mock();flow.find=Mock()
            flow.quick_dialogue_view=lambda:ConversationAuto.quick_dialogue_view(flow)
            prepare_successor(flow,{'timer':(0,85)})
            view=locate_successor(flow)
            self.assertEqual(view[1]['name'],'B')
            self.assertEqual(view[1]['timer'],(85,85))
            flow.find.assert_not_called();flow.scroll_page.assert_not_called()
            self.assertFalse(json.loads((flow.folder/'B_handover.json').read_text())['A_relocated'])

    def test_changed_b_hint_cannot_authorize_old_controls(self):
        flow=self.scope();prepare_successor(flow,{'timer':(0,85)})
        flow.quick_dialogue_view=Mock();flow.player_action_revisions['B']+=1
        self.assertIsNone(locate_successor(flow))
        flow.quick_dialogue_view.assert_not_called()

    def test_header_ocr_excludes_the_transcript_and_missing_b_does_not_trigger_repair(self):
        from vision import Detector
        image=cv2.imread(str(FIXTURE/'header.png'))
        with tempfile.TemporaryDirectory() as tmp:
            detector=Detector();calls=[];read=detector.ui_lines
            def traced(frame,**kwargs):
                calls.append((frame.shape,kwargs['max_aspect']))
                return read(frame,**kwargs)
            detector.ui_lines=traced
            flow=SimpleNamespace(folder=Path(tmp),identity=(),hwnd=1,detector=detector,
                mouse=Mock(),grab=Mock(return_value=(image,None)),scroll_page=Mock())
            result=reference_start_view(flow)
            self.assertIsNotNone(result)
            self.assertTrue({'Reference1','Reference2','A'}<=result[2].keys())
            self.assertEqual(calls[0][1],18)
            self.assertEqual(calls[0][0][0],round(image.shape[0]*.6))
            self.assertTrue(json.loads((flow.folder/'fast_start_observation.json').read_text())['registered_rule_pixels_reused'])
            self.assertLess(calls[1][0][0],image.shape[0])
            self.assertLessEqual(len(calls),3)
            for shape,_ in calls[1:]:self.assertLess(shape[0],image.shape[0])
            flow.scroll_page.assert_not_called()

    def test_real_recording_recovery_keeps_a_untouched_and_never_finds_it(self):
        from tests.test_conversation_record_pipeline_offline import ArchivedRecordFlow
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            flow=ArchivedRecordFlow(tmp,True)
            flow.persona_fast_path=True;flow.mouse.interference_count=0
            flow.player_action_revisions={};flow.completed_player_epochs={'A':0}
            flow.completed_a_scope={'identity':tuple(flow.identity),'epoch':0,'revision':0}
            prepare_successor(flow,{'timer':(0,17)})
            flow.quick_dialogue_view=lambda:(flow.backend.picture('B')[0],[],{'B':flow.backend.picture('B')[1]})
            find=flow.find;seen=[]
            def only_b(name):
                seen.append(name);self.assertEqual(name,'B');return find(name)
            flow.find=only_b
            a=Path(tmp)/'A.wav';a.write_bytes(b'complete A capture')
            digest=hashlib.sha256(a.read_bytes()).hexdigest()
            with patch('conversation_auto.time.monotonic',side_effect=lambda:flow.backend.now):flow.record('B')
            self.assertEqual(hashlib.sha256(a.read_bytes()).hexdigest(),digest)
            self.assertTrue(json.loads((Path(tmp)/'B_playback.json').read_text())['complete_playback_observed'])
            self.assertNotIn('A',seen)
