import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from conversation_form_prefetch import prepare,reuse


class PrefetchTests(unittest.TestCase):
    def test_real_cached_form_restores_web_short_listening_without_ocr(self):
        import json,tempfile,threading
        from pathlib import Path
        from conversation_auto import ConversationAuto
        from conversation_form_prefetch import restore_template
        source=Path('tests/fixtures/dec02_cached_short_listen')
        self.assertFalse(json.loads((source/'receipt.json').read_text())['question_instructions_existed'])
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            flow=ConversationAuto.__new__(ConversationAuto)
            flow.folder=Path(tmp);flow.identity=tuple(map(tuple,json.loads((source/'identity.json').read_text())))
            flow.durations={'A':88.1,'B':85.7};flow.status=Mock();flow.event=threading.Event()
            flow.detector=Mock();flow.mouse=Mock()
            self.assertTrue(restore_template(flow,source))
            self.assertTrue(flow.configure_rationale_short_listening())
            self.assertEqual([a.player for a in flow.replay_driver.queue],['A','B'])
            self.assertEqual(json.loads((flow.folder/'listening_plan.json').read_text())['source'],'webpage_players')
            flow.detector.rating_lines.assert_not_called();flow.mouse.click_box.assert_not_called()

    def test_cached_instructions_fail_closed_and_preserve_existing_evidence(self):
        import json,tempfile,copy
        from pathlib import Path
        from conversation_form_prefetch import restore_cached_instructions
        source=Path('tests/fixtures/dec02_cached_short_listen')
        original=json.loads((source/'rating_form_cache.json').read_text())
        identity=json.loads((source/'identity.json').read_text())
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            flow=SimpleNamespace(folder=Path(tmp),identity=identity)
            variants=[]
            for key,value in [('rationale_required',False),('overall_only',False),('preference_scope','persona_likeness'),('submit_boxes',[])]:
                screen=copy.deepcopy(original);screen[key]=value;variants.append(screen)
            screen=copy.deepcopy(original);screen['rows'][0]['key']='speaker';variants.append(screen)
            for screen in variants:self.assertFalse(restore_cached_instructions(flow,source,screen))
            flow.identity=[['prompt','wrong']]
            self.assertFalse(restore_cached_instructions(flow,source,original))
            flow.identity=identity
            path=flow.folder/'question_instructions.json';path.write_text('{"identity": "other"}')
            self.assertFalse(restore_cached_instructions(flow,source,original))
            self.assertEqual(path.read_text(),'{"identity": "other"}')

    def test_prepare_cached_tuple_materializes_gate_without_navigation(self):
        import json,tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            flow=self.flow();flow.folder=Path(tmp)
            (flow.folder/'identity.json').write_text(json.dumps(flow.identity))
            screen=json.loads(Path('tests/fixtures/dec02_cached_short_listen/rating_form_cache.json').read_text())
            flow.prefetched_form=(flow.top.return_value[0],screen)
            prepare(flow,('overall',))
            self.assertTrue((flow.folder/'question_instructions.json').exists())
            flow.top.assert_not_called();flow.scroll_page.assert_not_called()
            flow.detector.rating_lines.assert_not_called()

    def test_failed_early_identity_read_can_retry_but_is_bounded(self):
        flow=self.flow()
        with patch('conversation_form_prefetch._prepare',return_value=None) as attempt:
            for _ in range(5):prepare(flow,('overall',))
        self.assertEqual(attempt.call_count,3)

    def test_question_inventory_keeps_item_description_options_and_rationale_requirement(self):
        import json,tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            flow=self.flow();flow.folder=Path(tmp);flow.detector.rating_lines.return_value=[]
            screen={'rows':[{'key':'overall','name':'Overall Preference','description':'Judge how it is spoken',
                             'options':{'Response A':(1,2,3,4),'Response B':(5,2,3,4)}}],
                    'rationale_required':True,'rationale_minimum_characters':50}
            with patch('conversation_form_prefetch.checked_screen',return_value=screen):prepare(flow,('overall',))
            data=json.loads((flow.folder/'question_instructions.json').read_text())
            self.assertEqual(data['required_keys'],['overall'])
            self.assertEqual(data['rating_items'][0]['description'],'Judge how it is spoken')
            self.assertEqual(data['rating_items'][0]['options'],['Response A','Response B'])
            self.assertEqual(data['rationale_minimum_characters'],50)
            flow.mouse.click_box.assert_not_called()

    def test_old_compact_cache_without_question_scope_is_not_restored(self):
        import json,tempfile
        from pathlib import Path
        from conversation_form_prefetch import restore_template
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            p=Path(tmp);screen={'rows':[{'key':'overall'}],'submit_boxes':[(1,2,3,4)],'overall_only':True}
            path=p/'rating_form_cache.json';path.write_text(json.dumps(screen))
            with patch('conversation_form_prefetch.cv2.imread',return_value=np.zeros((20,20,3),np.uint8)):
                self.assertFalse(restore_template(SimpleNamespace(),p))
                screen['preference_scope']='conversation_overall';path.write_text(json.dumps(screen))
                self.assertTrue(restore_template(SimpleNamespace(),p))

    def flow(self):
        image=np.zeros((100,200,3),np.uint8)
        return SimpleNamespace(identity=(('prompt','15563185'),('run','29214')),
            top=Mock(return_value=(image,[(None,'Prompt #15563185 Run #29214',.99)],{})),
            same_identity_pixels=Mock(return_value=False),scroll_page=Mock(),mouse=Mock(),
            grab=Mock(return_value=(image,None)),hwnd=1,detector=Mock(),status=Mock(),event=Mock())

    def test_prepare_is_once_per_question_and_does_not_select_any_answer(self):
        flow=self.flow()
        with patch('conversation_form_prefetch.checked_screen',return_value={'rows':[]}) as scan:
            prepare(flow,('speaker',));prepare(flow,('speaker',))
        scan.assert_called_once();flow.scroll_page.assert_not_called()
        flow.mouse.click_box.assert_not_called()

    def test_different_question_does_not_cache_a_form(self):
        flow=self.flow();image=flow.top.return_value[0];flow.top.return_value=(image,[(None,'Prompt #15563186 Run #29214',.99)],{})
        with patch('conversation_form_prefetch.checked_screen') as scan:prepare(flow,('speaker',))
        scan.assert_not_called();flow.scroll_page.assert_not_called()

    def test_bound_player_layout_and_identity_pixels_do_not_rescan_top(self):
        flow=self.flow();flow.player_layout_identity=flow.identity
        flow.same_identity_pixels.return_value=True
        with patch('conversation_form_prefetch.checked_screen',return_value={'rows':[]}):prepare(flow,('speaker',))
        flow.top.assert_not_called();flow.detector.read_question_marker.assert_not_called()
        flow.scroll_page.assert_not_called()

    def test_changed_view_invalidates_cache_instead_of_clicking_old_coordinates(self):
        flow=self.flow();flow.prefetched_form=(flow.top.return_value[0],{'rows':[],'submit_boxes':[]})
        with patch('conversation_form_prefetch.refresh_selections',return_value=[]), \
                patch('conversation_form_prefetch.submit_enabled',return_value=True), \
                patch('conversation_form_prefetch.check_bound',side_effect=RuntimeError('page moved')):
            self.assertIsNone(reuse(flow))
        self.assertIsNone(flow.prefetched_form);flow.mouse.click_box.assert_not_called()
