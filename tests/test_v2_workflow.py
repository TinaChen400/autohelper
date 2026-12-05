import json,tempfile,unittest,wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from v2_policy import recognize,coverage
from conversation_v2 import ConversationV2

class V2PolicyTests(unittest.TestCase):
    def test_page_scan_keeps_top_middle_bottom_and_rejects_extra_dimension(self):
        from v2_page_scan import scan
        image=np.zeros((100,100,3),dtype=np.uint8)
        lines=[(np.zeros((4,2)), 'Conversation A Conversation B same conversation Overall Preference', .99)]
        identity=(('prompt','12345678'),('run','12345'))
        for extra in (False,True):
            with tempfile.TemporaryDirectory() as d:
                flow=SimpleNamespace(folder=Path(d),hwnd=1,mouse=SimpleNamespace(check=Mock(),wait_observation=Mock()),grab=Mock(return_value=(image,)),scroll_page=Mock(),log=Mock())
                anchors=({},['overall','naturalness'] if extra else ['overall'])
                with patch('v2_page_scan.read_view',return_value=(image,lines,{})),patch('v2_page_scan.question_marker',return_value=identity),patch('v2_page_scan.body_same',side_effect=[False,True,True]),patch('v2_page_scan.observed_anchors',return_value=anchors):
                    if extra:
                        with self.assertRaisesRegex(RuntimeError,'其他评分维度'):scan(flow)
                    else:
                        scan(flow)
                        report=json.loads((Path(d)/'v2_page_scan.json').read_text(encoding='utf-8'))
                        self.assertTrue(report['bottom_reached']);self.assertEqual(len(report['views']),4)
                        self.assertTrue((Path(d)/'v2_page_bottom.png').exists())
    def test_page_scan_does_not_call_unresponsive_scroll_bottom(self):
        from v2_page_scan import scan
        image=np.zeros((100,100,3),dtype=np.uint8)
        lines=[(np.zeros((4,2)), 'Conversation A Conversation B same conversation Overall Preference', .99)]
        with tempfile.TemporaryDirectory() as d:
            flow=SimpleNamespace(folder=Path(d),hwnd=1,mouse=SimpleNamespace(check=Mock(),wait_observation=Mock()),grab=Mock(return_value=(image,)),scroll_page=Mock(),log=Mock())
            with patch('v2_page_scan.read_view',return_value=(image,lines,{})),patch('v2_page_scan.question_marker',return_value=(('prompt','12345678'),('run','12345'))),patch('v2_page_scan.body_same',return_value=True),patch('v2_page_scan.observed_anchors',return_value=({},['overall'])):
                with self.assertRaisesRegex(RuntimeError,'未确认滚到页尾'):scan(flow,max_views=4)

    def test_visible_rationale_with_missing_footer_scrolls_down(self):
        from v2_form_navigation import should_scroll_down
        lines=[(None,'Overall Preference',.99),(None,'Rationale for Overall Preference',.99)]
        self.assertTrue(should_scroll_down(lines,default=False))
        self.assertFalse(should_scroll_down(lines+[(None,'Cannot evaluate this pair?',.99)],default=False))

    def test_resume_prestart_uses_current_scan_if_last_observation_missing(self):
        from v2_parallel import prestart
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            (folder/'v2_initial_observation.json').write_text(json.dumps({'lines':[{'text':'Conversation A Conversation B same conversation Overall Preference'}]}))
            for name in 'AB':(folder/(name+'_playback.json')).write_text(json.dumps({'coverage':{'ratio':1}}))
            flow=SimpleNamespace(folder=folder,identity=(('prompt','12345678'),('run','12345')),log=Mock())
            with patch('v2_parallel.subprocess.Popen') as launch:
                launch.return_value.pid=1
                prestart(flow)
            self.assertTrue((folder/'v2_analysis_observation.json').exists())
            self.assertEqual(json.loads((folder/'v2_analysis_observation.json').read_text())['identity'],[['prompt','12345678'],['run','12345']])

    def test_form_direction_uses_content_not_question_or_fixed_layout(self):
        from v2_form_navigation import should_scroll_down
        for words in ('Overall Preference','Rationale','Briefly explain','Conversation A','Conversation B'):
            for score in (.61,.99):
                self.assertTrue(should_scroll_down([(None,words,score),(None,'Submit ratings',.99)]))
        self.assertFalse(should_scroll_down([(None,'Cannot evaluate this pair?',.99),(None,'Submit ratings',.99)],default=True))
        self.assertFalse(should_scroll_down([(None,'Submit ratings',.99)]))

    def test_rationale_registry_is_guidance_not_audio_evidence(self):
        from v2_rationale_rules import guidance
        text=guidance()
        self.assertIn('never audio evidence',text)
        config=json.loads(Path('assets/task_type_snapshots/overall_v2_rationale_rules.json').read_text(encoding='utf-8'))
        self.assertEqual(len(config['structures']),8);self.assertEqual(len(config['topics']),9)
        self.assertIn('Use only current audio facts',text)

    def test_first_gate_records_before_click_and_adopts_auto_b_without_replay(self):
        flow=ConversationV2.__new__(ConversationV2);flow.durations={};flow.log=Mock()
        a={'name':'A','timer':(0,20),'control':'play a'}
        b={'name':'B','timer':(1,20),'control':'pause'}
        events=[]
        flow.start_capture=Mock(side_effect=lambda n:events.append('record_'+n))
        flow.finish_capture=Mock(side_effect=lambda n,*a:events.append('saved_'+n))
        flow.find_visible_player=Mock(side_effect=[(None,{**a,'timer':(2,20),'control':'pause'}),(None,b)])
        flow.wait_end=Mock(return_value=[{'current':20,'total':20,'monotonic':20}])
        flow.start_recording_player=Mock()
        with patch('conversation_v2.start_listening_button',return_value=(1,2,3,4)), \
             patch('conversation_auto.ConversationAuto.ensure_listening_started',side_effect=lambda *a,**k:events.append('gate_click')):
            flow.ensure_listening_started((None,[],{'A':a,'B':b}))
        self.assertEqual(events,['record_A','gate_click','saved_A','record_B','saved_B'])
        flow.start_recording_player.assert_not_called()
        flow.record('A');flow.record('B')
        self.assertEqual(flow.start_capture.call_count,2)
    def test_equivalent_dynamic_single_form_does_not_reenable_audio_abba_or_e4b(self):
        from v2_policy import registered_overall_profile
        from audio_lab.paired_preference_check import applicable
        p={'id':'verified_adaptive_conversation_form','scope':'spoken_delivery','required_answers':['overall'],'rationale_required':True}
        self.assertFalse(applicable(registered_overall_profile(p)))
        multi={**p,'required_answers':['naturalness','overall']}
        self.assertEqual(registered_overall_profile(multi),multi)
    def test_combined_partial_labels_pass_but_conflicting_task_does_not(self):
        text='Conversation A Conversation B same conversation Overall Preference'
        self.assertTrue(recognize(text)['accepted'])
        self.assertEqual(recognize(text)['score'],.7)
        self.assertFalse(recognize(text+' who is speaking')['accepted'])
        self.assertFalse(recognize('Tts Multiturn Conversation Elo Start listening')['accepted'])

    def test_coverage_is_played_interval_not_recorder_waiting_time(self):
        rows=[{'current':0,'monotonic':100},{'current':60,'monotonic':160}]
        self.assertEqual(coverage(rows,100)['ratio'],.6)
        self.assertEqual(coverage([{'current':0,'monotonic':0},{'current':0,'monotonic':80}],100)['ratio'],0)
        with self.assertRaises(RuntimeError):coverage([{'current':0,'monotonic':0},{'current':70,'monotonic':1}],100)

    def test_sixty_percent_saved_without_claiming_full_and_silence_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);capture=root/'capture';capture.mkdir()
            with wave.open(str(capture/'whole.wav'),'wb') as w:
                w.setnchannels(1);w.setsampwidth(2);w.setframerate(100)
                w.writeframes(np.ones(6000,dtype='<i2').tobytes())
            (capture/'capture_status.json').write_text(json.dumps({'state':'saved','pcm_peak':1}))
            flow=SimpleNamespace(folder=root,current_capture_folder=capture,stop_capture=Mock(),log=Mock(),
                identity=(('prompt','12345678'),('run','12345')),mouse=SimpleNamespace(interference_count=0))
            rows=[{'current':0,'monotonic':0},{'current':60,'monotonic':60}]
            ConversationV2.finish_capture(flow,'A',100,rows)
            saved=json.loads((root/'A_playback.json').read_text())
            self.assertFalse(saved['complete_playback_observed']);self.assertEqual(saved['coverage']['ratio'],.6)
            with wave.open(str(capture/'whole.wav'),'wb') as w:
                w.setnchannels(1);w.setsampwidth(2);w.setframerate(100);w.writeframes(bytes(12000))
            with self.assertRaisesRegex(RuntimeError,'无有效音频'):ConversationV2.finish_capture(flow,'B',100,rows)

    def test_ready_result_does_not_pause_web_audio(self):
        driver=SimpleNamespace(queue=[1,2],active={'playing':True},progress=Mock(),stop_fast=Mock())
        f=SimpleNamespace(replay_driver=driver,log=Mock())
        ConversationV2.finish_replays(f,0)
        driver.stop_fast.assert_not_called();self.assertIsNone(driver.active);self.assertEqual(driver.queue,[])

    def test_fill_submits_once_without_final_ocr_and_preserves_existing_choice(self):
        import v2_fill
        empty={'key':'overall','selection_state':'none','selected':None,'options':{'Response A':(10,10,20,10)}}
        selected={**empty,'selection_state':'selected','selected':'Response A'}
        frame=np.full((100,120,3),255,np.uint8);screen={'rows':[empty],'submit_boxes':[(10,80,40,10)]}
        mouse=Mock();detector=Mock();commit=Mock();typed=Mock(return_value=(frame,screen))
        with patch('v2_fill.refresh_selections',side_effect=[[empty],[selected]]), \
             patch('conversation_form.control_box',return_value=(10,80,40,10)),patch('v2_fill.record'):
            v2_fill.fill(detector,lambda:frame,mouse,(frame,screen),{'overall':'A'},commit,
                         submit=True,before_ready=typed,diagnostics=None)
            typed.assert_called_once();detector.ui_lines.assert_not_called()
            self.assertEqual(mouse.click_box.call_count,2)
            mouse.click_box.call_args.kwargs['before_press']();commit.assert_called_once()
        conflict={**selected,'selected':'Response B'}
        with patch('v2_fill.refresh_selections',return_value=[conflict]):
            with self.assertRaisesRegex(RuntimeError,'保留已有不同人工选项'):
                v2_fill.fill(detector,lambda:frame,mouse,(frame,screen),{'overall':'A'},commit,
                             submit=True,before_ready=typed,diagnostics=None)

if __name__=='__main__':unittest.main()
