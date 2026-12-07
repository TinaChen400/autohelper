import json,tempfile,unittest,wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from v2_policy import recognize,coverage
from conversation_v2 import ConversationV2

class V2PolicyTests(unittest.TestCase):
    def test_real_neutral_option_pixels_are_selected_only_after_click(self):
        import cv2,hashlib
        from v2_selection import refresh
        folder=Path(__file__).parent/'fixtures/dec05_v2_tie_selection'
        for case in json.loads((folder/'expected.json').read_text())['cases']:
            path=folder/case['image'];self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),case['sha256'])
            row=refresh(cv2.imread(str(path)),[{'key':'overall','options':case['options']}])[0]
            self.assertEqual(row['selected'],case['expected'])
            self.assertEqual(row['selection_state'],'selected' if case['expected'] else 'none')
    def test_prefetched_form_cannot_survive_return_to_header_by_white_pixel_match(self):
        from v2_form_binding import reuse_current
        image=np.full((100,200,3),255,dtype=np.uint8)
        old={'overall_only':True,'rows':[{'key':'overall'}]}
        flow=SimpleNamespace(detector=Mock(),log=Mock(),prefetched_form=('old',old))
        with patch('v2_form_binding.read',side_effect=RuntimeError('Current page shows header, not form')):
            self.assertIsNone(reuse_current(flow,('old',old),image,0))
        self.assertEqual(flow.prefetched_form,('old',old))
        self.assertFalse(flow.log.call_args.kwargs['cached_coordinates_used'])
    def test_unreadable_half_size_form_retries_native_anchors_before_direction(self):
        from v2_form_reader import attach
        q=np.array([[20,20],[200,20],[200,40],[20,40]])
        image=np.full((1000,2000,3),255,dtype=np.uint8)
        def read(pixels,**kwargs):return [(q,'soft unreadable text',.9)] if pixels.shape[1]==1000 else [(q,'Overall Preference',.99)]
        detector=SimpleNamespace(rating_lines=Mock(),ui_lines=Mock(side_effect=read))
        attach(detector);lines=detector.rating_lines(image)
        self.assertIn('Overall Preference',[t for _,t,s in lines])
        self.assertEqual(detector.ui_lines.call_count,2)
    def test_navigation_missing_or_codec_softened_anchors_never_implies_top_overscroll(self):
        from v2_form_navigation import action
        self.assertEqual(action([],default=False),'down')
        self.assertEqual(action([(None,'Overal Preferenee',.95)],default=False),'down')
        self.assertEqual(action([(None,'Cannot evaluate this pair?',.95)],default=False),'up')
    def test_resume_uses_actual_two_full_percentages_but_never_unheard_zero(self):
        ident=(('prompt','16454186'),('run','34150'));image=np.full((200,500,3),255,dtype=np.uint8)
        with tempfile.TemporaryDirectory() as root:
            source=Path(root)/'source';source.mkdir()
            (source/'identity.json').write_text(json.dumps(ident))
            for name,total in (('A',78),('B',65)):
                import hashlib
                with wave.open(str(source/(name+'.wav')),'wb') as wav:
                    wav.setparams((1,2,8000,0,'NONE','not compressed'));wav.writeframes(b'\x01\x00'*(total*8000))
                digest=hashlib.sha256((source/(name+'.wav')).read_bytes()).hexdigest()
                (source/(name+'_playback.json')).write_text(json.dumps({'identity':dict(ident),'expected_seconds':total,'audio_sha256':digest}))
            for index,(text,accepted) in enumerate((('A 100% - B 100% hes.rd',True),('A 100% B 0% heard',False),('A 10% B 100% heard',False),('A 100% B 100% not heard',False))):
                f=ConversationV2.__new__(ConversationV2);f.identity=ident;f.capture_resume_source=source
                f.folder=Path(root)/str(index);f.folder.mkdir();f.mouse=Mock();f.hwnd=1;f.grab=Mock(return_value=(image,));f.durations={};f.log=Mock()
                f.detector=SimpleNamespace(ui_lines=Mock(return_value=[(np.zeros((4,2)),text,.99)]))
                with patch('rating_reader.question_marker',return_value=ident),patch('conversation_auto.ConversationAuto.complete_resume_page_playback') as parent:
                    f.complete_resume_page_playback((image,[],{}));self.assertEqual(parent.call_count,int(not accepted))
                if accepted:
                    record=json.loads((f.folder/'resume_page_playback.json').read_text());self.assertFalse(record['new_playback_performed']);self.assertTrue(record['archive_validation_still_required'])
    def test_minimum_label_alias_requires_consistent_literal_numbers(self):
        from v2_form_reader import reread_heading
        q=np.array([[10,10],[400,10],[400,40],[10,40]])
        image=np.full((100,500,3),255,dtype=np.uint8);raw=(q,'Rationale for Overall Preference (minlinum 5Q characters)',.95)
        for numbers,wanted in ((['50']*3,'minimum 50'),(['60']*3,'minimum 60'),(['50','50','5Q'],'minimum 50'),(['50','60','50'],'5Q')):
            d=SimpleNamespace(ocr=Mock(side_effect=[([[f'Rationale for Overall Preference (minlinum {n} characters)',.95]],0) for n in numbers]))
            self.assertIn(wanted,reread_heading(d,image,raw)[1])
    def test_whole_page_resume_requires_exact_identity_and_all_original_image_hashes(self):
        from v2_scan_resume import restore
        import hashlib,cv2,time
        with tempfile.TemporaryDirectory() as root:
            source=Path(root)/'source';source.mkdir();dest=Path(root)/'dest';dest.mkdir()
            image=np.full((100,100,3),255,dtype=np.uint8)
            cv2.imwrite(str(source/'top.png'),image);cv2.imwrite(str(source/'v2_page_bottom.png'),image)
            ident={'prompt':'16454186','run':'34150'}
            report={'identity':ident,'bottom_reached':True,'recognition':{'accepted':True},'seconds':36,
                'views':[{'image':'top.png','image_sha256':hashlib.sha256((source/'top.png').read_bytes()).hexdigest()}]}
            (source/'v2_page_scan.json').write_text(json.dumps(report))
            f=SimpleNamespace(capture_resume_source=source,folder=dest,log=Mock())
            self.assertFalse(restore(f,(('prompt','18454186'),('run','34150')),(image,[],{}),time.monotonic()))
            self.assertTrue(restore(f,tuple(ident.items()),(image,[],{}),time.monotonic()))
            self.assertFalse(f.v2_scan_report['click_coordinates_reused'])
            (source/'top.png').write_bytes(b'changed')
            self.assertFalse(restore(f,tuple(ident.items()),(image,[],{}),time.monotonic()))
    def test_transient_clock_ocr_outlier_is_excluded_but_real_rewind_stops(self):
        import threading
        from itertools import repeat
        p={'name':'B','timer':(0,65),'control':'pause'}
        def flow(sequence):
            return SimpleNamespace(event=threading.Event(),read_player=Mock(side_effect=[(None,{**p,'timer':(n,65)}) for n in sequence]),
                mouse=Mock(),log=Mock(),send=Mock())
        f=flow([28,20,29,65])
        with patch('conversation_v2.time.monotonic',side_effect=repeat(100)):
            rows=ConversationV2.wait_end(f,p,origin_reading={'current':0,'monotonic':0})
        self.assertEqual([r['current'] for r in rows],[28,29,65]);self.assertEqual(f.log.call_count,1)
        f=flow([28]+[20]*12)
        with patch('conversation_v2.time.monotonic',side_effect=repeat(100)):
            with self.assertRaisesRegex(RuntimeError,'连续新帧计时仍倒退'):ConversationV2.wait_end(f,p,origin_reading={'current':0,'monotonic':0})
    def test_restored_a_idle_scope_is_invalidated_by_manual_input_or_owned_play(self):
        ident=(('prompt','16454186'),('run','34150'))
        for epoch,revision,skip in ((2,0,True),(3,0,False),(2,1,False)):
            state=SimpleNamespace(identity=ident,mouse=SimpleNamespace(interference_count=epoch),
                completed_a_scope={'identity':ident,'epoch':2,'revision':0},completed_player_epochs={'A':2},
                player_action_revisions={'A':revision},log=Mock())
            f=ConversationV2.__new__(ConversationV2);f.__dict__.update(vars(state))
            with patch('conversation_auto.ConversationAuto.pause_other_player') as parent:
                ConversationV2.pause_other_player(f,'B');self.assertEqual(parent.call_count,int(not skip))
    def test_gray_badge_reader_uses_literal_three_scale_agreement(self):
        from v2_badge_reader import attach
        image=np.full((200,500,3),240,dtype=np.uint8)
        q=np.array([[30,30],[430,30],[430,59],[30,59]])
        native=(('prompt','18454186'),('run','34150'))
        for texts,wanted in ((['Prompt #16454186 Run #34150']*3,'16454186'),
                             (['Prompt #16454186 Run #34150','Prompt #18454186 Run #34150','Prompt #16454186 Run #34150'],'18454186'),
                             (['Prompt #98765432 Run #54321']*3,'98765432')):
            d=SimpleNamespace(read_question_marker=Mock(return_value=native),
                last_marker_lines=[(q,'Prompt #18454186 Run #34150',.95)],
                ocr=Mock(side_effect=[([[t,.95]],0) for t in texts]))
            attach(d);self.assertEqual(dict(d.read_question_marker(image,fresh=True))['prompt'],wanted)
    def test_badge_conflict_requires_two_fresh_exact_full_identities(self):
        expected=(('prompt','16454186'),('run','34150'))
        wrong=(('prompt','18454186'),('run','34150'))
        for readings,wanted in (([expected,expected],True),([wrong]*5,False),([(),expected,(),(),()],False),([wrong,expected,expected],True)):
            flow=SimpleNamespace(identity=expected,mouse=Mock(),grab=Mock(return_value=(None,)),hwnd=1,
                detector=SimpleNamespace(read_question_marker=Mock(side_effect=readings),last_marker_lines=[]),
                bind_identity_pixels=Mock(),log=Mock())
            self.assertEqual(ConversationV2.confirm_v2_identity_conflict(flow,wrong,wrong),wanted)
            self.assertEqual(flow.bind_identity_pixels.call_count,int(wanted))
    def test_compression_noise_does_not_count_as_page_motion(self):
        from v2_page_scan import body_same
        image=np.full((300,400,3),245,dtype=np.uint8)
        self.assertTrue(body_same(image,np.full_like(image,244)))
        moved=image.copy();moved[80:160,100:300]=80
        self.assertFalse(body_same(image,moved))
    def test_no_audio_frames_do_not_block_stop_poll(self):
        from v2_recorder import read_available
        stream=Mock();stream.get_read_available.return_value=0
        self.assertIsNone(read_available(stream,4800));stream.read.assert_not_called()
        stream.get_read_available.return_value=120
        read_available(stream,4800);stream.read.assert_called_once_with(120,exception_on_overflow=False)

    def test_fresh_gate_guard_rejects_different_question_and_running_a(self):
        from v2_gate_guard import validate
        image=np.zeros((100,300,3),dtype=np.uint8)
        identity=(('prompt','12345678'),('run','12345'))
        detector=Mock();detector.read_question_marker.return_value=(('prompt','87654321'),('run','12345'))
        flow=SimpleNamespace(identity=identity,detector=detector,log=Mock())
        player={'header':(10,20,50,10),'button':(10,50,30,15),'timer':(0,20),'control':'play a'}
        self.assertFalse(validate(flow,image,(70,5,40,12),player));detector.ui_lines.assert_not_called()
        detector.read_question_marker.return_value=identity;detector.ui_lines.return_value=[]
        with patch('conversation_auto.player_rows',return_value={'A':{**player,'control':'pause','timer':(1,20)}}):
            self.assertFalse(validate(flow,image,(70,5,40,12),player))

    def test_codec_control_guard_rejects_changed_role_state_or_position(self):
        from v2_gate_guard import same_control
        image=np.zeros((100,300,3),dtype=np.uint8)
        player={'name':'A','header':(10,20,50,10),'button':(10,50,30,15),'timer':(0,20),'control':'play a'}
        flow=SimpleNamespace(detector=Mock(),log=Mock());flow.detector.ui_lines.return_value=[]
        for actual,expected in ((player,True),({**player,'control':'pause'},False),({**player,'timer':(0,21)},False),({**player,'button':(30,50,30,15)},False)):
            with patch('conversation_auto.player_rows',return_value={'A':actual}):
                self.assertEqual(same_control(flow,image,player),expected)
        with patch('conversation_auto.player_rows',return_value={'B':player}):
            self.assertFalse(same_control(flow,image,player))
    def test_header_reader_replaces_partial_generic_marker_with_actual_local_read(self):
        from v2_page_scan import header_view
        from rating_reader import question_marker
        q=np.array([[0,0],[100,0],[100,10],[0,10]])
        old=[(q,'Prompt #12345678',.95)]
        fresh=[(q,'Prompt #12345678 Run #12345',.99)]
        detector=SimpleNamespace(read_question_marker=Mock(return_value=(('prompt','12345678'),('run','12345'))),last_marker_lines=fresh)
        with patch('v2_page_scan.read_view',return_value=(None,old,{})):
            result=header_view(SimpleNamespace(detector=detector,log=Mock(),mouse=SimpleNamespace(wait_observation=Mock())))
        self.assertEqual(dict(question_marker(result[1])),{'prompt':'12345678','run':'12345'})
        self.assertEqual(len(result[1]),1)

    def test_header_retry_grabs_new_frame_without_scroll(self):
        from v2_page_scan import header_view
        q=np.array([[0,0],[100,0],[100,10],[0,10]])
        fresh=[(q,'Prompt #12345678 Run #12345',.99)]
        marker=(('prompt','12345678'),('run','12345'))
        detector=SimpleNamespace(read_question_marker=Mock(side_effect=[(),marker,marker]),last_marker_lines=fresh)
        flow=SimpleNamespace(detector=detector,mouse=SimpleNamespace(wait_observation=Mock()),log=Mock())
        with patch('v2_page_scan.read_view',side_effect=[(None,[],{}),(None,fresh,{}),(None,fresh,{})]) as read:
            header_view(flow)
        self.assertEqual(read.call_count,3);self.assertEqual(flow.mouse.wait_observation.call_args_list[0].args,(.8,))
    def test_capture_surface_rejects_black_and_mismatched_geometry(self):
        from v2_capture import usable
        geometry=(10,10,100,100)
        self.assertFalse(usable(np.zeros((100,100,3),dtype=np.uint8),geometry))
        self.assertTrue(usable(np.full((100,100,3),255,dtype=np.uint8),geometry))
        self.assertFalse(usable(np.full((102,100,3),255,dtype=np.uint8),geometry))

    def test_complete_observed_rrompt_label_does_not_repair_digits_or_accept_partial(self):
        from rating_reader import question_marker
        q=np.zeros((4,2))
        self.assertEqual(dict(question_marker([(q,'Rrompt #16454186 Run #34150',.832)])),{'prompt':'16454186','run':'34150'})
        self.assertEqual(dict(question_marker([(q,'Rrompt #16454186 Run #34156',.95)])),{'prompt':'16454186','run':'34156'})
        self.assertNotIn('prompt',dict(question_marker([(q,'Rrompt #16454186',.95)])))
        self.assertNotIn('prompt',dict(question_marker([(q,'Rrompt #16454186 Run #34150 extra words',.95)])))

    def test_delayed_frames_can_catch_up_within_bound_start_clock(self):
        rows=[{'current':0,'monotonic':100},{'current':13,'monotonic':120},{'current':13,'monotonic':124},{'current':22,'monotonic':125}]
        self.assertEqual(coverage(rows,78)['end'],22)
        with self.assertRaises(RuntimeError):coverage([*rows,{'current':40,'monotonic':126}],78)
    def test_rating_anchors_confirm_stable_layout_but_not_real_scroll(self):
        from v2_page_scan import labels_same
        def lines(y):
            return [(np.array([[20,y],[150,y],[150,y+15],[20,y+15]]),'Overall Preference',.99),(np.array([[20,y+80],[300,y+80],[300,y+95],[20,y+95]]),'Rationale for Overall Preference',.99)]
        self.assertTrue(labels_same(lines(100),lines(102)))
        self.assertFalse(labels_same(lines(100),lines(160)))
        self.assertFalse(labels_same([],[]))

    def test_unreadable_cached_player_uses_existing_footer_aware_navigation(self):
        flow=ConversationV2.__new__(ConversationV2);flow.log=Mock();flow.find_visible_player=Mock(return_value=('frame','B'))
        with patch('conversation_auto.ConversationAuto.find',side_effect=RuntimeError('播放器定位变化或计时不可读，停止录音。')):
            self.assertEqual(flow.find('B'),('frame','B'))
        flow.find_visible_player.assert_called_once_with('B',verify_identity=True)
        flow.find_visible_player.side_effect=RuntimeError('题号变化')
        with self.assertRaisesRegex(RuntimeError,'题号变化'):flow.find('B')

    def test_local_gpu_player_read_rejects_changed_duration_or_location(self):
        anchor={'name':'B','header':(10,20,120,20),'button':(10,90,70,25),'timer':(0,65),'control':'resume'}
        image=np.full((200,500,3),255,dtype=np.uint8)
        for actual in ({**anchor,'timer':(0,66)},{**anchor,'button':(10,150,70,25)}):
            flow=SimpleNamespace(mouse=Mock(),grab=Mock(return_value=(image,)),hwnd=1,detector=Mock(),log=Mock())
            with patch('player_control_crop.read',return_value=[]),patch('conversation_auto.player_rows',return_value={'B':actual}):
                with self.assertRaisesRegex(RuntimeError,'播放器定位变化'):ConversationV2.read_player(flow,anchor)

    def test_top_restore_reobserves_after_small_bursts_and_stops_on_new_identity(self):
        from v2_page_scan import restore_top
        identity=(('prompt','12345678'),('run','12345'));image=np.zeros((100,100,3),dtype=np.uint8)
        with tempfile.TemporaryDirectory() as d:
            flow=SimpleNamespace(folder=Path(d),scroll_page=Mock(),mouse=SimpleNamespace(wait_observation=Mock()),log=Mock())
            with patch('v2_page_scan.header_view',return_value=(image,[],{})),patch('v2_page_scan.question_marker',side_effect=[(),identity]):
                restore_top(flow,image,identity,32)
            self.assertEqual([c.kwargs['notches'] for c in flow.scroll_page.call_args_list],[32,6])
            flow.scroll_page.reset_mock()
            with patch('v2_page_scan.header_view',return_value=(image,[],{})),patch('v2_page_scan.question_marker',return_value=(('prompt','87654321'),('run','12345'))):
                with self.assertRaisesRegex(RuntimeError,'题号变化'):restore_top(flow,image,identity,32)
            self.assertEqual(flow.scroll_page.call_count,1)

    def test_page_scan_keeps_top_middle_bottom_and_rejects_extra_dimension(self):
        from v2_page_scan import scan
        image=np.zeros((100,100,3),dtype=np.uint8)
        lines=[(np.zeros((4,2)), 'Conversation A Conversation B same conversation Overall Preference Cannot evaluate this pair Submit ratings', .99)]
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
                        self.assertTrue(report['bottom_reached']);self.assertEqual(len(report['views']),3)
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
        flow.identity=(('prompt','12345678'),('run','12345'));flow.capture=Mock();flow.capture.poll.return_value=None
        a={'name':'A','timer':(0,20),'control':'play a'}
        b={'name':'B','timer':(1,20),'control':'pause'}
        events=[]
        flow.mouse=Mock();flow.grab=Mock(return_value=(np.full((100,120,3),255,np.uint8),None));flow.hwnd=1
        def click(*a,**k):
            k['before_press']();events.append('gate_click')
        flow.mouse.click_box.side_effect=click
        flow.start_capture=Mock(side_effect=lambda n:events.append('record_'+n))
        flow.finish_capture=Mock(side_effect=lambda n,*a:events.append('saved_'+n))
        flow.find_visible_player=Mock(side_effect=[(None,a),(None,{**a,'timer':(2,20),'control':'pause'}),(None,b)])
        flow.wait_end=Mock(return_value=[{'current':20,'total':20,'monotonic':20}])
        flow.start_recording_player=Mock()
        with patch('conversation_v2.start_listening_button',return_value=(1,2,3,4)), \
             patch('v2_gate_guard.validate',return_value=True):
            flow.ensure_listening_started((np.full((100,120,3),255,np.uint8),[],{'A':a,'B':b}))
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
             patch('v2_fill.fresh_form',return_value=screen),patch('v2_fill.current_row',return_value=selected), \
             patch('conversation_form.control_box',return_value=(10,80,40,10)),patch('v2_fill.record'):
            v2_fill.fill(detector,lambda:frame,mouse,(frame,screen),{'overall':'A'},commit,
                         submit=True,before_ready=typed,diagnostics=None)
            typed.assert_called_once();detector.ui_lines.assert_not_called()
            self.assertEqual(mouse.click_box.call_count,2)
            mouse.click_box.call_args.kwargs['before_press']();commit.assert_called_once()
        conflict={**selected,'selected':'Response B'}
        with patch('v2_fill.refresh_selections',return_value=[conflict]),patch('v2_fill.fresh_form',return_value=screen):
            with self.assertRaisesRegex(RuntimeError,'保留已有不同人工选项'):
                v2_fill.fill(detector,lambda:frame,mouse,(frame,screen),{'overall':'A'},commit,
                             submit=True,before_ready=typed,diagnostics=None)

class CanvasTests(unittest.TestCase):
    def test_clock_punctuation_loss_does_not_change_or_guess_digits(self):
        from v2_player_reader import clock
        self.assertEqual(clock('0:05 / 059',59),(5,59))
        self.assertEqual(clock('012/059',59),(12,59))
        self.assertIsNone(clock('0:12/0:58',59))
        self.assertIsNone(clock('060/059',59))
        self.assertIsNone(clock('0:O5/059',59))

    def test_native_badge_region_stays_stable_but_new_digits_are_reread(self):
        from v2_badge_reader import attach
        q=lambda x,y,w,h:np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])
        image=np.zeros((940,1614,3),np.uint8);image[126:846,166:1446]=255
        original=Mock(return_value=(('prompt','16453612'),('run','34150')))
        responses=[]
        for prompt in ('16453612','16453612','16453613','16453613'):
            responses.append(([(q(2,2,180,14),'Prompt #'+prompt+' Run #34150',.99)],.01))
        d=SimpleNamespace(read_question_marker=original,ocr=Mock(side_effect=responses),
                          last_marker_lines=[(q(400,400,220,40),'Prompt #16453612 Run #34150',.99)])
        attach(d)
        self.assertEqual(dict(d.read_question_marker(image,fresh=True))['prompt'],'16453612')
        region=d._v2_native_badge_region
        self.assertEqual(dict(d.read_question_marker(image,fresh=True))['prompt'],'16453613')
        self.assertEqual(d._v2_native_badge_region,region)
        original.assert_called_once()

    def test_owned_scroll_start_scope_rejects_manual_takeover_and_new_id(self):
        import time
        from v2_gate_guard import validate
        q=lambda x,y,w,h:np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])
        player={'name':'A','header':(20,30,100,20),'button':(20,70,50,20),'timer':(0,59),'control':'play a'}
        lines=[(q(15,12,100,20),'Conversation A',.99),(q(15,52,50,20),'Play A',.99),(q(75,52,80,20),'0:00 / 0:59',.99)]
        detector=Mock();detector.read_question_marker.return_value=()
        detector.ui_lines.side_effect=[lines,[(q(1,1,50,10),'Start listening',.99)]]
        flow=SimpleNamespace(identity=(('prompt','16453612'),('run','34150')),mouse=SimpleNamespace(interference_count=0),detector=detector,log=Mock())
        scope={'identity':dict(flow.identity),'epoch':0,'total':59,'started':time.monotonic()}
        image=np.full((110,240,3),255,np.uint8)
        self.assertTrue(validate(flow,image,(20,5,70,20),player,scope))
        flow.mouse.interference_count=1
        self.assertFalse(validate(flow,image,(20,5,70,20),player,scope))
        flow.mouse.interference_count=0
        detector.read_question_marker.return_value=(('prompt','16453613'),('run','34150'))
        self.assertFalse(validate(flow,image,(20,5,70,20),player,scope))

    def test_keyboard_redundancy_releases_without_repeating_key_down(self):
        import v2_keyboard
        user=Mock();user.MapVirtualKeyW.return_value=30;user.SendInput.side_effect=lambda n,*a:n
        with patch.object(v2_keyboard.C.windll,'user32',user),patch.object(v2_keyboard.time,'sleep'):
            v2_keyboard.press(65,True)
        self.assertEqual(user.SendInput.call_count,1)
        self.assertEqual(user.SendInput.call_args.args[0],4)
        self.assertEqual(user.keybd_event.call_count,6)
        self.assertTrue(all(c.args[2]==2 for c in user.keybd_event.call_args_list))

    def test_letterbox_and_overlay_do_not_move_remote_gutter(self):
        from v2_canvas import bounds
        image=np.zeros((940,1614,3),np.uint8)
        image[126:846,166:1446]=255
        image[40:80,500:620]=180
        self.assertEqual(bounds(image),(166,126,1280,720))
        self.assertEqual(bounds(np.full((720,1280,3),255,np.uint8)),(0,0,1280,720))
        with self.assertRaises(RuntimeError):bounds(np.zeros((940,1614,3),np.uint8))

if __name__=='__main__':unittest.main()
