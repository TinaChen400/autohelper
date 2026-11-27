import json
from pathlib import Path
import tempfile
import unittest
import random
from unittest.mock import Mock,patch

import numpy as np
from fault_guard import Guardian,fault_reason,notification_text
from remote_timer import timer_page,outlier_tab,TimerStopper,tab_press_box,stop_press_box,same_stop_target
from phone_notify import paired_chat,enqueue,deliver_pending,telegram_api,crypt_token

ROOT=Path(__file__).resolve().parents[1]


def line(text,x=100,y=200,score=.99):
    return (np.array([[x,y],[x+140,y],[x+140,y+18],[x,y+18]]),text,score)


def portal(stopped=False):
    return [line('app.outlier.ai/en/expert/tasks',120,70),line('Your Current Session',y=200),
        line('6acfe658115996e06781f292',y=230),
        *([line('Your timer has been recorded successfully!',y=400),line('Continue Tasking',y=500)]
          if stopped else [line('Stop Timer',y=500)])]


class FakeClock:
    def __init__(self):self.now=1000
    def __call__(self):return self.now
    def sleep(self,seconds):self.now+=seconds


class RemoteTimerTests(unittest.TestCase):
    def test_compressed_outlicr_title_is_recognized_without_accepting_ambiguity(self):
        from remote_timer import outlier_clock
        rows=[line('Outlicr - 00:13:00',10,40)]
        self.assertIsNotNone(outlier_tab(rows,1000))
        self.assertEqual(outlier_clock(rows,1000),780)
        self.assertIsNone(outlier_tab(rows+[line('Outlier - 00:14:00',210,40)],1000))
        self.assertIsNone(outlier_tab([line('OutlicrHelp',10,40)],1000))

    def test_actual_running_screenshot_finds_real_button_not_instruction(self):
        import cv2
        from vision import Detector
        from screen_ocr import ui_text_lines
        image=cv2.imread(str(ROOT/'tests/fixtures/outlier_running_timer.png'))
        detector=Detector();lines=ui_text_lines(detector.ocr,image,max_aspect=100)
        result=timer_page(lines,image.shape[0])
        self.assertTrue(result['verified']);self.assertFalse(result['stopped'])
        self.assertGreater(result['stop'][1],image.shape[0]*.7)
        self.assertEqual(result['session_id'],'6acfe658115996e06781f292')
        self.assertIsNotNone(outlier_tab(lines,image.shape[0]))

    def test_wrong_host_and_duplicate_buttons_never_authorize_stop(self):
        rows=portal()
        for host in ('app.outlier.ai.evil/expert/tasks','evilapp.outlier.ai/en/expert/tasks','multimango.com/tasks/test'):
            with self.subTest(host=host):self.assertFalse(timer_page([line(host,120,70),*rows[1:]],1000)['verified'])
        self.assertIsNone(timer_page(rows+[line('Stop Timer',y=600)],1000)['stop'])
        self.assertIsNone(timer_page(rows[:-1]+[line("Press 'Stop Timer' when done",y=500)],1000)['stop'])

    def run_stopper(self,frames):
        clock=FakeClock();last=frames[-1];iterator=iter(frames)
        def read(image):return next(iterator,last)
        mouse=Mock();clicks=[]
        def click(box,shape,before_press=None,quick=False):
            if before_press:before_press()
            clicks.append(box)
        mouse.click_box.side_effect=click
        folder=tempfile.TemporaryDirectory(dir=ROOT/'artifacts');self.addCleanup(folder.cleanup)
        stopper=TimerStopper(lambda:np.zeros((1000,1600,3),np.uint8),read,mouse,folder.name,clock.sleep,clock)
        return stopper,clicks

    def test_stop_presses_once_and_requires_two_success_frames(self):
        stopper,clicks=self.run_stopper([portal(),portal(),portal(True),portal(True)])
        self.assertTrue(stopper.stop()['confirmed']);self.assertEqual(len(clicks),1)

    def test_already_stopped_never_clicks_continue_tasking(self):
        stopper,clicks=self.run_stopper([portal(True),portal(True)])
        self.assertTrue(stopper.stop()['confirmed']);self.assertEqual(clicks,[])

    def test_page_changed_before_press_no_input(self):
        changed=[line('multimango.com/tasks/test',120,70),*portal()[1:]]
        stopper,clicks=self.run_stopper([portal(),changed])
        result=stopper.stop()
        self.assertFalse(result['confirmed']);self.assertFalse(result['clicked'])
        self.assertIn('点击前变化',result['reason'])
        self.assertEqual(clicks,[])

    def test_small_stop_text_ocr_jitter_still_dispatches_click(self):
        fresh=portal();fresh[-1]=line('Stop Timer',102,501)
        stopper,clicks=self.run_stopper([portal(),fresh,portal(True),portal(True)])
        self.assertTrue(stopper.stop()['confirmed']);self.assertEqual(len(clicks),1)

    def test_moved_stop_button_is_not_clicked(self):
        fresh=portal();fresh[-1]=line('Stop Timer',200,600)
        stopper,clicks=self.run_stopper([portal(),fresh])
        result=stopper.stop()
        self.assertFalse(result['confirmed']);self.assertFalse(result['clicked']);self.assertEqual(clicks,[])

    def test_real_orange_stop_button_click_avoids_its_text(self):
        import cv2
        from vision import Detector
        from screen_ocr import ui_text_lines
        im=cv2.imread(str(ROOT/'tests/fixtures/stop_timer_before_hover.png'))
        page=timer_page(ui_text_lines(Detector().ocr,im,max_aspect=100),im.shape[0])
        self.assertTrue(page['verified']);self.assertIsNotNone(page['stop'])
        tx,ty,tw,th=page['stop'];x,y,w,h=stop_press_box(im,page['stop'])
        self.assertLess(x+w+14,tx)
        self.assertGreater(y,ty-th);self.assertLess(y+h,ty+th*2)

    def test_missing_acknowledgement_does_not_repeat_stop(self):
        stopper,clicks=self.run_stopper([portal(),portal(),[]])
        result=stopper.stop()
        self.assertFalse(result['confirmed']);self.assertTrue(result['clicked']);self.assertEqual(len(clicks),1)

    def test_same_running_session_observed_twice_allows_one_retry(self):
        stopper,clicks=self.run_stopper([portal()])
        result=stopper.stop()
        self.assertFalse(result['confirmed']);self.assertTrue(result['clicked']);self.assertEqual(len(clicks),2)

    def test_changed_session_after_stop_never_retries(self):
        changed=[row if '6acfe' not in row[1] else line('aaaaaaaaaaaaaaaaaaaaaaaa',y=230) for row in portal()]
        stopper,clicks=self.run_stopper([portal(),portal(),changed])
        self.assertFalse(stopper.stop()['confirmed']);self.assertEqual(len(clicks),1)

    def test_yesterday_tab_height_jitter_keeps_same_anchor(self):
        from remote_timer import same_tab_anchor
        self.assertTrue(same_tab_anchor((63,59,60,17),(64,57,70,20)))

    def test_tab_prepress_uses_dedicated_small_region_reader(self):
        tab=[line('Outlier',10,40)]
        stopper,clicks=self.run_stopper([tab,portal(),portal(),portal(True),portal(True)])
        stopper.read_tab=Mock(return_value=tab)
        self.assertTrue(stopper.stop()['confirmed'])
        # The dedicated reader covers the initial lookup and pre-press check;
        # it may also recover the small clock after tab navigation.
        self.assertGreaterEqual(stopper.read_tab.call_count,2)
        self.assertEqual(len(clicks),2)

    def test_navigate_existing_outlier_tab_then_stop(self):
        initial=[line('Outlier00:01:00',10,40),line('multimango.com/tasks/test',120,70)]
        stopper,clicks=self.run_stopper([initial,initial,portal(),portal(),portal(True),portal(True)])
        self.assertTrue(stopper.stop()['confirmed']);self.assertEqual(len(clicks),2)

    def test_running_tab_clock_width_and_small_ocr_jitter_keep_name_anchor(self):
        initial=[line('Outlier 00:03:27',10,40)]
        changed=line('Outlier 00:03:28',12,41)
        changed[0][1:3,0]+=18
        stopper,clicks=self.run_stopper([initial,[changed],portal(),portal(),portal(True),portal(True)])
        self.assertTrue(stopper.stop()['confirmed'])
        self.assertEqual(len(clicks),2)
        self.assertLess(clicks[0][2],100)

    def test_moved_or_duplicate_outlier_tab_does_not_click(self):
        initial=[line('Outlier 00:03:27',10,40)]
        for changed in ([line('Outlier 00:03:28',150,40)],
                        [*initial,line('Outlier 00:03:28',200,40)]):
            stopper,clicks=self.run_stopper([initial,changed])
            with self.assertRaisesRegex(RuntimeError,'标签页已变化'):stopper.stop()
            self.assertEqual(clicks,[])

    def test_tab_hover_preview_is_not_a_second_browser_tab(self):
        initial=[line('Outlier 00:03:27',10,40)]
        hover=[*initial,line('Outlier 00:03:28',10,70)]
        stopper,clicks=self.run_stopper([initial,hover,portal(),portal(),portal(True),portal(True)])
        self.assertTrue(stopper.stop()['confirmed'])
        self.assertEqual(len(clicks),2)

    def test_tab_press_targets_lower_padding_instead_of_occluding_name(self):
        tab=outlier_tab([line('Outlier 00:03:27',10,40)],1000)
        x,y,w,h=tab_press_box(tab)
        self.assertGreater(y,tab[1]+tab[3])
        self.assertEqual(x,tab[0]);self.assertLessEqual(w,tab[2])
        self.assertLess(y+h,tab[1]+tab[3]+5)

    def test_real_hover_occluded_title_is_not_treated_as_a_verified_tab(self):
        import cv2
        from vision import Detector
        from screen_ocr import ui_text_lines
        im=cv2.imread(str(ROOT/'tests/fixtures/outlier_tab_hover.jpg'))
        rows=ui_text_lines(Detector().ocr,im,max_aspect=100)
        self.assertIsNone(outlier_tab(rows,im.shape[0]))

    def test_full_internal_path_dispatches_down_and_up_for_tab_then_stop(self):
        """Exercise the real click method with Win32 fully mocked: no desktop IO."""
        from human_mouse import HumanMouse
        state={'page':0};clock=FakeClock();boxes=[]
        mouse=object.__new__(HumanMouse)
        mouse.hwnd=123;mouse.expected=(0,0);mouse.rng=random.Random(9)
        mouse.geometry=(0,0,1600,1000)
        mouse.event=Mock();mouse.event.wait.return_value=False
        mouse.check=Mock(return_value=False);mouse.wait=Mock()
        def move(point,shape,**kwargs):mouse.expected=tuple(map(round,point))
        mouse.move=Mock(side_effect=move)
        native=Mock();native.GetAncestor.return_value=123
        def native_event(flag,*args):
            if flag==0x0004:state['page']+=1
        native.mouse_event.side_effect=native_event
        def read(image):
            return ([line('Outlier 00:03:27',10,40)] if state['page']==0
                    else portal(stopped=state['page']>=2))
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as folder,patch('human_mouse.u',native):
            stopper=TimerStopper(lambda:np.zeros((1000,1600,3),np.uint8),read,mouse,folder,clock.sleep,clock)
            self.assertTrue(stopper.stop()['confirmed'])
        self.assertEqual([call.args[0] for call in native.mouse_event.call_args_list],
                         [0x0002,0x0004,0x0002,0x0004])
        self.assertEqual(state['page'],2)
        self.assertEqual(mouse.move.call_count,2)
        self.assertTrue(mouse.last_click['mouse_down_sent'])
        self.assertTrue(mouse.last_click['mouse_up_sent'])

    def test_tab_click_does_not_count_as_a_stop_click_if_prepress_is_cancelled(self):
        fresh=portal();fresh[-1]=line('Stop Timer',200,600)
        stopper,clicks=self.run_stopper([portal(),fresh])
        stopper.mouse.last_click={'box':(10,59,60,2),'mouse_down_sent':True,'mouse_up_sent':True}
        result=stopper.stop()
        self.assertFalse(result['clicked']);self.assertEqual(clicks,[])

    def test_after_real_tab_press_waits_for_portal_load_before_stop(self):
        initial=[line('Outlier 00:03:27',10,40)]
        stopper,clicks=self.run_stopper([initial,initial,[],[],portal(),portal(),portal(True),portal(True)])
        self.assertTrue(stopper.stop()['confirmed'])
        self.assertEqual(len(clicks),2)
        self.assertEqual(clicks[1],(100,500,140,18))

    def test_portal_never_loads_does_not_press_unknown_content(self):
        initial=[line('Outlier 00:03:27',10,40)]
        stopper,clicks=self.run_stopper([initial,initial,[]])
        result=stopper.stop()
        self.assertFalse(result['confirmed'])
        self.assertIn('尚未加载',result['reason'])
        self.assertEqual(len(clicks),1)


class PhoneTests(unittest.TestCase):
    def test_pairing_requires_unique_matching_private_message(self):
        item=lambda ident,text,kind='private':{'message':{'chat':{'id':ident,'type':kind},'text':text}}
        self.assertEqual(paired_chat([item(12345,'/start abc'),item(98765,'/start wrong')],'abc'),'12345')
        for values in ([item(12345,'/start abc','group')],[item(12345,'/start abc'),item(98765,'/start abc')]):
            with self.assertRaises(ValueError):paired_chat(values,'abc')

    def test_windows_token_encryption_round_trip(self):
        token='123456:fake_token_for_unit_tests_only_abcdef'
        encrypted=crypt_token(token)
        self.assertNotIn(token,encrypted);self.assertEqual(crypt_token(encrypted,True),token)

    def test_transport_errors_never_expose_credential_url(self):
        token='123456:fake_sensitive_token'
        transport=Mock(side_effect=RuntimeError('https://api.telegram.org/bot'+token+'/sendMessage'))
        with self.assertRaises(RuntimeError) as error:telegram_api(token,'sendMessage',{},transport=transport)
        self.assertNotIn(token,str(error.exception))

    def test_outbox_receipt_deduplicates_and_failed_send_retries(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as directory:
            root=Path(directory);enqueue('故障通知','test_incident',root)
            enqueue('重复通知','test_incident',root)
            config={'enabled':True,'token_dpapi':'encrypted','chat_id':'12345'}
            sender=Mock(side_effect=[RuntimeError('secret token'),{'message_id':7}])
            with patch('phone_notify.settings',return_value=config),patch('phone_notify.crypt_token',return_value='token'):
                deliver_pending(root,sender,now=100)
                deliver_pending(root,sender,now=101);self.assertEqual(sender.call_count,1)
                deliver_pending(root,sender,now=200);deliver_pending(root,sender,now=400)
            data=json.loads((root/'artifacts/notification_outbox/test_incident.json').read_text(encoding='utf-8'))
            self.assertEqual(data['state'],'sent');self.assertEqual(sender.call_count,2)
            self.assertNotIn('secret',json.dumps(data));self.assertEqual(data['text'],'故障通知')


class GuardianTests(unittest.TestCase):
    def status(self,clock,**changes):
        return {'run_id':'run1','pid':123,'process_created':'birth1','running':True,'cancel_requested':False,
            'heartbeat_epoch':clock(),'last_progress_epoch':clock(),'run_started_epoch':clock(),
            'task_id':'task1','progress':{'phase':'rating','label':'核对评价'},'target_hwnd':99,**changes}

    def process(self,state='alive'):
        process=Mock();process.created='birth1';process.state.return_value=state
        return process

    def test_three_hours_of_new_questions_have_no_fixed_runtime_limit(self):
        clock=FakeClock();process=self.process()
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as directory:
            guard=Guardian(directory,process_ref=lambda pid:process,clock=clock,sleep=clock.sleep)
            guard.handle=Mock()
            for number in range(180):
                for step in range(4):
                    guard.tick(self.status(clock,task_id=str(number)));clock.sleep(15)
            guard.handle.assert_not_called()

    def test_long_recording_and_model_have_larger_progress_windows(self):
        clock=FakeClock();now=clock()
        self.assertIsNone(fault_reason(self.status(clock,progress={'phase':'recording'},last_progress_epoch=now-59),now))
        self.assertIsNone(fault_reason(self.status(clock,progress={'phase':'analyzing'},last_progress_epoch=now-179),now))
        self.assertIsNone(fault_reason(self.status(clock,last_progress_epoch=now-181),now))
        self.assertIn('心跳',fault_reason(self.status(clock,heartbeat_epoch=now-31),now))

    def test_fast_fault_policy_uses_real_progress_and_separate_model_budget(self):
        clock=FakeClock();now=clock()
        self.assertIsNone(fault_reason(self.status(clock,last_progress_epoch=now-61),now))
        self.assertIsNone(fault_reason(self.status(clock,progress={'phase':'analyzing'},last_progress_epoch=now-181),now))
        self.assertIn('15',fault_reason(self.status(clock,heartbeat_epoch=now-16),now))
        self.assertIn('两次',fault_reason(self.status(clock,repeated_fault_count=3),now))

    def test_dashboard_and_guard_use_identical_deadlines_even_during_replay(self):
        from health_monitor import HealthMonitor
        clock=FakeClock();now=clock();monitor=HealthMonitor();monitor.begin('task1',0)
        self.assertEqual(monitor.snapshot(30,True)['level'],'warning')
        self.assertEqual(monitor.snapshot(60,True)['level'],'warning')
        self.assertIsNone(fault_reason(self.status(clock,last_progress_epoch=now-59.99),now))
        self.assertIsNone(fault_reason(self.status(clock,last_progress_epoch=now-60),now))
        monitor.observe('analysis_started',{'task_id':'task1'},0)
        self.assertEqual(monitor.snapshot(120,True,analysis_started=0)['level'],'warning')
        self.assertEqual(monitor.snapshot(180,True,analysis_started=0)['level'],'warning')
        state=self.status(clock,analysis_active=True,analysis_started_epoch=now-180,
                          last_progress_epoch=now,progress={'phase':'recording'})
        self.assertIsNone(fault_reason(state,now))
        self.assertIsNone(fault_reason(self.status(clock,last_progress_epoch=now-3600,task_observed_epoch=now-3600),now))

    def test_warning_is_persisted_and_queued_before_timer_or_cleanup(self):
        clock=FakeClock();process=self.process('gone')
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as directory:
            root=Path(directory)
            def stop_timer(hwnd,folder):
                state=json.loads((root/'artifacts/timer_stop_status.json').read_text(encoding='utf-8'))
                self.assertEqual(state['state'],'stopping');self.assertFalse(state['confirmed'])
                receipt=list((root/'artifacts/notification_outbox').glob('fault_pending_*.json'))
                self.assertEqual(len(receipt),1)
                self.assertEqual(clock(),1000)  # No sleep before the warning.
                return {'confirmed':False,'reason':'按钮没有响应'}
            guard=Guardian(root,stop_timer,lambda pid:process,clock,clock.sleep)
            guard.handle(self.status(clock),'测试故障')
            state=json.loads((root/'artifacts/timer_stop_status.json').read_text(encoding='utf-8'))
            self.assertEqual(state['state'],'failed');self.assertFalse(state['confirmed'])

    def test_idle_startup_does_not_stop_previous_unarmed_task(self):
        clock=FakeClock()
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as directory:
            guard=Guardian(directory,clock=clock);guard.handle=Mock()
            guard.tick(self.status(clock,running=False));guard.handle.assert_not_called()

    def test_crash_stops_timer_and_queues_one_truthful_notification(self):
        clock=FakeClock();process=self.process('gone');timer=Mock(return_value={'confirmed':True,'reason':'网站已确认'})
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as directory:
            root=Path(directory);guard=Guardian(root,timer,lambda pid:process,clock,clock.sleep)
            status=self.status(clock);guard.tick(status);guard.tick(status);guard.tick(status)
            timer.assert_called_once();process.terminate.assert_not_called()
            receipts=list((root/'artifacts/notification_outbox').glob('*.json'));self.assertEqual(len(receipts),2)
            texts=[json.loads(p.read_text(encoding='utf-8'))['text'] for p in receipts]
            self.assertTrue(any('已确认停止' in text for text in texts))
            self.assertTrue(any('尚未确认停止' in text for text in texts))

    def test_unknown_process_identity_never_kills_or_controls_remote(self):
        clock=FakeClock();process=self.process('unknown');timer=Mock()
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as directory:
            guard=Guardian(directory,timer,lambda pid:process,clock,clock.sleep)
            status=self.status(clock);guard.tick(status);guard.tick(status)
            timer.assert_not_called();process.terminate.assert_not_called()
            incident=json.loads(Path(guard.state['last_incident']).read_text(encoding='utf-8'))
            self.assertIn('尚未确认退出',notification_text(incident));self.assertFalse(incident['timer']['confirmed'])

    def test_unresponsive_owner_gets_stop_request_then_termination_before_remote(self):
        clock=FakeClock();process=self.process()
        process.terminate.side_effect=lambda:process.state.configure_mock(return_value='gone')
        timer=Mock(return_value={'confirmed':False,'reason':'远程已断连'})
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as directory:
            guard=Guardian(directory,timer,lambda pid:process,clock,clock.sleep)
            status=self.status(clock);guard.tick(status);clock.sleep(31);guard.tick(status)
            process.terminate.assert_called_once();timer.assert_called_once()
            request=json.loads((Path(directory)/'artifacts/guardian_stop_request.json').read_text(encoding='utf-8'))
            self.assertEqual(request['run_id'],'run1')
            incident=json.loads(Path(guard.state['last_incident']).read_text(encoding='utf-8'))
            self.assertIn('未确认停止',notification_text(incident));self.assertTrue(incident['assistant_stopped'])

    def test_interrupted_guard_does_not_repeat_remote_input_on_restart(self):
        clock=FakeClock();timer=Mock()
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as directory:
            root=Path(directory);guard=Guardian(root,timer,clock=clock)
            incident={'id':'interrupted','assistant':self.status(clock),'reason':'故障',
                      'occurred_at':'2026-10-14T22:00:00+01:00','assistant_stopped':True}
            (guard.folder/'interrupted').mkdir()
            guard.state={'pending_incident':incident,'handled':['run1']};guard.save()
            restarted=Guardian(root,timer,clock=clock);restarted.tick(self.status(clock))
            timer.assert_not_called()
            receipt=json.loads((root/'artifacts/notification_outbox/fault_interrupted.json').read_text(encoding='utf-8'))
            self.assertIn('未确认停止',receipt['text'])

