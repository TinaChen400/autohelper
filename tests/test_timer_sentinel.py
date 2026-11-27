from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
import time
import threading
from unittest.mock import Mock, patch

from audio_lab.durable_io import write_json
from fault_guard import Guardian, GUARD_BUILD
from timer_handover import request_takeover, begin_stop, state
from timer_sentinel import tick, folder, arm
from stop_requests import pending

ROOT=Path(__file__).resolve().parents[1]


class SentinelTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'artifacts')
        self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        (self.root/'artifacts/fault_guard').mkdir(parents=True)
        self.record={'run_id':'old','armed_epoch':100,'hwnd':99,
            'assistant':{'pid':11,'process_created':'a'},
            'guard':{'pid':22,'process_created':'b'}}
        self.states={11:'gone',22:'gone'}
        self.recover=Mock()

    def process(self,pid):
        result=Mock();result.created=str(pid);result.state.return_value=self.states.get(pid,'unknown');return result

    def test_both_dead_without_runtime_or_stop_intent_reconstructs_request(self):
        self.assertTrue(tick(self.root,self.record,self.process,self.recover))
        self.recover.assert_called_once_with('old',root=self.root)
        self.assertEqual(next(pending(self.root))[1]['hwnd'],99)

    def test_live_or_unknown_owner_never_authorizes_rescue(self):
        for pid in (11,22):
            for value in ('alive','unknown'):
                with self.subTest(pid=pid,value=value):
                    self.states={11:'gone',22:'gone'};self.states[pid]=value
                    self.assertFalse(tick(self.root,self.record,self.process,self.recover))
        self.recover.assert_not_called()

    def test_manual_takeover_before_simultaneous_crash_cancels_rescue(self):
        request_takeover(self.root,'old')
        self.assertTrue(tick(self.root,self.record,self.process,self.recover))
        self.recover.assert_not_called();self.assertEqual(list(pending(self.root)),[])

    def test_manual_takeover_between_queue_and_recovery_blocks_timer(self):
        timer=Mock()
        def recover(run,root):
            request_takeover(root,run)
            guard=Guardian(root,timer,self.process)
            self.assertEqual(guard.check_request(next(pending(root))[1])['state'],'manual')
        tick(self.root,self.record,self.process,recover)
        timer.assert_not_called()

    def test_existing_stop_claim_is_never_repeated_after_owner_crash(self):
        begin_stop(self.root,'old');timer=Mock()
        def recover(run,root):
            guard=Guardian(root,timer,self.process)
            guard.check_request(next(pending(root))[1])
        tick(self.root,self.record,self.process,recover)
        timer.assert_not_called()

    def test_new_run_retires_old_sentinel_without_timer_input(self):
        write_json(self.root/'artifacts/assistant_runtime_status.json',
            {'run_id':'new','run_started_epoch':101,'target_hwnd':777})
        self.assertTrue(tick(self.root,self.record,self.process,self.recover))
        self.recover.assert_not_called()

    def test_restarted_live_guard_is_respected_instead_of_old_pid(self):
        self.states[33]='alive'
        write_json(self.root/'artifacts/fault_guard/status.json',
            {'pid':33,'process_created':'new','build':GUARD_BUILD})
        self.assertFalse(tick(self.root,self.record,self.process,self.recover))
        self.recover.assert_not_called()

    def test_cancelled_launch_never_becomes_late_stop(self):
        write_json(folder(self.root,'old')/'cancel.json',{})
        self.assertTrue(tick(self.root,self.record,self.process,self.recover))
        self.recover.assert_not_called()

    def test_start_requires_pinned_ready_acknowledgment(self):
        self.states[11]='alive';self.states[33]='alive'
        child=Mock(pid=33);child.poll.return_value=None
        def launch(*args,**kwargs):
            write_json(folder(self.root,'old')/'status.json',{'run_id':'old',
                'pid':33,'process_created':'sentinel','build':GUARD_BUILD,'state':'armed'})
            return child
        self.assertIs(arm(self.root,'old',self.record['assistant'],self.record['guard'],99,
                          self.process,launch),child)

    def test_failed_ack_refuses_start_and_persists_cancellation(self):
        self.states[11]='alive'
        with self.assertRaisesRegex(RuntimeError,'未开始'):
            arm(self.root,'old',self.record['assistant'],self.record['guard'],99,
                self.process,Mock(return_value=Mock(pid=33)),timeout=0)
        self.assertTrue((folder(self.root,'old')/'cancel.json').exists())

    def test_windows_redirected_child_requires_exact_launcher_birth(self):
        self.states.update({11:'alive',33:'alive',44:'alive'})
        child=Mock(pid=33);child.poll.return_value=None
        def launch(*args,**kwargs):
            write_json(folder(self.root,'old')/'status.json',{'run_id':'old',
                'pid':44,'process_created':'44','parent_pid':33,'parent_created':'33',
                'build':GUARD_BUILD,'state':'armed'})
            return child
        self.assertIs(arm(self.root,'old',self.record['assistant'],self.record['guard'],99,
                          self.process,launch),child)
        for parent,birth in ((34,'33'),(33,'wrong_birth')):
            def wrong_launch(*args,**kwargs):
                write_json(folder(self.root,'old')/'status.json',{'run_id':'old',
                    'pid':44,'process_created':'44','parent_pid':parent,'parent_created':birth,
                    'build':GUARD_BUILD,'state':'armed'})
                return child
            with self.assertRaisesRegex(RuntimeError,'未开始'):
                arm(self.root,'old',self.record['assistant'],self.record['guard'],99,
                    self.process,wrong_launch,timeout=.06)

    def test_real_venv_launcher_acknowledgment_offline(self):
        from fault_guard import ProcessRef
        process=ProcessRef(__import__('os').getpid())
        try:owner={'pid':__import__('os').getpid(),'process_created':process.created}
        finally:process.close()
        code='''
import os,sys,time
from pathlib import Path
from fault_guard import ProcessRef,GUARD_BUILD
from timer_sentinel import folder
from audio_lab.durable_io import write_json
root=Path(sys.argv[1]);location=folder(root,'old')
current=ProcessRef(os.getpid());parent=ProcessRef(os.getppid())
write_json(location/'status.json',{'run_id':'old','build':GUARD_BUILD,'state':'armed',
 'pid':os.getpid(),'process_created':current.created,
 'parent_pid':os.getppid(),'parent_created':parent.created})
current.close();parent.close()
deadline=time.monotonic()+5
while time.monotonic()<deadline and not (location/'cancel.json').exists():time.sleep(.02)
'''
        children=[]
        def launch(*args,**kwargs):
            child=subprocess.Popen([sys.executable,'-c',code,str(self.root)],cwd=str(ROOT),
                stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            children.append(child);return child
        try:
            self.assertIs(arm(self.root,'old',owner,self.record['guard'],99,ProcessRef,launch),children[0])
        finally:
            write_json(folder(self.root,'old')/'cancel.json',{})
            for child in children:
                _,error=child.communicate(timeout=7)
                self.assertEqual(child.returncode,0,error.decode(errors='replace'))

    def test_takeover_remains_available_with_dead_primary_guard(self):
        from integrated_app import IntegratedApp
        from types import SimpleNamespace
        app=SimpleNamespace(guard_ready=Mock(return_value=False),guard_run_id='old',
            stop=Mock(),status=Mock(),root=Mock())
        with patch('integrated_app.ROOT',self.root),patch('compact_ui.show_health_alert'):
            self.assertEqual(IntegratedApp.manual_takeover(app)['state'],'manual')
        app.guard_ready.assert_not_called()
        self.assertEqual(state(self.root,'old')['state'],'manual')

    def test_real_third_process_survives_both_owned_process_exits_offline(self):
        # All three are plain Python processes; the recovery callback only
        # writes a receipt. No production sentinel, browser, or input is used.
        from fault_guard import ProcessRef,read
        children=[]
        def spawn(code,*args):
            child=subprocess.Popen([sys.executable,'-c',code,*args],cwd=str(ROOT),
                stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            children.append(child);return child
        def cleanup():
            for child in children:
                if child.poll() is None:child.kill()
                child.communicate(timeout=5)
        self.addCleanup(cleanup)
        for name in ('assistant','guard'):
            child=spawn('import time; time.sleep(30)')
            ref=ProcessRef(child.pid)
            try:self.record[name]={'pid':child.pid,'process_created':ref.created}
            finally:ref.close()
        write_json(self.root/'record.json',self.record)
        code='''
import sys,time
from pathlib import Path
from fault_guard import ProcessRef,read
from timer_sentinel import tick
from audio_lab.durable_io import write_json
root=Path(sys.argv[1]);record=read(root/'record.json')
write_json(root/'third_ready.json',{'ready':True})
def receipt(run,root):write_json(root/'rescued.json',{'run':run})
deadline=time.monotonic()+10
while time.monotonic()<deadline:
    if tick(root,record,ProcessRef,receipt):break
    time.sleep(.02)
'''
        third=spawn(code,str(self.root));deadline=time.monotonic()+5
        while not read(self.root/'third_ready.json') and time.monotonic()<deadline:time.sleep(.02)
        self.assertTrue(read(self.root/'third_ready.json'))
        self.assertFalse((self.root/'rescued.json').exists())
        for child in children[:2]:child.kill();child.wait(timeout=5)
        _,error=third.communicate(timeout=10)
        self.assertEqual(third.returncode,0,error.decode(errors='replace'))
        self.assertEqual(read(self.root/'rescued.json'),{'run':'old'})

    def test_ui_refuses_to_launch_answer_when_sentinel_is_not_ready(self):
        from integrated_app import IntegratedApp
        from fault_guard import GUARD_BUILD
        app=object.__new__(IntegratedApp)
        app.guard_ready=Mock(return_value=True);app.guard_run_id='previous'
        app.guard_process_created='birth';app.status=Mock()
        # This fixture isolates sentinel readiness; its temp root contains
        # runtime records, not a second copy of the production source tree.
        with patch('integrated_app.ROOT',self.root),patch('fault_guard.source_build',return_value=GUARD_BUILD),patch('timer_sentinel.arm',
                side_effect=RuntimeError('救援未就绪')),patch('dynamic_app.DynamicApp.start_task') as start:
            app.start_task(Mock())
        start.assert_not_called();self.assertEqual(app.guard_run_id,'previous')
        self.assertIn('未就绪',app.status.set.call_args.args[0])

    def test_takeover_cancels_old_arm_before_any_runtime_or_queue_publication(self):
        from integrated_app import IntegratedApp
        from types import SimpleNamespace
        write_json(folder(self.root,'old')/'arm.json',self.record)
        app=SimpleNamespace(guard_run_id='new',stop=Mock(),status=Mock(),root=Mock())
        with patch('integrated_app.ROOT',self.root),patch('compact_ui.show_health_alert'):
            self.assertEqual(IntegratedApp.manual_takeover(app)['state'],'manual')
        self.assertEqual(state(self.root,'old')['state'],'manual')
        self.assertTrue(tick(self.root,self.record,self.process,self.recover))
        self.recover.assert_not_called()

    def test_simultaneous_ui_takeover_and_sentinel_never_report_manual_then_click(self):
        from integrated_app import IntegratedApp
        from types import SimpleNamespace
        # Exercise the full UI takeover and sentinel-to-guardian path together,
        # with a real shared on-disk exclusive claim and mocked remote input.
        for index in range(30):
            with self.subTest(index=index):
                root=self.root/str(index);(root/'artifacts/fault_guard').mkdir(parents=True)
                write_json(folder(root,'old')/'arm.json',self.record)
                timer=Mock(return_value={'confirmed':True})
                guard=Guardian(root,timer,self.process)
                barrier=threading.Barrier(2);results={};errors=[]
                app=SimpleNamespace(guard_run_id='old',stop=Mock(),status=Mock(),root=Mock())
                def recover(run,root):
                    results['stop']=guard.check_request(next(pending(root))[1])
                def takeover():
                    try:
                        barrier.wait(timeout=5)
                        results['manual']=IntegratedApp.manual_takeover(app)
                    except BaseException as exc:errors.append(exc)
                def rescue():
                    try:
                        barrier.wait(timeout=5)
                        tick(root,self.record,self.process,recover)
                    except BaseException as exc:errors.append(exc)
                with patch('integrated_app.ROOT',root),patch('compact_ui.show_health_alert'):
                    threads=[threading.Thread(target=takeover),threading.Thread(target=rescue)]
                    for thread in threads:thread.start()
                    for thread in threads:thread.join(timeout=5)
                self.assertFalse(any(thread.is_alive() for thread in threads))
                self.assertEqual(errors,[])
                if results['manual']['state']=='manual':timer.assert_not_called()
                else:
                    self.assertIn(results['manual']['state'],('busy','stopping','confirmed'))
                    timer.assert_called_once()

    def test_takeover_after_rescue_claim_reports_stopping_until_real_result(self):
        from integrated_app import IntegratedApp
        from types import SimpleNamespace
        entered=threading.Event();release=threading.Event();errors=[]
        def stopper(*args):
            entered.set()
            if not release.wait(timeout=5):raise RuntimeError('offline test timeout')
            return {'confirmed':True}
        timer=Mock(side_effect=stopper);guard=Guardian(self.root,timer,self.process)
        def recover(run,root):guard.check_request(next(pending(root))[1])
        def run():
            try:tick(self.root,self.record,self.process,recover)
            except BaseException as exc:errors.append(exc)
        thread=threading.Thread(target=run);thread.start()
        try:
            self.assertTrue(entered.wait(timeout=5))
            app=SimpleNamespace(guard_run_id='old',stop=Mock(),status=Mock(),root=Mock())
            with patch('integrated_app.ROOT',self.root),patch('compact_ui.show_health_alert'):
                self.assertEqual(IntegratedApp.manual_takeover(app)['state'],'stopping')
            self.assertIn('已经开始',app.status.set.call_args.args[0])
        finally:release.set();thread.join(timeout=5)
        self.assertFalse(thread.is_alive());self.assertEqual(errors,[])
        timer.assert_called_once();self.assertEqual(state(self.root,'old')['state'],'confirmed')
