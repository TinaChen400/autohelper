"""Replay today's metadata, end-of-playback and non-task-page failures offline."""
from copy import deepcopy
import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from conversation_auto import ConversationAuto,TaskPageUnavailable,require_task_page,start_conversation
from audio_lab.runtime_health import review_reference,RuntimeUnavailable


class TodayAbAuditTests(unittest.TestCase):
    def lines(self,data):
        return [(np.asarray(r['box']),r['text'],r['score']) for r in data['lines']]

    def test_saved_reference_zero_duration_is_unknown_until_real_metadata_loads(self):
        data=json.loads((Path(__file__).parent/'fixtures/nov16_reference_lazy_metadata.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as tmp:
            f=ConversationAuto.__new__(ConversationAuto);f.folder=Path(tmp)
            f.identity=tuple(tuple(p) for p in data['identity']);f.capture=None
            f.status=Mock();f.bind_identity_pixels=Mock();f.same_identity_pixels=Mock(return_value=False)
            f.detector=Mock();f.detector.read_question_marker.return_value=f.identity
            player=data['failure']['observed_player'];self.assertEqual(player['timer'],[1,23])
            f.player_pixel_cache={'Reference2':{'player':{'timer':(0,0)}}}
            f.observe=Mock(return_value=(np.zeros((1128,1920,3),np.uint8),self.lines(data),{'Reference2':player}))
            self.assertEqual(f.recover_player_layout('Reference2')['timer'][1],23)
            self.assertEqual(f.player_pixel_cache['Reference2']['player']['timer'][1],23)
            self.assertEqual(f.player_supplement_scans,0)

    def test_saved_dashboard_is_reported_as_wrong_page_not_bad_ocr(self):
        data=json.loads((Path(__file__).parent/'fixtures/nov16_outlier_dashboard.json').read_text(encoding='utf-8'))
        with self.assertRaisesRegex(TaskPageUnavailable,'Outlier 控制台'):require_task_page(self.lines(data))
        require_task_page([])  # Unknown content is not enough to identify a dashboard.

    def test_wrong_page_never_restarts_five_questions_or_clicks_a_tab(self):
        from tests.test_conversation_continuous_mode import ContinuousModeTests
        with tempfile.TemporaryDirectory() as tmp:
            helper=ContinuousModeTests();event=Mock();event.is_set.return_value=False
            flow=helper.flow();flow.folder=Path(tmp);flow.run.side_effect=TaskPageUnavailable('当前显示 Outlier 控制台')
            app=helper.app(event,Mock())
            with patch('audio_lab.local_service.ensure_service'),patch('conversation_auto.ConversationAuto',return_value=flow) as factory:
                with self.assertRaisesRegex(RuntimeError,'当前窗口未显示任务页'):start_conversation(app)
            factory.assert_called_once();event.wait.assert_not_called()

    def test_terminal_pause_uses_original_pause_helper_and_never_restarts_old_audio(self):
        from tests.test_conversation_capture_reset import CaptureResetTests
        helper=CaptureResetTests()
        def player(current,control):
            p=helper.player(current,control);p['timer']=(current,14);return p
        flow,image=helper.flow([player(13,'pause'),player(14,'play b'),player(14,'play b'),
                               player(0,'resume'),player(0,'resume')])
        flow.wait_end=Mock()
        with patch('conversation_listening.timeline_box',return_value=(10,40,300,20)):
            result=flow.reset_for_recording(image,player(11,'pause'))[1]
        self.assertEqual(result['timer'],(0,14))
        flow.wait_end.assert_called_once();flow.click_player.assert_not_called()
        flow.mouse.click_box.assert_called_once()  # Only the verified seek.

    def test_player_ending_during_before_press_is_not_an_error_or_a_restart(self):
        from tests.test_conversation_capture_reset import CaptureResetTests
        helper=CaptureResetTests()
        flow,image=helper.flow([helper.player(),helper.player(76,'play b'),helper.player(76,'play b'),
                               helper.player(0,'resume'),helper.player(0,'resume')])
        flow.wait_end=Mock()
        with patch('conversation_listening.timeline_box',return_value=(10,40,300,20)):
            self.assertEqual(flow.reset_for_recording(image,helper.player())[1]['timer'],(0,76))
        flow.wait_end.assert_not_called();flow.mouse.click_box.assert_called_once()

    def test_model_load_failure_after_good_cuda_probe_falls_back_once_and_preserves_cause(self):
        with tempfile.TemporaryDirectory() as tmp:
            gpu={'ready':True,'device':'cuda','runtime':'gpu-python'}
            cpu={'ready':True,'device':'cpu','runtime':'cpu-python'}
            failure={'judgment':'Unknown','checks':[],'runtime_unavailable':True,'runtime_error':'WinError 4551 during model loading'}
            success={'judgment':'A','checks':[{'judgment':'A'}]}
            with patch('audio_lab.runtime_health.require_reference_runtime',return_value=gpu), \
                 patch('audio_lab.runtime_health.require_cpu_reference',return_value=cpu), \
                 patch('audio_lab.runtime_health._review_reference_with_runtime',side_effect=[failure,success]) as worker:
                result=review_reference(Path(tmp),'.')
            self.assertEqual(result['judgment'],'A');self.assertEqual(worker.call_count,2)
            self.assertEqual(worker.call_args.args[2]['device'],'cpu')
            self.assertIn('4551',worker.call_args.args[2]['gpu_error'])
            self.assertEqual(json.loads((Path(tmp)/'reference_gpu_failure.json').read_text())['runtime_error'],failure['runtime_error'])

    def test_genuine_model_disagreement_does_not_trigger_a_backend_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch('audio_lab.runtime_health.require_reference_runtime',return_value={'ready':True,'device':'cuda'}), \
                 patch('audio_lab.runtime_health.require_cpu_reference') as cpu, \
                 patch('audio_lab.runtime_health._review_reference_with_runtime',return_value={'judgment':'Unknown','checks':[{'judgment':'A'},{'judgment':'B'}]}) as worker:
                self.assertEqual(review_reference(Path(tmp),'.')['judgment'],'Unknown')
            worker.assert_called_once();cpu.assert_not_called()

    def test_cpu_failure_after_gpu_model_error_is_retained_without_another_retry(self):
        from conversation_reference import reference_unresolved_message
        with tempfile.TemporaryDirectory() as tmp:
            failure={'judgment':'Unknown','checks':[],'runtime_unavailable':True,'runtime_error':'WinError 4551'}
            with patch('audio_lab.runtime_health.require_reference_runtime',return_value={'ready':True,'device':'cuda'}), \
                 patch('audio_lab.runtime_health.require_cpu_reference',side_effect=RuntimeUnavailable('CPU weights missing')), \
                 patch('audio_lab.runtime_health._review_reference_with_runtime',return_value=failure) as worker:
                result=review_reference(Path(tmp),'.')
            worker.assert_called_once()
            self.assertIn('CPU weights missing',reference_unresolved_message(result))

    def test_test_mode_cannot_start_a_stale_loaded_build(self):
        from integrated_app import IntegratedApp
        app=SimpleNamespace(status=Mock(),test_mode_var=SimpleNamespace(get=lambda:True))
        with patch('fault_guard.source_build',return_value='new-on-disk'), \
             patch('fault_guard.GUARD_BUILD','old-loaded'), \
             patch('dynamic_app.DynamicApp.start_task') as start:
            IntegratedApp.start_task(app,Mock())
        start.assert_not_called()
        self.assertIn('当前窗口仍加载旧版',app.status.set.call_args.args[0])

    def test_native_worker_exit_code_is_not_lost_when_traceback_is_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch('audio_lab.runtime_health.require_reference_runtime',return_value={'ready':True,'device':'cpu','runtime':'cpu-python'}), \
                 patch('audio_lab.runtime_health.subprocess.run',return_value=SimpleNamespace(returncode=-1)):
                result=review_reference(Path(tmp),'.')
            self.assertEqual(result['exit_code'],-1)
            self.assertIn('0xFFFFFFFF',result['runtime_error'])


if __name__=='__main__':unittest.main()
