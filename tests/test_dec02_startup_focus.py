"""Retain the pre-OCR focus stall; startup must not park the pointer first."""
import json
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock,patch

import numpy as np

from integrated_app import RecordedWorkflow
from human_mouse import HumanMouse,Cancelled


class StartupFocusTests(unittest.TestCase):
    def test_real_receipt_stopped_before_any_identification_or_recording(self):
        folder=Path(__file__).parent/'fixtures/dec02_remote_focus_wait'
        events=[json.loads(line) for line in (folder/'events.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual([row['event'] for row in events],['session_start','session_stopped'])
        runtime=json.loads((folder/'stopped_runtime.json').read_text(encoding='utf-8'))
        self.assertFalse(runtime['analysis_active'])
        self.assertEqual(runtime['progress']['phase'],'identifying')

    def test_startup_keeps_pointer_and_allows_readonly_recognition_first(self):
        flow=object.__new__(RecordedWorkflow);flow.mouse=Mock();flow.log=Mock()
        flow.parked(np.zeros((100,200,3),np.uint8))
        flow.mouse.move.assert_not_called()
        flow.mouse.observation_glide.assert_not_called()

    def test_focus_wait_does_not_claim_recording_or_analysis_already_started(self):
        mouse=object.__new__(HumanMouse)
        mouse.hwnd=123;mouse.event=threading.Event();mouse.expected=(10,10)
        mouse.check_context=Mock();mouse.position=Mock(return_value=(10,10))
        mouse.on_pause=Mock();mouse.context_wait_seconds=None
        # Stop while genuinely unfocused: no focus bypass, click or typing.
        mouse.event.wait=Mock(side_effect=lambda seconds:True)
        with patch('human_mouse.u.GetForegroundWindow',return_value=456), \
             patch('human_mouse.u.GetAncestor',side_effect=lambda hwnd,root:hwnd):
            with self.assertRaises(Cancelled):mouse.check()
        message=mouse.on_pause.call_args.args[0]
        self.assertIn('仅移入鼠标不会激活窗口',message)
        self.assertNotIn('已保存录音和后台分析继续',message)

    def test_completed_analysis_wait_reports_the_actual_stage(self):
        flow=object.__new__(RecordedWorkflow);flow.analysis_done=threading.Event();flow.analysis_done.set()
        flow.comparison_record=Mock(data={'model':{'state':'draft_ready'}});flow.status=Mock()
        flow.input_pause_status('远程窗口未获得焦点')
        text=flow.status.call_args.args[0]
        self.assertIn('分析已完成',text)
        self.assertNotIn('尚未开始录音',text)


if __name__=='__main__':unittest.main()
