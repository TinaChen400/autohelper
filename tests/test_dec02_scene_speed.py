"""Actual short-scene latency incident and GPU worker import failure."""
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch

import cv2

ROOT=Path(__file__).resolve().parents[1]
FIX=Path(__file__).parent/'fixtures/dec02_scene_speed'


class SceneSpeedTests(unittest.TestCase):
    def test_receipt_distinguishes_initial_ocr_model_stages_and_later_manual_input(self):
        events=[json.loads(line) for line in (FIX/'events.jsonl').read_text(encoding='utf-8').splitlines()]
        location=next(row for row in events if row['event']=='player_location_timing')
        self.assertGreater(location['seconds'],30)
        self.assertGreater(location['attempts'][0]['ocr_seconds'],30)
        status=json.loads((FIX/'old_pipeline_status.json').read_text(encoding='utf-8'))
        self.assertGreater(status['stage_timings']['analyzing_naturalness'],30)
        self.assertGreater(status['elapsed_seconds'],70)
        self.assertIn('analyzing_quality',status['stage_timings'])

    def test_real_scene_uses_short_label_path_and_reads_only_scene_and_line(self):
        from vision import Detector
        from reference_delivery import task_profile,SCENE,read_context,read_form
        detector=Detector();detector.player_layouts=[]
        image=cv2.imread(str(FIX/'initial.png'))
        targets,issues,seconds=detector.detect(image)
        self.assertEqual(set(targets),{'A','B'})
        self.assertEqual(detector.last_structure_path,'five_level_short_labels')
        self.assertEqual(task_profile(detector.last_task_lines),SCENE)
        from rating_reader import question_marker
        self.assertEqual(dict(question_marker(detector.last_task_lines)),{'prompt':'18906810','run':'33918'})
        with tempfile.TemporaryDirectory() as tmp:
            context=read_context(detector,image,targets,SCENE,tmp)
        self.assertIn('mustard',context['scene'])
        self.assertIn('never change',context['target_text'])
        self.assertNotIn('Please use headphones',context['target_text'])
        screen=read_form(detector,image,SCENE)
        self.assertIsNotNone(screen)
        self.assertEqual(screen['form_schema']['required_keys'],[SCENE])

    def test_gpu_worker_imports_without_ui_opencv(self):
        interpreter=ROOT/'audio_lab/.venv_gpu/Scripts/python.exe'
        result=subprocess.run([str(interpreter),'-c',
            "from audio_lab.reference_delivery_review import decode; import sys; assert 'cv2' not in sys.modules"],
            cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stdout)

    def test_analysis_error_is_reported_before_trying_to_read_missing_result(self):
        from reference_delivery import fill,VARIANT
        done=threading.Event();done.set()
        flow=SimpleNamespace(five_level_task=VARIANT,analysis_done=done,
            comparison_record=SimpleNamespace(data={'model':{'state':'needs_review',
                'reason':"ModuleNotFoundError: No module named 'cv2'"}}))
        with patch('reference_delivery.load_result') as load:
            with self.assertRaisesRegex(RuntimeError,'cv2'):fill(flow)
            load.assert_not_called()


if __name__=='__main__':unittest.main()
