import json
from pathlib import Path
import sys
import threading
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from audio_lab import pipeline
from audio_lab import segment_session,decision_engine
from audio_lab.comparison_record import ComparisonRecord, DIMENSIONS


class PipelineIsolationTests(unittest.TestCase):
    def test_optional_review_timeout_is_saved_for_automatic_fallback(self):
        import subprocess
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            with patch.object(pipeline,'run_cancellable',side_effect=subprocess.TimeoutExpired(['review'],150)):
                pipeline.review_pronunciation_once(folder)
            result=json.loads((folder/'pronunciation_review.json').read_text(encoding='utf-8'))
            self.assertEqual(result['state'],'failed')

    def test_stop_during_review_never_enters_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            (folder/'STOP_ANALYSIS').touch()
            with self.assertRaises(RuntimeError):pipeline.review_pronunciation_once(folder)
            self.assertFalse((folder/'pronunciation_review.json').exists())

    def test_heavy_stages_are_serial_and_owned_fields_merge_without_stale_votes(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'artifacts') as directory:
            folder=Path(directory)
            (folder/'model_comparison.json').write_text(json.dumps({'transcripts':{'Input':'old task'}}))
            active=threading.Lock()
            def run(folder_arg,command,timeout,**kwargs):
                self.assertTrue(active.acquire(blocking=False),'Heavy stages overlapped')
                stage=command[command.index('--stage')+1] if '--stage' in command else 'naturalness'
                if stage!='naturalness':
                    path=Path(command[command.index('--output')+1])
                    part={'transcripts':{'A':'current text'} if stage=='asr' else {'Input':'must not leak'},
                          'quality':{'A':{'MOS_OVRL':4}} if stage=='quality' else {},
                          'timings':{stage:1},'models':{stage:stage}}
                    path.write_text(json.dumps(part))
                else:(folder_arg/'naturalness.json').write_text('{"scores":{}}')
                active.release()
                return SimpleNamespace(returncode=0)
            manifest={'task_type':'ab_only','bounds_seconds':{}}
            with patch.object(sys,'argv',['pipeline.py',directory]), \
                    patch.object(segment_session,'segment',return_value=manifest), \
                    patch.object(pipeline,'run_cancellable',side_effect=run), \
                    patch.object(decision_engine,'build_decisions'):
                pipeline.main()
            status=json.loads((folder/'pipeline_status.json').read_text(encoding='utf-8'))
            merged=json.loads((folder/'model_comparison.json').read_text(encoding='utf-8'))
            self.assertEqual(status['state'],'draft_ready')
            self.assertEqual(merged['transcripts'],{'A':'current text'})
            self.assertEqual(merged['quality'],{'A':{'MOS_OVRL':4}})
            self.assertFalse(merged['speaker_applicable'])
            self.assertEqual(set(merged['timings']),{'asr','quality'})

    def test_failed_asr_does_not_prevent_other_three_stages(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'artifacts') as directory:
            calls=[]
            def run(folder_arg,command,timeout,**kwargs):
                calls.append(command)
                failed='asr' in command
                if failed: kwargs['stdout'].write('ImportError: 应用程序控制策略已阻止此文件。\n')
                else:
                    stage=command[command.index('--stage')+1] if '--stage' in command else 'naturalness'
                    key={'quality':'quality','speaker':'speaker_similarity','naturalness':'scores'}[stage]
                    path=Path(directory)/('naturalness.json' if stage=='naturalness' else stage+'_report.json')
                    path.write_text(json.dumps({key:{}}))
                return SimpleNamespace(returncode=int(failed))
            with patch.object(sys,'argv',['pipeline.py',directory]), \
                    patch.object(segment_session,'segment',return_value={}), \
                    patch.object(pipeline,'run_cancellable',side_effect=run):
                pipeline.main()
            status=json.loads((Path(directory)/'pipeline_status.json').read_text(encoding='utf-8'))
            self.assertEqual(len(calls),5)
            self.assertEqual(status['state'],'partial_ready')
            self.assertIn('Windows 应用控制',status['stage_errors']['asr'])
            self.assertIn('completed_at',status)

    def test_partial_results_preserve_successful_model_judgment(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'artifacts') as directory:
            folder=Path(directory)
            (folder/'model_comparison.json').write_text(json.dumps({'speaker_similarity':{'A':.8,'B':.4}}))
            record=ComparisonRecord(folder)
            record.save_model({'state':'partial_ready','stage_errors':{'asr':'转写依赖失败'}},record.started,record.started)
            record.save_human({key:{'judgment':'','reason':''} for key in DIMENSIONS},record.started,True)
            self.assertEqual(record.data['final_judgments']['speaker']['judgment'],'A')
            self.assertTrue(record.data['final_judgments']['speaker']['usable_for_learning'])
            self.assertEqual(record.data['model']['judgments']['pronunciation']['judgment'],'需复核')


if __name__=='__main__': unittest.main()
