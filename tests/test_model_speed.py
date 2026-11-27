import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from audio_lab.naturalness_trial import choose_threads
from audio_lab import pipeline


class ModelSpeedTests(unittest.TestCase):
    def test_reuse_of_verified_frame_keeps_final_fresh_consistency_check(self):
        from remote_ratings import RatingController
        import numpy as np
        controller=object.__new__(RatingController);image=np.zeros((100,200,3),np.uint8)
        controller.flow=SimpleNamespace(mouse=Mock(),snapshot=Mock(return_value=image),log=Mock())
        controller.record=SimpleNamespace(data={'remote_ratings':{}},update=Mock())
        controller.store=Mock()
        with patch('remote_ratings.consistent_preference',return_value={}), \
                patch('remote_ratings.preference_conflict',return_value=[]), \
                patch('remote_ratings.same_layout',return_value=True), \
                patch('remote_ratings.refresh_selections',return_value=[]):
            controller.reconcile_preferences(image,{'rows':[]},{},verified_frame=True)
            controller.flow.snapshot.assert_not_called()
            controller.reconcile_preferences(image,{'rows':[]},{})
            controller.flow.snapshot.assert_called_once()
            self.assertEqual(controller.store.call_count,2)
    def test_unchanged_verified_choice_still_observed_without_duplicate_writes(self):
        from remote_ratings import RatingController
        controller=object.__new__(RatingController)
        choice={'judgment':'A','source':'model_auto'}
        controller.flow=SimpleNamespace(strict_source_attribution=False)
        controller.record=SimpleNamespace(data={'remote_ratings':{'quality':choice},'auto_actions':[]},
            save_remote=Mock(),save_auto_action=Mock())
        controller.tracker=Mock();controller.tracker.observe.return_value={'quality':choice}
        controller.evidence=Mock(return_value='image.png')
        controller.store(None,[]);controller.store(None,[])
        self.assertEqual(controller.tracker.observe.call_count,2)
        controller.evidence.assert_not_called()
        controller.record.data['auto_actions']=[{'dimension':'quality','state':'unverified'}]
        controller.store(None,[])
        controller.record.save_remote.assert_called_once()
        controller.record.save_auto_action.assert_called_once()

    def test_thread_count_stays_conservative_on_smaller_hosts(self):
        for count,expected in ((None,4),(4,4),(8,4),(16,8),(24,8)):
            with patch('audio_lab.naturalness_trial.os.cpu_count',return_value=count):
                self.assertEqual(choose_threads(),expected)

    def test_native_failure_has_one_fresh_cpu_retry(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'artifacts') as directory:
            folder=Path(directory);commands=[]
            def run(folder,command,*args,**kwargs):
                commands.append(command)
                if '--threads' in command:
                    (folder/'naturalness.json').write_text('{"scores":{}}')
                    return SimpleNamespace(returncode=0)
                return SimpleNamespace(returncode=3221225477)
            with patch.object(pipeline,'run_cancellable',side_effect=run):
                _,error=pipeline.run_stage(folder,'naturalness','naturalness_trial.py',['--responses-only'])
            self.assertIsNone(error);self.assertEqual(len(commands),2)
            self.assertEqual(commands[1][-2:],['--threads','4'])

    def test_cancel_prevents_cpu_retry(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'artifacts') as directory:
            folder=Path(directory)
            def run(*args,**kwargs):
                (folder/'STOP_ANALYSIS').touch();return SimpleNamespace(returncode=1)
            with patch.object(pipeline,'run_cancellable',side_effect=run) as worker:
                pipeline.run_stage(folder,'naturalness','naturalness_trial.py',[])
            self.assertEqual(worker.call_count,1)
