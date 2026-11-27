import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np

from audio_lab.cpu_delivery_notes import inference_budget,run
from audio_lab.runtime_health import RuntimeUnavailable
from conversation_auto import conversation_work


class CpuAudioRouteTests(unittest.TestCase):
    def test_cpu_route_does_not_start_unused_ollama_service(self):
        from tests.test_conversation_continuous_mode import ContinuousModeTests
        helper=ContinuousModeTests();event=Mock();event.is_set.return_value=False
        app=helper.app(event,Mock());app.conversation_cpu_audio_review=True
        app.conversation_auto_submit=False
        app.conversation_agent_assisted_submit=True
        flow=helper.flow(False)
        with patch('audio_lab.runtime_health.require_cpu_audio'), \
                patch('audio_lab.runtime_health.require_cuda') as gpu, \
                patch('audio_lab.local_service.ensure_service') as ollama, \
                patch('conversation_auto.ConversationAuto',return_value=flow):
            conversation_work(app,123)(event,Mock())
        gpu.assert_not_called();ollama.assert_not_called()
        self.assertTrue(flow.cpu_audio_review)

    def test_explicit_cpu_start_never_probes_cuda(self):
        app=SimpleNamespace(conversation_cpu_audio_review=True,
                            conversation_agent_assisted_submit=True,activate=Mock())
        with patch('audio_lab.runtime_health.require_cpu_audio',side_effect=RuntimeUnavailable('CPU missing')), \
                patch('audio_lab.runtime_health.require_cuda') as gpu:
            with self.assertRaisesRegex(RuntimeUnavailable,'CPU missing'):
                conversation_work(app,123)(Mock(),Mock())
        gpu.assert_not_called();app.activate.assert_not_called()

    def test_cpu_cannot_enable_model_only_submission(self):
        app=SimpleNamespace(conversation_cpu_audio_review=True,conversation_agent_assisted_submit=False)
        with self.assertRaisesRegex(RuntimeError,'在线复核'):
            conversation_work(app,123)(Mock(),Mock())

    def test_timeout_scales_for_complete_recordings_but_stays_bounded(self):
        self.assertGreater(inference_budget({'A':90,'B':95}),360)
        self.assertLessEqual(inference_budget({'A':10000,'B':10000}),1800)
        with self.assertRaises(ValueError):inference_budget({'A':float('nan')})

    def test_complete_cpu_notes_keep_all_votes_unknown(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            folder=Path(tmp);identity=[['prompt','12345'],['run','67890']]
            keys=['naturalness','overall','human_a','human_b']
            observed={'identity':identity,'schema_guard_complete':True,'required_keys':keys,
                'rating_items':[{'key':key} for key in keys],'rationale_required':True,'lines':[]}
            for name in ('identity','rationale_transcript_observation','question_instructions'):
                value=identity if name=='identity' else observed
                (folder/(name+'.json')).write_text(json.dumps(value),encoding='utf-8')
            for name in 'AB':(folder/(name+'.wav')).write_bytes(name.encode())
            samples=np.zeros(16000,np.float32)
            reviewer=Mock();reviewer.describe.return_value='The question rises, followed by a short pause.'
            factory=Mock(return_value=reviewer)
            gemma=SimpleNamespace(Reviewer=factory,chunks=Mock(return_value=[(0.,1.,samples),(1.,2.,samples)]))
            with patch.dict('sys.modules',{'audio_lab.gemma_audio_probe':gemma,
                    'torch':SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False))}):
                result=run(folder)
            factory.assert_called_once_with('cpu')
            self.assertEqual(reviewer.describe.call_count,4)
            self.assertEqual(result['inference_device'],'cpu')
            self.assertFalse(result['validated_for_live_auto_submit'])
            self.assertTrue(all(v['judgment']=='Unknown' for v in result['judgments'].values()))
            self.assertEqual(result['section_coverage']['B'][-1]['end'],2.)
            self.assertEqual(json.loads((folder/'phrase_interruption_check.json').read_text())['state'],'unavailable')


if __name__=='__main__':unittest.main()
