"""Use fake libraries only; never initialize CUDA or load model weights."""
from contextlib import nullcontext
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import sys
from tests import test_overall_delivery_bridge as bridge


class AudioMemoryTests(unittest.TestCase):
    def reviewer_type(self):
        signal=SimpleNamespace(resample_poly=Mock())
        spec=importlib.util.spec_from_file_location('_memory_test_probe',Path(__file__).resolve().parents[1]/'audio_lab/gemma_audio_probe.py')
        module=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{'soundfile':Mock(),'scipy':SimpleNamespace(signal=signal),'scipy.signal':signal}):
            spec.loader.exec_module(module)
        self.probe_module=module
        return module.Reviewer

    def runtime(self):
        config=SimpleNamespace(vision_config=object(),audio_config=object(),text_config=object())
        processor=Mock();model=Mock();model.device='cuda:0';model.dtype='bf16'
        model.model.audio_tower.modules.return_value=[]
        model.model.embed_audio.modules.return_value=[]
        torch=SimpleNamespace(set_num_threads=Mock(),manual_seed=Mock(),bfloat16='bf16',float32='fp32',
            inference_mode=lambda:nullcontext(),cuda=SimpleNamespace(is_available=lambda:False,is_initialized=lambda:False,empty_cache=Mock()))
        transformers=SimpleNamespace(AutoConfig=Mock(),AutoProcessor=Mock(),Gemma4ForConditionalGeneration=Mock(),BitsAndBytesConfig=Mock())
        transformers.AutoConfig.from_pretrained.return_value=config
        transformers.AutoProcessor.from_pretrained.return_value=processor
        transformers.Gemma4ForConditionalGeneration.from_pretrained.return_value=model
        class Quantized:pass
        bnb=SimpleNamespace(nn=SimpleNamespace(Linear4bit=Quantized,Linear8bitLt=Quantized))
        modules={'torch':torch,'transformers':transformers,'bitsandbytes':bnb,
            'transformers.utils':SimpleNamespace(),
            'transformers.utils.logging':SimpleNamespace(disable_progress_bar=lambda:None)}
        return config,processor,model,torch,transformers,modules

    def test_e4b_omits_only_vision_and_uses_exact_host_cache(self):
        Reviewer=self.reviewer_type()
        config,processor,model,torch,transformers,modules=self.runtime()
        audio=config.audio_config;text=config.text_config
        with patch.dict(sys.modules,modules),patch('model_process.configure_headless_model_errors'):
            reviewer=Reviewer('nf4',variant='e4b')
        options=transformers.Gemma4ForConditionalGeneration.from_pretrained.call_args.kwargs
        self.assertIsNone(options['config'].vision_config)
        self.assertIs(options['config'].audio_config,audio)
        self.assertIs(options['config'].text_config,text)
        self.assertEqual(options['device_map'],{'':0})
        self.assertEqual(options['dtype'],'bf16')
        self.assertEqual(reviewer.generation_options,{'cache_implementation':'offloaded'})
        self.assertTrue(reviewer.memory_policy['host_ram_used_for_kv_cache'])

    def test_existing_e2b_loading_keeps_original_config_and_cache(self):
        Reviewer=self.reviewer_type()
        config,processor,model,torch,transformers,modules=self.runtime()
        with patch.dict(sys.modules,modules),patch('model_process.configure_headless_model_errors'):
            reviewer=Reviewer('nf4',variant='e2b')
        self.assertNotIn('config',transformers.Gemma4ForConditionalGeneration.from_pretrained.call_args.kwargs)
        self.assertEqual(reviewer.generation_options,{})

    def test_ask_passes_cache_policy_without_changing_coverage_or_generation_limit(self):
        Reviewer=self.reviewer_type()
        config,processor,model,torch,transformers,modules=self.runtime()
        class Tensor:
            def __init__(self,shape):self.shape=shape
            def is_floating_point(self):return False
        class Inputs(dict):
            def to(self,device):return self
        inputs=Inputs(input_ids=Tensor((1,8)),input_features=Tensor((2,4,128)))
        processor.apply_chat_template.return_value=inputs
        processor.decode.return_value='CHOICE: A\nA has a better timed pause.'
        model.generate.return_value=[list(range(10))]
        with patch.dict(sys.modules,modules),patch('model_process.configure_headless_model_errors'):
            reviewer=Reviewer('nf4',variant='e4b')
            with patch.object(self.probe_module,'chunks',return_value=[(0.,4.,[0,0])]):
                row=reviewer.ask([Path('A.wav'),Path('B.wav')])
        self.assertEqual(model.generate.call_args.kwargs['cache_implementation'],'offloaded')
        self.assertEqual(model.generate.call_args.kwargs['max_new_tokens'],320)
        self.assertEqual([r['end'] for r in row['coverage']['A']],[4.])
        self.assertEqual(row['choice'],'A')

    def test_memory_failure_stops_once_with_short_message_and_saved_detail(self):
        from audio_lab.direct_overall_resolution import resolve
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=bridge.OverallDeliveryBridgeTests().fixture(folder)
            factory=Mock(side_effect=RuntimeError('CUDA out of memory. Tried to allocate 88.00 MiB.'))
            with patch('audio_lab.direct_overall_resolution.release_cuda_cache') as cleanup:
                row=resolve(folder,result,reviewer_factory=factory,call=lambda *a,**k:{})
            factory.assert_called_once()
            self.assertEqual(row['failure_kind'],'gpu_memory')
            self.assertEqual(row['failure_stage'],'loading_audio_model')
            self.assertEqual(row['choice'],'Unknown');self.assertIsNone(row['text'])
            self.assertNotIn('88.00',row['error']);self.assertIn('88.00',row['error_detail'])
            self.assertEqual(cleanup.call_count,2)

    def test_cleanup_does_not_initialize_cuda_or_mask_the_original_failure(self):
        from audio_lab.direct_overall_resolution import release_cuda_cache
        torch=Mock();torch.cuda.is_initialized.return_value=False
        with patch.dict(sys.modules,{'torch':torch}):release_cuda_cache()
        torch.cuda.empty_cache.assert_not_called()
        torch.cuda.is_initialized.return_value=True
        torch.cuda.empty_cache.side_effect=RuntimeError('failed context')
        with patch.dict(sys.modules,{'torch':torch}):release_cuda_cache()


if __name__=='__main__':unittest.main()
