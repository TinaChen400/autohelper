"""Use real local tokenizer/audio features, with no model weights or UI."""
from pathlib import Path
import sys,unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


class AudioOnlyProcessorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/'audio_lab/omni_legacy_runtime'))
        from model_process import configure_headless_model_errors
        configure_headless_model_errors()
        from audio_lab.audio_only_processor import load_audio_processor
        cls.processor=load_audio_processor(ROOT/'audio_lab/models/conversation-omni')

    def test_real_audio_features_cover_each_input_without_loading_native_codecs(self):
        p=self.processor
        messages=[{'role':'user','content':[
            {'type':'text','text':'Compare two recordings.'},
            {'type':'audio','audio':'recording-a'},
            {'type':'audio','audio':'recording-b'}]}]
        text=p.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        result=p(text=text,audio=[np.zeros(16000,np.float32),np.zeros(32000,np.float32)],
            audio_kwargs={'sampling_rate':16000,'truncation':False},return_tensors='pt',padding=True)
        self.assertEqual(result['feature_attention_mask'].sum(-1).tolist(),[100,200])
        self.assertTrue(result['input_ids'].numel()>0)
        self.assertFalse(any(name.startswith('torchvision.io') for name in sys.modules))

    def test_visual_input_is_rejected_instead_of_silently_ignored(self):
        for name in ('images','videos'):
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,'只接受音频'):
                self.processor(text='test',**{name:np.zeros((2,2,3))})


if __name__=='__main__':unittest.main()
