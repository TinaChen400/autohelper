import tempfile,unittest
from pathlib import Path
import numpy as np
import soundfile as sf
from types import SimpleNamespace
from unittest.mock import Mock,patch
from audio_lab.gemma_audio_probe import chunks,choice,reconcile

class AudioProbeTests(unittest.TestCase):
    def test_first_line_choice_survives_following_explanation_but_not_ambiguity(self):
        self.assertEqual(choice('CHOICE: Both Good. Both recordings fit the teasing dialogue.'),'Both Good')
        self.assertEqual(choice('CHOICE: B\nThe replies connect more naturally.'),'B')
        self.assertEqual(choice('CHOICE: A or B'),'Unknown')
        self.assertEqual(choice('CHOICE: A. CHOICE: B.'),'Unknown')
    def test_cpu_uses_fp32_without_changing_gpu_precision_or_offload(self):
        from audio_lab.gemma_audio_probe import Reviewer
        for precision,expected in (('cpu','fp32'),('bf16','bf16')):
            with self.subTest(precision=precision):
                torch=SimpleNamespace(set_num_threads=Mock(),manual_seed=Mock(),float32='fp32',bfloat16='bf16')
                model=Mock();processor=Mock()
                transformers=SimpleNamespace(AutoProcessor=processor,Gemma4ForConditionalGeneration=model,BitsAndBytesConfig=Mock())
                logging=SimpleNamespace(disable_progress_bar=Mock())
                with patch.dict('sys.modules',{'torch':torch,'transformers':transformers,'transformers.utils.logging':logging}):
                    Reviewer(precision)
                options=model.from_pretrained.call_args.kwargs
                self.assertEqual(options['dtype'],expected)
                if precision=='cpu':self.assertNotIn('device_map',options)
                else:self.assertEqual(options['device_map'],'auto')

    def test_tiny_tail_is_rebalanced_without_losing_audio(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as directory:
            path=Path(directory)/'audio.wav';length=16000*81+3200
            sf.write(path,np.zeros(length,dtype=np.float32),16000)
            rows=chunks(path)
            self.assertEqual(sum(len(row[2]) for row in rows),length)
            self.assertTrue(all(3<=row[1]-row[0]<=27 for row in rows))
            self.assertTrue(all(a[1]==b[0] for a,b in zip(rows,rows[1:])))

    def test_chunks_cover_long_recording_without_silent_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'audio.wav'
            sf.write(path,np.zeros(16000*61+7,dtype=np.float32),16000)
            rows=chunks(path)
            self.assertEqual(len(rows),3)
            self.assertEqual(sum(len(row[2]) for row in rows),16000*61+7)
            self.assertTrue(all(row[1]-row[0]<=27 for row in rows))
            self.assertEqual(rows[0][1],rows[1][0])

    def test_reversed_position_must_map_to_same_recording(self):
        self.assertEqual(reconcile('A','B'),'A')
        self.assertEqual(reconcile('B','A'),'B')
        self.assertEqual(reconcile('A','A'),'Unknown')
        self.assertEqual(reconcile('Both Good','Both Good'),'Both Good')
        self.assertEqual(reconcile('A','B',identical=True),'Unknown')

    def test_conflicting_or_missing_final_choice_rejected(self):
        self.assertEqual(choice('Observations here.\nCHOICE: B'),'B')
        self.assertEqual(choice('CHOICE: A\nCHOICE: B'),'Unknown')
        self.assertEqual(choice('Probably B'),'Unknown')

if __name__=='__main__':unittest.main()
