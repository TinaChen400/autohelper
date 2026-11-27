import json,tempfile,threading,unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from audio_lab.conversation_pipeline import run,acoustic_timeout

class ReachedReview(Exception):pass

class ParallelAnalysisTests(unittest.TestCase):
 def test_failed_gpu_acoustics_retries_cpu_without_accepting_partial_report(self):
  import subprocess
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp);commands=[]
   def acoustic(command,**kwargs):
    commands.append(command)
    if len(commands)==1:raise subprocess.CalledProcessError(1,command)
    (folder/'acoustic_evidence.json').write_text(json.dumps({'state':'complete'}),encoding='utf-8')
   torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False))
   with patch('audio_lab.conversation_pipeline.subprocess.run',side_effect=acoustic),patch('audio_lab.source_detector_compare.score',return_value={}),patch('audio_lab.local_conversation_review.review',side_effect=ReachedReview),patch('audio_lab.independent_conversation_assessment.qualified_fallback',return_value=False),patch.dict('sys.modules',{'torch':torch}):
    with self.assertRaises(ReachedReview):run(folder)
   self.assertEqual(len(commands),2)
   self.assertIn('.venv_gpu',commands[0][0])
   self.assertNotIn('.venv_gpu',commands[1][0])
   self.assertEqual(commands[1][-1],'cpu')

 def test_long_recording_gets_bounded_duration_aware_cpu_budget(self):
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp)
   for name,seconds in [('A',112),('B',114)]:
    with wave.open(str(folder/(name+'.wav')),'wb') as audio:
     audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(10)
     audio.writeframes(b'\0\0'*seconds*10)
   self.assertEqual(acoustic_timeout(folder),221)
   self.assertLessEqual(acoustic_timeout(folder),240)

 def test_source_and_acoustics_are_serial_and_review_waits_for_both(self):
  with tempfile.TemporaryDirectory() as tmp:
   folder=Path(tmp);started=threading.Event();source_done=threading.Event();events=[]
   def acoustic(*args,**kwargs):
    self.assertTrue(source_done.is_set());events.append('acoustic_started');started.set()
    (folder/'acoustic_evidence.json').write_text(json.dumps({'state':'complete'}),encoding='utf-8')
    events.append('acoustic_finished')
   def source(*args,**kwargs):
    self.assertFalse(started.is_set());events.append('source_finished');source_done.set();return {}
   def review(*args,**kwargs):
    self.assertIn('source_finished',events);self.assertIn('acoustic_finished',events)
    raise ReachedReview()
   torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False))
   with patch('audio_lab.conversation_pipeline.subprocess.run',side_effect=acoustic),patch('audio_lab.source_detector_compare.score',side_effect=source),patch('audio_lab.local_conversation_review.review',side_effect=review),patch('audio_lab.independent_conversation_assessment.qualified_fallback',return_value=False),patch.dict('sys.modules',{'torch':torch}):
    with self.assertRaises(ReachedReview):run(folder)
   self.assertEqual(events,['source_finished','acoustic_started','acoustic_finished'])
