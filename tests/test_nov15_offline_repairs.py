import unittest,cv2,json,tempfile,shutil,hashlib
from pathlib import Path
from vision import Detector
from same_rating_dialog import read_dialog,character_counter
from rating_reader import read_rating_screen
from audio_lab.segment_session import segment,terminal_audio_end
from audio_lab.observed_segments import player_window
from types import SimpleNamespace
from unittest.mock import Mock,patch
import threading
ROOT=Path(__file__).resolve().parents[1]
class Nov15RegressionTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.detector=Detector();cls.detector.fast_ui_ocr=False
 def test_actual_empty_modal_counter_and_question(self):
  image=cv2.imread(str(ROOT/'tests/fixtures/nov15_same_rating_dialog.png'))
  d=read_dialog(self.detector,image)
  self.assertEqual((d['count'],d['minimum']),(0,20))
  self.assertIn('every dimension',d['question']);self.assertFalse(d['enabled'])
 def test_counter_does_not_guess_missing_numbers_or_words(self):
  for s in ['0/20.characters','0 / 20 characters','25/20 characters']:self.assertIsNotNone(character_counter(s))
  for s in ['0/characters','0/2O.characters','20 characters','0/20 words','0/20 characters extra']:self.assertIsNone(character_counter(s))
 def test_actual_new_form_is_inventoried_instead_of_phantom_factor(self):
  im=cv2.imread(str(ROOT/'tests/fixtures/nov15_voice_style_form.png'))
  screen=read_rating_screen(self.detector,im)
  self.assertEqual(screen['unrecognized_rows'],[])
  self.assertIn('instruction_following',{r['key'] for r in screen['rows']})
  self.assertNotIn('factor',{r['key'] for r in screen['rows']})
  self.assertEqual(screen['form_schema']['basis'],'complete_bordered_instruction_form')
 def test_only_silent_padding_can_be_shortened(self):
  self.assertEqual(terminal_audio_end([(146.67,149)],149,0,145,True,146.7),146.75)
  # Sound beyond the budget is retained so downstream validation rejects it.
  self.assertGreater(terminal_audio_end([(146.8,149)],149,0,145,True,146.8),146.75)
 def test_unreadable_start_requires_predecessor_transition(self):
  p=ROOT/'audio_lab/sessions/integrated_session_20261115_145647_165082/timeline.jsonl'
  rows=[json.loads(l) for l in p.read_text(encoding='utf-8').splitlines()]
  self.assertEqual(player_window(rows,'A','B')['start_evidence'],'stopped_transition_and_progress_clock')
  for r in rows:r['readings']['Input']['state']='idle'
  with self.assertRaisesRegex(ValueError,'没有确认从开头'):player_window(rows,'A','B')
 def test_unknown_form_stops_before_any_choice_click(self):
  from remote_ratings import RatingController,ReviewPending
  from tests.test_remote_ratings import RemoteRatingTests
  helper=RemoteRatingTests()
  with helper.folder() as folder:
   record=helper.record(folder)
   record.data['model']={'judgments':{'naturalness':{'judgment':'A'}}}
   done=threading.Event();done.set()
   flow=SimpleNamespace(comparison_record=record,analysis_done=done,mouse=Mock(interference_count=0),
      settings=SimpleNamespace(max_scrolls=0),snapshot=Mock(return_value=cv2.imread(str(ROOT/'tests/fixtures/nov15_same_rating_dialog.png'))),
      detector=object(),send=Mock(),log=Mock(),status=Mock())
   unknown={'key':'unrecognized:voice_style_instruction_following','name':'Voice & Style Instruction Following'}
   screen={'rows':[],'unrecognized_rows':[unknown],'question_marker':()}
   with patch('remote_ratings.read_rating_screen',return_value=screen):
    with self.assertRaisesRegex(ReviewPending,'Voice & Style'):RatingController(flow).run()
   flow.mouse.click_box.assert_not_called()
   self.assertEqual(record.data['unsupported_rating_items'],[unknown])
 def test_actual_long_capture_passes_without_changing_sources(self):
  p=ROOT/'audio_lab/sessions/integrated_session_20261115_160425_234634'
  names=['whole.wav','timeline.jsonl','session.json','capture_status.json']
  hashes={n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in names}
  with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as t:
   for n in names:shutil.copy2(p/n,Path(t)/n)
   m=segment(t);self.assertEqual(m['player_order'],['Input','A','B'])
   self.assertAlmostEqual(m['bounds_seconds']['B'][1]-m['bounds_seconds']['B'][0],146.75)
  self.assertEqual(hashes,{n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in names})
if __name__=='__main__':unittest.main()
