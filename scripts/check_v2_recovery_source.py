"""Replay empty-hint recovery on retained audio/footer pixels; no desktop input."""
import os,sys,json,time,shutil,hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.update(AUTOHELPER_WORKFLOW_V2='1',AUTOHELPER_GPU_OCR='1')

def main():
 import cv2
 from vision import Detector
 from conversation_v2 import ConversationV2
 from v2_recovery_source import select,retain
 from v2_resume import restore
 source=ROOT/'artifacts/conversation_auto/20261207_185834_258604'
 failed=ROOT/'artifacts/conversation_auto/20261207_190022_303352'
 out=ROOT/'artifacts'/('dec07_recovery_hint_'+str(time.time_ns()));out.mkdir()
 good=out/'recorded';good.mkdir();empty=out/'empty_failed';empty.mkdir();current=out/'current';current.mkdir()
 names=['identity.json','A.wav','B.wav','A_playback.json','B_playback.json']
 hashes={n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in names}
 for n in names:shutil.copy2(source/n,good/n)
 identity=json.loads((source/'identity.json').read_text(encoding='utf-8'))
 (current/'identity.json').write_text(json.dumps(identity),encoding='utf-8')
 flow=ConversationV2.__new__(ConversationV2);flow.folder=current;flow.identity=identity
 flow.capture_resume_source=empty;flow.resume_source=None;flow.log=Mock();flow.mouse=Mock();flow.hwnd=0;flow.durations={}
 flow.ensure_listening_started=Mock(side_effect=AssertionError('existing pair must not trigger fresh capture'))
 assert select(flow,search=True,require_pair=True)==good
 raw_restore=out/'raw_validation';raw_restore.mkdir();restored={}
 for name in 'AB':
  total=json.loads((source/(name+'_playback.json')).read_text(encoding='utf-8'))['expected_seconds']
  restored[name]=restore(source,raw_restore,identity,name,total)
 assert all(restored.values())
 image=cv2.imread(str(failed/'v2_page_bottom.png'));assert image is not None
 detector=Detector();flow.detector=detector;flow.grab=lambda _:(image.copy(),)
 began=time.monotonic()
 try:
  # This offline replay starts from the recorded question binding; ONLY the
  # footer is freshly OCR'd. No invented live question/OCR claim.
  with patch('rating_reader.question_marker',return_value=tuple(map(tuple,identity))):
   flow.complete_resume_page_playback((image,[],{}))
 finally:detector.ocr.close()
 assert flow.capture_resume_source==good and set(flow.durations)=={'A','B'}
 flow.ensure_listening_started.assert_not_called()
 assert hashes=={n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in names}
 report={'passed':True,'question':identity,'scope':'saved identity binding, real retained WAV restore, real saved-footer GPU OCR, virtual inputs',
  'fresh_question_identity_ocr':False,'footer_check_seconds':time.monotonic()-began,'raw_restore_validated':restored,
  'empty_hint_replaced':True,'new_capture_started':False,'model_calls':0,'desktop_input_sent':False,
  'source_unchanged':True,'input_sha256':hashes,'footer_image_sha256':hashlib.sha256((failed/'v2_page_bottom.png').read_bytes()).hexdigest(),
  'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in
   ['v2_recovery_source.py','conversation_v2.py','conversation_auto.py']}}
 (out/'acceptance.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 (ROOT/'artifacts/dec07_recovery_hint_location.json').write_text(json.dumps({'target':str(out)}),encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':main()
