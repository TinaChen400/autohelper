import json,hashlib,shutil,sys,time
from pathlib import Path

def main():
 from audio_lab.local_service import ensure_service
 from audio_lab.local_conversation_review import review
 root=Path(__file__).resolve().parent
 source=root/'artifacts/partial_route_real_audio_20261030_093645'
 cache=root/'artifacts/internal_media_validation_20261029_222059'
 target=root/'artifacts'/('partial_quality_original_'+time.strftime('%Y%m%d_%H%M%S'));target.mkdir()
 for name in ('A.wav','B.wav'):shutil.copy2(source/name,target/name)
 evidence=json.loads((cache/'acoustic_evidence.json').read_text(encoding='utf-8'))
 for name in ('A','B'):
  if hashlib.sha256((target/(name+'.wav')).read_bytes()).hexdigest()!=evidence['audio_sha256'][name]:raise RuntimeError('Cached acoustic evidence does not match repaired recording')
 shutil.copy2(cache/'acoustic_evidence.json',target/'acoustic_evidence.json')
 ensure_service(root);print(str(target),flush=True)
 started=time.monotonic();result=review(target)
 report={'state':result['state'],'scope':'fresh_local_reasoning_on_repaired_original_audio_using_hash_verified_cached_acoustic_models',
         'elapsed':time.monotonic()-started,'judgments':result['judgments'],'hash_verified_acoustic_cache':str(cache),
         'direct_audio_listening':False,'real_ui_operated':False,'live_partial_mapping_validated':False,
         'validated_for_live_auto_submit':False}
 (target/'repaired_original_review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(report,ensure_ascii=True),flush=True)
if __name__=='__main__':main()
