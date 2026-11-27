"""Replay the saved Nov24 wording failure without desktop input or audio re-inference."""
import hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audio_lab.soft_preference import resolve
from audio_lab.local_reasoner import request

def main():
    source=ROOT/'artifacts/conversation_auto/20261124_182354_453042'
    folder=ROOT/'artifacts/nov24_conversation_wording_replay'
    folder.mkdir(exist_ok=True)
    for name in ('identity.json','A.wav','B.wav','direct_audio_sections.json','conversation_review.json','bound_identity_pixels.png','soft_preference_attempt.json','soft_preference_wording_repair.json'):
        shutil.copy2(source/name,folder/name)
    result=json.loads((source/'conversation_review.json').read_text(encoding='utf-8'))
    first=json.loads((source/'soft_preference_attempt.json').read_text(encoding='utf-8'))['candidate']
    calls=[]
    def call(path,data,timeout):
        calls.append(data)
        if len(calls)==1:return {'message':{'content':json.dumps(first)}}
        return request(path,data,timeout=timeout)
    row=resolve(folder,result,call=call)
    files=['audio_lab/soft_preference.py','audio_lab/overall_delivery_review.py','conversation_auto.py','compact_ui.py']
    report={'passed':row.get('state')=='ready' and row.get('choice')==first['choice'] and row.get('evidence')==first['evidence'],
        'scope':'offline production rationale repair with saved complete audio notes and fresh local text inference',
        'audio_model_inference_rerun':False,'desktop_input_sent':False,'online_verified':False,
        'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in files},
        'original_choice':first['choice'],'result':row,'request_count':len(calls)}
    (folder/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True,indent=2))
    return 0 if report['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
