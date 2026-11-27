"""Fresh saved-audio regression; never copies recorded preference selections."""
import argparse,json,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audio_lab.independent_conversation_assessment import qualified_fallback
from audio_lab.local_conversation_review import review

def main():
 p=argparse.ArgumentParser();p.add_argument('sessions',nargs='+');args=p.parse_args()
 if not qualified_fallback(ROOT):raise RuntimeError('Independent fallback controls not qualified; no live configuration change')
 summary=[]
 for session in args.sessions:
  source=ROOT/'artifacts/conversation_auto'/session
  dest=ROOT/'artifacts/conversation_fallback_regression'/session;dest.mkdir(parents=True,exist_ok=True)
  for name in ('A.wav','B.wav','acoustic_evidence.json'):shutil.copy2(source/name,dest/name)
  started=time.monotonic();r=review(dest,independent_fallback=True)
  original=json.loads((source/'conversation_review.json').read_text(encoding='utf-8'))
  for key in ('human_a','human_b'):
   item=original['judgments'][key]
   if item.get('source')!='pella_with_local_speech_activity_guard':raise RuntimeError('Source field is not independent detector output')
   r['judgments'][key]=item
  r['validated_for_live_auto_submit']=False
  r['state']='candidate_ready' if all(v['judgment']!='Unknown' for v in r['judgments'].values()) else 'uncertain'
  (dest/'conversation_review.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
  row={'session':session,'state':r['state'],'seconds':round(time.monotonic()-started,3),
      'judgments':{k:v['judgment'] for k,v in r['judgments'].items()},'operator_answers_used':False,'submitted':False}
  summary.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
  (dest.parent/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
