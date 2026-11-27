"""Preview revised comments in isolated copies of archived evidence only."""
import hashlib,json,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
 from conversation_comment_writer import generate
 from audio_lab.local_service import ensure_service
 from audio_lab.durable_io import write_json
 out=ROOT/'artifacts/comment_previews_20261115';out.mkdir(exist_ok=True)
 ensure_service(ROOT)
 rows=[]
 sources=[p for p in sorted((ROOT/'artifacts/conversation_auto').iterdir(),reverse=True)
          if all((p/n).exists() for n in ('A.wav','B.wav','identity.json','conversation_review.json','rationale_passage_review.json'))]
 for source in sources:
  result=json.loads((source/'conversation_review.json').read_text(encoding='utf-8'))
  choice=result.get('judgments',{}).get('overall',{}).get('judgment')
  if choice not in ('A','B','Both Good','Both Bad'):continue
  folder=out/(source.name+'_'+str(time.time_ns()));folder.mkdir()
  names=['A.wav','B.wav','identity.json','conversation_review.json','rationale_passage_review.json']
  hashes={n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in names}
  for n in names:shutil.copy2(source/n,folder/n)
  try:
   text=generate(folder,result,{'overall':choice})
   row={'source':source.name,'choice':choice,'text':text,'characters':len(text),'passed_evidence_validator':True}
  except (ValueError,RuntimeError,OSError) as exc:row={'source':source.name,'choice':choice,'blocked':str(exc),'passed_evidence_validator':False}
  row['source_unchanged']=all(hashlib.sha256((source/n).read_bytes()).hexdigest()==h for n,h in hashes.items())
  rows.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
  write_json(out/'report.json',{'cases':rows,'native_input_sent':False,'source_audio_uploaded':False,
             'scope':'local writing preview based on archived verified facts, not new human listening judgments'})
  if len(rows)>=5:break


if __name__=='__main__':main()
