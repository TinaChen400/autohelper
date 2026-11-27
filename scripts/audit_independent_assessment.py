import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audio_lab.independent_conversation_assessment import assess,resolve
from audio_lab.local_reasoner import request

def main():
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--model',default='qwen3:8b');args=p.parse_args()
 e=json.loads((args.folder/'acoustic_evidence.json').read_text(encoding='utf-8'))
 out=ROOT/'artifacts/independent_assessment_audit'/args.model.replace(':','_')/args.folder.name;out.mkdir(parents=True,exist_ok=True)
 report={'reference_answers_used':False,'real_ui_operated':False,'model':args.model,'criteria':{}};start=time.monotonic()
 try:
  for key in ('responsiveness','naturalness','overall'):
   rows={name:assess(e,name,key,model=args.model) for name in ('A','B')}
   report['criteria'][key]={'judgment':resolve(rows['A'],rows['B']),'assessments':rows}
   (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
   print(args.folder.name,key,report['criteria'][key]['judgment'],{n:r['score'] for n,r in rows.items()},flush=True)
 finally:request('/api/generate',{'model':args.model,'stream':False,'keep_alive':0})
 report['elapsed_seconds']=time.monotonic()-start
 (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
