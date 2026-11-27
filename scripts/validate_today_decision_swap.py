"""Fresh decision builds on today's saved inference, swapping all A/B evidence."""
import hashlib,json,shutil,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
 from audio_lab.decision_engine import build_decisions
 from audio_lab.durable_io import write_json
 out=ROOT/'artifacts/today_decision_swap_20261115';out.mkdir(exist_ok=True)
 cases=[]
 names=['A.wav','B.wav','task_context.json','model_comparison.json','naturalness.json','session.json','pronunciation_review.json']
 for source in sorted((ROOT/'audio_lab/sessions').glob('integrated_session_20261115*')):
  if not all((source/n).exists() for n in names[:-1]):continue
  hashes={n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in names if (source/n).exists()}
  row={'source':source.name,'rounds':[]}
  for round_id in range(3):
   with tempfile.TemporaryDirectory(dir=out) as temp:
    p=Path(temp)
    for n in hashes:shutil.copy2(source/n,p/n)
    first=build_decisions(p)['judgments']
    a=(p/'A.wav').read_bytes();b=(p/'B.wav').read_bytes()
    (p/'A.wav').write_bytes(b);(p/'B.wav').write_bytes(a)
    for filename in ('model_comparison.json','naturalness.json','pronunciation_review.json'):
     if not (p/filename).exists():continue
     d=json.loads((p/filename).read_text(encoding='utf-8'))
     for key in ('transcripts','quality','speaker_similarity','scores','transcription_details'):
      if isinstance(d.get(key),dict) and {'A','B'}<=d[key].keys():d[key]['A'],d[key]['B']=d[key]['B'],d[key]['A']
     (p/filename).write_text(json.dumps(d),encoding='utf-8')
    second=build_decisions(p)['judgments']
    mapped={k:{'A':'B','B':'A'}.get(v['judgment'],v['judgment']) for k,v in second.items()}
    original={k:v['judgment'] for k,v in first.items()}
    row['rounds'].append({'round':round_id+1,'judgments':original,'swapped_mapped':mapped,'passed':original==mapped})
  row['source_unchanged']=all(hashlib.sha256((source/n).read_bytes()).hexdigest()==h for n,h in hashes.items())
  cases.append(row);print(source.name,all(r['passed'] for r in row['rounds']),flush=True)
 report={'cases':cases,'all_passed':all(c['source_unchanged'] and all(r['passed'] for r in c['rounds']) for c in cases),
         'scope':'Fresh deterministic decision evaluation on saved model results; not fresh ASR/MOS or human accuracy',
         'native_input_sent':False,'automatic_style_preference_qualified':False}
 write_json(out/'report.json',report)
 print(json.dumps({'cases':len(cases),'rounds':3,'all_passed':report['all_passed']}))


if __name__=='__main__':main()
