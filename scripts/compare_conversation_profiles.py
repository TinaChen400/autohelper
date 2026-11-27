"""Offline model/input audit. Never operates the rating page or uses user labels."""
import argparse,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audio_lab.local_reasoner import compare,request
from audio_lab.conversation_evidence import note
from audio_lab.grounded_refinement import relations
from audio_lab.compact_conversation_context import compact_context


def main():
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path)
    parser.add_argument('--model',default='qwen2.5:14b');args=parser.parse_args()
    folder=args.folder;e=json.loads((folder/'acoustic_evidence.json').read_text(encoding='utf-8'))
    for name,digest in e['audio_sha256'].items():
        if hashlib.sha256((folder/(name+'.wav')).read_bytes()).hexdigest()!=digest:raise RuntimeError('Audio mismatch')
    context=compact_context(e.get('conversation_context',{}))
    output=ROOT/'artifacts/conversation_profile_audit'/args.model.replace(':','_')/folder.name
    output.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    result={'model':args.model,'recorded_user_answers_used':False,'submitted':False,
        'profile':'compact_delivery_context','orders':{},'audio_sha256':e['audio_sha256']}
    try:
        for key in ('responsiveness','naturalness','overall'):
            choices=[];rows=[]
            for order in (('A','B'),('B','A')):
                payload={'measured_audio_evidence':note(e,order),'machine_checked_numeric_relations':relations(e,order),
                    'conversation_context':{label:context.get(name,{}) for label,name in zip(('A','B'),order)}}
                r=compare(payload,criteria=(key,),model=args.model,thinking=False,keep_alive='5m')
                item=r['judgments'][key];choice=item['judgment']
                choices.append({'A':'B','B':'A'}.get(choice,choice) if order[0]=='B' else choice)
                rows.append(r)
            result['orders'][key]={'mapped_choices':choices,'consistent':choices[0]==choices[1] and choices[0]!='Unknown', 'results':rows}
            (output/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
            print(folder.name,args.model,key,choices,flush=True)
    finally:request('/api/generate',{'model':args.model,'stream':False,'keep_alive':0})
    result['elapsed_seconds']=round(time.monotonic()-started,3)
    (output/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
