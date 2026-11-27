"""Independent intervention controls or blind repeatability; no operator labels."""
import argparse,hashlib,json,math
from pathlib import Path
from audio_lab.conversation_judge import audio_input
from audio_lab.dialogue_reward_candidate import DialogueCandidateScorer,ROOT

MARGIN=.10

def control_messages(case,kind,audio):
    """Recover exact synthetic turn boundaries, never diarize live voices."""
    import soundfile as sf
    manifest=json.loads((ROOT.parent/'artifacts/quality_controls_v1/manifest.json').read_text())
    row=next(r for r in manifest['cases'] if r['id']==f'dialogue_{int(case):02d}')
    ends=[];position=0
    for index in range(4):
        part=ROOT.parent/f'artifacts/quality_controls_v1/parts/{int(case):02d}_{index}.wav'
        info=sf.info(part);position+=(info.frames*16000+info.samplerate-1)//info.samplerate
        if index<3:position+=3520
        ends.append(position)
    if kind=='gapped':
        ends=[2*(n//12800)*12800+n%12800 for n in ends]
    ends[-1]=len(audio);start=0;messages=[];clips=[]
    for index,end in enumerate(ends):
        if not start<end<=len(audio):raise ValueError('Invalid control turn boundaries')
        messages.append({'role':'user' if index%2==0 else 'assistant','content':[
            {'type':'text','text':row['script'][index]}, {'type':'audio','audio':f'control-turn-{index}'}]})
        clips.append(audio[start:end]);start=end
    if sum(map(len,clips))!=len(audio):raise ValueError('Dropped control samples')
    return messages,clips

def vote(scores):
    if any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in scores.values()):return 'Unknown'
    if set(scores)!=set('AB') or abs(scores['A']-scores['B'])<MARGIN:return 'Unknown'
    return 'A' if scores['A']>scores['B'] else 'B'

def evaluate(args):
    args.output.mkdir(parents=True,exist_ok=True)
    reviewer=DialogueCandidateScorer(args.precision)
    report={'candidate':reviewer.runtime,'margin':MARGIN,'qualified':False,
        'input_format':'alternating_text_audio_turns' if args.turn_format else 'whole_recording',
        'operator_labels_loaded':False,'human_preference_accuracy_measured':False,'pairs':[]}
    cases=([(p.name,p/'A.wav',p/'B.wav',None) for p in args.recordings] if args.recordings else [
        (str(i),ROOT.parent/f'artifacts/quality_controls_v1/dialogue_{i:02d}_clean.wav',
         ROOT.parent/f'artifacts/quality_controls_v1/dialogue_{i:02d}_gapped.wav','A') for i in args.control_ids])
    for name,a,b,expected in cases:
        data={n:audio_input(p) for n,p in zip('AB',(a,b))}
        row={'id':name,'audio_sha256':{n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in zip('AB',(a,b))},'orders':{}}
        for order in ('AB','BA'):
            readings={n:(reviewer._score(*control_messages(name,'clean' if n=='A' else 'gapped',data[n]))
                         if args.turn_format else reviewer.score_audio(data[n])) for n in order}
            scores={n:readings[n]['reward'] for n in 'AB'}
            row['orders'][order]={'scores':scores,'original_recording_choice':vote(scores),'readings':readings}
            print(json.dumps({'case':name,'order':order,'scores':scores,'choice':vote(scores)}),flush=True)
        choices=[r['original_recording_choice'] for r in row['orders'].values()]
        row['order_consistent']=len(set(choices))==1
        if expected is not None:
            row['expected_control_only']=expected;row['passed']=all(v==expected for v in choices)
        else:row['no_reference_label']=True
        report['pairs'].append(row)
        (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--recordings',type=Path,nargs='*')
    parser.add_argument('--precision',choices=['nf4','bf16'],default='nf4')
    parser.add_argument('--turn-format',action='store_true')
    parser.add_argument('--control-ids',type=int,nargs='+',choices=range(1,5),default=[1,2,3,4])
    args=parser.parse_args()
    if args.turn_format and args.recordings:parser.error('Turn formatting is restricted to exact synthetic controls')
    from audio_lab.audio_device_lock import reserve_audio_gpu
    with reserve_audio_gpu():evaluate(args)

if __name__=='__main__':main()
