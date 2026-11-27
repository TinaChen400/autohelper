"""Pilot controls, with no user labels in model inputs or decision thresholds."""
import argparse,hashlib,json,time,math
from pathlib import Path
from audio_lab.anyaudio_delivery_probe import AudioRubricReviewer,RUBRICS
from audio_lab.conversation_judge import audio_input

ROOT=Path(__file__).resolve().parents[1]
FEATURES=('phrase_breaks','contextual_intonation','word_emphasis','contextual_emotion')
MARGIN=.10
def delivery_score(items):
    if any(not items.get(key,{}).get('answer_valid',False) for key in FEATURES):return None
    if any(not isinstance(items[key].get('p_yes_uncalibrated'),(int,float)) or
           not math.isfinite(items[key]['p_yes_uncalibrated']) or not 0<=items[key]['p_yes_uncalibrated']<=1 for key in FEATURES):return None
    return sum((1-items[key]['p_yes_uncalibrated'] if key=='phrase_breaks' else items[key]['p_yes_uncalibrated']) for key in FEATURES)/len(FEATURES)
def compare_scores(first,second):
    a,b=delivery_score(first),delivery_score(second)
    if a is None or b is None or abs(a-b)<MARGIN:return 'Unknown'
    return 'A' if a>b else 'B'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--recordings',type=Path,nargs='*',help='Blind repeatability only; no reference labels are loaded')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True);reviewer=AudioRubricReviewer();report={'margin':MARGIN,'features':FEATURES,
        'model_inputs_contain_operator_choices':False,'uses_operator_reference_labels':False,'qualified':False,'pairs':[]}
    cases=([(str(i),ROOT/f'artifacts/quality_controls_v1/dialogue_{i:02d}_clean.wav',ROOT/f'artifacts/quality_controls_v1/dialogue_{i:02d}_gapped.wav','A') for i in range(1,5)]
        if not args.recordings else [(p.name,p/'A.wav',p/'B.wav',None) for p in args.recordings])
    for name,a,b,expected in cases:
        audio={key:audio_input(path) for key,path in zip('AB',(a,b))}
        row={'id':name,'audio_sha256':{key:hashlib.sha256(path.read_bytes()).hexdigest() for key,path in zip('AB',(a,b))},'orders':{}}
        for order in ('AB','BA'):
            readings={}
            for key in order:
                readings[key]={}
                for feature,question in RUBRICS:
                    readings[key][feature]=reviewer.score(audio[key],question)
            # Original recording keys stay attached to the waveform, not the display position.
            vote=compare_scores(readings['A'],readings['B'])
            row['orders'][order]={'readings':readings,'original_recording_choice':vote,
                'scores':{key:delivery_score(items) for key,items in readings.items()}}
            print(json.dumps({'id':name,'order':order,'choice':vote,'scores':row['orders'][order]['scores']}),flush=True)
        if expected is not None:
            row['expected_control_intervention_only']=expected
            row['passed']=all(v['original_recording_choice']==expected for v in row['orders'].values())
        else:
            row['no_reference_label']=True
            row['passed']=row['orders']['AB']['original_recording_choice']==row['orders']['BA']['original_recording_choice']
        report['pairs'].append(row);report['all_passed']=all(r['passed'] for r in report['pairs'])
        (args.output/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'all_passed':report['all_passed'],'pairs':len(report['pairs']),'qualified':False}),flush=True)
if __name__=='__main__':main()
