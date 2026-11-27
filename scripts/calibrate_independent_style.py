"""Three fresh scoring rounds on today's saved style tasks; no page input."""
import hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    import librosa
    from audio_lab.conversation_judge import audio_input
    from audio_lab.style_review import GemmaStyleReviewer,tempo_evidence,split_voice_design
    from audio_lab.independent_style import annotate_single,compare_ratings
    from audio_lab.durable_io import write_json
    out=ROOT/'artifacts/independent_style_calibration_20261115';out.mkdir(exist_ok=True)
    engine=GemmaStyleReviewer(out/'model')
    tasks=[]
    sources={}
    for suffix in ['151535_644657','155141_850340']:
        p=ROOT/'audio_lab/sessions'/('integrated_session_20261115_'+suffix)
        context=split_voice_design(json.loads((p/'task_context.json').read_text(encoding='utf-8')))
        audios={n:audio_input(p/(n+'.wav')) for n in 'AB'}
        sources[suffix]={n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in ['A.wav','B.wav','task_context.json']}
        tasks.append({'id':suffix,'audios':audios,'instructions':context['voice_style_instructions'],'expected':None,'measured':None})
    # Controls use today's first complete A/B utterance, held apart from the
    # real style cases. Labels follow a known DSP intervention, not a model.
    p=ROOT/'audio_lab/sessions/integrated_session_20261115_153954_180101/B.wav'
    base=audio_input(p);slow=librosa.effects.time_stretch(base,rate=.65);fast=librosa.effects.time_stretch(base,rate=1.45)
    audios={'A':slow,'B':fast};measure=tempo_evidence(audios)
    tasks.extend([{'id':'control_slow','audios':audios,'instructions':'Speak very slowly and deliberately.','expected':'A','measured':measure},
                  {'id':'control_fast','audios':audios,'instructions':'Speak very quickly and briskly.','expected':'B','measured':measure}])
    report={'rounds':[],'native_input_sent':False,'human_labels_used':False,'automatic_submission_qualified':False,
            'swap_consistency_by_construction_is_not_accuracy':True,'source_hashes':sources}
    for round_id in range(3):
        rows=[]
        for task in tasks:
            ratings={}
            for n in ('AB' if round_id%2==0 else 'BA'):
                ratings[n]=annotate_single(engine,task['audios'][n],task['instructions'],(task['measured'] or {}).get(n))
            choice=compare_ratings(ratings['A'],ratings['B'])
            swapped=compare_ratings(ratings['B'],ratings['A'])
            mapped={'A':'B','B':'A'}.get(swapped,swapped)
            rows.append({'id':task['id'],'annotations':ratings,'choice':choice,'swapped_mapped':mapped,
                         'order_consistent':choice==mapped,'expected':task['expected'],
                         'control_passed':choice==task['expected'] if task['expected'] else None})
            print(json.dumps({'round':round_id+1,'case':task['id'],'choice':choice,'scores':{n:r['score'] for n,r in ratings.items()}}),flush=True)
        report['rounds'].append(rows);write_json(out/'report.json',report)
    report['source_unchanged']=all(hashlib.sha256((ROOT/'audio_lab/sessions'/('integrated_session_20261115_'+suffix)/n).read_bytes()).hexdigest()==h
        for suffix,files in sources.items() for n,h in files.items())
    report['all_controls_passed']=all(r['control_passed'] for rs in report['rounds'] for r in rs if r['expected'])
    report['stable_across_fresh_rounds']=all(len({rs[i]['choice'] for rs in report['rounds']})==1 for i in range(len(tasks)))
    write_json(out/'report.json',report)
    print(json.dumps({k:report[k] for k in ['source_unchanged','all_controls_passed','stable_across_fresh_rounds']}),flush=True)


if __name__=='__main__':main()
