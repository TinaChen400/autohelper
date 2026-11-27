"""Real saved-waveform rejudgment; source answers are report-only, never inputs."""
import copy,hashlib,json,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audio_lab.local_conversation_review import review

SOURCES=['20261112_175544_991162','20261112_180804_521354','20261112_181030_339122']
FIELDS=('quality','utmos','acoustic_observations','durations','audio_sha256','conversation_context')


def prepare(source,destination,order):
    destination.mkdir(parents=True,exist_ok=True)
    evidence=json.loads((source/'acoustic_evidence.json').read_text(encoding='utf-8'))
    mapped=copy.deepcopy(evidence)
    for field in FIELDS:
        if field in evidence:mapped[field]={n:copy.deepcopy(evidence[field][old]) for n,old in zip('AB',order)}
    for n,old in zip('AB',order):shutil.copy2(source/(old+'.wav'),destination/(n+'.wav'))
    (destination/'acoustic_evidence.json').write_text(json.dumps(mapped,ensure_ascii=False),encoding='utf-8')
    if order[0]!=order[1] and (source/'rationale_passage_review.json').exists():
        data=json.loads((source/'rationale_passage_review.json').read_text(encoding='utf-8'))
        for item in data['observations']:
            for field in ('facts','bounds','measurements'):
                item[field]={n:item[field][old] for n,old in zip('AB',order)}
        data['audio_sha256']=mapped['audio_sha256']
        (destination/'rationale_passage_review.json').write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')
    return mapped['audio_sha256']


def main():
    root=ROOT/'artifacts/criterion_bias_validation/label_free_v2';root.mkdir(parents=True,exist_ok=True)
    rows=[];cases=[]
    for index,name in enumerate(SOURCES):
        cases.append((index,name,'normal',('A','B')))
        if index<2:cases.append((index,name,'swapped',('B','A')))
    cases.append((0,SOURCES[0],'identical',('A','A')))
    for index,name,case,order in cases:
        source=ROOT/'artifacts/conversation_auto'/name;folder=root/(str(index+1)+'_'+case)
        hashes=prepare(source,folder,order);began=time.monotonic()
        result=review(folder,best_effort=True)
        choices={k:result['judgments'][k]['judgment'] for k in ('responsiveness','naturalness','overall')}
        row={'case':case,'source':name,'folder':str(folder),'choices':choices,
             'audio_sha256':hashes,'seconds':round(time.monotonic()-began,3),
             'original_choices_report_only':{k:v['judgment'] for k,v in json.loads((source/'conversation_review.json').read_text(encoding='utf-8'))['judgments'].items() if k in choices}}
        rows.append(row)
        (root/'progress.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(row,ensure_ascii=True),flush=True)
    checks=[]
    reverse={'A':'B','B':'A'}
    for index,name in enumerate(SOURCES[:2]):
        a=next(r for r in rows if r['source']==name and r['case']=='normal')
        b=next(r for r in rows if r['source']==name and r['case']=='swapped')
        checks.append({'source':name,'mapped_choices_match':all(a['choices'][k]==reverse.get(b['choices'][k],b['choices'][k]) for k in a['choices'])})
    identity=next(r for r in rows if r['case']=='identical')
    report={'runs':rows,'swap_checks':checks,'identical_has_no_directional_choice':not any(v in ('A','B') for v in identity['choices'].values()),
            'human_accuracy_established':False,'online_tasks_operated':False,
            'limits':'Position invariance and separated evidence do not establish a human preference ground truth.'}
    (root/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
