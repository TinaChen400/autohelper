"""Validate fresh local inference artifacts plus actual production form writes."""
import hashlib,json,shutil,sys
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    from audio_lab.original_rationale import load,fingerprint,valid_text
    from scripts.replay_nov24_overall_form import main as replay
    root=ROOT/'artifacts/dec01_specific_rationale_validation'
    fixtures=ROOT/'tests/fixtures/dec01_specific_rationale';fixtures.mkdir(exist_ok=True)
    images={'case_A':ROOT/'artifacts/session_20261201_153152_154686/chain_end_1796139275601476400.png',
            'case_B':ROOT/'artifacts/session_20261201_152120_554766/chain_end_1796138513960925400.png'}
    cases=[]
    for name,image in images.items():
        source=root/name;row=load(source)
        if row is None or row.get('fresh_audio_inference') is not True:raise RuntimeError(name+' lacks valid fresh audio inference')
        assert valid_text(row['text'],row['winner'])
        fixture=fixtures/name;fixture.mkdir(exist_ok=True)
        for filename in ('A.wav','B.wav','session.json','task_context.json','evaluation_decisions.json',
                         'original_audio_rationale.json','original_audio_rationale_notes.json','original_rationale_wording_attempts.json'):
            shutil.copy2(source/filename,fixture/filename)
        shutil.copy2(image,fixture/'blank_form.png')
        target=root/'form_replays'/name;target.mkdir(parents=True,exist_ok=True)
        for filename in ('A.wav','B.wav','session.json','task_context.json','original_audio_rationale.json'):
            shutil.copy2(source/filename,target/filename)
        shutil.copy2(source/'evaluation_decisions.json',target/'model_validation.json')
        replay(target,image,flow_options={'detailed_rationale_required':True})
        form=json.loads((target/'form_replay_report.json').read_text(encoding='utf-8'))
        assert form['rationale_verified'] and form['winner']==row['winner'] and form['rationale']==row['text']
        cases.append({'case':name,'text':row['text'],'winner':row['winner'],
            'previous_scalar_choice':row['previous_naturalness_vote'],'fresh_audio_inference':True,
            'audio_sha256':row['audio_sha256'],'model_device':row['device'],'form_rationale_verified':True,
            'implementation_sha256':row['implementation_sha256'],'form_replay':str(target/'form_replay_report.json')})
    assert cases[0]['text']!=cases[1]['text']
    sources=['audio_lab/original_rationale.py','integrated_app.py','remote_ratings.py','legacy_rationale.py',
             'compact_ui.py','conversation_rationale.py','rationale_voice.py','scripts/replay_nov24_overall_form.py','scripts/validate_original_specific_rationale.py']
    report={'passed':True,'performed_at':datetime.now().astimezone().isoformat(),
        'scope':'fresh full A/B local inference separately; production writer on real saved pixels with virtual input',
        'implementation_sha256':fingerprint(),'cases':cases,'desktop_input_sent':False,'online_verified':False,
        'source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources}}
    (root/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (fixtures/'incident.json').write_text(json.dumps({'problem':'Original single-overall writer had only MOS/transcripts, so added cue templates had no producer and always fell back to naturalness.',
        'repair':'Complete A/B audio notes and evidence comparison before result readiness; strict production writer consumes bound prepared reason.',
        'old_scalar_preserved':True,'scope':'single overall+rationale only','real_inference_cases':cases,
        'original_voice_examples_are_style_only':True,'online_verified':False},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'passed':True,'cases':cases},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
