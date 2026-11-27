"""Replay the saved production candidate; no model, desktop or network calls."""
import hashlib,json,shutil,sys
from pathlib import Path
from unittest.mock import Mock

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audio_lab.soft_preference import resolve,apply,load
from conversation_form import apply_listening_review,overall_form_answers


def main():
    source=ROOT/'tests/fixtures/nov25_invalid_soft_fact'
    target=ROOT/'artifacts/nov25_soft_citation_replay'
    target.mkdir(exist_ok=True)
    for path in source.iterdir():
        if path.suffix in ('.wav','.json'):shutil.copy2(path,target/path.name)
    result=json.loads((target/'conversation_review.json').read_text(encoding='utf-8'))
    saved=json.loads((target/'soft_preference_attempt.json').read_text(encoding='utf-8'))['candidate']
    call=Mock(return_value={'message':{'content':json.dumps(saved)}})
    row=resolve(target,result,call=call)
    assert row['state']=='ready',row
    assert (row['choice'],row['text'])==(saved['choice'],saved['text'])
    revised=apply(result,row)
    review=load(target,revised,row)
    assert review is not None
    revised,answers=apply_listening_review(revised,{},review)
    answers=overall_form_answers(revised,answers,{'overall_only':True,'preference_scope':'spoken_delivery'})
    assert answers=={'overall':'A'},answers
    report={'passed':True,'scope':'offline saved-model-output production-code replay',
        'fresh_audio_inference':False,'fresh_text_inference':False,'online_page_operated':False,
        'desktop_input_sent':False,'choice':row['choice'],'rationale':row['text'],
        'evidence':row['evidence'],'answers':answers,'mock_response_count':call.call_count,
        'source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
            ('audio_lab/soft_preference.py','audio_lab/overall_delivery_review.py','conversation_form.py',
             'tests/test_soft_preference.py','scripts/replay_nov25_soft_citation.py')},
        'incident_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}}
    (target/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True,indent=2))


if __name__=='__main__':main()
