"""Replay exact saved wording failure, then prepare independent real text inference."""
import os,sys,json,hashlib,shutil
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['AUTOHELPER_WORKFLOW_V2']='1'

def main():
    from v2_single_comparison import evaluate,load
    source=ROOT/'artifacts/conversation_auto/20261206_195652_249221'
    target=ROOT/'artifacts'/('dec06_casual_rationale_'+datetime.now(timezone.utc).strftime('%H%M%S'));target.mkdir()
    omit={'overall_delivery_review.json','v2_single_response.json','v2_rationale_rewrite.json',
          'analysis_progress.json','failure.json','v2_live_gpu_handoff.json','v2_wait_for_actual_form.json'}
    inputs=[p for p in source.iterdir() if p.is_file() and p.suffix in ('.wav','.json')
            and p.name not in omit and not p.name.startswith('v2_text_gpu_')]
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    replay=target/'saved_production_replay';fresh=target/'fresh_text_model'
    for folder in (replay,fresh):
        folder.mkdir()
        for p in inputs:shutil.copy2(p,folder/p.name)
    original=json.loads((source/'overall_delivery_review.json').read_text(encoding='utf-8'))
    response=json.loads((source/'v2_single_response.json').read_text(encoding='utf-8'))
    result=json.loads((source/'conversation_review.json').read_text(encoding='utf-8'));calls=[]
    def call(path,payload=None,**kwargs):
        calls.append(path)
        if path=='/api/tags':return {'models':[{'name':original['model'],'digest':original['model_digest']}]}
        if path=='/api/ps':return {'models':[original['runtime']]}
        if path=='/api/chat':return response
        return {}
    row=evaluate(replay,result,call=call)
    assert row['state']=='ready' and row['choice']=='B' and calls.count('/api/chat')==1
    assert row.get('rationale_rewrite_count',0)==0
    assert load(replay,{**result,'overall_delivery_review':row})
    assert hashes=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    report={'saved_production_replay_passed':True,'saved_replay_choice':row['choice'],'saved_replay_text':row['text'],
            'saved_replay_comparison_calls':calls.count('/api/chat'),'saved_replay_rewrite_calls':0,
            'input_sha256':hashes,'fresh_text_model_folder':str(fresh),'fresh_text_model_completed':False,
            'source_unchanged':True,'audio_inference_repeated':False,'desktop_input_sent':False}
    (target/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (ROOT/'artifacts/dec06_casual_rationale_location.json').write_text(json.dumps({'target':str(target)}),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__':main()
