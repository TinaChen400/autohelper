"""Prepare isolated actual-incident replays; never write into the source case."""
import os,sys,json,shutil,hashlib
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['AUTOHELPER_WORKFLOW_V2']='1'

def main():
    from v2_legacy_capture import measured_coverage
    target=ROOT/'artifacts'/('dec06_empty_audio_repair_'+datetime.now(timezone.utc).strftime('%H%M%S'))
    target.mkdir();legacy=target/'legacy_receipt';legacy.mkdir()
    source=ROOT/'artifacts/conversation_auto/20261206_152631_103184'
    names=['identity.json','restored_evidence.json','A.wav','B.wav','A_playback.json','B_playback.json']
    before={n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in names}
    for name in names:shutil.copy2(source/name,legacy/name)
    identity=json.loads((legacy/'identity.json').read_text(encoding='utf-8'))
    coverage={n:measured_coverage(legacy,n,identity) for n in 'AB'}
    assert all((legacy/(n+'_restored.json')).exists() for n in 'AB')
    assert before=={n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in names}
    fresh=target/'fresh_model';fresh.mkdir()
    recent=ROOT/'artifacts/conversation_auto/20261206_152235_355942'
    copies=['identity.json','A.wav','B.wav','A_playback.json','B_playback.json','question_instructions.json']
    for name in ('identity.json','question_instructions.json'):shutil.copy2(recent/name,fresh/name)
    from conversation_resume import restore_recording
    for name in 'AB':
        total=json.loads((recent/(name+'_playback.json')).read_text(encoding='utf-8'))['expected_seconds']
        assert restore_recording(recent,fresh,identity,name,total)
    report={'legacy_receipt_passed':True,'legacy_coverage':coverage,'source_unchanged':True,
            'legacy_source':str(source),'fresh_model_source':str(recent),'fresh_model_folder':str(fresh),
            'fresh_model_input_sha256':{n:hashlib.sha256((recent/n).read_bytes()).hexdigest() for n in copies},
            'fresh_model_completed':False,'desktop_input_sent':False}
    (target/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (ROOT/'artifacts/dec06_empty_audio_repair_location.json').write_text(json.dumps({'target':str(target)}),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__':main()
