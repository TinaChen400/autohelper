"""Fresh single text comparison on immutable same-question GPU audio notes."""
import hashlib,json,os,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['AUTOHELPER_WORKFLOW_V2']='1'

def main():
    from model_process import configure_headless_model_errors
    configure_headless_model_errors()
    from v2_single_comparison import finalize,load
    from audio_lab.audio_device_lock import reserve_audio_gpu
    from audio_lab.durable_io import write_json
    source=ROOT/'artifacts/conversation_auto/20261205_121021_065723'
    target=ROOT/('artifacts/'+(sys.argv[1] if len(sys.argv)>1 else 'v2_single_comparison_20261205_final'))
    if target.exists():raise RuntimeError('保留已有实测，不重复覆盖')
    target.mkdir()
    for p in source.iterdir():
        if p.is_file() and p.suffix.lower() in ('.json','.jsonl','.png','.wav'):shutil.copy2(p,target/p.name)
        if p.is_dir() and p.name.startswith('capture_'):shutil.copytree(p,target/p.name)
    result=json.loads((source/'conversation_review.json').read_text(encoding='utf-8'))
    began=time.monotonic()
    with reserve_audio_gpu():result=finalize(target,result)
    row=result['overall_delivery_review'];seconds=time.monotonic()-began
    receipt={'source':str(source),'target':str(target),'scope':'fresh Qwen single comparison; validated saved E2B notes and phrase cues reused',
        'question_identity':row.get('question_identity'),'state':row['state'],'choice':row['choice'],'text':row.get('text'),
        'seconds':seconds,'review_seconds':row['elapsed_seconds'],'timing':row.get('timing'),
        'previous_text_review_seconds':105.313,'previous_model_seconds':215.704,
        'text_module_seconds_saved':105.313-row['elapsed_seconds'],
        'projected_model_seconds_with_same_upstream':215.704-105.313+row['elapsed_seconds'],
        'projection_is_not_fresh_end_to_end_measurement':True,'audio_model_recomputed':False,'desktop_input_sent':False,
        'implementation_sha256':row['implementation_sha256'],'bound_result_loads':load(target,result) is not None,
        'original_failure_preserved':True,'error':row.get('error')}
    write_json(target/'single_comparison_receipt.json',receipt)
    print(json.dumps(receipt,ensure_ascii=False),flush=True)
    return 0 if row['state']=='ready' and receipt['bound_result_loads'] else 1

if __name__=='__main__':raise SystemExit(main())
