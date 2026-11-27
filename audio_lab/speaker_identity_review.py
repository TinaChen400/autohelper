"""Reference-role verification using dedicated speaker embeddings, not an LLM."""
import hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from model_process import configure_headless_model_errors
configure_headless_model_errors()
from audio_lab.speaker_verification import BACKEND,SpeakerEncoder,score_recordings
from audio_lab.durable_io import write_json


def implementation_digest():
    return hashlib.sha256(b''.join((ROOT/p).read_bytes() for p in
        ('audio_lab/speaker_verification.py','audio_lab/speaker_identity_review.py'))).hexdigest()


def qualification(model_sha256):
    path=ROOT/'audio_lab/models/wavlm-base-plus-sv/identity_qualification.json'
    try:row=json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return {'qualified':False,'reason':'specialist_validation_not_installed'}
    valid=(row.get('passed') is True and row.get('identity_backend')==BACKEND
        and row.get('model_sha256')==model_sha256 and row.get('implementation_sha256')==implementation_digest())
    return {'qualified':valid,'record':str(path),'reason':'validated_speaker_ranker' if valid else 'specialist_validation_version_mismatch'}


def evaluate(folder,encoder=None):
    folder=Path(folder);encoder=encoder or SpeakerEncoder();started=time.monotonic()
    rounds=[]
    for index,order in enumerate((('A','B'),('B','A'))):
        write_json(folder/'analysis_progress.json',{'phase':'reference_identity_review','device':encoder.device,
            'speaker':'全部','order':list(order),'completed_checks':index})
        try:rounds.append(score_recordings(folder,encoder,order))
        except ValueError as exc:
            result={'judgment':'Unknown','checks':[],'identity_backend':BACKEND,
                'input_error':str(exc),'runtime_unavailable':False,'submitted':False,
                'model_sha256':encoder.weight_hash,'implementation_sha256':implementation_digest()}
            write_json(folder/'reference_role_review.json',result)
            return result
    a,b=rounds
    stable=(a['judgment']==b['judgment'] and a['judgment'] in ('A','B')
        and a['audio_sha256']==b['audio_sha256'] and a['question_identity']==b['question_identity']
        and abs(a['mean_difference']-b['mean_difference'])<=1e-5)
    checks=[]
    for result in rounds:
        for role in result['role_scores']:
            delta=role['difference']
            checks.append({'speaker':role['speaker'],'order':result['presentation_order'],
                'judgment':'A' if delta>1e-5 else 'B' if delta< -1e-5 else 'Unknown',
                'scores':{n:role[n] for n in 'AB'},'windows':role['windows'],'source':BACKEND})
    result={**a,'judgment':a['judgment'] if stable else 'Unknown','checks':checks,
        'order_checks':[{'order':r['presentation_order'],'judgment':r['judgment'],
            'aggregate_scores':r['aggregate_scores'],'mean_difference':r['mean_difference']} for r in rounds],
        'order_stable':stable,'quality_validation':qualification(encoder.weight_hash),
        'implementation_sha256':implementation_digest(),'elapsed_seconds':time.monotonic()-started,
        'submitted':False,'scope':'all eligible voiced windows; equal weight for each reference role'}
    write_json(folder/'reference_role_review.json',result)
    model_folder=folder/'identity_model';model_folder.mkdir(exist_ok=True)
    write_json(model_folder/'model_runtime.json',{'identity_backend':BACKEND,'source':encoder.source,
        'model_sha256':encoder.weight_hash,'device':encoder.device,'compute_dtype':'float32',
        'speaker_embedding_model':True,'source_recordings_uploaded':False})
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('folder');parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=parser.parse_args()
    if args.device=='cpu':
        from filelock import FileLock
        write_json(Path(args.folder)/'analysis_progress.json',{'phase':'reference_waiting_for_cpu','device':'cpu'})
        with FileLock(str(ROOT/'artifacts/cpu_audio_inference.lock'),timeout=1200):
            result=evaluate(args.folder,SpeakerEncoder(args.device))
    else:result=evaluate(args.folder,SpeakerEncoder(args.device))
    print(json.dumps(result,ensure_ascii=True),flush=True)
