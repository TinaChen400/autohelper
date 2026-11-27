"""Re-run today's immutable reference recordings, isolated from the live UI."""
import hashlib,json,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audio_lab.reference_pipeline import run
from audio_lab.reference_decision import reference_names
from audio_lab.reference_audit import audit


def main():
    out=ROOT/'artifacts/nov12_reference_validation';out.mkdir(parents=True,exist_ok=True)
    report={'rows':[],'website_operated':False,'human_answer_accuracy_measured':False}
    for name in ('20261112_073031_891467','20261112_073657_686659','20261112_083913_725163','20261112_085553_653736'):
        source=ROOT/'artifacts/conversation_auto'/name;dest=out/name;dest.mkdir(exist_ok=True)
        for file in ('identity.json','task_variant.json'):shutil.copyfile(source/file,dest/file)
        names=(*reference_names(dest),'A','B');hashes={}
        for n in names:
            file=n+'.wav';hashes[n]=hashlib.sha256((source/file).read_bytes()).hexdigest();shutil.copyfile(source/file,dest/file)
        start=time.monotonic();result=run(dest)
        assert hashes==result['audio_sha256']
        assert all(hashlib.sha256((source/(n+'.wav')).read_bytes()).hexdigest()==h for n,h in hashes.items())
        e=json.loads((dest/'reference_similarity_evidence.json').read_text(encoding='utf-8'))
        swapped={**e,'conversations':{'A':e['conversations']['B'],'B':e['conversations']['A']}}
        from audio_lab.reference_decision import similarity_inference
        first=similarity_inference(e,reference_names(dest));second=similarity_inference(swapped,reference_names(dest))
        report['rows'].append({'source':name,'seconds':round(time.monotonic()-start,3),
            'judgment':result['judgment'],'basis':result['decision_basis'],'runtime_unavailable':result['runtime_unavailable'],
            'window_stability':result['window_stability'],'inference':result['inference'],
            'swap_consistent':first['judgment']=={'A':'B','B':'A'}.get(second['judgment'],second['judgment']),
            'audio_hashes_verified':True,'originals_unchanged':True})
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(name,report['rows'][-1]['seconds'],result['judgment'],result['decision_basis'],flush=True)


if __name__=='__main__':main()
