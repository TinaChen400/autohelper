"""Fresh end-to-end preference reasoning over two saved, complete recordings."""
import json,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from audio_lab.local_conversation_review import review
from audio_lab.durable_io import write_json


def main():
    rows=[]
    for name in ('20261111_153717_840579','20261111_160511_624909'):
        source=ROOT/'artifacts/conversation_auto'/name
        out=ROOT/'artifacts/blind_conflict_validation/fresh_review'/name;out.mkdir(parents=True,exist_ok=True)
        for file in ('A.wav','B.wav','acoustic_evidence.json'):shutil.copyfile(source/file,out/file)
        start=time.monotonic();result=review(out,best_effort=True)
        old=json.loads((source/'pipeline_timing.json').read_text(encoding='utf-8')) if (source/'pipeline_timing.json').exists() else {}
        rows.append({'folder':name,'seconds':round(time.monotonic()-start,3),
            'old_review_seconds':old.get('review_seconds'),'judgments':result['judgments'],
            'audio_sha256':result['audio_sha256'],'order_checks_passed':result['order_checks_passed']})
        write_json(ROOT/'artifacts/blind_conflict_validation/fresh_review.json',{'rows':rows,'human_accuracy_measured':False})
        print(name,rows[-1]['seconds'],{k:v['judgment'] for k,v in result['judgments'].items()},flush=True)


if __name__=='__main__':main()
