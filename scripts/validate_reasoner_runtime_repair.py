"""Fresh saved-audio production inference; no UI or model download."""
import argparse,hashlib,json,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main(source,output):
    from audio_lab.durable_io import write_json
    from audio_lab.audio_device_lock import reserve_audio_gpu
    from audio_lab.direct_delivery_notes import run
    from audio_lab.overall_delivery_review import load_review
    from audio_lab.local_reasoner import request,MODEL
    source,output=Path(source),Path(output);output.mkdir(parents=True,exist_ok=False)
    for name in ('A.wav','B.wav','identity.json','question_instructions.json','rationale_transcript_observation.json'):
        shutil.copy2(source/name,output/name)
    files=('audio_lab/local_reasoner.py','audio_lab/overall_delivery_review.py','audio_lab/direct_overall_resolution.py',
           'audio_lab/direct_delivery_notes.py','audio_lab/gemma_audio_probe.py',__file__)
    hashes={str(n):hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in files}
    began=time.monotonic()
    try:
        with reserve_audio_gpu():result=run(output)
        write_json(output/'conversation_review.json',result)
        loaded=load_review(output,result)
        runtime=json.loads((output/'audio_model_runtime.json').read_text(encoding='utf-8'))
        audio_fresh=(runtime.get('cached_audio_notes_reused') is not True and runtime.get('completed_audio_sections')==sum(len(v) for v in result['section_coverage'].values()))
        same=all(hashlib.sha256(Path(n).read_bytes()).hexdigest()==h for n,h in hashes.items())
        report={'scope':'fresh full saved-audio production inference; excludes webpage playback and physical typing',
            'source':str(source),'identity':json.loads((output/'identity.json').read_text(encoding='utf-8')),
            'audio_sha256':result['audio_sha256'],'source_sha256':hashes,'source_unchanged':same,
            'elapsed_seconds':time.monotonic()-began,'fresh_audio_inference':audio_fresh,
            'state':result['state'],'choice':result.get('overall_delivery_review',{}).get('choice'),
            'rationale':loaded.get('text') if loaded else None,'production_result_loadable':loaded is not None,
            'passed':audio_fresh and same and loaded is not None,
            'desktop_input_sent':False,'submitted':False,'human_accuracy_measured':False}
        write_json(output/'validation_report.json',report)
        return report
    except Exception as exc:
        write_json(output/'validation_report.json',{'passed':False,'error':str(exc),'desktop_input_sent':False,'submitted':False})
        raise


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser();parser.add_argument('source');parser.add_argument('output')
    args=parser.parse_args();print(json.dumps(main(args.source,args.output),ensure_ascii=True))
