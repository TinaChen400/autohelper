"""Check saved CPU coverage and bindings without operating the live page."""
import argparse,hashlib,json,wave
from pathlib import Path


def validate(folder):
    folder=Path(folder)
    result=json.loads((folder/'conversation_review.json').read_text(encoding='utf-8'))
    assert result['inference_device']=='cpu'
    assert result['validated_for_live_auto_submit'] is False
    assert all(row['judgment']=='Unknown' for row in result['judgments'].values())
    identity=json.loads((folder/'identity.json').read_text(encoding='utf-8'))
    assert result.get('question_identity',identity)==identity
    coverage={}
    for name in 'AB':
        path=folder/(name+'.wav')
        assert result['audio_sha256'][name]==hashlib.sha256(path.read_bytes()).hexdigest()
        with wave.open(str(path)) as audio:duration=audio.getnframes()/audio.getframerate()
        sections=result['section_coverage'][name];notes=result['audio_notes'][name]
        assert len(notes)==len(sections)>0
        previous=0.
        for segment,note in zip(sections,notes):
            assert abs(segment['start']-previous)<.001
            assert segment['end']>segment['start']
            assert abs(segment['samples']/16000-(segment['end']-segment['start']))<.001
            assert (note['start'],note['end'])==(segment['start'],segment['end'])
            assert note['text'].strip()
            previous=segment['end']
        assert abs(previous-duration)<.001
        coverage[name]={'full_seconds':duration,'windows':len(sections),'sha256':result['audio_sha256'][name]}
    report={'complete_coverage_verified':True,'cpu_runtime_completed':True,
        'independent_preference_accuracy_verified':False,'qualified_for_live_submit':False,
        'elapsed_seconds':result['elapsed_seconds'],'coverage':coverage,'live_input_sent':False}
    (folder/'cpu_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path)
    print(json.dumps(validate(parser.parse_args().folder)))
