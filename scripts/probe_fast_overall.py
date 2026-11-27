"""Bounded offline fast reasoning probe using the current recorded evidence."""
import argparse,json,sys,time
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path);args=parser.parse_args()
    from audio_lab.local_reasoner import request,compare
    from audio_lab.grounded_refinement import refine
    folder=args.folder
    evidence=json.loads((folder/'acoustic_evidence.json').read_text(encoding='utf-8'))
    original=json.loads((folder/'conversation_review.json').read_text(encoding='utf-8'))
    agreed={key:original['judgments'][key]['judgment'] for key in ('responsiveness','naturalness')}
    def fast_request(path,data=None,**kwargs):
        if path=='/api/chat':
            data={**data,'think':False,'options':{**data['options'],'num_predict':650}}
            data['messages']=[{**row} for row in data['messages']]
            data['messages'][0]['content']+=' Give one short reason (at most 30 words) per criterion. Obey the supplied numeric relations; do not reverse their direction.'
        return request(path,data,**kwargs)
    started=time.monotonic()
    with patch('audio_lab.local_reasoner.request',side_effect=fast_request):
        result=refine(evidence,('A','B'),('overall',),agreed,evidence.get('conversation_context',{}),call=compare)
    result.update(profile='short_non_thinking_two_order_probe',elapsed_seconds=round(time.monotonic()-started,3),
        audio_sha256=original['audio_sha256'],prior_agreed=agreed,submitted=False)
    output=ROOT/'artifacts/conversation_fast_probe';output.mkdir(exist_ok=True)
    (output/'current_overall.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
