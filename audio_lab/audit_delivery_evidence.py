"""Probe concrete audible defects before considering subjective task ratings."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from audio_lab.conversation_judge import audio_input
from audio_lab.conversation_review import AudioReviewer,parse_choice

ROOT=Path(__file__).resolve().parents[1]


def main():
    folder=ROOT/'artifacts/delivery_evidence_audit';folder.mkdir(exist_ok=True)
    b=audio_input(ROOT/'artifacts/conversation_offline_full/B.wav')
    gapped=np.concatenate([part for start in range(0,len(b),12800)
        for part in (b[start:start+12800],np.zeros(12800,np.float32))])
    clipped=(np.clip(b*12,-.25,.25)*2).astype(np.float32)
    engine=AudioReviewer(folder,'3b',evidence_first=True)
    result={}
    for name,x in [('first',b),('second',gapped),('third',clipped)]:
        pause=engine.ask(name+'_timing',[x],
            'Listen specifically to the timing. Are there regularly repeated long silences that cut up phrases or syllables? '
            'Do not judge the words or the source. Options: Regularly interrupted, No regular interruption, Unknown.')
        distortion=engine.ask(name+'_distortion',[x],
            'Listen specifically for harsh buzzing or clipping distortion of the voices. '
            'Do not judge the words or the source. Options: Distorted, No clear distortion, Unknown.')
        result[name]={'timing':parse_choice(pause,('Regularly interrupted','No regular interruption','Unknown')),
                      'distortion':parse_choice(distortion,('Distorted','No clear distortion','Unknown'))}
    result['known_modifications']={'first':'original','second':'800ms_gaps','third':'hard_clipping'}
    result['reference_choices_used']=False
    (folder/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
