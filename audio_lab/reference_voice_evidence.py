"""Local reference-voice similarity evidence, without forcing a rating."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audio_lab.conversation_judge import audio_input


def analyze(folder):
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    from audio_lab.source_activity import speech_evidence
    folder=Path(folder);root=Path(__file__).resolve().parent
    from audio_lab.reference_decision import reference_names
    names=reference_names(folder)
    torch.set_num_threads(4)
    encoder=EncoderClassifier.from_hparams(source=str(root/'models/ecapa'),savedir=str(root/'models/ecapa-runtime'),
        overrides={'pretrained_path':(root/'models/ecapa').as_posix()},run_opts={'device':'cpu'},local_strategy=LocalStrategy.COPY)
    def windows(audio):
        regions=speech_evidence(audio)['regions'];starts=[]
        for start in range(0,max(1,len(audio)-32000+1),16000):
            coverage=sum(max(0,min((start+32000)/16000,r['end'])-max(start/16000,r['start'])) for r in regions)
            if coverage>=1.3:starts.append(start)
        if not starts:raise RuntimeError('Insufficient voiced reference evidence')
        batch=np.stack([np.pad(audio[s:s+32000],(0,max(0,32000-len(audio[s:s+32000])))) for s in starts])
        with torch.inference_mode():
            vectors=np.concatenate([encoder.encode_batch(torch.from_numpy(batch[i:i+24])).squeeze(1).cpu().numpy() for i in range(0,len(batch),24)])
        vectors/=np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-9)
        return starts,vectors
    refs=[]
    for name in names:
        _,v=windows(audio_input(folder/(name+'.wav')))
        center=v.mean(axis=0);refs.append(center/np.linalg.norm(center))
    refs=np.stack(refs);result={'criterion':'reference_voice_similarity','conversations':{},
        'reference_cross_cosine':float(refs[0]@refs[1]) if len(refs)==2 else None,
        'reference_names':list(names),'rating_generated':False,
        'limitations':'Window-to-role assignments are estimates; cosine values are not calibrated identity probabilities.'}
    for name in ('A','B'):
        starts,v=windows(audio_input(folder/(name+'.wav')));sim=v@refs.T;assign=sim.argmax(axis=1)
        rows=[];summary={}
        for i,start in enumerate(starts):
            rows.append({'start':start/16000,'end':start/16000+2,'reference_cosines':sim[i].tolist(),'closest_reference':int(assign[i])+1})
        for role in range(len(names)):
            values=sim[assign==role,role]
            summary['speaker_'+str(role+1)]={'windows':len(values),'median':float(np.median(values)) if len(values) else None,
                'p10':float(np.quantile(values,.1)) if len(values) else None}
        result['conversations'][name]={'summary':summary,'windows':rows}
        (folder/'reference_similarity_evidence.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(name+': '+json.dumps(summary),flush=True)
    return result


if __name__=='__main__':analyze(Path(sys.argv[1]))
