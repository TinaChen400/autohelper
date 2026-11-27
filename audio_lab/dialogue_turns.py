"""Estimate two-speaker turns with the existing local ECAPA model.

Boundaries are estimates, not verified speaker identities. Whole audio is kept.
"""
import numpy as np
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def segment(audio,device='cpu'):
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score
    from audio_lab.source_activity import speech_evidence
    torch.set_num_threads(4)
    if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
    if device not in ('cpu','cuda'):raise ValueError('Unsupported speaker-analysis device')
    encoder=EncoderClassifier.from_hparams(source=str(ROOT/'models/ecapa'),savedir=str(ROOT/'models/ecapa-runtime'),
        overrides={'pretrained_path':(ROOT/'models/ecapa').as_posix()},run_opts={'device':'cuda:0' if device=='cuda' else device},local_strategy=LocalStrategy.COPY)
    width=32000;step=8000
    starts=list(range(0,max(1,len(audio)-width+1),step))
    if starts[-1]!=max(0,len(audio)-width):starts.append(max(0,len(audio)-width))
    regions=speech_evidence(audio)['regions']
    starts=[s for s in starts if sum(max(0.,min((s+width)/16000,r['end'])-max(s/16000,r['start'])) for r in regions)>=1.2]
    if len(starts)<4:raise ValueError('Insufficient voiced windows for estimating two speakers')
    windows=[np.pad(audio[s:s+width],(0,max(0,width-len(audio[s:s+width])))) for s in starts]
    with torch.inference_mode():
        if device=='cuda':
            embeddings=np.concatenate([encoder.encode_batch(torch.from_numpy(np.stack(windows[i:i+32])).to(device)).squeeze(1).cpu().numpy()
                for i in range(0,len(windows),32)])
        else:embeddings=encoder.encode_batch(torch.from_numpy(np.stack(windows))).squeeze(1).cpu().numpy()
    embeddings=embeddings/np.maximum(np.linalg.norm(embeddings,axis=1,keepdims=True),1e-9)
    labels=AgglomerativeClustering(n_clusters=2,metric='cosine',linkage='average').fit_predict(embeddings)
    centers=[embeddings[labels==label].mean(0) for label in (0,1)]
    distance=1-float(np.dot(*centers)/(np.linalg.norm(centers[0])*np.linalg.norm(centers[1])))
    silhouette=float(silhouette_score(embeddings,labels,metric='cosine'))
    smooth=labels.copy()
    for i in range(1,len(labels)-1):smooth[i]=int(np.median(labels[i-1:i+2]))
    centers_time=[(s+min(width,len(audio)-s)/2)/16000 for s in starts]
    cuts=[0.];speakers=[int(smooth[0])]
    for i in range(1,len(smooth)):
        if smooth[i]!=smooth[i-1]:
            boundary=(centers_time[i-1]+centers_time[i])/2
            if boundary-cuts[-1]<.8:continue
            cuts.append(boundary);speakers.append(int(smooth[i]))
    cuts.append(len(audio)/16000)
    turns=[{'start':round(a,4),'end':round(b,4),'speaker':speakers[i]} for i,(a,b) in enumerate(zip(cuts,cuts[1:]))]
    return {'turns':turns,'cluster_cosine_distance':distance,'silhouette':silhouette,
        'scope':'estimated_speaker_turns','all_audio_preserved':True,'speaker_identities_verified':False}
