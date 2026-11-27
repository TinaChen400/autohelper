"""Local four-class affect probabilities; never a verified emotion or vote."""
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent


def annotate(clips,context,device='cpu'):
    import torch
    from transformers import Wav2Vec2ForSequenceClassification,Wav2Vec2FeatureExtractor
    path=ROOT/'models/superb-emotion'
    if not (path/'source.json').exists():return {'state':'unavailable','reason':'model_not_installed'}
    model=Wav2Vec2ForSequenceClassification.from_pretrained(path,local_files_only=True,
        trust_remote_code=False,weights_only=True).to(device).eval()
    processor=Wav2Vec2FeatureExtractor.from_pretrained(path,local_files_only=True)
    labels=[model.config.id2label[i] for i in range(4)]
    for name,audio in clips.items():
        row=context.get(name,{})
        for turn in row.get('delivery_measurements',{}).get('turns',[]):
            predictions=[];weights=[]
            for start in np.arange(turn['start'],turn['end'],10):
                x=audio[round(start*16000):round(min(start+10,turn['end'])*16000)]
                if len(x)<16000:continue
                inputs=processor(x,sampling_rate=16000,return_tensors='pt').to(device)
                with torch.inference_mode():predictions.append(model(**inputs).logits.softmax(-1)[0].cpu().numpy())
                weights.append(len(x))
            if predictions:
                values=np.average(predictions,axis=0,weights=weights)
                turn['affect_probabilities']=dict(zip(labels,[round(float(v),4) for v in values]))
        row['affect_limits']='Uncalibrated four-class IEMOCAP predictions, not verified emotion; anger probability can reflect assertive emphasis. Contextual appropriateness and preference are not model labels.'
    return {'state':'complete','model':'superb/wav2vec2-base-superb-er','device':device,
        'scope':'turn_level_affect_probabilities_not_human_emotion_truth','source_recordings_uploaded':False}
