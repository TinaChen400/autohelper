"""Local waveform evidence from two source detectors; no remote inference.

Pella architecture/preprocessing follows the MIT-licensed reference at
https://huggingface.co/Sadanie/pellav2-audio-deepfake-detector .
Raw sigmoid/softmax scores below are NOT calibrated authenticity probabilities.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from audio_lab.conversation_judge import audio_input

ROOT=Path(__file__).resolve().parent/'models'/'source-detectors'


def windows(length,rate=16000,seconds=4,stride=2):
    if length<=0 or rate<=0 or seconds<=0 or not 0<stride<=seconds:
        raise ValueError('Invalid full-coverage window parameters')
    width=round(seconds*rate)
    if length<=width:return [(0,length)]
    starts=list(range(0,length-width+1,round(stride*rate)))
    if starts[-1]!=length-width:starts.append(length-width)
    return [(start,start+width) for start in starts]


def energy_activity(segment):
    """Energy diagnostic only; not a speech-activity or synthesis classifier."""
    frames=[segment[i:i+320] for i in range(0,len(segment),320)]
    rms=np.array([np.sqrt(np.mean(x*x)) for x in frames if len(x)])
    if not len(rms):return 0.
    peak=float(rms.max())
    if peak<1e-6:return 0.
    # A relative energy diagnostic must not discard the same spoken interval
    # merely because the user turned down volume. This is still not a VAD.
    return float(np.mean(rms>max(1e-7,peak*.02)))


def pella_module(torch):
    from transformers import Wav2Vec2BertConfig,Wav2Vec2BertModel
    import torchaudio.compliance.kaldi as kaldi
    class Detector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            config=Wav2Vec2BertConfig.from_pretrained(ROOT/'pella-backbone-config',local_files_only=True)
            self.backbone=Wav2Vec2BertModel(config)
            self.layer_weights=torch.nn.Parameter(torch.zeros(config.num_hidden_layers+1))
            self.head=torch.nn.Linear(config.hidden_size,1)
        def forward(self,waveforms):
            features=[]; lengths=[]
            for waveform in waveforms:
                nonzero=torch.nonzero(waveform).flatten()
                end=int(nonzero[-1])+1 if len(nonzero) else len(waveform)
                matrix=kaldi.fbank(waveform[None,:max(end,400)]*32768,
                    num_mel_bins=80,sample_frequency=16000,dither=0.,window_type='povey')
                matrix=(matrix-matrix.mean(0,keepdim=True))/torch.sqrt(matrix.var(0,keepdim=True)+1e-7)
                even=matrix.shape[0]//2*2
                features.append(matrix[:even].reshape(even//2,160));lengths.append(even//2)
            data=torch.zeros(len(features),max(lengths),160,device=waveforms.device)
            mask=torch.zeros(data.shape[:2],dtype=torch.long,device=waveforms.device)
            for i,(matrix,n) in enumerate(zip(features,lengths)):data[i,:n]=matrix;mask[i,:n]=1
            states=self.backbone(input_features=data,attention_mask=mask,output_hidden_states=True).hidden_states
            mix=torch.stack(states).mul(self.layer_weights.softmax(0)[:,None,None,None]).sum(0)
            pooled=(mix*mask[:,:,None]).sum(1)/mask.sum(1)[:,None].clamp(min=1)
            return self.head(pooled).squeeze(-1)
    return Detector()


def normalize_pella(segment):
    try:
        import pyloudnorm as pyln
        level=float(pyln.Meter(16000).integrated_loudness(segment.astype(np.float64)))
        method='integrated_LUFS'
    except ImportError:
        level=float(20*np.log10(np.sqrt(np.mean(segment**2))+1e-9)-.691)
        method='reference_RMS_fallback'
    if np.isfinite(level):
        segment=np.clip(segment*10**(np.clip(-23-level,-40,40)/20),-1,1)
    return np.pad(segment,(0,max(0,64000-len(segment)))).astype(np.float32),method


def score(folder,model_names=('pella','xlsr'),*,pella_batch_size=None):
    import torch
    from scipy.signal import butter,sosfiltfilt
    from transformers import AutoFeatureExtractor,AutoModelForAudioClassification
    folder=Path(folder); torch.set_num_threads(4)
    files={p.stem:p for p in sorted(folder.glob('*.wav'))}
    if not files:raise ValueError('No PCM WAV inputs')
    audio={key:audio_input(path) for key,path in files.items()}
    device='cuda' if torch.cuda.is_available() else 'cpu'
    batch_size=(4 if device=='cuda' else 1) if pella_batch_size is None else pella_batch_size
    if not isinstance(batch_size,int) or batch_size<1:raise ValueError('Invalid source batch size')
    report={'scope':'offline_local_source_detection','device':device,'models':{},'inputs':{},
            'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scores_are_calibrated_probabilities':False,'real_submission':False,
            'limitations':['原 A/B 的实际来源没有独立核验；录像选择不是真值。','分段多数倾向不是已经验证的整段来源判定。','窗口高度重叠，不是独立统计样本。']}
    output=folder/'source_detector_comparison.json'
    def save():output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    for key,x in audio.items():report['inputs'][key]={'path':str(files[key].resolve()),'seconds':len(x)/16000,
        'sha256':hashlib.sha256(files[key].read_bytes()).hexdigest()}
    save()
    if not model_names or any(name not in ('pella','xlsr') for name in model_names):
        raise ValueError('Unsupported source detector selection')
    for name in model_names:
        began=time.monotonic()
        source=json.loads((ROOT/name/'source.json').read_text())
        if name=='pella':
            model=pella_module(torch)
            state=torch.load(ROOT/name/'pellav2_detector.pt',map_location='cpu',weights_only=True)
            model.load_state_dict(state,assign=True,strict=True);del state
            model=model.to(device).eval()
            extractor=None
        else:
            extractor=AutoFeatureExtractor.from_pretrained(ROOT/name,local_files_only=True,trust_remote_code=False)
            model=AutoModelForAudioClassification.from_pretrained(ROOT/name,local_files_only=True,
                trust_remote_code=False,use_safetensors=True).to(device).eval()
        model_report={'source':source,'inputs':{},'normalization':{},'load_seconds':time.monotonic()-began}
        report['models'][name]=model_report;save()
        for key,raw in audio.items():
            if name=='pella':
                raw=raw-raw.mean()
                raw=sosfiltfilt(butter(2,20.,btype='highpass',fs=16000,output='sos'),raw).astype(np.float32)
            rows=[]
            bounds=windows(len(raw))
            probabilities=[]
            if name=='pella':
                for offset in range(0,len(bounds),batch_size):
                    samples=[]
                    for a,b in bounds[offset:offset+batch_size]:
                        segment,method=normalize_pella(raw[a:b])
                        model_report['normalization'][key]=method
                        samples.append(segment)
                    with torch.inference_mode():
                        batch=torch.from_numpy(np.stack(samples)).to(device)
                        probabilities.extend(torch.sigmoid(model(batch)).cpu().tolist())
            for index,(a,b) in enumerate(bounds):
                segment=raw[a:b]
                with torch.inference_mode():
                    if name=='pella':
                        probability=float(probabilities[index])
                    else:
                        inputs=extractor(segment,sampling_rate=16000,return_tensors='pt',padding=True).to(device)
                        scores=model(**inputs).logits.softmax(-1).cpu()[0]
                        labels={int(i):str(label).lower() for i,label in model.config.id2label.items()}
                        fake=[i for i,label in labels.items() if label in ('fake','spoof','ai','ai-generated')]
                        if len(fake)!=1:raise RuntimeError('Unverified detector label mapping: '+str(labels))
                        probability=float(scores[fake[0]])
                activity=energy_activity(audio[key][a:b])
                rows.append({'start':a/16000,'end':b/16000,'fake_score':probability,
                             'energy_active_fraction':activity,'low_activity_warning':activity<.5})
            values=np.array([row['fake_score'] for row in rows])
            model_report['inputs'][key]={'windows':rows,'median_fake_score':float(np.median(values)),
                'range_fake_score':[float(values.min()),float(values.max())],
                'fake_window_fraction':float(np.mean(values>=.5)),
                'native_threshold_tendency':'AI' if np.median(values)>=.5 else 'human',
                'threshold_note':'Model-native 0.5; not calibrated for remote recordings.'}
            print(name+' '+key+' median_fake_score='+str(round(float(np.median(values)),5)),flush=True);save()
        del model,extractor;gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path)
    score(parser.parse_args().folder)
