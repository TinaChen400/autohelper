"""Local, order-independent speaker embeddings; no language-model voting."""
import hashlib,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BACKEND='wavlm_speaker_verification_v1'


class SpeakerEncoder:
    def __init__(self,device='cpu'):
        from model_process import configure_headless_model_errors
        configure_headless_model_errors()
        import torch
        import transformers
        from transformers.utils import import_utils
        if hasattr(import_utils,'_torchvision_available'):import_utils._torchvision_available=False
        from transformers import Wav2Vec2FeatureExtractor,WavLMForXVector
        self.torch=torch;torch.set_num_threads(4)
        self.path=ROOT/'audio_lab/models/wavlm-base-plus-sv'
        self.source=json.loads((self.path/'source.json').read_text(encoding='utf-8'))
        self.processor=Wav2Vec2FeatureExtractor.from_pretrained(self.path,local_files_only=True)
        weight=self.path/self.source['weight']
        self.weight_hash=hashlib.sha256(weight.read_bytes()).hexdigest()
        dtype_key='dtype' if int(transformers.__version__.split('.')[0])>=5 else 'torch_dtype'
        self.model=WavLMForXVector.from_pretrained(self.path,local_files_only=True,
            trust_remote_code=False,low_cpu_mem_usage=True,**{dtype_key:torch.float32}).to(device).eval()
        self.device=device
        if device=='cuda':
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False

    def encode(self,clips,batch_size=1):
        if not clips or any(len(c)<16000 for c in clips):
            raise ValueError('Speaker verification requires at least one second of actual audio per clip')
        # WavLM's convolutional normalization is affected by zero padding.
        # Encode each real clip independently so its embedding cannot depend
        # on which candidate happens to share a padded batch with it.
        if batch_size!=1:raise ValueError('Speaker clips must be encoded independently of candidate batch order')
        rows=[]
        for start in range(0,len(clips),batch_size):
            inputs=self.processor(clips[start:start+batch_size],sampling_rate=16000,
                padding=True,return_tensors='pt',return_attention_mask=True).to(self.device)
            with self.torch.inference_mode():
                vector=self.model(**inputs).embeddings
                vector=self.torch.nn.functional.normalize(vector,dim=-1)
            rows.append(vector.cpu().float().numpy())
        return np.concatenate(rows)


def voiced_windows(audio,seconds=2):
    from audio_lab.source_activity import speech_evidence
    regions=speech_evidence(audio)['regions'];size=round(seconds*16000)
    rows=[]
    for start in range(0,len(audio)-size+1,size):
        a,b=start/16000,(start+size)/16000
        voiced=sum(max(0.,min(b,r['end'])-max(a,r['start'])) for r in regions)
        if voiced>=seconds*.65:rows.append((a,b,audio[start:start+size]))
    # Keep a short final utterance instead of silently dropping it. One second
    # is the encoder's minimum; no padding, repetition or synthetic speech.
    tail=(len(audio)//size)*size
    if len(audio)-tail>=16000:
        a,b=tail/16000,len(audio)/16000
        voiced=sum(max(0.,min(b,r['end'])-max(a,r['start'])) for r in regions)
        if voiced>=(b-a)*.65:rows.append((a,b,audio[tail:]))
    if not rows and seconds>1:
        # A brief reference can straddle the fixed grid with silence on either
        # side. Use its detected speech interval, preserving actual samples.
        for r in regions:
            a,b=max(0.,r['start']),min(len(audio)/16000,r['end'])
            if b-a>=1:rows.append((a,b,audio[round(a*16000):round(b*16000)]))
    if not rows:raise ValueError('No eligible voiced interval of at least one second for speaker verification')
    return rows


def reference_audio(folder,name,audio):
    """Use a clock-estimated interior, keeping the original capture untouched."""
    folder=Path(folder);proof_path=folder/(name+'_playback.json')
    if not proof_path.exists():return audio,{'method':'direct_audio_without_capture_padding'}
    proof=json.loads(proof_path.read_text(encoding='utf-8'));total=proof.get('expected_seconds',0)
    rows=[r for r in proof.get('readings',[]) if r.get('control')=='pause'
          and isinstance(r.get('current'),(int,float)) and 0<=r['current']<total
          and isinstance(r.get('monotonic'),(int,float))]
    if total<=0 or len(rows)<2:return audio,{'method':'unresolved_capture_context'}
    candidates=list(folder.glob('capture_'+name+'*'))
    restored=folder/(name+'_restored.json')
    if restored.exists():
        source=Path(json.loads(restored.read_text(encoding='utf-8')).get('raw_capture',''))
        if source.resolve().is_relative_to(ROOT.resolve()):candidates.append(source)
    digest=hashlib.sha256((folder/(name+'.wav')).read_bytes()).hexdigest()
    matching=[];visited=set()
    for source in candidates:
        resolved=source.resolve()
        if resolved in visited:continue
        visited.add(resolved)
        status=source/'capture_status.json';raw=source/'whole.wav'
        if status.exists() and raw.exists() and hashlib.sha256(raw.read_bytes()).hexdigest()==digest:
            item=json.loads(status.read_text(encoding='utf-8'))
            if isinstance(item.get('audio_zero_monotonic'),(int,float)):matching.append((source,item))
    if len(matching)!=1:return audio,{'method':'unresolved_capture_context'}
    source,status=matching[0]
    estimates=np.asarray([r['monotonic']-r['current'] for r in rows],dtype=float)
    origin=float(np.median(estimates))-.5-float(status['audio_zero_monotonic'])
    margin=min(1.,total*.08)
    start=max(0.,origin+margin);end=min(len(audio)/16000,origin+total-margin)
    if not np.isfinite(origin) or end-start<2 or origin< -2 or origin+total>len(audio)/16000+3:
        return audio,{'method':'unresolved_capture_context'}
    return audio[round(start*16000):round(end*16000)],{
        'method':'capture_clock_interior','start':start,'end':end,'expected_seconds':total,
        'estimated_native_origin':origin,'guard_seconds':margin,'matching_capture':str(source),
        'sample_exact_alignment_verified':False,'note':'Page-clock interior estimate; remote audiovisual delay is not independently calibrated.'}


def speech_samples(audio):
    """Keep all detected speech, including short utterances between pauses."""
    from audio_lab.source_activity import speech_evidence
    regions=speech_evidence(audio)['regions']
    pieces=[audio[round(r['start']*16000):round(r['end']*16000)] for r in regions]
    result=np.concatenate(pieces) if pieces else np.empty(0,dtype=np.float32)
    if len(result)<16000:raise ValueError('Reference contains less than one second of detected speech')
    return result


def unit_center(vectors):
    if vectors.ndim!=2 or len(vectors)==0 or not np.isfinite(vectors).all():
        raise ValueError('Non-empty finite speaker embeddings required')
    center=np.mean(vectors,axis=0)
    return center/max(float(np.linalg.norm(center)),1e-12)


def compare_vectors(reference_vectors,candidates):
    """Named candidates use identical enrollment and aggregation rules."""
    reference=unit_center(reference_vectors)
    if any(v.ndim!=2 or len(v)==0 or not np.isfinite(v).all() for v in candidates.values()):
        raise ValueError('Non-empty finite candidate speaker embeddings required')
    return {name:float(np.median(vectors@reference)) for name,vectors in candidates.items()}


def group_speakers(vectors,reference_centers):
    """Cluster dialogue voices before matching clusters to reference roles."""
    roles=len(reference_centers)
    if roles==1:return {0:vectors}
    if roles!=2 or len(vectors)<2:raise ValueError('Insufficient voiced windows for both speakers')
    from sklearn.cluster import KMeans
    labels=KMeans(n_clusters=2,n_init=10,random_state=20261116).fit_predict(vectors)
    groups={i:vectors[labels==i] for i in (0,1)}
    if any(len(v)==0 for v in groups.values()):raise ValueError('No voiced window for a dialogue speaker')
    centers=np.stack([unit_center(groups[i]) for i in (0,1)])
    scores=centers@reference_centers.T
    direct=float(scores[0,0]+scores[1,1]);swapped=float(scores[0,1]+scores[1,0])
    if abs(direct-swapped)<1e-5:raise ValueError('Reference-to-dialogue speaker mapping is ambiguous')
    return {0:groups[0],1:groups[1]} if direct>swapped else {0:groups[1],1:groups[0]}


def score_recordings(folder,encoder=None,order=('A','B')):
    """Score actual named WAVs. Presentation position never enters the score."""
    from audio_lab.reference_decision import reference_names
    from audio_lab.conversation_judge import audio_input
    folder=Path(folder);names=reference_names(folder)
    if len(order)!=2 or set(order)!={'A','B'}:raise ValueError('Exactly A and B are required')
    encoder=encoder or SpeakerEncoder()
    identity=json.loads((folder/'identity.json').read_text(encoding='utf-8'))
    fields=dict(identity)
    if not {'prompt','run'}<=fields.keys() or any(not str(fields[k]).isdigit() or len(str(fields[k]))<5 for k in ('prompt','run')):
        raise ValueError('Complete current-question identity required')
    paths={n:folder/(n+'.wav') for n in (*names,'A','B')}
    hashes={n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in paths.items()}
    windows={};regions={};reference_speech={}
    for n in (*names,*order):
        audio=audio_input(paths[n])
        if n in names:
            audio,regions[n]=reference_audio(folder,n,audio)
            reference_speech[n]=speech_samples(audio)
            windows[n]=[(0.,len(reference_speech[n])/16000,reference_speech[n])]
        else:windows[n]=voiced_windows(audio)
    clips=[];keys=[]
    for n in (*names,*order):
        for i,(_,_,clip) in enumerate(windows[n]):keys.append(n);clips.append(clip)
    vectors=encoder.encode(clips)
    bank={n:[] for n in windows}
    for n,v in zip(keys,vectors):bank[n].append(v)
    bank={n:np.stack(v) for n,v in bank.items()}
    centers=np.stack([unit_center(bank[n]) for n in names])
    reference_checks=[]
    if len(names)==2:
        for role,n in enumerate(names):
            speech=reference_speech[n];half=len(speech)//2
            if half<16000:
                reference_checks.append({'reference':n,'status':'insufficient_disjoint_speech'})
                continue
            halves=encoder.encode([speech[:half],speech[half:]])
            own=float(halves[0]@halves[1]);other=float(max(halves@centers[1-role]))
            reference_checks.append({'reference':n,'status':'inconsistent_reference' if other>own else 'consistent',
                'same_reference_halves':own,'other_reference_similarity':other,
                'note':'A diagnostic for mixed/unstable reference input, not proof of distinct biological identities.'})
    grouped={n:group_speakers(bank[n],centers) for n in order}
    scores=[]
    for role,ref in enumerate(names):
        values=compare_vectors(bank[ref],{n:grouped[n][role] for n in order})
        scores.append({'speaker':role+1,'reference':ref,'A':values['A'],'B':values['B'],
            'difference':values['A']-values['B'],
            'windows':{n:len(grouped[n][role]) for n in order}})
    means={n:float(np.mean([r[n] for r in scores])) for n in 'AB'}
    delta=means['A']-means['B']
    choice='Unknown' if hashes['A']==hashes['B'] or abs(delta)<=1e-5 else 'A' if delta>0 else 'B'
    unchanged=all(hashlib.sha256(p.read_bytes()).hexdigest()==hashes[n] for n,p in paths.items())
    if not unchanged:raise RuntimeError('Reference audio changed during identity analysis')
    return {'judgment':choice,'identity_backend':BACKEND,'model_revision':encoder.source['revision'],
        'model_sha256':encoder.weight_hash,'device':encoder.device,'role_scores':scores,
        'aggregate_scores':means,'mean_difference':delta,'numerical_tie_tolerance':1e-5,
        'audio_sha256':hashes,'question_identity':identity,'sources_unchanged':unchanged,
        'presentation_order':list(order),'voiced_windows':{n:[[a,b] for a,b,_ in rows] for n,rows in windows.items()},
        'reference_regions':regions,
        'reference_input_checks':reference_checks,
        'limitations':['Cosine scores are relative speaker-likeness evidence, not identity probabilities.',
                      'Presentation-order stability does not measure agreement with human A/B ratings.']}
