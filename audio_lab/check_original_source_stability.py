"""Original A/B were held out from threshold fitting; test mild channel changes."""
import io
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import soundfile as sf
from scipy.signal import correlate,correlation_lags
from audio_lab.conversation_judge import audio_input
from audio_lab.source_detector_compare import score
from audio_lab.source_policy import apply_profile
from audio_lab.durable_io import write_json

ROOT=Path(__file__).resolve().parents[1]


def aac_roundtrip(audio):
    import av
    buffer=io.BytesIO()
    output=av.open(buffer,'w',format='adts')
    stream=output.add_stream('aac',rate=16000);stream.layout='mono';stream.bit_rate=64000
    for start in range(0,len(audio),1024):
        frame=av.AudioFrame.from_ndarray(audio[start:start+1024].reshape(1,-1),format='fltp',layout='mono')
        frame.sample_rate=16000
        for packet in stream.encode(frame):output.mux(packet)
    for packet in stream.encode(None):output.mux(packet)
    output.close()
    payload=buffer.getvalue();input=av.open(io.BytesIO(payload),'r')
    decoded=np.concatenate([frame.to_ndarray().reshape(-1) for frame in input.decode(audio=0)]).astype(np.float32)
    # Codec priming is aligned using waveform correlation, not class scores.
    probe=min(64000,len(audio));limit=min(len(decoded),probe+4096)
    similarity=correlate(decoded[:limit],audio[:probe],method='fft')
    lags=correlation_lags(limit,probe);eligible=(lags>=0)&(lags<=2048)
    offset=int(lags[eligible][np.argmax(similarity[eligible])])
    aligned=decoded[offset:offset+len(audio)]
    aligned=np.pad(aligned,(0,max(0,len(audio)-len(aligned))))
    return aligned,{'codec':'AAC','bit_rate':64000,'sample_rate':16000,'priming_samples_removed':offset,
                    'alignment_method':'waveform_correlation_without_label_information'}


def main():
    folder=ROOT/'artifacts/source_calibration/original_ab_stability';folder.mkdir(exist_ok=True)
    provenance={}
    for name in ('A','B'):
        original=ROOT/'artifacts/conversation_offline_full'/(name+'.wav')
        audio=audio_input(original);compressed,details=aac_roundtrip(audio)
        for suffix,data,transform in (('raw',audio,{'type':'unchanged'}),
                                      ('gain',audio*.5,{'type':'gain','factor':.5}),
                                      ('aac',compressed,details)):
            key=name+'_'+suffix
            sf.write(folder/(key+'.wav'),data,16000,subtype='PCM_16')
            provenance[key]={'original':str(original),'variant_of':name,'transform':transform}
    write_json(folder/'variant_manifest.json',provenance)
    report=score(folder,model_names=('pella',))
    profile=json.loads((ROOT/'audio_lab/models/source-detectors/pella/source_policy.json').read_text(encoding='utf-8'))
    result=apply_profile(report,profile)
    result['stability']={}
    for name in ('A','B'):
        choices={suffix:result.get('candidates',{}).get(name+'_'+suffix,{}).get('judgment','Unknown')
                 for suffix in ('raw','gain','aac')}
        result['stability'][name]={'choices':choices,'consistent':len(set(choices.values()))==1 and choices['raw']!='Unknown'}
    result.update(original_AB_used_to_fit_thresholds=False,real_ui_operated=False,real_submission=False,
                  original_sources_independently_verified=False)
    write_json(folder/'stability_report.json',result)
    print(json.dumps(result,ensure_ascii=True,indent=2))


if __name__=='__main__':main()
