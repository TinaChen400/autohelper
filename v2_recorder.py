"""v2 WASAPI loopback recorder; never opens an ordinary microphone."""
import argparse,json,sys,time,wave
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor/audio_backend'))
import pyaudiowpatch as pa
import numpy as np

def read_available(stream,size):
    available=int(stream.get_read_available())
    return stream.read(min(size,available),exception_on_overflow=False) if available>0 else None

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--folder',type=Path,required=True)
    args=parser.parse_args();folder=args.folder;folder.mkdir(parents=True,exist_ok=True)
    from audio_lab.durable_io import write_json
    info={'backend':'PyAudioWPatch','source':'host_system_output_loopback','microphone_opened':False,
          'started_at':datetime.now(timezone.utc).isoformat(),'pcm_peak':0,'nonzero_samples_total':0,'signal_seconds':0.}
    frames=0
    try:
        with pa.PyAudio() as audio:
            device=audio.get_default_wasapi_loopback()
            if not device.get('isLoopbackDevice'):raise RuntimeError('Refusing non-loopback input')
            rate=int(device['defaultSampleRate']);channels=min(2,int(device['maxInputChannels']))
            info.update(device=device['name'],device_index=device['index'],sample_rate=rate,channels=channels)
            size=max(1,rate//10)
            with audio.open(format=pa.paInt16,channels=channels,rate=rate,input=True,
                            input_device_index=device['index'],frames_per_buffer=size) as stream, \
                 wave.open(str(folder/'whole.wav'),'wb') as out:
                out.setnchannels(channels);out.setsampwidth(2);out.setframerate(rate)
                write_json(folder/'capture_status.json',{**info,'state':'recording','seconds':0})
                last=time.monotonic();deadline=last+600
                while time.monotonic()<deadline and not (folder/'STOP').exists():
                    raw=read_available(stream,size)
                    if raw is None:
                        time.sleep(.02);continue
                    count=len(raw)//(2*channels)
                    if not count:raise RuntimeError('WASAPI returned no frames')
                    pcm=np.frombuffer(raw,dtype='<i2').astype(np.int32)
                    peak=int(np.max(np.abs(pcm)))
                    info['pcm_peak']=max(info['pcm_peak'],peak)
                    info['nonzero_samples_total']+=int(np.count_nonzero(pcm))
                    if peak:info['signal_seconds']+=count/rate
                    if not frames:info['audio_zero_monotonic']=time.monotonic()-count/rate
                    out.writeframes(raw);frames+=count
                    if time.monotonic()-last>=1:
                        write_json(folder/'capture_status.json',{**info,'state':'recording','seconds':frames/rate,
                            'checkpoint_seconds':frames/rate,'recent_peak':peak/32768})
                        last=time.monotonic();deadline=last+600
            write_json(folder/'capture_status.json',{**info,'state':'saved','seconds':frames/rate})
    except Exception as exc:
        write_json(folder/'capture_status.json',{**info,'state':'failed','error':str(exc),'frames':frames})
        raise
if __name__=='__main__':main()
