"""Compare loopback-only capture with live endpoint/session evidence."""
import sys,time,json,threading,argparse,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'vendor/audio_backend'),str(ROOT/'vendor/audio_diagnostics')]
import numpy as np
import pyaudiowpatch as pa

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    rows=[];threads=[]
    with pa.PyAudio() as audio:
        devices=list(audio.get_loopback_device_info_generator())
        def sample(device):
            row={'backend':'PyAudioWPatch','device':device['name'],'is_loopback':bool(device['isLoopbackDevice'])}
            try:
                if not device['isLoopbackDevice']:raise RuntimeError('Microphone capture prohibited')
                rate=int(device['defaultSampleRate']);channels=min(2,device['maxInputChannels'])
                blocks=[]
                with audio.open(format=pa.paInt16,channels=channels,rate=rate,input=True,
                                input_device_index=device['index'],frames_per_buffer=1024) as stream:
                    for _ in range(int(rate*2/1024)):
                        blocks.append(stream.read(1024,exception_on_overflow=False))
                pcm=np.frombuffer(b''.join(blocks),dtype='<i2').astype(np.int32)
                row.update(peak=float(np.max(np.abs(pcm)))/32768,nonzero_samples=int(np.count_nonzero(pcm)),
                           sample_rate=rate,channels=channels)
            except Exception as exc:row['error']=str(exc)
            rows.append(row)
        for device in devices:
            t=threading.Thread(target=sample,args=(device,));t.start();threads.append(t)
        # Sessions are sampled while the same live playback is captured.
        time.sleep(.3)
        proc=subprocess.run([sys.executable,'-X','utf8',str(ROOT/'scripts/probe_v2_audio_sessions.py')],
                            cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=8,
                            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        for t in threads:t.join(timeout=8)
    result={'at_unix':time.time(),'system_output_only':True,'microphone_opened':False,'loopbacks':rows,
            'sessions':json.loads(proc.stdout) if proc.returncode==0 else {'error':proc.stderr}}
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True))
if __name__=='__main__':main()
