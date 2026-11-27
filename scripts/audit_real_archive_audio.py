"""Decode genuine saved recordings without playback or altering the source."""
import hashlib,json,sys,wave
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
    import numpy as np
    source=ROOT/'artifacts/abt_nov5_video';audit=json.loads((source/'video_audio_audit.json').read_text())
    rows=[]
    for kind,case in audit['cases'].items():
        expected=json.loads((source/kind/'reference_result.json').read_text()).get('audio_sha256',{}) if kind=='reference' else {}
        for name,clip in case['clips'].items():
            p=source/kind/(name+'.wav');before=hashlib.sha256(p.read_bytes()).hexdigest()
            with wave.open(str(p),'rb') as audio:
                rate=audio.getframerate();channels=audio.getnchannels();width=audio.getsampwidth();frames=audio.getnframes()
                count=0;energy=0.;peak=0.;data_bytes=0
                while True:
                    raw=audio.readframes(rate)
                    if not raw:break
                    data_bytes+=len(raw)
                    dtype={1:np.uint8,2:np.int16,4:np.int32}[width]
                    values=np.frombuffer(raw,dtype=dtype).astype(np.float64)
                    values=(values-128)/128 if width==1 else values/(2**(8*width-1))
                    energy+=float(values@values);count+=len(values);peak=max(peak,float(np.max(np.abs(values))))
            assert before==hashlib.sha256(p.read_bytes()).hexdigest()
            seconds=frames/rate;window=clip['video_end']-clip['video_start']
            row={'case':kind,'clip':name,'path':str(p.relative_to(ROOT)),'sha256':before,
                 'sample_rate':rate,'channels':channels,'seconds':seconds,'source_video_window_seconds':window,
                 'rms':float(np.sqrt(energy/max(1,count))),'peak':peak,
                 'all_pcm_decoded':data_bytes==frames*channels*width,'source_unchanged':True,
                 'matches_saved_analysis_hash':before==expected[name] if name in expected else None}
            row['passed']=row['all_pcm_decoded'] and row['peak']>0 and abs(seconds-window)<.06 and row['matches_saved_analysis_hash'] is not False
            rows.append(row)
    out=ROOT/'artifacts/real_archive_acceptance/audio_validation.json'
    out.write_text(json.dumps({'clips':rows,'all_passed':all(r['passed'] for r in rows),'speaker_output_used':False,
        'limits':'Full genuine WAV integrity and source-window checks. This is not fresh model inference or validation of submitted judgments.'},indent=2),encoding='utf-8')
    print('Genuine recordings checked:',len(rows),'passed:',sum(r['passed'] for r in rows))
if __name__=='__main__':main()
