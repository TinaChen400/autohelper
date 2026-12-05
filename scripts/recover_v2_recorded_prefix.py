"""Recover an auditable, corroborated prefix without altering original audio."""
import sys,json,hashlib,wave,shutil
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v2_policy import coverage,COVERAGE_THRESHOLD

def main(source,destination):
 source=Path(source);destination=Path(destination);destination.mkdir(exist_ok=False,parents=True)
 read=lambda p:json.loads(p.read_text(encoding='utf-8'))
 identity=read(source/'identity.json');events=[json.loads(x) for x in (source/'v2_events.jsonl').read_text(encoding='utf-8').splitlines()]
 if any('人工' in str(x.get('detail','')) for x in events):raise ValueError('Manual intervention requires separate review')
 starts=[x for x in events if x['event']=='start_succeeded' and x.get('player')=='B']
 assert len(starts)==1 and starts[0]['timer'][0]==0
 raw=source/'capture_B/whole.wav';info=read(raw.parent/'capture_status.json')
 assert info['state']=='saved' and info['pcm_peak']>0 and info['microphone_opened'] is False
 rows=[x for x in [json.loads(x) for x in (source/'playback_journal.jsonl').read_text(encoding='utf-8').splitlines()]
       if x.get('player')=='B' and x.get('capture_folder')==str(raw.parent) and x.get('identity')==identity and x['control']=='pause']
 rows=[{'current':x['current'],'total':x['total'],'monotonic':x['monotonic']} for x in rows]
 zero=next(x for x in rows if x['current']==0);total=zero['total']
 with wave.open(str(raw),'rb') as w:params=w.getparams();pcm=w.readframes(w.getnframes())
 available=params.nframes/params.framerate;corroborated=[]
 for first,second in zip(rows,rows[1:]):
  offset=second['monotonic']-info['audio_zero_monotonic']
  if (first['current']==second['current'] and second['total']==total and 0<offset<=available
      and second['current']<=second['monotonic']-zero['monotonic']+2.25):corroborated.append(second)
 end=max(corroborated,key=lambda x:x['current']);proof=coverage([zero,end],total)
 assert proof['ratio']>=COVERAGE_THRESHOLD and end['current']<total
 count=int((end['monotonic']-info['audio_zero_monotonic'])*params.framerate)
 prefix=pcm[:count*params.nchannels*params.sampwidth];assert len(prefix)>0
 cap=destination/'capture_B_recovered';cap.mkdir()
 with wave.open(str(cap/'whole.wav'),'wb') as w:w.setparams(params);w.writeframes(prefix)
 shutil.copy2(cap/'whole.wav',destination/'B.wav')
 receipt={'source':str(raw),'source_sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),
          'frame_count':count,'prefix_pcm_sha256':hashlib.sha256(prefix).hexdigest(),
          'end_reading':end,'audio_zero_monotonic':info['audio_zero_monotonic'],
          'basis':'two_consecutive_literal_clock_readings; exported PCM is original prefix; audiovisual offset not calibrated'}
 (destination/'B_prefix_recovery.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
 peak=int(abs(np.frombuffer(prefix,dtype='<i2').astype(np.int32)).max())
 status={**info,'state':'saved','seconds':count/params.framerate,'pcm_peak':peak,'derived_prefix':receipt}
 (cap/'capture_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
 meta={'identity':dict(identity),'expected_seconds':total,'recorded_seconds':count/params.framerate,
       'readings':[zero,end],'coverage':proof,'complete_playback_observed':False,
       'source':'host_loopback_v2','audio_sha256':hashlib.sha256((destination/'B.wav').read_bytes()).hexdigest(),
       'derived_prefix':receipt,'boundary_note':'Retained corroborated prefix; not complete audio or sample-accurate A/B alignment.'}
 (destination/'B_playback.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
 # A was already hash-validated by the live workflow. Copy its original raw
 # capture too, so the normal restore validator remains in use.
 a=read(source/'A_restored.json');a_raw=Path(a['raw_capture']);a_cap=destination/'capture_A_restored';a_cap.mkdir()
 for name in ('whole.wav','capture_status.json'):shutil.copy2(a_raw/name,a_cap/name)
 for name in ('A.wav','A_playback.json','identity.json','v2_page_scan.json','v2_page_bottom.png'):shutil.copy2(source/name,destination/name)
 scan=read(source/'v2_page_scan.json')
 for row in scan['views']:shutil.copy2(source/row['image'],destination/row['image'])
 (destination/'recovery_bundle.json').write_text(json.dumps({'source_attempt':str(source),'A_source':a,'B_prefix':receipt,'B_coverage':proof},indent=2),encoding='utf-8')
 print(json.dumps({'destination':str(destination),'B_coverage':proof,'seconds':count/params.framerate},ensure_ascii=False))
if __name__=='__main__':main(ROOT/sys.argv[1],ROOT/sys.argv[2])
