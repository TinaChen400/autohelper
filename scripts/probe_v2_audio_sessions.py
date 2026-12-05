"""Read-only endpoint/session volume evidence; never changes mute or volume."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'vendor/audio_diagnostics'))
from pycaw.pycaw import AudioUtilities
from pycaw.api.audiopolicy import IAudioSessionControl2
from pycaw.utils import AudioSession

if __name__=='__main__':
    rows=[]
    for d in AudioUtilities.GetAllDevices(data_flow=0,device_state=1):
        entry={'device':d.FriendlyName,'id':d.id,'sessions':[]}
        try:
            entry.update(muted=bool(d.EndpointVolume.GetMute()),volume=float(d.EndpointVolume.GetMasterVolumeLevelScalar()))
            e=d.AudioSessionManager.GetSessionEnumerator()
            for i in range(e.GetCount()):
                session=AudioSession(e.GetSession(i).QueryInterface(IAudioSessionControl2))
                name=session.Process.name() if session.Process else 'system'
                entry['sessions'].append({'process':name,'pid':session.ProcessId,'state':session.State,
                    'muted':bool(session.SimpleAudioVolume.GetMute()),'volume':float(session.SimpleAudioVolume.GetMasterVolume())})
        except Exception as exc:entry['error']=str(exc)
        rows.append(entry)
    text=json.dumps(rows,ensure_ascii=False,indent=2)
    (ROOT/'artifacts/v2_audio_sessions.json').write_text(text,encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8');print(text)
