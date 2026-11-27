import hashlib,json,time,wave,threading
from pathlib import Path
import numpy as np
from conversation_auto import ConversationAuto
from conversation_archive_capture import ArchiveCaptureBackend

class NoInput:
 def __getattr__(self,name):raise AssertionError('Physical input is forbidden in archive validation: '+name)
class ArchiveFlow(ConversationAuto):
 def status(self,message):self.messages.append(message)
 def find(self,name):
  return np.zeros((100,200,3),dtype=np.uint8),{'name':name,'timer':(0,self.sources[name]['total']),'control':'play '+name.lower()}

def main():
 root=Path(__file__).resolve().parent;folder=root/'artifacts'/('partial_route_real_audio_'+time.strftime('%Y%m%d_%H%M%S'));folder.mkdir()
 identity=(('prompt','archived_audio_fixture'),('run','offline_contract'))
 sources={}
 for name in ('A','B'):
  path=root/'artifacts/conversation_offline_full'/(name+'.wav')
  with wave.open(str(path),'rb') as stream:total=stream.getnframes()/stream.getframerate()
  sources[name]={'path':path,'identity':identity,'total':total,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'retained_ranges':[(0,8),(15,total)]}
 backend=ArchiveCaptureBackend(sources,folder/'segments')
 flow=ArchiveFlow.__new__(ArchiveFlow);flow.folder=folder;flow.identity=identity;flow.recovery_backend=backend
 flow.offline_replay=True;flow.messages=[];flow.mouse=NoInput();flow.durations={};flow.event=threading.Event();flow.sources=sources
 for name in ('A','B'):flow.record(name)
 comparisons={}
 for name,source in sources.items():
  with wave.open(str(source['path']),'rb') as stream:original=stream.readframes(stream.getnframes())
  with wave.open(str(folder/(name+'.wav')),'rb') as stream:repaired=stream.readframes(stream.getnframes())
  comparisons[name]={'pcm_identical':original==repaired,'file_identical':source['sha256']==hashlib.sha256((folder/(name+'.wav')).read_bytes()).hexdigest(),'original_sha256':source['sha256'],'total':source['total']}
 report={'scope':'actual_record_method_with_archived_file_clock_adapter_not_live_player_calibration',
         'comparisons':comparisons,'requests':backend.calls,'messages':flow.messages,
         'requested_audio_seconds':sum(c['end']-c['start'] for c in backend.calls),
         'original_audio_seconds':sum(s['total'] for s in sources.values()),
         'physical_input':False,'remote_operated':False,'live_mapping_validated':False}
 (folder/'integration_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(str(folder));print(json.dumps(report,ensure_ascii=True))
if __name__=='__main__':main()
