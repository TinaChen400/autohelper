"""Persistent original-audio run through delayed raw-capture alignment and record()."""
import hashlib,json,time,wave,threading
from pathlib import Path
import numpy as np
from conversation_auto import ConversationAuto
from conversation_archive_capture import ArchiveCaptureBackend
from conversation_capture_alignment import ContentAlignedBackend,RawCapture

class NoInput:
 def __getattr__(self,name):raise AssertionError('Physical input forbidden: '+name)
class OfflineFlow(ConversationAuto):
 def status(self,message):self.messages.append(message)
 def find(self,name):return np.zeros((100,200,3),dtype=np.uint8),{'name':name,'timer':(0,self.sources[name]['total']),'control':'play '+name.lower()}

def main():
 root=Path(__file__).resolve().parent;folder=root/'artifacts'/('aligned_partial_route_'+time.strftime('%Y%m%d_%H%M%S'));folder.mkdir()
 identity=(('prompt','archived_audio_fixture'),('run','offline_contract'));sources={}
 for name in ('A','B'):
  path=root/'artifacts/conversation_offline_full'/(name+'.wav')
  with wave.open(str(path),'rb') as stream:total=stream.getnframes()/stream.getframerate()
  sources[name]={'path':path,'identity':identity,'total':total,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'retained_ranges':[(0,8),(15,total)]}
 archive=ArchiveCaptureBackend(sources,folder/'retained');seeds={n:archive.seed_segments(identity,n,s['total']) for n,s in sources.items()};calls=[]
 def producer(identity,player,total,start,end):
  path=folder/(player+'_raw.wav')
  with wave.open(str(sources[player]['path']),'rb') as stream:
   rate=stream.getframerate();channels=stream.getnchannels();a=max(0,round((start-.1)*rate));b=min(stream.getnframes(),round((end+.2)*rate))
   stream.setpos(a);data=stream.readframes(b-a)
  with wave.open(str(path),'wb') as stream:
   stream.setnchannels(channels);stream.setsampwidth(2);stream.setframerate(rate)
   stream.writeframes(bytes(round(.3*rate)*channels*2)+data)
  calls.append({'player':player,'requested':[start,end],'preroll_seconds':.3,'coarse_origin':start-.2})
  return RawCapture(path,identity,player,total,start-.2,.75)
 backend=ContentAlignedBackend(seeds,producer,folder/'aligned',{n:s['total'] for n,s in sources.items()},mapping_kind='archive_file_clock')
 flow=OfflineFlow.__new__(OfflineFlow);flow.folder=folder;flow.identity=identity;flow.recovery_backend=backend;flow.offline_replay=True
 flow.sources=sources;flow.mouse=NoInput();flow.messages=[];flow.durations={};flow.event=threading.Event()
 for name in ('A','B'):flow.record(name)
 equal={n:hashlib.sha256((folder/(n+'.wav')).read_bytes()).hexdigest()==s['sha256'] for n,s in sources.items()}
 report={'scope':'record_route_with_raw_archive_capture_preroll_and_content_alignment','file_identical':equal,'calls':calls,
         'messages':flow.messages,'real_ui_operated':False,'source_files_modified':False,'live_player_clock_verified':False}
 (folder/'integration_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(str(folder));print(json.dumps(report,ensure_ascii=True))
if __name__=='__main__':main()
