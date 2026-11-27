import json,os,shutil,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
folder=root/'artifacts'/('internal_media_validation_'+time.strftime('%Y%m%d_%H%M%S'))
folder.mkdir();print(str(folder),flush=True)
source=root/'artifacts/conversation_offline_full'
for name in ('A.wav','B.wav'):shutil.copy2(source/name,folder/name)
from audio_lab.local_service import ensure_service
print('local_service',json.dumps(ensure_service(root)),flush=True)
started=time.monotonic()
try:
 with (folder/'pipeline.log').open('w',encoding='utf-8') as log:
  result=subprocess.run([sys.executable,'-B',str(root/'audio_lab/conversation_pipeline.py'),str(folder)],cwd=root,stdout=log,stderr=subprocess.STDOUT,timeout=900)
 summary={'scope':'existing_user_audio_local_models_only','returncode':result.returncode,'elapsed':time.monotonic()-started,'real_ui_operated':False,'remote_operated':False}
 if (folder/'conversation_review.json').exists():
  report=json.loads((folder/'conversation_review.json').read_text(encoding='utf-8'))
  summary.update(state=report.get('state'),judgments=report.get('judgments'),validated_for_live_auto_submit=report.get('validated_for_live_auto_submit'))
 (folder/'validation_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(summary,ensure_ascii=True),flush=True)
except subprocess.TimeoutExpired:
 (folder/'validation_summary.json').write_text(json.dumps({'state':'timeout','elapsed':time.monotonic()-started,'real_ui_operated':False}),encoding='utf-8')
 print('pipeline timed out; evidence retained',flush=True)
