"""Accept only a fresh same-attempt recording-to-submission run."""
import sys,json,hashlib
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def audit(folder):
 folder=Path(folder);read=lambda n:json.loads((folder/n).read_text(encoding='utf-8'))
 events=[json.loads(x) for x in (folder/'v2_events.jsonl').read_text(encoding='utf-8').splitlines()]
 statuses=[json.loads(x) for x in (folder/'events.jsonl').read_text(encoding='utf-8').splitlines()]
 first=lambda event:next(r for r in events if r['event']==event)
 stamp=lambda r:datetime.fromisoformat(r['at'])
 assert not any(r['event']=='attempt_stopped' for r in events),'Attempt stopped; recovery is not a fresh pass'
 assert not any((folder/n).exists() for n in ('restored_evidence.json','A_restored.json','B_restored.json','resume_page_playback.json')),'Restored evidence in attempted fresh run'
 identity=dict(read('identity.json'));submission=read('submit_attempt.json')
 assert submission['outcome']=='confirmed_new_question' and dict(submission['question'])==identity
 assert dict(submission['next_question'])!=identity
 assert first('start_gate_fresh_ocr_verified')['zero_verified']
 assert first('start_listening_pressed')
 from v2_resume import restore
 audit_dir=folder/'fresh_capture_audit';audit_dir.mkdir(exist_ok=True)
 audio={}
 for name in 'AB':
  proof=read(name+'_playback.json');total=proof['expected_seconds']
  assert proof['source']=='host_loopback_v2' and proof['identity']==identity
  assert proof['coverage']['ratio']==1 and proof['coverage']['start']==0 and proof['coverage']['end']==total
  assert proof['complete_playback_observed'] is True
  assert restore(folder,audit_dir,identity.items(),name,total),'Raw capture chain invalid'
  audio[name]={'page_seconds':total,'recorded_seconds':proof['recorded_seconds'],'coverage':proof['coverage'],
    'sha256':hashlib.sha256((folder/(name+'.wav')).read_bytes()).hexdigest()}
 runtime=read('audio_model_runtime.json');result=read('conversation_review.json');review=result['overall_delivery_review']
 assert runtime['model_device'].startswith('cuda') and not runtime.get('cached_audio_notes_reused')
 assert result['audio_sha256']=={n:a['sha256'] for n,a in audio.items()}
 assert review['comparison_count']==1 and review['order']==['A','B'] and review['swap_check_performed'] is False
 assert read('phrase_interruption_check.json')['state']=='not_run'
 from v2_single_comparison import load
 import os
 os.environ['AUTOHELPER_WORKFLOW_V2']='1'
 assert load(folder,result) is not None,'Current model evidence binding invalid'
 starts=[r for r in events if r['event']=='capture_backend_started'];saves=[r for r in events if r['event']=='capture_saved']
 phases=[json.loads(x) for x in (folder/'phase_timing.jsonl').read_text().splitlines()]
 seconds=lambda a,b:round((stamp(b)-stamp(a)).total_seconds(),3)
 candidate=next(r for r in statuses if r['status'].startswith('模型候选'))
 timings={'attempt_total':seconds(first('attempt_started'),first('attempt_finished')),
  'recognize_and_recording_setup':seconds(first('attempt_started'),starts[0]),
  'A_capture':seconds(next(r for r in starts if r['player']=='A'),next(r for r in saves if r['player']=='A')),
  'B_capture':seconds(next(r for r in starts if r['player']=='B'),next(r for r in saves if r['player']=='B')),
  'analysis_wall_parallel_to_form':seconds(first('parallel_analysis_started'),candidate),
  'text_comparison':review['timing']['chat_wall_seconds']}
 for phase in ('locate_form','fill','submit','next_question_confirmed'):
  row=next(r for r in phases if r['phase']==phase)
  timings[{'locate_form':'model_wait_after_prefetch','fill':'result_form_location','submit':'choice_and_slow_typing','next_question_confirmed':'submit_and_next_question'}[phase]]=row['previous_phase_seconds']
 issues=[{'at':r['at'],'event':r['event'],'error':r.get('error'),'reason':r.get('reason')}
         for r in events if r.get('error') or r['event']=='timer_outlier_rechecked']
 report={'fresh_new_question_end_to_end_passed':True,'scope':'single actual new-question GUI attempt, not recovery',
  'identity':identity,'next_question':dict(submission['next_question']),'audio':audio,'timings_seconds':timings,
  'choice':review['choice'],'rationale':review['text'],'model_recomputed':True,'audio_device':runtime['model_device'],
  'handled_observations':issues,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
    [ROOT/n for n in ('conversation_v2.py','v2_audio_policy.py','v2_single_comparison.py','v2_gate_guard.py','v2_fill.py','v2_form_binding.py')]+[ROOT/'audio_lab/direct_delivery_notes.py']},
  'limitations':['One successful fresh question does not establish all-question reliability or independent preference accuracy.',
   'Analysis/form overlap; overlapping durations must not be summed as independent stages.']}
 (folder/'fresh_end_to_end_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 return report
if __name__=='__main__':print(json.dumps(audit(sys.argv[1]),ensure_ascii=False))
