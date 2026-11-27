"""All task modes on saved evidence and virtual controls; no native input."""
import argparse,hashlib,json,sys,time,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

GROUPS={
 'legacy_and_style':['independent_style','adaptive_style_schema','nov15_offline_repairs','ab_naturalness_form','form_variants','same_rating_dialog','remote_ratings','continuous_runner','submission_repair','observed_segments','single_player_repair'],
 'conversation':['conversation_form','conversation_continuous_mode','conversation_auto_submit_mode','conversation_capture_reset','conversation_recording_resume','conversation_fast_fill','conversation_recorded_controls','conversation_record_pipeline_offline','conversation_archive_integration','conversation_task_profile','review_variant_routing'],
 'reference_and_narrator':['conversation_reference','reference_decision','single_player_repair','task_modes'],
 'arena':['arena_review_offline'],
 'comment_evidence':['storage_budget','style_bias_and_text','grounded_comment_writer','preference_alignment','quick_delivery_reason'],
}


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--output',type=Path,default=ROOT/'artifacts/all_modes_offline_20261115')
 args=parser.parse_args()
 from audio_lab.task_context import normalize_voice_design
 from audio_lab.durable_io import write_json
 from tests.offline_conversation_backend import run_case,SOURCES
 out=args.output;out.mkdir(parents=True,exist_ok=True)
 report={'native_input_sent':False,'live_submitted':False,'inventory':[],'test_groups':{},'continuous_rounds':[],
         'historical_conversation_sources':list(SOURCES),'today_conversation_full_audio_available':False,
         'arena_scope':'saved/virtual cases; no live preview or fresh website interaction'}
 for p in sorted((ROOT/'audio_lab/sessions').glob('integrated_session_20261115*')):
  if not (p/'task_context.json').exists():continue
  c=normalize_voice_design(json.loads((p/'task_context.json').read_text(encoding='utf-8')))
  metadata=json.loads((p/'session.json').read_text(encoding='utf-8'))
  report['inventory'].append({'source':str(p),'players':metadata['player_order'],
       'kind':'voice_design' if c.get('voice_style_instructions') else 'reference_ab' if 'Input' in metadata['player_order'] else 'ab',
       'instructions':c.get('voice_style_instructions') or c.get('instructions'),
       'target':c['target_text'],'AB_files_available':all((p/(n+'.wav')).exists() for n in 'AB')})
 original={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for source in SOURCES
           for p in (ROOT/'artifacts/conversation_auto'/source).iterdir() if p.name in ('A.wav','B.wav','identity.json','A_playback.json','B_playback.json','conversation_review.json')}
 for name,modules in GROUPS.items():
  # Repository variants use different names for some supported subprofiles.
  existing=[m for m in modules if (ROOT/'tests'/('test_'+m+'.py')).exists()]
  suite=unittest.defaultTestLoader.loadTestsFromNames(['tests.test_'+m for m in existing])
  with (out/(name+'.log')).open('w',encoding='utf-8') as stream:r=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
  report['test_groups'][name]={'tests':r.testsRun,'failures':len(r.failures),'errors':len(r.errors),'skipped':len(r.skipped),
       'passed':r.wasSuccessful(),'modules':existing,'unavailable_modules':sorted(set(modules)-set(existing))}
  write_json(out/'report.json',report);print(name,json.dumps(report['test_groups'][name]),flush=True)
 for round_id in range(3):
  rows=[]
  for scenario in ('normal','lost_click','delayed','ocr_rebind','manual_selection','unknown_submit'):
   count=1 if scenario=='unknown_submit' else 6
   folder=out/f'round_{round_id+1}_{scenario}_{time.time_ns()}'
   result=run_case(folder,scenario,count)
   # These WAVs are verified test copies; immutable originals stay in SOURCES.
   # Keep reports and frames while bounding disk use across repeated runs.
   if folder.resolve().parent!=out.resolve():raise ValueError('Unexpected test cleanup root')
   copied_audio=list(folder.rglob('*.wav'))
   for path in copied_audio:
    if not path.resolve().is_relative_to(folder.resolve()):raise ValueError('Test audio escaped output folder')
    path.unlink()
   result['verified_audio_copies_removed']=len(copied_audio)
   rows.append({k:v for k,v in result.items() if k not in ('actions','messages')})
  report['continuous_rounds'].append(rows)
  write_json(out/'report.json',report)
  print('round',round_id+1,'passed',all(r['passed'] for r in rows),flush=True)
 report['source_unchanged']=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in original.items())
 from audio_lab.reference_decision import reference_names,similarity_inference
 report['saved_reference_replays']=[]
 for round_id in range(3):
  for suffix in ('20261112_073031_891467','20261112_073657_686659','20261112_083913_725163','20261112_085553_653736'):
   source=ROOT/'artifacts/conversation_auto'/suffix
   path=source/'reference_similarity_evidence.json';before=hashlib.sha256(path.read_bytes()).hexdigest()
   evidence=json.loads(path.read_text(encoding='utf-8'));names=reference_names(source)
   original=similarity_inference(evidence,names)
   swapped={**evidence,'conversations':{'A':evidence['conversations']['B'],'B':evidence['conversations']['A']}}
   second=similarity_inference(swapped,names)
   report['saved_reference_replays'].append({'source':suffix,'round':round_id+1,'judgment':original['judgment'],
         'swap_consistent':original['judgment']=={'A':'B','B':'A'}.get(second['judgment'],second['judgment']),
         'source_unchanged':hashlib.sha256(path.read_bytes()).hexdigest()==before,
         'scope':'stored reference-voice measurements only, not fresh model inference or human accuracy'})
 report['all_passed']=(all(r['passed'] for r in report['test_groups'].values()) and
                       all(r['passed'] for rs in report['continuous_rounds'] for r in rs) and report['source_unchanged']
                       and all(r['swap_consistent'] and r['source_unchanged'] for r in report['saved_reference_replays']))
 report['unattended_qualified']=False
 write_json(out/'report.json',report)
 print(json.dumps({'all_passed':report['all_passed'],'unit_tests':sum(r['tests'] for r in report['test_groups'].values()),'continuous_rounds':3}),flush=True)
 if not report['all_passed']:raise SystemExit(1)


if __name__=='__main__':main()
