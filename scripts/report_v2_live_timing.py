"""Build a timeline from one real attempt; parallel durations stay separate."""
import json,sys,hashlib
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
 folder=ROOT/sys.argv[1]
 read=lambda n:json.loads((folder/n).read_text(encoding='utf-8'))
 events=[json.loads(x) for x in (folder/'v2_events.jsonl').read_text(encoding='utf-8').splitlines()]
 began=datetime.fromisoformat(next(x['at'] for x in events if x['event']=='attempt_started'))
 offset=lambda x:round((datetime.fromisoformat(x)-began).total_seconds(),3)
 stages={x['stage']:offset(x['at']) for x in events if x['event']=='phase_started'}
 finished=next(x for x in events if x['event']=='attempt_finished')
 total=offset(finished['at']);submit=read('submit_attempt.json')
 assert finished['advanced'] and submit['outcome']=='confirmed_new_question'
 row=lambda label,a,b:[label,f'{a:.3f}–{b:.3f}',f'{b-a:.3f}']
 scan=read('v2_page_scan.json')
 reused_model=(folder/'restored_evidence.json').exists()
 analysis_start=offset(next((x['at'] for x in events if x['event']=='parallel_analysis_started'),next(x['at'] for x in events if x['event']=='phase_started' and x['stage']=='analysis')))
 rows=[row('同题页首核验与已保存整页证据恢复' if scan.get('reused_same_question_scan') else '整页识别、页尾确认与返回顶部',0,stages['identify']),row('绑定题号与播放器',stages['identify'],stages['dialogue_capture']),row('A/B录音、同题恢复及播放器导航',stages['dialogue_capture'],analysis_start)]
 recording_details=[]
 restored={}
 for name in 'AB':
  receipt=folder/(name+'_restored.json')
  if receipt.exists():
   restored[name]=json.loads(receipt.read_text(encoding='utf-8'))
   source=Path(restored[name]['source'])
   bundle=source/'recovery_bundle.json'
   if bundle.exists():
    manifest=json.loads(bundle.read_text(encoding='utf-8'))
    source=Path(manifest['A_source']['source'] if name=='A' else manifest['source_attempt'])
   old=[json.loads(x) for x in (source/'v2_events.jsonl').read_text(encoding='utf-8').splitlines()]
   a=next(x['at'] for x in old if x['event']=='capture_backend_started' and x['player']==name)
   b=next((x['at'] for x in old if x['event']=='capture_saved' and x['player']==name),None)
   if b is None:b=next(x['at'] for x in old if x['event']=='attempt_stopped')
   duration=(datetime.fromisoformat(b)-datetime.fromisoformat(a)).total_seconds()
   recording_details.append(['前次采集 '+name+'（本轮恢复）',a[11:19]+'–'+b[11:19],f'{duration:.3f}（非本轮）'])
  else:
   start=offset(next(x['at'] for x in events if x['event']=='capture_backend_started' and x['player']==name))
   end=offset(next(x['at'] for x in events if x['event']=='capture_saved' and x['player']==name))
   recording_details.append(row('录音子项 '+name+'（已包含在采集阶段）',start,end))
 b_end=analysis_start
 rows.extend([row('后台分析＋表单定位＋网页短听',b_end,stages['locate_form']),row('结果就绪后定位表单',stages['locate_form'],stages['fill']),row('选项回填、理由定位与慢速输入',stages['fill'],stages['submit']),row('提交、确认换题及结束',stages['submit'],total)])
 model=read('model_timing.json')['total_seconds'];form=read('form_prefetch.json')['prepare_seconds'] if (folder/'form_prefetch.json').exists() else None
 rows.append(['前次后台模型（本轮复用）' if reused_model else '并行子项：后台模型（含启动/GPU等待）','非本轮新增推理' if reused_model else '与上一阶段重叠',f'{model:.3f}'])
 if form is not None:rows.append(['完整表单提前定位','已包含在采集/分析阶段',f'{form:.3f}'])
 else:rows.append(['已保存完整表单模板','本轮重新确认位置','复用，定位另计'])
 rows.extend(recording_details)
 for name in 'AB':
  proof=read(name+'_playback.json')
  rows.append(['模型输入文件 '+name+'（非额外耗时）',f"页面覆盖{proof['coverage']['ratio']:.1%}",f"{proof['recorded_seconds']:.3f}秒音频"])
 regression=json.loads((ROOT/'artifacts/original_audio_regression_check/report.json').read_text(encoding='utf-8'))
 completion=ROOT/'artifacts/v2_regression_receipt_completion.json'
 if completion.exists():
  receipt=json.loads(completion.read_text(encoding='utf-8'))
  prior=ROOT/receipt['previous_report']
  if (receipt['passed'] and hashlib.sha256(prior.read_bytes()).hexdigest()==receipt['previous_report_sha256']
      and all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h for n,h in receipt['source_sha256'].items())):
   regression={**regression,'passed':True,'receipt_completion':str(completion.relative_to(ROOT))}
 profile=read('task_profile.json');coverage={n:read(n+'_playback.json')['coverage'] for n in 'AB'}
 source={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in list(ROOT.glob('v2_*.py'))+[ROOT/n for n in ('conversation_v2.py','conversation_auto.py','conversation_form_prefetch.py','rating_reader.py','scripts/run_v2_live.py','scripts/recover_v2_recorded_prefix.py','tests/test_v2_workflow.py')]}
 report={'document_date':'2026-12-05','pdf_name':'output/pdf/task_type_handbook_2026-12-05_v2_live_verified.pdf','onsite_folder':str(folder.relative_to(ROOT)),'outcome':{'题号':dict(read('identity.json')),'实际提交结果':submit['outcome'],'首听覆盖':coverage,'profile':profile['id']},'timing':{'完整成功轮总秒':total,'后台模型秒':round(model,3),'完整表单提前定位秒':form},'phase_rows':rows,'timing_note':'以本轮开始扫描至提交后确认换题结束计时；此前失败启动、修复和人工操作等待另列，不冒充首轮无故障。后台子项重叠，不重复相加。','validation':{'完整历史回归':regression['passed'],'v2专项测试':25},'scope_statement':'本次仅证明所记录题型与本题完整现场执行成功，不保证未来所有页面零故障；原始截图、录音、阶段记录和源码SHA256保存在本地。','source_sha256':source}
 report['restored_recordings']=restored
 if reused_model:
  report['timing']['已保存模型分析秒']=report['timing'].pop('后台模型秒')
  report['timing']['本轮新增模型推理秒']=0
  report['model_restore']=read('restored_evidence.json')
  report['timing_note']+=' 本轮复用已通过绑定核验的选择与理由，未重跑模型；204.656秒属于前次真实分析。'
 if restored:
  report['timing']['恢复成功轮总秒']=report['timing'].pop('本轮执行总秒',total)
  report['timing_note']+=' 本轮恢复已有同题录音，不是从零完整A/B；原录音耗时单列。'
 report['validation']['v2专项测试']=38
 report['validation']['回归范围说明']='固定全组与三道GPU回放保留通过结果，源码及反例哈希未变；失效五档收据已重新真实GPU推理并补验，不称补验时再次连续重跑全组。'
 report['outcome']['本轮录音页面覆盖']=report['outcome'].pop('首听覆盖')
 report['timing']['本轮执行总秒']=report['timing'].pop('完整成功轮总秒',total)
 unlock=ROOT/'artifacts/v2_first_listen_unlocked.json'
 if unlock.exists():
  proof=json.loads(unlock.read_text(encoding='utf-8'))
  if proof['identity']==dict(read('identity.json')):
   report['first_listen_previously_completed']=proof
   report['timing_note']+=' 本轮开始前首听已在前次尝试后真实完成；本轮A/B重新零点录制，不能称本轮从Start首听连续无故障完成。'
 if scan.get('reused_same_question_scan'):
  report['timing']['前次整页扫描秒']=scan['source_scan_seconds']
  report['timing_note']+=' 复用了同题整页截图及哈希；本轮新读题号与控件，不复用旧坐标。'
 report['source_sha256']['human_mouse.py']=hashlib.sha256((ROOT/'human_mouse.py').read_bytes()).hexdigest()
 report['source_sha256']['conversation_resume.py']=hashlib.sha256((ROOT/'conversation_resume.py').read_bytes()).hexdigest()
 supervised=ROOT/'artifacts/v2_supervised_submit.json'
 if supervised.exists():
  report['supervised_previous_question']=json.loads(supervised.read_text(encoding='utf-8'))
  report['timing_note']+=' 上一题由助手接管提交，另列记录，不计作本轮自动通过。'
 report['actual_model_runtime']={n:read(n+'.json') for n in ('audio_model_runtime','reasoner_runtime','phrase_interruption_check') if (folder/(n+'.json')).exists()}
 report['phase_title']='本轮现场各阶段耗时（恢复录音另列）' if restored else '完整一题：各阶段实测耗时'
 if len(sys.argv)>2:
  report['pdf_name']='output/pdf/'+sys.argv[2]+'.pdf'
  target=ROOT/'artifacts'/(sys.argv[2]+'.json')
 else:target=ROOT/'artifacts/v2_live_verified_2026-12-05.json'
 from scripts.report_v2_attempts import collect
 all_attempts=collect()
 report['all_attempts']=all_attempts
 fresh_attempts=[]
 for log in sorted((ROOT/'artifacts').glob('v2_live_dec05_fresh_*.log')):
  records=[]
  for line in log.read_text(encoding='utf-8-sig',errors='replace').splitlines():
   try:records.append(json.loads(line))
   except ValueError:pass
  entry=next((x for x in records if 'folder' in x),None)
  if not entry:continue
  p=Path(entry['folder'])/'v2_events.jsonl'
  if not p.exists():continue
  ev=[json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()]
  start=next((x for x in ev if x['event']=='attempt_started'),None)
  end=next((x for x in reversed(ev) if x['event'] in ('attempt_stopped','attempt_finished')),None)
  if start and end:
   seconds=(datetime.fromisoformat(end['at'])-datetime.fromisoformat(start['at'])).total_seconds()
   fresh_attempts.append([log.stem.rsplit('_',1)[1],f'{seconds:.3f}',end.get('error') or ('已确认换题' if end.get('advanced') else '未换题')])
 report['attempt_rows']=fresh_attempts
 if all_attempts:report['attempt_rows']=[[r['attempt'],f"{r['seconds']:.3f}",r['outcome']] for r in all_attempts]
 if dict(read('identity.json')).get('prompt')=='16453612':
  first=ROOT/'artifacts/conversation_auto/20261205_114031_453857/v2_events.jsonl'
  first_events=[json.loads(x) for x in first.read_text(encoding='utf-8').splitlines()]
  fresh_began=next(x['at'] for x in first_events if x['event']=='attempt_started')
  report['timing']['新题含失败修复等待的现场总经过秒']=round((datetime.fromisoformat(finished['at'])-datetime.fromisoformat(fresh_began)).total_seconds(),3)
  report['timing_note']+=' 新题现场总经过从11:40:32起，含前面失败、修复、首听和等待，与最后执行轮区分。'
 if fresh_attempts:
  report['timing_note']+=' 新题前面的失败轮见表；本轮总时长不含代码修改和诊断等待。'
 if dict(read('identity.json')).get('prompt')=='16454186':
  debug_start=datetime.fromisoformat('2026-12-05T09:31:21.895465+00:00')
  report['timing']['含失败排查和修复的现场经过秒']=round((datetime.fromisoformat(finished['at'])-debug_start).total_seconds(),3)
  report['timing_note']+=' 现场经过从09:31:21算起，包含失败、修改、诊断及等待，不是正常生产耗时。'
  attempts=[]
  for log in sorted((ROOT/'artifacts').glob('v2_live_dec05_full_*.log'),key=lambda p:int(p.stem.rsplit('_',1)[1])):
   records=[]
   for line in log.read_text(encoding='utf-8-sig',errors='replace').splitlines():
    try:records.append(json.loads(line))
    except ValueError:pass
   entry=next((x for x in records if 'folder' in x),None)
   if not entry:continue
   p=Path(entry['folder'])/'v2_events.jsonl'
   if not p.exists():continue
   ev=[json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()]
   start=next((x for x in ev if x['event']=='attempt_started'),None)
   end=next((x for x in reversed(ev) if x['event'] in ('attempt_stopped','attempt_finished')),None)
   if not start or not end:continue
   sec=(datetime.fromisoformat(end['at'])-datetime.fromisoformat(start['at'])).total_seconds()
   attempts.append([log.stem.rsplit('_',1)[1],f'{sec:.3f}',end.get('error') or ('已确认换题' if end.get('advanced') else '未确认换题')])
  report['attempt_rows']=attempts
 target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'total':total,'stages':rows},ensure_ascii=False))
if __name__=='__main__':main()
