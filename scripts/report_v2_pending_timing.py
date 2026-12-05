"""Report an incomplete field test honestly; no invented fill/submit timings."""
import hashlib,json,sys
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.report_v2_attempts import collect

def main():
 folder=ROOT/'artifacts/conversation_auto/20261205_121021_065723'
 read=lambda n:json.loads((folder/n).read_text(encoding='utf-8'))
 events=[json.loads(x) for x in (folder/'v2_events.jsonl').read_text(encoding='utf-8').splitlines()]
 begin=datetime.fromisoformat(next(e['at'] for e in events if e['event']=='attempt_started'))
 offset=lambda e:round((datetime.fromisoformat(e['at'])-begin).total_seconds(),3)
 end=next(e for e in reversed(events) if e['event']=='attempt_stopped')
 phases={e['stage']:offset(e) for e in events if e['event']=='phase_started'}
 model_event=next(e for e in events if e['event']=='parallel_analysis_started');model_start=offset(model_event)
 model=read('model_timing.json')['total_seconds'];form=read('form_prefetch.json')['prepare_seconds']
 rows=[['新鲜题号核验＋同题整页证据恢复',f"0–{phases['identify']:.3f}",f"{phases['identify']:.3f}"],
       ['绑定题号和播放器',f"{phases['identify']:.3f}–{phases['dialogue_capture']:.3f}",f"{phases['dialogue_capture']-phases['identify']:.3f}"],
       ['播放器导航＋新录A/B',f"{phases['dialogue_capture']:.3f}–{model_start:.3f}",f"{model_start-phases['dialogue_capture']:.3f}"],
       ['GPU分析＋表单定位＋网页短听（重叠）',f"{model_start:.3f}–{offset(end):.3f}",f"{offset(end)-model_start:.3f}"],
       ['模型子项：E2B、断句线索、文字比较', '包含于上一行',f'{model:.3f}'],
       ['完整表单定位（与模型重叠）','并行子项',f'{form:.3f}']]
 for name in 'AB':
  a=next(e for e in events if e['event']=='capture_backend_started' and e['player']==name)
  b=next(e for e in events if e['event']=='capture_saved' and e['player']==name)
  p=read(name+'_playback.json')
  rows.append([name+'采集子项（包含于采集阶段）',f'{offset(a):.3f}–{offset(b):.3f}',f'{offset(b)-offset(a):.3f}'])
  rows.append([name+'实际输入文件（非额外耗时）',f"播放器区间 {p['coverage']['start']}–{p['coverage']['end']} / {p['expected_seconds']}，{p['coverage']['ratio']:.1%}",f"{p['recorded_seconds']:.3f}秒音频"])
 rows.extend([['选择与理由回填','未进入','未执行'],['Submit及换题确认','未进入','未执行']])
 diagnostic=ROOT/'artifacts/v2_explicit_e4b_diagnostic_20261205/explicit_diagnostic_receipt.json'
 diag=json.loads(diagnostic.read_text(encoding='utf-8'))
 rows.append(['明确启用的一次E4B换序离线诊断','在停止后另行执行，非默认门槛',f"{diag['seconds']:.3f}"])
 now=datetime.now(timezone.utc)
 first=datetime.fromisoformat('2026-12-05T11:40:32.438302+00:00')
 completion=json.loads((ROOT/'artifacts/v2_regression_receipt_completion.json').read_text(encoding='utf-8'))
 attempts=collect();previous=json.loads((ROOT/'artifacts/v2_supervised_submit.json').read_text(encoding='utf-8'))
 files=list(ROOT.glob('v2_*.py'))+[ROOT/n for n in ('conversation_v2.py','conversation_auto.py','conversation_form_prefetch.py','conversation_resume.py','rating_reader.py','human_mouse.py','scripts/run_v2_live.py','tests/test_v2_workflow.py')]
 report={'document_date':'2026-12-05','pdf_name':'output/pdf/task_type_handbook_2026-12-05_v2_field_test_pending.pdf',
  'onsite_folder':str(folder.relative_to(ROOT)),'outcome':{'当前新题':dict(read('identity.json')),'实际状态':'录音、表单通过；模型顺序冲突，未回填、未提交','自动端到端通过':False},
  'timing':{'本轮启动至保留停止秒':offset(end),'后台模型秒':model,'并行表单定位秒':form,'另行E4B诊断秒':diag['seconds'],
    '新题截至报告生成现场总经过秒':round((now-first).total_seconds(),3),'统计截至UTC':now.isoformat()},
  'phase_title':'当前题各阶段实测：已完成与未执行', 'phase_rows':rows,
  'timing_note':'本轮开始前首听已由网页完成；重新零点录制A/B，复用同题整页截图但新读题号和控件。阶段主行可相加；模型、表单和采集子项不重复相加。停止原因是模型换序不一致，不是录音静音。现场总经过含此前失败、修改、诊断和等待，不能当正常生产速度。',
  'supervised_previous_question':previous,'all_attempts':attempts,
  'attempt_rows':[[r['attempt'],f"{r['seconds']:.3f}",r['outcome']] for r in attempts],
  'validation':{'固定测试与历史GPU回放加失效收据补验':completion['passed'],'v2专项测试':38,'本题自动端到端':False,
   '说明':'冻结源码全组及三道GPU回放已通过；五档题旧收据失效后已真实GPU重推并补验，补验未再次连续重跑全组。'},
  'scope_statement':'尚未完成本题自动提交。E2B笔记＋Qwen换序比较及显式E4B换序诊断均未形成一致偏好；保留本题，等待实际听感。不能为了跑通默认平局、忽略顺序冲突或宣称所有同类题已无故障。',
  'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
 reasoner=read('overall_delivery_review.json');phrase=read('phrase_interruption_check.json')
 phrase_seconds=sum(c.get('seconds',0) for c in phrase.get('candidates',{}).values())
 report['model_rows']=[['页首、题型、表单、按钮、计时','PP-OCRv4检测/识别；局部读数独立读取','CUDA / ONNXRuntime 1.23.2','含在识别、导航阶段；纯OCR未单独汇总'],
  ['当题A/B分段听感笔记','Gemma-4 E2B，6段','cuda:0 / bfloat16','含在215.704秒模型墙钟；未单独拆计'],
  ['短语中断线索（不作偏好票）','AnyAudio-Judge 7B','CUDA',f'{phrase_seconds:.3f}秒调用（不含加载；已包含在模型总时长）'],
  ['整体比较、换序、事实核对','Qwen2.5 14B，8192上下文','模型完全驻留GPU',f"模块记录{reasoner.get('elapsed_seconds',0):.3f}秒；未形成一致选择"],
  ['仅本题显式离线换序诊断','Gemma-4 E4B','cuda:0；音频原BF16，KV存主机RAM',f"{diag['seconds']:.3f}秒，仍有位置偏差"]]
 out=ROOT/'artifacts/v2_field_test_pending_2026-12-05.json';out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(report['timing'],ensure_ascii=False));print(out)
if __name__=='__main__':main()
