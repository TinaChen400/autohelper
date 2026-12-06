"""Record the real new-question attempt and every recovery separately."""
from pathlib import Path
from datetime import datetime
import json,hashlib
ROOT=Path(__file__).resolve().parents[1]
NAMES=['20261206_101132_312022','20261206_102106_919200','20261206_102628_484409','20261206_103032_471942']
STARTS=['2026-12-06T10:11:32.072+00:00','2026-12-06T10:21:06.779+00:00','2026-12-06T10:26:28.328+00:00','2026-12-06T10:30:32.379+00:00']
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def lines(p):return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def seconds(a,b):return (datetime.fromisoformat(b)-datetime.fromisoformat(a)).total_seconds()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
folders=[ROOT/'artifacts/conversation_auto'/n for n in NAMES]
events=[lines(p/'v2_events.jsonl') for p in folders]
def ev(i,n):return next(x for x in events[i] if x.get('event')==n)
completed=ev(3,'rationale_input_completed')
attempts=[]
for i,rows in enumerate(events):
 stop=next((r for r in rows if r.get('event')=='attempt_stopped'),None)
 end=stop or completed
 active=[r for r in rows if r['at']<=end['at']]
 assert not any(r.get('event')=='submit_clicked' for r in active),'Unexpected live submit'
 attempts.append({'folder':str(folders[i].relative_to(ROOT)),'gui_start':STARTS[i],'end':end['at'],
   'seconds':seconds(STARTS[i],end['at']),'error':stop.get('error') if stop else None,
   'capture_count':sum(r.get('event')=='capture_saved' for r in active),'live_submit_count':0})
virtual=[r for r in events[0] if r.get('event')=='submit_clicked' and r['at']>attempts[0]['end']]
dump(folders[0]/'offline_trace_separation.json',{'original_log_preserved':True,'live_attempt_ended':attempts[0]['end'],
 'post_stop_virtual_replay_records':virtual,'source':'artifacts/dec06_newform_replay and artifacts/dec06_six_forms_after_hover',
 'desktop_input_sent':False,'future_replay_output_isolated':True})
review=read(folders[0]/'overall_delivery_review.json');text=review['text']
assert review['choice']=='A'
audio={n:read(folders[0]/(n+'_playback.json')) for n in 'AB'}
for p in folders[1:]:
 assert read(p/'overall_delivery_review.json')['text']==text
 assert read(p/'conversation_review.json')['audio_sha256']==read(folders[0]/'conversation_review.json')['audio_sha256']
main=events[0];engine=ev(0,'attempt_started')['at']
typing=next(x for x in lines(folders[3]/'events.jsonl') if '正在慢速填写' in x.get('status',''))['at']
model=read(folders[0]/'model_timing.json');joint=read(folders[0]/'joint_audio_observations.json');qwen=read(folders[0]/'v2_single_response.json')
times={'recognition_engine_to_capture_phase':seconds(engine,ev(0,'phase_started')['at']),
 'gui_to_start_click':seconds(STARTS[0],ev(0,'start_listening_pressed')['at']),
 'gui_to_playing_observed':seconds(STARTS[0],ev(0,'start_gate_response_observed')['at']),
 'first_attempt_until_failure':attempts[0]['seconds'],
 'background_analysis':model['total_seconds'],
 'result_to_fill':seconds(ev(0,'result_handoff')['at'],next(r['at'] for r in main if r.get('event')=='phase_started' and r.get('stage')=='fill')),
 'final_recovery_until_filled':attempts[3]['seconds'],
 'physical_typing':seconds(typing,completed['at']),
 'whole_session_until_filled_including_debugging':seconds(STARTS[0],completed['at'])}
times['active_attempts_sum']=sum(a['seconds'] for a in attempts)
times['debug_and_relaunch_gaps']=times['whole_session_until_filled_including_debugging']-times['active_attempts_sum']
scan=ev(0,'fast_start_structure_bound');times['recognition']=scan['seconds']
for n in 'AB':
 begun=next(r['at'] for r in main if r.get('event')=='capture_backend_started' and r.get('player')==n)
 ended=next(r['at'] for r in main if r.get('event')=='capture_saved' and r.get('player')==n)
 times[n+'_capture_backend_wall']=seconds(begun,ended)
reg=read(ROOT/'artifacts/original_audio_regression_check/report.json')
last=json.loads((ROOT/'artifacts/dec06_final_hover_layout_original_regressions.log').read_text(encoding='utf-8-sig').strip().splitlines()[-1])
assert last.get('passed') and last['elapsed_seconds']==reg['elapsed_seconds'] and reg['state']=='passed'
manifest=read(Path('D:/Dev/autohelper/backups/v2_baseline_20261204_222112/manifest.json'))
changed=[p for p,v in manifest['files'].items() if sha(Path('D:/Dev/autohelper')/p)!=v['sha256']];assert not changed
report={'date':'2026-12-06','question':{'prompt':'16454615','run':'35387'},'choice':'A','text':text,'submitted':False,
 'filled_after_recovery':True,'fresh_uninterrupted_acceptance':False,'attempts':attempts,'seconds':times,
 'recorded_seconds':{n:audio[n]['recorded_seconds'] for n in 'AB'},'coverage':{n:audio[n]['coverage'] for n in 'AB'},
 'one_start_click':sum(r.get('event')=='start_listening_pressed' for r in main)==1,
 'B_autoplay_without_button':ev(0,'first_listen_autoplay_adopted'),
 'audio_model_load_seconds':joint['load_seconds'],'audio_generation_seconds':joint['inference_seconds'],
 'text_api_seconds':qwen['total_duration']/1e9,'text_load_seconds':qwen['load_duration']/1e9,
 'unit_tests':98,'regression_passed':True,'regression_seconds':reg['elapsed_seconds'],
 'original_files_checked':len(manifest['files']),'original_changed':changed,
 'post_stop_virtual_submit_records_not_live':virtual,
 'source_sha256':{p:sha(ROOT/p) for p in ['v2_fill.py','v2_selection.py','conversation_v2.py','v2_fast_start.py','v2_single_comparison.py']}}
dump(ROOT/'artifacts/dec06_new_question_no_submit_report.json',report)
md=f'''# V2 新题现场测试：回填后停留（2026-12-06）

当前题16454615 / 35387，选择A，理由已填入，未点击Submit。按用户本次要求停止在提交前；正常启动器仍保留自动提交。本轮首次从新题零点开始，后发生三次现场停止，最终恢复填写成功，不能称新题连续无故障通过。

## 实际时间，不能只报最后一次恢复

| 阶段 | 秒数 |
|---|---|
| 结构识别 | {times['recognition']:.3f} |
| 点助手开始→实际Start点击 | {times['gui_to_start_click']:.3f} |
| 点助手开始→观察到播放状态 | {times['gui_to_playing_observed']:.3f} |
| A录音后台范围（含前置启动） | {times['A_capture_backend_wall']:.3f} |
| B录音后台范围 | {times['B_capture_backend_wall']:.3f} |
| 后台分析（含启动和GPU交接） | {times['background_analysis']:.3f} |
| 结果就绪→进入回填 | {times['result_to_fill']:.3f} |
| 首次新题运行→失败停止 | {times['first_attempt_until_failure']:.3f} |
| 最后一次恢复→理由填完 | {times['final_recovery_until_filled']:.3f} |
| 最后一次物理慢速输入 | {times['physical_typing']:.3f} |
| 首次开始→最终填完，含全部调试间隙 | {times['whole_session_until_filled_including_debugging']:.3f} |
| 四轮实际运行合计（不是正常一题耗时） | {times['active_attempts_sum']:.3f} |
| 现场修复、回归与重启间隙 | {times['debug_and_relaunch_gaps']:.3f} |

A实际文件{audio['A']['recorded_seconds']:.2f}秒，B实际文件{audio['B']['recorded_seconds']:.2f}秒，页面计时覆盖均100%。首听仅一次Start，B从零点自动交接，未点Play B。恢复阶段没有新录音、没有重新比较模型，题号、音频哈希与选择理由逐次核验。

后台分析在B保存后即启动，表单核验并行；界面显示分析阶段晚于实际子进程启动，不按界面文字误算。音频子进程65.218秒；音频模型内部加载{joint['load_seconds']:.3f}秒、生成{joint['inference_seconds']:.3f}秒；文字API {qwen['total_duration']/1e9:.3f}秒，其中加载{qwen['load_duration']/1e9:.3f}秒。固定A→B一次联合音频观察、一次文字比较，无换序；本题无需理由重写。OCR与模型神经推理使用GPU，不回退CPU模型。

## 每次现场停止与修复

| 运行 | 实测秒数 | 结果 |
|---|---|---|
'''
for i,a in enumerate(attempts):md+=f"| {'首次新题' if i==0 else '恢复'+str(i)} / {NAMES[i]} | {a['seconds']:.3f} | {a['error'] or '理由已填，按本次要求不提交'} |\n"
md+='''
1. 空白A按钮的文字轮廓被误当外框，选项状态不明。V2改为核验真实四边外框与另外两个以上按钮的实际高度；必须有广泛白色背景才认空白，不把未知默认成空白。
2. 点击前悬停提示干扰整页OCR，四选项读不全。表单标签与三个真实按钮像素仍匹配时沿用已识别标签；任何位置变化、多个按钮变化或空白图均拒绝复用。不为悬停反复整页识别。
3. A点击成功后页面上移约100像素，旧行绑定正确失效；整页OCR漏字又停止。改为一次实际完整评分卡局部重读。手形光标使A轮廓高度增大，蓝色比例被低估，现用真实封闭蓝色连通区域及广泛填充确认，空白蓝边仍不能算已选。

## 还有哪些问题

恢复1整页扫描26.953秒；恢复2／3复用同题已核验扫描，但仍约13.7秒。这与新题首次识别分开，不称恢复已在十秒内。结果后表单导航仍有多次下滚，尚未完全消除；理由仍偏正式且较长，慢速输入耗时仍高。本轮未调整模型评分或为了速度省略音频，不声称以后全部无故障。

实际填入：

'''+text+'''

## 证据与检查

98项V2专项通过，包括真实空白、悬停、布局变化后选中截图与否定条件。六道原表单真实GPU OCR、生产回填与虚拟输入回放通过；新题也经过原图回放，但不能替代现场通过。最终完整共用回归结果见机器报告，原版871文件不变。

离线诊断脚本首次缺Windows子进程入口保护，已修复，未操作页面。离线模拟器首次仍用文字轮廓绘制选中区域，已改用实际外框。早期模拟回放把两条虚拟submit_clicked写入首次已停止的题目日志，原日志不删改；offline_trace_separation.json逐条登记它们为停止后的虚拟输入，并有desktop_input_sent=false证明。后续模拟回放已隔离到独立virtual_inputs目录，绝不把虚拟提交当实际提交。本题网页始终没有提交。

本次完整回归日志：artifacts/dec06_final_hover_layout_original_regressions.log。机器报告：artifacts/dec06_new_question_no_submit_report.json。首次失败、每次恢复目录按上表保留。原始完成截图：artifacts/dec06_new_question_filled_no_submit.jpg。
'''
md+=f"\n完整共用回归：通过，{reg['elapsed_seconds']:.2f}秒（测试套件时间）。\n"
doc=ROOT/'docs/task_type_handbook/v2_runtime/NEW_QUESTION_NO_SUBMIT_2026-12-06.md';doc.write_text(md,encoding='utf-8')
latest=read(ROOT/'docs/task_type_handbook/v2_runtime/LATEST_RUN.json')
latest.update(state='new_question_filled_after_three_stops_not_submitted',question=report['question'],last_online_attempt=str(folders[3].relative_to(ROOT)),fresh_new_question_end_to_end_passed=False,
 actual_submitted_choice=None,current_choice='A',current_question_submitted=False,unit_tests_passed=98,full_original_regression_seconds=reg['elapsed_seconds'],full_original_regression_passed=True,
 latest_full_regression_log='artifacts/dec06_final_hover_layout_original_regressions.log',today_report=str(doc.relative_to(ROOT)),today_final_report='artifacts/dec06_new_question_no_submit_report.json',
 source_sha256=report['source_sha256'],original_baseline_changed=changed,next_action='Leave current filled question for user inspection; no Submit and no next question authorized.')
latest.pop('unstarted_question',None);dump(ROOT/'docs/task_type_handbook/v2_runtime/LATEST_RUN.json',latest)
print(json.dumps({'report':'artifacts/dec06_new_question_no_submit_report.json','seconds':times,'regression_seconds':reg['elapsed_seconds']},ensure_ascii=False))
