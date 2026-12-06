"""Measured clean run, distinct from the previous question and recovery."""
from pathlib import Path
from datetime import datetime
import json,hashlib
ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'artifacts/conversation_auto/20261206_104056_466427'
START='2026-12-06T10:40:56.181+00:00'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def lines(p):return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def diff(a,b):return (datetime.fromisoformat(b)-datetime.fromisoformat(a)).total_seconds()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
events=lines(FOLDER/'v2_events.jsonl');statuses=lines(FOLDER/'events.jsonl')
def ev(name):return next(r for r in events if r.get('event')==name)
done=ev('rationale_input_completed');identity=ev('start_listening_pressed')['identity']
assert identity=={'prompt':'16453709','run':'35387'}
assert not any(r.get('event') in ('attempt_stopped','submit_clicked') for r in events if r['at']<=done['at'])
assert len([r for r in events if r.get('event')=='capture_saved'])==2
assert len([r for r in events if r.get('event')=='start_listening_pressed'])==1
assert not (FOLDER/'restored_evidence.json').exists()
review=read(FOLDER/'overall_delivery_review.json');audio={n:read(FOLDER/(n+'_playback.json')) for n in 'AB'}
assert all(audio[n]['complete_playback_observed'] and audio[n]['coverage']['ratio']==1 for n in 'AB')
assert review['comparison_count']==1 and review['order']==['A','B'] and not review['swap_check_performed']
typing=next(r['at'] for r in statuses if '正在慢速填写' in r.get('status',''))
model=read(FOLDER/'model_timing.json');joint=read(FOLDER/'joint_audio_observations.json');qwen=read(FOLDER/'v2_single_response.json')
capture_end=max(r['at'] for r in events if r.get('event')=='capture_saved')
fill=next(r['at'] for r in events if r.get('event')=='phase_started' and r.get('stage')=='fill')
times={'recognition':ev('fast_start_structure_bound')['seconds'],
 'gui_to_start_click':diff(START,ev('start_listening_pressed')['at']),
 'gui_to_playing_observed':diff(START,ev('start_gate_response_observed')['at']),
 'gui_to_capture_end':diff(START,capture_end),'background_analysis':model['total_seconds'],
 'result_to_fill':diff(ev('result_handoff')['at'],fill),'fill_until_complete':diff(fill,done['at']),
 'physical_typing':diff(typing,done['at']),'total_to_filled':diff(START,done['at'])}
finished=ev('attempt_finished')
times['filled_then_waiting_for_stop']=diff(done['at'],finished['at'])
times['total_until_manual_stop']=diff(START,finished['at'])
for n in 'AB':
 a=next(r['at'] for r in events if r.get('event')=='capture_backend_started' and r.get('player')==n)
 b=next(r['at'] for r in events if r.get('event')=='capture_saved' and r.get('player')==n)
 times[n+'_capture_backend']=diff(a,b)
snapshot=read(FOLDER/'clean_run_source_snapshot.json');assert all(sha(ROOT/n)==h for n,h in snapshot.items())
old=read(ROOT/'artifacts/dec06_new_question_no_submit_report.json')
reg=read(ROOT/'artifacts/dec06_natural_typing_final_acceptance.json')
reglog=ROOT/'artifacts/dec06_natural_typing_evidence_revalidation_verified.log'
last=json.loads(reglog.read_text(encoding='utf-8-sig').strip().splitlines()[-1])
assert last.get('passed') and last['elapsed_seconds']==reg['elapsed_seconds'] and reg['state']=='passed'
manifest=read(Path('D:/Dev/autohelper/backups/v2_baseline_20261204_222112/manifest.json'))
changed=[p for p,v in manifest['files'].items() if sha(Path('D:/Dev/autohelper')/p)!=v['sha256']];assert not changed
report={'date':'2026-12-06','identity':identity,'folder':str(FOLDER.relative_to(ROOT)),'start':START,'filled_at':done['at'],
 'fresh_capture_and_model_run':True,'resumed':False,'submitted':False,'choice':review['choice'],'text':review['text'],
 'seconds':times,'recording':{n:{k:audio[n][k] for k in ('expected_seconds','recorded_seconds','coverage','complete_playback_observed','audio_sha256')} for n in 'AB'},
 'audio_generation_count':joint['audio_generation_count'],'comparison_count':review['comparison_count'],
 'audio_load_seconds':joint['load_seconds'],'audio_generation_seconds':joint['inference_seconds'],
 'text_api_seconds':qwen['total_duration']/1e9,'text_model_load_seconds':qwen['load_duration']/1e9,
 'typing_characters':done['characters'],'typing_characters_per_second':done['characters']/times['physical_typing'],
 'old_typing_characters':167,'old_typing_seconds':old['seconds']['physical_typing'],
 'platform_reassigned_on_refresh':True,'old_question':old['question'],'same_question_rerun':False,
 'old_report':'artifacts/dec06_new_question_no_submit_report.json','old_snapshot':'artifacts/dec06_before_clean_rerun.jpg',
 'source_sha256':snapshot,'unit_tests_passed':106,'full_regression_passed':False,'final_composite_acceptance_passed':True,
 'full_regression_seconds':reg['elapsed_seconds'],'acceptance_scope':reg['scope'],
 'auxiliary_revalidation_seconds':reg['auxiliary_revalidation_seconds'],
 'original_files_checked':len(manifest['files']),'original_changed':changed,
 'recorded_warnings':[r for r in events if r.get('error') or r.get('event') in ('timer_outlier_rechecked','prefetch_geometry_rejected_after_navigation','result_form_navigation')]}
dump(ROOT/'artifacts/dec06_clean_fresh_run_report.json',report)
md=f'''# V2 自然输入与独立新题全流程（2026-12-06）

## 实际结果

题号{identity['prompt']} / {identity['run']}，从Start与A/B零点开始，全新录音、全新音频观察和文字比较，最终选择{review['choice']}，理由{done['characters']}字符已填入，未点击Submit。没有恢复、没有复用旧录音或结果，没有中途停止。正式计时从按助手开始到输入完成：{times['total_to_filled']:.3f}秒，即{int(times['total_to_filled']//60)}分{times['total_to_filled']%60:.1f}秒。不含此前代码修改与之后离线回归时间。

用户要求重做前一题，旧题16454615的选择、理由、截图、录音及22分钟日志已完整保留。但网页刷新后平台重新分配为16453709，音频也不同，因此本轮必须记为独立新题，不能称同一道音频的重测。刷新前备份为artifacts/dec06_before_clean_rerun.jpg。

## 每阶段实测

| 阶段 | 秒数 |
|---|---|
| 结构识别 | {times['recognition']:.3f} |
| 点开始→Start实际点击 | {times['gui_to_start_click']:.3f} |
| 点开始→观察到播放状态 | {times['gui_to_playing_observed']:.3f} |
| A录音后台范围（含启动缓冲） | {times['A_capture_backend']:.3f} |
| B录音后台范围 | {times['B_capture_backend']:.3f} |
| 开始→A/B全部保存 | {times['gui_to_capture_end']:.3f} |
| 后台分析包装时间 | {times['background_analysis']:.3f} |
| 结果就绪→进入回填 | {times['result_to_fill']:.3f} |
| 回填阶段直到完成 | {times['fill_until_complete']:.3f} |
| 其中物理逐字输入 | {times['physical_typing']:.3f} |
| 开始→填写完成合计 | {times['total_to_filled']:.3f} |
| 填完后等待查看／停止 | {times['filled_then_waiting_for_stop']:.3f} |
| 开始→助手实际停止 | {times['total_until_manual_stop']:.3f} |

A页面{audio['A']['expected_seconds']}秒，文件{audio['A']['recorded_seconds']:.2f}秒；B页面{audio['B']['expected_seconds']}秒，文件{audio['B']['recorded_seconds']:.2f}秒。两段页面计时覆盖均100%，B自动接播，不主动点Play B。录音按实际长度结束，27秒仅编码分块上限，所有分块均分析。

最终截图中A约0:18、B约0:09，是分析期间网页短听后的暂停位置，不是首听只听了这些秒数；首听完整覆盖0→83和0→73，有录音与Heard in full／100%状态证据。分析短听不重录整题，不替代完整录音。

界面最终约342秒包含输入完成后约34秒等待人工查看／停止，也与GUI请求开始和引擎实际启动的计时起点略有差异。不能隐藏这段时间：到填写完成5分9.5秒，到助手实际停止约5分43.4秒；后者不是仍在输入或分析。

后台分析与实际完整表单核验并行，不能把重叠时长重复相加。音频模型GPU内部加载{joint['load_seconds']:.3f}秒、生成{joint['inference_seconds']:.3f}秒；文字API {qwen['total_duration']/1e9:.3f}秒，其中加载{qwen['load_duration']/1e9:.3f}秒。Gemma-4 E2B与Qwen2.5 14B模型和音频精度未改，固定A先B后一次比较，无BA换序。没有同时运行本助手离线回归争抢GPU；冷加载与网页响应仍计入实测。

## 输入为什么变快

旧V2每字额外3次0.12秒补发松键，167字仅这一项约60秒，叠加旧字符停顿后实测133.442秒。新V2仍逐字发送原子按下／松开，不用剪贴板；补发缩为1次0.008秒，字符约0.08～0.18秒，词间、逗号和句尾保留自然停顿。每字仍检查停止、焦点、窗口与人工接管，正常原版默认节奏不变。

本轮{done['characters']}字实测{times['physical_typing']:.3f}秒，约{done['characters']/times['physical_typing']:.2f}字符／秒；旧167字133.442秒，约1.25字符／秒。两个题的理由长度不同，应按字符速度对照，不能把总题时长差都归功于输入。

## 上次22分钟是什么

前一题首次启动至最终恢复填写1318.239秒，含三次真实故障、修复与重启。其中四轮运行合计559.784秒，排错和重启间隙758.456秒。本轮是修复后的独立完整运行，不能拿旧恢复段177.932秒冒充正常全流程，也不能声称对同一题做了严格A/B性能实验。

实际理由：

'''+review['text']+'''

## 检查、故障记忆与边界

本轮没有attempt_stopped或实际submit_clicked。表单导航和计时重读等非致命记录仍保存于机器报告，不因为最终填完就删掉。此前已登记空白按钮误框、悬停OCR丢字、选中后页面移动与手形光标放大轮廓；对应真实截图及否定条件已加入回归。恢复入口仍有十多秒核验和表单导航开销；本轮未证明所有题型都快、所有声音判断都准确。

显示仍有一处未修：等待手动提交时，助手可能仍显示“理由尚待补全”；实际网页已有89字符与完成勾号，输入完成事件也已记录。本轮以真实网页为准，不把旧状态提示当成理由未输入，也不声称状态文案已修好。

102项V2流程专项及4项证据审计测试通过，共106项。本轮现场完成后才运行共用回归，避免干扰计时；原版871文件逐一核验不变。一次提前启动的回归为避免争抢资源主动中止，记录在artifacts/dec06_typing_regression_interruption.json，不算通过，也不把它当线上故障。正常V2启动器自动提交设置未改，本次仅由--conversation-test停在提交前。

共用运行的618项固定检查（6项既定跳过）和三道历史表单回放均通过；原始整套报告因五档旧音频证据绑定了输入文件SHA而报失败，完整保留为artifacts/dec06_natural_typing_failed_full_report.json。音频模型／评分代码没有变。补验只允许精确撤销本次两个可选输入接口后还原旧SHA，并同时核验所有题号、录音、模型与其他源码相同；任何额外源码变化均拒绝。生产结果加载器仍严格核验，没有修改旧结果绑定或伪造新推理。检查器自身这项审计变化也经精确逆变换SHA验证。

因此随后只重跑失败的辅助证据核验，已通过，形成复合验收；未重复运行已通过且生产源码未变的618项检查。不能把补验说成另一轮完整套件通过。最终复合报告为artifacts/dec06_natural_typing_final_acceptance.json，补验日志为artifacts/dec06_natural_typing_evidence_revalidation_verified.log。

机器报告：artifacts/dec06_clean_fresh_run_report.json。现场目录：artifacts/conversation_auto/20261206_104056_466427。最终截图：artifacts/dec06_clean_fresh_filled_no_submit.jpg。完整回归日志：artifacts/dec06_natural_typing_original_regressions_final.log。
'''
md+=f"\n固定检查与三回放所在整套运行：{reg['elapsed_seconds']:.2f}秒；随后辅助证据补验{reg['auxiliary_revalidation_seconds']:.3f}秒通过。最终复合验收通过，原始失败报告保留；这些均不是题目处理时间。\n"
doc=ROOT/'docs/task_type_handbook/v2_runtime/CLEAN_FRESH_NATURAL_TYPING_2026-12-06.md';doc.write_text(md,encoding='utf-8')
latest=read(ROOT/'docs/task_type_handbook/v2_runtime/LATEST_RUN.json')
latest.update(state='fresh_new_question_completed_to_fill_without_recovery_not_submitted',question=identity,last_online_attempt=str(FOLDER.relative_to(ROOT)),
 fresh_new_question_end_to_end_passed=False,fresh_new_question_through_fill_passed=True,actual_submitted_choice=None,current_choice=review['choice'],current_question_submitted=False,
 unit_tests_passed=106,full_original_regression_passed=False,final_composite_acceptance_passed=True,
 full_original_regression_seconds=reg['elapsed_seconds'],latest_full_regression_log='artifacts/dec06_natural_typing_original_regressions_final.log',
 latest_auxiliary_revalidation_log=str(reglog.relative_to(ROOT)),final_acceptance_report='artifacts/dec06_natural_typing_final_acceptance.json',
 today_report=str(doc.relative_to(ROOT)),today_final_report='artifacts/dec06_clean_fresh_run_report.json',source_sha256=snapshot,
 next_action='User inspection only. No Submit or next-question operation authorized.',original_baseline_changed=changed)
latest.update(latest_entry_and_decision_online_verified=True,repaired_online_verified=True,
 repaired_online_scope='fresh recording and inference through filled form only; Submit intentionally withheld',
 gui_start_to_playing_observed_seconds=times['gui_to_playing_observed'],live_start_under_ten_seconds_verified=True,
 recognition_live_seconds=times['recognition'],normal_auto_submit_preserved=True,
 current_model_seconds={'background_wrapper':model['total_seconds'],'audio_internal':joint['elapsed_seconds'],
                       'audio_load':joint['load_seconds'],'audio_generation':joint['inference_seconds'],'text_api':qwen['total_duration']/1e9},
 candidate_quality_status='Fresh production pipeline executed online through fill; independent preference accuracy not measured.',
 latest_candidate_quality='Current fresh recording and one fixed A/B comparison selected B and filled. No independent human accuracy claim.')
latest.pop('gui_start_to_actual_first_progress_seconds',None)
latest.pop('last_fresh_model_internal_seconds',None)
dump(ROOT/'docs/task_type_handbook/v2_runtime/LATEST_RUN.json',latest)
print(json.dumps({'seconds':times,'choice':review['choice'],'characters':done['characters'],'report':str(doc.relative_to(ROOT))},ensure_ascii=False))
