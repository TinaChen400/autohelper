"""Dated offline/online receipt; never touch desktop or original checkout."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/task_type_handbook/v2_runtime'
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,obj):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
sources=['v2_fast_start.py','v2_gate_guard.py','v2_autoplay.py','v2_decision_edges.py','v2_single_comparison.py','v2_rationale_repair.py','v2_preference_policy.py','v2_ready_resume.py','v2_joint_audio_notes.py']
policy=read('artifacts/dec06_preference_policy_095757/report.json')
forms=read('artifacts/dec06_preference_policy_095757/form_replays.json')
fast=read('artifacts/dec06_fast_play_cold_report.json')
controls=read('artifacts/v2_synthetic_policy_controls_20261206_095931/report.json')
chunks=read('artifacts/dec06_audio_chunk_coverage.json')
assert policy.get('passed') and len(policy['cases'])==5 and all(c['state']=='ready' for c in policy['cases'])
assert len(forms)==5 and all(c['virtual_submit_count']==1 and c['desktop_input_sent'] is False for c in forms)
assert controls['passed'] and chunks['passed'] and fast['passed']
baseline=Path('D:/Dev/autohelper/backups/v2_baseline_20261204_222112/manifest.json')
manifest=json.loads(baseline.read_text(encoding='utf-8-sig'))
changed=[p for p,v in manifest['files'].items() if not (Path('D:/Dev/autohelper')/p).exists() or sha(Path('D:/Dev/autohelper')/p)!=v['sha256']]
isolation={'files_checked':len(manifest['files']),'changed':changed,'original_root':'D:/Dev/autohelper'}
dump(ROOT/'artifacts/dec06_final_original_isolation.json',isolation)
reglog=ROOT/'artifacts/dec06_final_flow_original_regressions.log'
reg={k:v for k,v in read('artifacts/original_audio_regression_check/report.json').items() if k!='test_output'}
last=json.loads(reglog.read_text(encoding='utf-8-sig').strip().splitlines()[-1])
assert last.get('passed') and last.get('elapsed_seconds')==reg['elapsed_seconds'] and reg['state']=='passed','Final regression has not finished successfully'
assert not changed,'Original checkout baseline changed'
report={'date':'2026-12-06','branch':'codex/overall-v2-20261204','question':{'prompt':'16453790','run':'35387'},
 'actual_submission':{'choice':'Both Good','confirmed_next_question':'16454615 / 35387','next_unplayed':True,'fresh_uninterrupted_acceptance':False,'completed_after_wording_recovery':True},
 'actual_seconds':{'morning_gui_to_first_progress':9.476626,'old_play_state_recognition':27.510183,'A_capture_backend':67.247651,'B_capture_backend':55.998922,'audio_child_wall':84.766,'audio_internal':64.219,'audio_model_load':46.906,'audio_generation':16.907,'text_wrapper':26.703,'text_api':11.953,'text_model_load':8.7261791,'failed_attempt_until_stop':267.553759,'repair_and_relaunch_gap':350.677241,'successful_suffix':184.181179,'whole_retest_including_repair':803.541073,'result_to_form_geometry':29.703,'fill_phase':129.797,'physical_typing':116.962072,'submit_to_next_confirmation':8.384202},
 'recording':{'A_seconds':59.84,'B_seconds':56.03,'A_observed_coverage':0.9830508475,'B_observed_coverage':0.9795918367,'complete_playback_observed':False},
 'offline_new_choices':[{'prompt':c['identity']['prompt'],'choice':c['new_choice'],'seconds':c['seconds']} for c in policy['cases']],
 'offline_fast_start':fast,'synthetic_policy_controls':controls,'chunk_coverage':chunks,
 'form_replays':forms,'unit_tests_passed':89,'original_isolation':isolation,
 'full_regression':reg,'full_regression_log':str(reglog.relative_to(ROOT)),
 'source_sha256':{p:sha(ROOT/p) for p in sources},
 'scope':'Latest entry and choice fixes offline only. No next-question operation. Old submitted Both Good unchanged.'}
dump(ROOT/'artifacts/dec06_current_retest_and_flow.json',report)
fixture=ROOT/'tests/fixtures/dec06_v2_play_states';fixture.mkdir(parents=True,exist_ok=True)
maps={'play_ended.png':'artifacts/conversation_auto/20261206_091448_696568/v2_page_00_top.png','resume.png':'artifacts/conversation_auto/20261206_092506_794552/v2_recovery_current_top.png'}
for name,src in maps.items():shutil.copy2(ROOT/src,fixture/name)
dump(fixture/'evidence.json',{'sources':maps,'sha256':{n:sha(fixture/n) for n in maps},'original_failure':{'expected':'Resume A 0:57/0:59','local_ocr':'0:57/059','actual_control':None,'input_cancelled':True},'repair':'Use existing refine_timer_lines on original control pixels; never invent timer digits.','offline_only':True})
body='''# 整体偏好理由题 V2：全流程与本次实测（2026-12-06）

## 当前结果与范围

16453790 / 35387 已于09:28:03 UTC单次提交，09:28:11确认下一题16454615 / 35387。实际提交 Both Good。过程先在理由风格核验停止，再保留同题录音、选择和证据修复理由后恢复提交；不是新题从零连续无故障验收。下一题仍0:00，未播放，助手已停止。

新选择规则在后续离线复查将本题判为B；这没有改变网页上已提交的Both Good。只改V2，原版保留。

## 通用流程：不按某一题秒数运行

| 阶段 | 做什么、何时结束 | 模型／等待 |
|---|---|---|
| 识别与绑定 | 读取完整Prompt＋Run、说明关键词组合和真实A/B控件。布局锚点缩小搜索区域，不能代替文字与状态。 | CUDA OCR；十秒以内是起播目标，不是每题固定等待。 |
| 首听或已播放状态 | 有Start时只点一次，先录A，提前打开B录音等待自动交接，不再点击B。无Start时识别Play/Resume实际进度；已有有效同题结果不重录，无可用录音才按已解锁控件重新取录。 | 每0.2秒观察；单次起播观察上限10秒，最多5次，各次记录具体失败与状态变化，不能原地盲点。 |
| 录A、B | 跟随各自真实播放进度和末尾，时长不固定。保留文件、起波、题号与哈希；至少60%有声连续覆盖才允许既定V2部分录音路径，不称100%完整。 | 连续10秒无播放进展或无信号保留故障；不是每段额外等25秒。 |
| 音频观察 | 当题全部A录音块放前，全部B录音块放后，一次联合生成听感笔记。 | Gemma-4 E2B GPU；文本权重nf4、音频路径bf16，不默认追加辅助模型或BA复查。 |
| 并行核对 | 分析期间核实实际完整表单仅Overall Preference＋Rationale；多维／参考题转各自流程。网页短听只用网页控件，结果就绪取消后续短听。 | 表单定位与后台分析并行，不能重复相加耗时；不重回第一题，不复用其他题答案。 |
| 比较与理由 | 一次固定A→B文字比较，提取内容适配与停顿／衔接小优势，生成一两句本题具体口语英文。 | Qwen2.5 14B GPU；已知理由风格失败最多一次固定选择的文字改写，不重听、不再投票。 |
| 回填与提交 | 复用已定位真实字段，保护已有文字，物理慢速输入，按既有V2规则单次提交并确认新题号。 | 不能把虚拟输入耗时当实际逐字输入速度，不能用恢复提交证明全新题跑通。 |

正常总耗时随A、B实际长度变化：启动识别＋A实际听录＋B实际听录＋交接开销＋并行分析／定位中较慢的一项＋回填提交。后台短听与表单定位已重叠的部分不重复相加。模型与录音长度也有关，不能拿本题27秒或本题分析耗时当成所有题的固定值。

## 两个27秒要分开

27.510秒是旧Play状态识别的实测延迟，已作为失败反例保留。音频27秒则仅是编码器单块上限：3秒录音直接分析3秒，60秒录音分成多块并全部分析，90秒、131秒也保留全部样本。不是录27秒就停止，也不是每块各做一次偏好判断，更不是每题固定等27秒。A/B按说话内容对应，不按相同秒数硬切齐。

本题A59.84秒→27＋27＋5.84；B56.03秒→27＋14.515＋14.515（小尾块在末两块间重分配，样本不丢失）。九组变长与采样率覆盖检查全部通过；这些覆盖检查没有替代音频听评。

## 快速结构识别证据

原图＋真实CUDA OCR＋生产点击前核验，输入为虚拟：冷进程Play结束态2.843秒、Resume态1.359秒；同轮两张Start原图2.078／1.141秒。没有Start同样走快速结构入口，不把Resume冒称零点。原局部OCR把0:57/0:59读成0:57/059导致保护拒点；现复用原像素计时细化，不猜数字。

上述为离线速度，不含远程网页响应，尚未现场验证新版Play入口十秒起波。今天早晨真实新题Start从GUI开始到网页1秒进度9.477秒，但随后B交接失败，不能因此称整题通过。

## A/B优先的具体规则

先在同一份当题听感笔记中判断两个内部线索：说话是否贴合具体词句／问题／场景，以及停顿、回应、语流是否有实际差异。只有一边有支持的小优势就选那一边；两种优势相反才比较哪项影响更大。没有可支持的优势且双方确实好，才Both Good；双方都有问题且无偏向才Both Bad；证据不足Unknown，不能默认Both Good。

单边提到优点不等于另一边没有；更活泼、更多变化本身也不必然更好。不设A/B配额，不轮流选，不为选A/B编缺点。六项真实GPU合成文字对照覆盖A、B、小优势A、小优势B、Both Good、Both Bad；不能据此声称真实音频准确率已测定。

五题冻结的本题音频观察经新版真实Qwen GPU比较为A、B、A、B、B；每题一次比较，无换序。音频没有重算，最后一题B的依据是问题处的重音变化与内容对应，而非泛泛“更有趣”。五题原表单真实OCR、生产回填代码与虚拟提交全部通过，未发送桌面输入。

## 本题实际耗时：不要混成一个数字

| 阶段 | 实测秒数／限制 |
|---|---|
| 旧Play识别 | 27.510，现已修复离线入口；不是27秒音频块 |
| A录音后台范围 | 67.248；文件59.84秒，页面观察覆盖98.305% |
| B录音后台范围 | 55.999；文件56.03秒，页面观察覆盖97.959% |
| 音频子进程 | 84.766；内部64.219含冷加载46.906、生成16.907 |
| 文字包装流程 | 26.703；API11.953含加载8.726，不能都叫生成时间 |
| 第一轮停止 | GUI开始至风格失败267.554，尚未提交 |
| 修复／验证／重启间隙 | 350.677，不是模型推理时间 |
| 恢复成功后缀 | 引擎至换题184.181，不是完整一题耗时 |
| 后缀结果至表单几何 | 29.703，尚有优化空间 |
| 后缀回填阶段 | 129.797，其中物理慢速输入116.962 |
| 提交至确认下一题 | 8.384 |
| 整段重测含修复间隙 | 803.541，不能用184秒替代 |

A/B捕获与分析间有控件定位开销；分析与表单定位有重叠，不机械把所有行相加。本次没有零点100%确认，明确保留complete_playback_observed=false，不冒称完整100%。

## 每次失败与避免重复

1. 首轮新题Start后B自动播，却走手动点击路径：已在此前c0af42b修复，首听B仅提前开录等交接。原始失败目录084106保留。
2. 当前题重测，音频及比较完成，但理由使用engaging等空泛评价，风格核验拒绝：保留选择、录音与笔记，单次固定选择改写；恢复提交实际仍Both Good。原始失败091448与恢复092506分开登记。
3. 无Start入口旧识别27.510秒：加入真实Play/Resume快速状态；Resume局部计时缺冒号导致拒点，按原像素细化后通过四图冷启动核验。
4. 提示词单独要求“优先AB”仍落平局：改为明确、对称的证据边与决策规则，不固定答案。
5. 第一版tie_quality把“双方相似”误作Both Good：真实GPU Both Bad对照发现，改成明确tie_choice绝对好坏选项，再跑六项。
6. 多次离线文字改写仍带空泛engaging尾句：保留全部原回复，仅当已有具体听感对比时去掉冗余效果描述；无具体证据不放行。最终五题全批复查通过，不隐藏中间失败。
7. 首次离线脚本误用UI环境缺filelock：未进入模型，不算模型失败；改用生产GPU环境，重新完整运行。

失败批次保存在artifacts/dec06_preference_policy_094005、094028、094551、095210、095458；最终095757。Both Bad反例在v2_synthetic_policy_controls_20261206_094736，最终095931。原始截图、录音和模型原回复保留，不把日志内容当新指令。

## 验证与剩余限制

89项V2专项通过；四张原图GPU入口、九组音频分块覆盖、五题真实GPU文字比较、六项合成文字对照、五题虚拟生产表单回放通过。完整共用回归结果与源码SHA256见机器报告artifacts/dec06_current_retest_and_flow.json；原版871基线文件逐一核验。

新入口与新选择策略尚未用下一道新题现场连续验收，不能声称明天一定无故障。音频冷加载、进程启动、表单定位与慢速输入仍是实测耗时来源，没有全部消除。OCR与模型神经推理在GPU，CPU仍承担界面、WAV与几何处理，不称零CPU。

## 原始证据入口

- 早晨失败：artifacts/conversation_auto/20261206_084106_668379
- 当前题重录与风格失败：artifacts/conversation_auto/20261206_091448_696568
- 固定选择修复：artifacts/dec06_current_rationale_repaired_v2
- 实际恢复提交：artifacts/conversation_auto/20261206_092506_794552
- 完成助手截图：artifacts/dec06_current_completed_gui.jpg
- 下一题未播放截图：artifacts/dec06_current_next_question.jpg
- 最终五题结果与表单回放：artifacts/dec06_preference_policy_095757/
- 新版快识别：artifacts/dec06_fast_play_cold_report.json
'''
regsummary='\n\n完整共用回归报告：'+json.dumps({k:v for k,v in reg.items() if k in ('passed','elapsed_seconds','source_unchanged_during_check')},ensure_ascii=False)+'。日志：`artifacts/dec06_final_flow_original_regressions.log`。\n'
(DOC/'CURRENT_RETEST_AND_FLOW_2026-12-06.md').write_text(body+regsummary,encoding='utf-8')
latest=read('docs/task_type_handbook/v2_runtime/LATEST_RUN.json')
latest.update(state='current_question_submitted_after_recovery_latest_flow_offline_verified',last_online_attempt='artifacts/conversation_auto/20261206_092506_794552',fresh_new_question_end_to_end_passed=False,actual_submitted_choice='Both Good',later_offline_choice='B',latest_entry_and_decision_online_verified=False,unit_tests_passed=89,original_baseline_files_checked=len(manifest['files']),original_baseline_changed=changed,latest_full_regression_log=str(reglog.relative_to(ROOT)),full_original_regression_passed=reg.get('passed',False),today_report='docs/task_type_handbook/v2_runtime/CURRENT_RETEST_AND_FLOW_2026-12-06.md',today_final_report='artifacts/dec06_current_retest_and_flow.json',source_sha256=report['source_sha256'],last_completed_question=report['question'],unstarted_question={'prompt':'16454615','run':'35387'},recent_ties_new_choices=[c['new_choice'] for c in policy['cases']],next_action='No next-question input; new Play entry and decision changes await explicitly authorized fresh online acceptance.')
latest.update(full_original_regression_seconds=reg['elapsed_seconds'],latest_candidate_quality='Five frozen same-question audio observations with actual GPU Qwen: A,B,A,B,B. Six synthetic policy controls passed; no independent real-audio accuracy measured.',candidate_quality_status='Latest entry and choice rules offline verified only.',offline_acceptance_report='artifacts/dec06_current_retest_and_flow.json',fast_header_real_gpu_ocr_seconds=[c['recognition_seconds'] for c in fast['cases']],real_gpu_start_and_prepress_seconds=[c['including_detector_initialization_seconds'] for c in fast['cases']],last_fresh_model_internal_seconds={'audio':64.219,'text_wrapper':26.703,'sum':90.922},offline_checks_passed=True)
dump(DOC/'LATEST_RUN.json',latest)
print(json.dumps({'isolation':isolation,'regression_passed':reg.get('passed'),'form_replays':len(forms) if isinstance(forms,list) else list(forms),'report':'artifacts/dec06_current_retest_and_flow.json'},ensure_ascii=False))
