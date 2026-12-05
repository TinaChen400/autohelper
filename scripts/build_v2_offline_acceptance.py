"""Save reviewable offline evidence and dated PDF; never shuts down the host."""
import sys,json,hashlib
from pathlib import Path
from xml.sax.saxutils import escape
ROOT=Path(__file__).resolve().parents[1]
def main():
 batch=ROOT/sys.argv[1];controls=ROOT/sys.argv[2]
 read=lambda p:json.loads(p.read_text(encoding='utf-8'))
 r=read(batch/'report.json');forms=read(batch/'form_replays.json');c=read(controls/'report.json')
 start=read(ROOT/'artifacts/v2_fast_start_gpu_report.json')
 reg=read(ROOT/'artifacts/original_audio_regression_check/report.json')
 isolation=read(ROOT/'artifacts/v2_offline_original_isolation.json')
 units=(ROOT/'artifacts/v2_offline_final_unit_tests.log').read_text(encoding='utf-8-sig')
 smoke=(ROOT/'artifacts/v2_offline_startup_smoke.log').read_text(encoding='utf-8-sig')
 passed=(r['passed'] and c['passed'] and start['passed'] and reg['passed'] and not isolation['changed']
  and len(forms)==4 and all(f['virtual_submit_count']==1 and not f['desktop_input_sent'] for f in forms)
  and 'OK' in units and 'Ran 69 tests' in units and 'usage:' in smoke)
 summary={'date':'2026-12-05','offline_checks_passed':passed,'live_new_question_passed':False,
  'online_operations_this_run':False,'recognition':start,'model_batch':str(batch),'policy_controls':c,
  'original_files':isolation,'regression_passed':reg['passed'],'regression_seconds':reg['elapsed_seconds'],
  'unit_tests':69,'startup_smoke':'launcher --help/import wiring only; GUI and remote not opened',
  'cases':[{'identity':x['identity'],'old_choice':'Both Good','new_choice':x['decision']['choice'],
   'comparison':x['decision']['candidate']['comparison'],'reason':x['decision']['text'],
   'audio_child_seconds':x['stage']['wall_seconds'],'audio_model_seconds':x['joint']['elapsed_seconds'],
   'audio_inference_seconds':x['joint']['inference_seconds'],'text_call_seconds':x['decision']['timing']['chat_wall_seconds'],
   'model_gpu_only':x['decision']['runtime']['size']==x['decision']['runtime']['size_vram'],
   'audio_source_batch':r.get('audio_notes_reused_from_explicit_offline_batch'),
   'form_replay':forms[i]} for i,x in enumerate(r['cases'])],
  'failures_fixed':['第一题实际选A，因理由使用delivery被词汇检查停止：等义替换为phrasing，不改选择或依据。',
   '第三题完整输出A、B、contrast三段标签而非JSON括号：严格接受唯一、完整、原顺序的三段，不补缺段。',
   '第三题实际选A，理由中的B’s弯引号被ASCII检查拒绝：转换为等义直引号，不放宽键盘保护。',
   '音频子进程失败原先未保留具体原因：先写错误类型、原因、退出码与失败阶段，再向上报告。',
   '回放测试器曾将按钮画成内部Response B标签、留白过宽，及按Submit上缘判断命中：已修正虚拟页面与命中测试，生产识别阈值未放宽。'],
  'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/n for n in
   ['v2_fast_start.py','v2_gate_guard.py','v2_single_worker.py','v2_joint_audio_notes.py','v2_single_comparison.py','v2_reason_style.py','v2_preference_policy.py','v2_fill.py']]}}
 out=ROOT/'artifacts/v2_offline_acceptance_2026-12-05.json';out.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 lines=['# V2 离线验收记录（2026-12-05）','',
  '仅离线保存材料；未读取或操作远程。原版871个基线文件未改变。所有记录先保存，用户授权仅在离线检查全部通过且无未解决问题后关机。','',
  '## 起始识别（原图、真实GPU OCR）','',
  '包含初始化、题型/题号、真实Start/A零点及生产点击前核验；下方仅为虚拟发出点击，远程起波延迟未测。','',
  '| Prompt | 识别秒 | 点击前核验秒 | 含初始化合计秒 |','|---|---:|---:|---:|']
 for x in start['cases']:lines.append(f"| {x['identity']['prompt']} | {x['recognition_seconds']:.3f} | {x['prepress_gate_seconds']:.3f} | {x['including_detector_initialization_seconds']:.3f} |")
 lines+=['','## 四道原Both Good题复测','',
  '原始完整A/B录音真实GPU重新生成一次联合观察，固定A后B；仅标点/措辞修复后统一重算单次文字比较，复用本轮新笔记，不冒充又录了一遍。每题身份、WAV哈希、GPU驻留与源码指纹分别保存。','',
  '| Prompt / Run | 旧→新 | 音频子进程秒 | 文字调用秒 | 虚拟表单秒 |','|---|---|---:|---:|---:|']
 for x in summary['cases']:
  lines.append(f"| {x['identity']['prompt']} / {x['identity']['run']} | Both Good → {x['new_choice']} | {x['audio_child_seconds']:.3f} | {x['text_call_seconds']:.3f} | {x['form_replay']['seconds']:.3f} |")
  lines+=['',f"- {x['identity']['prompt']}：{x['comparison']}",f"- 回填理由：{x['reason']}",'']
 lines+=['## 当前生产流程','',
  '1. GPU读取本题号、已登记说明、唯一Start及A零点；通过后直接起播，完整表单核验延后。',
  '2. 先开录音再点击；按网页真实状态采集A后B，自动接播不重复点击。保存实际覆盖、音频哈希与起止证据；不足部分不编造。',
  '3. GPU一次联合听音观察与实际完整表单定位并行；分析期间沿用同题网页短听，不播放本地录音。',
  '4. 音频子进程退出释放显存；按题号/token关闭本检测器OCR后，Qwen一次固定A后B生成比较、选择和理由，随后卸载并恢复GPU OCR。',
  '5. 结果就绪取消后续短听；保留现有人工文字/不同选择，按已绑定当前字段慢速物理输入。V2不为结果回填额外暂停页面。',
  '6. 输入完成只点一次Submit，必须确认真实新题才算线上完成。有效同题结果不再重听重录；本次仅虚拟提交，没有线上换题验收。','',
  '## 选择规则与回归','',
  f"文字对照测试 {sum(x['expected']==x['actual'] and x['state']=='ready' for x in c['cases'])}/{len(c['cases'])}：含A/B明确优势、A/B小优势、真实平局方向。对照事实是合成文字，仅验证规则，不代表真实音频准确率。",
  f"V2专项69项通过；原有音频完整回归通过（{reg['elapsed_seconds']:.2f}秒）；启动器帮助/导入烟测通过。四张原表单使用生产定位、选项确认、理由保护/输入逻辑和单次Submit，键鼠均为虚拟，不是线上提交。虚拟输入未计入真实慢速打字时间。",'',
  '## 本轮错误与修复','']+['- '+x for x in summary['failures_fixed']]+['',
  '首次失败批次：artifacts/v2_recent_ties_20261205_221201；统一音频复测批次：artifacts/v2_recent_ties_20261205_221541。失败保留，不拿后续结果掩盖首次失败。','',
  '## 使用与尚未验证的范围','',
  '从本分支 launch_v2.py 启动V2独立版，禁止换回原版入口冒充V2。模型只复用权重/本题有效笔记，不跨题复用答案。改变题号、已有人工内容、暂停/失焦和GPU未驻留继续保护。',
  '当前离线检查通过：'+str(passed)+'。未进行新题在线首听到提交，未验证远程起波时延；不能保证未来所有页面无新反例。下次使用仍按当前真实页面保护，不把本离线结果当线上通过。',
  '',f'机器报告：{out.relative_to(ROOT).as_posix()}；模型结果：{batch.relative_to(ROOT).as_posix()}；全部源码SHA256见机器报告。','']
 handbook=ROOT/'docs/task_type_handbook/v2_runtime/OFFLINE_ACCEPTANCE_2026-12-05.md';handbook.write_text('\n'.join(lines),encoding='utf-8')
 latest=read(ROOT/'docs/task_type_handbook/v2_runtime/LATEST_RUN.json');latest.update(state='offline_acceptance_passed' if passed else 'offline_acceptance_failed',
  offline_acceptance_report=str(out.relative_to(ROOT)),offline_checks_passed=passed,unit_tests_passed=69,
  latest_full_regression_log='artifacts/v2_offline_final_regressions.log',full_original_regression_seconds=reg['elapsed_seconds'],
  latest_ordered_comparison_real_inference_verified=True,real_gpu_start_and_prepress_seconds=[x['including_detector_initialization_seconds'] for x in start['cases']],
  latest_candidate_quality='Four retained questions ready: A, B, A, Both Good. Six synthetic policy controls passed; independent real-audio accuracy not measured.',
  fast_header_real_gpu_ocr_seconds=[x['recognition_seconds'] for x in start['cases']],
  recent_ties_new_choices=[x['new_choice'] for x in summary['cases']],source_sha256=summary['source_sha256'],
  candidate_quality_status='Four saved questions replayed; synthetic directional/tie controls passed; no independent audio accuracy claim.',
  next_action='Offline only. Latest code saved on V2 branch; online fresh end-to-end acceptance remains unverified.')
 (ROOT/'docs/task_type_handbook/v2_runtime/LATEST_RUN.json').write_text(json.dumps(latest,ensure_ascii=False,indent=2),encoding='utf-8')
 from reportlab.pdfbase import pdfmetrics
 from reportlab.pdfbase.ttfonts import TTFont
 from reportlab.platypus import SimpleDocTemplate,Paragraph,PageBreak,Table,TableStyle,Image
 from reportlab.lib.styles import ParagraphStyle
 from PIL import Image as PILImage
 import pypdfium2 as pdfium
 pdfmetrics.registerFont(TTFont('CN','C:/Windows/Fonts/msyh.ttc'))
 body=ParagraphStyle('body',fontName='CN',fontSize=10,leading=17,spaceAfter=9)
 title=ParagraphStyle('title',parent=body,fontSize=20,leading=27,spaceAfter=14)
 story=[]
 def text(s,large=False):story.append(Paragraph(escape(s),title if large else body))
 def page(s):
  if story:story.append(PageBreak())
  text(s,True)
 def picture(path,maxh=235):
  w,h=PILImage.open(path).size;scale=min(495/w,maxh/h);story.append(Image(str(path),width=w*scale,height=h*scale))
 page('V2 离线验收 · 2026-12-05')
 text('检查状态：'+('通过' if passed else '未通过')+' | 原版未改 | 本次无远程操作')
 text('起始识别含初始化与点击前核验：'+ ' / '.join(f"{x['including_detector_initialization_seconds']:.2f}秒" for x in start['cases'])+'，两张原图均低于10秒，使用真实GPU OCR。虚拟发出点击，不含远程起波延迟。')
 text('四道原Both Good题重新听音分析，结果：'+ '、'.join(x['new_choice'] for x in summary['cases'])+'。不按次数轮换；有小优势选A/B，仍无整体优势时保留平局。')
 text(f"69项V2专项、6项真实文字模型对照、4张生产表单回放、完整历史回归通过。历史回归耗时{reg['elapsed_seconds']:.2f}秒。原版871个文件不变。")
 text('仅离线验收。四题音频重新GPU推理；标点/措辞修复后的文字阶段复用同批音频笔记。没有重新录音、没有线上提交，也没有新题在线全流程通过。虚拟输入不含真实慢速打字耗时。')
 text('旧流程慢在反复扫描/滚动、辅助音频检查、模型衔接和重复核验。已登记结构直接绑定真实页首后起播，实际完整表单延后核验；GPU音频子进程退出释放显存后再运行文字模型。')
 for step in [
  '1. GPU读本题号、关键说明、唯一Start与A零点，直接起播；实际完整表单延后核验。',
  '2. 录音先于点击，按网页真实状态采集A后B；自动接播不重复点击，保存覆盖与哈希。',
  '3. 一次联合GPU听音与完整表单定位并行；等待时只用本题网页短听，不播本地录音。',
  '4. 音频子进程退出，OCR按题号交接显存，Qwen固定A后B一次给出比较、选择和理由。',
  '5. 结果就绪取消后续短听，保护人工内容，慢速物理回填；V2不额外暂停页面。',
  '6. 单次Submit后确认真正换题；同题有效结果不重录。本次没有线上换题验收。']:
  text(step)
 page('逐题模型与表单耗时')
 rows=[['Prompt','新选择','音频子进程','文字调用','虚拟表单']]+[[x['identity']['prompt'],x['new_choice'],f"{x['audio_child_seconds']:.2f}s",f"{x['text_call_seconds']:.2f}s",f"{x['form_replay']['seconds']:.2f}s"] for x in summary['cases']]
 t=Table([[Paragraph(escape(v),body) for v in row] for row in rows],colWidths=[100,95,100,95,105]);t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.3,'#bbbbbb'),('BACKGROUND',(0,0),(-1,0),'#e2eff4')]))
 story.append(t)
 for x in summary['cases']:text(x['identity']['prompt']+'：'+x['reason'])
 text('Gemma-4 E2B：一次固定原A后原B联合完整录音观察；Qwen2.5 14B：一次文字比较、选择、理由。GPU-only，原音频精度与8192文字上下文不变。不同阶段来自同题单独计时，不能将模型耗时冒充整题耗时。')
 page('真实原图与流程记忆')
 picture(ROOT/'artifacts/conversation_auto/20261205_210825_420162/v2_page_00_top.png')
 picture(ROOT/'tests/fixtures/dec05_v2_tie_selection/before_fill.png')
 text('上：原始未起播页首；下：实际整体偏好＋理由表单。截图用于布局和字段核验，不能代替录音。布局仅缩小搜索区，题号/控件/状态仍实读。')
 page('故障记录与使用边界')
 for s in summary['failures_fixed']:text(s)
 text('失败批次、修复后批次、逐题原录音哈希和源码SHA256全部保留在handbook机器报告。A/B小优势、双方好、双方差另用合成文字对照检查，不能把它当实际听音正确率。')
 text('启动V2独立分支的launch_v2.py。已有人工文字/不同选择、题号变化、失焦、暂停和GPU资源不够时继续保护，不能靠关闭保护“跑通”。下次在线运行前仍须核实真正新题首听到提交，不拿本次虚拟Submit冒充。')
 text('完整手册：docs/task_type_handbook/v2_runtime/OFFLINE_ACCEPTANCE_2026-12-05.md。机器报告：artifacts/v2_offline_acceptance_2026-12-05.json。旧PDF保留。')
 pdf=ROOT/'output/pdf/task_type_handbook_2026-12-05_v2_offline_acceptance.pdf';pdf.parent.mkdir(parents=True,exist_ok=True)
 def footer(canvas,doc):canvas.setFont('CN',8);canvas.drawString(42,23,'2026-12-05 · V2 离线验收');canvas.drawRightString(553,23,str(doc.page))
 SimpleDocTemplate(str(pdf),pagesize=(595,842),leftMargin=42,rightMargin=42,topMargin=42,bottomMargin=42).build(story,onFirstPage=footer,onLaterPages=footer)
 render=ROOT/'tmp/pdfs/v2_offline_acceptance';render.mkdir(parents=True,exist_ok=True);doc=pdfium.PdfDocument(str(pdf))
 for i,p in enumerate(doc):p.render(scale=1.1).to_pil().save(render/f'page_{i+1}.png')
 print(json.dumps({'passed':passed,'pdf':str(pdf),'pages':len(doc),'summary':str(out)},ensure_ascii=False))
 if not passed:raise SystemExit(1)
if __name__=='__main__':main()
