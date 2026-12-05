"""Dated online workflow, timings, conditional spoken-language bank and evidence."""
import json,sys,hashlib
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,Table,TableStyle,Image
from reportlab.lib.styles import ParagraphStyle
from PIL import Image as PILImage
import pypdfium2 as pdfium
ROOT=Path(__file__).resolve().parents[1];r=json.loads((ROOT/'artifacts/v2_online_update_2026-12-05.json').read_text(encoding='utf-8'))
pdfmetrics.registerFont(TTFont('CN','C:/Windows/Fonts/msyh.ttc'))
body=ParagraphStyle('body',fontName='CN',fontSize=10.5,leading=18,spaceAfter=10)
title=ParagraphStyle('title',parent=body,fontSize=21,leading=29,spaceAfter=18)
small=ParagraphStyle('small',parent=body,fontSize=9,leading=15)
story=[]
def text(value,heading=False):story.append(Paragraph(escape(str(value)),title if heading else body))
def page(name):
 if story:story.append(PageBreak())
 text(name,True)
def table(rows,widths):
 t=Table([[Paragraph(escape(str(x)),small) for x in row] for row in rows],colWidths=widths,repeatRows=1)
 t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.4,'#bbbbbb'),('BACKGROUND',(0,0),(-1,0),'#e2eff4'),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]));story.append(t)
def picture(path,width=490,height=280):
 p=ROOT/path;im=PILImage.open(p);w,h=im.size;s=min(width/w,height/h)
 story.append(Image(str(p),width=w*s,height=h*s))
page('整体偏好理由题：在线更新版')
text('2026-12-05 | 独立分支 codex/overall-v2-20261204 | 旧PDF与原版保留')
text('当前题已由GUI助手自动恢复、回填并单次提交；确认从Prompt16453612 / Run34150换到Prompt16453547 / Run35387。单题测试已停止，新题未开始播放。')
text('范围：最后一轮恢复提交成功，复用同题完整录音及已核验结果；不是首次启动便无故障，也不是本版从零首听到提交的连续整题实测。')
table([['项目','实际口径'],['整页扫描',f"{r['fresh_scan_old_seconds']:.3f}秒 → {r['fresh_scan_new_seconds']:.3f}秒（未复用扫描）"],
 ['启动至题型确认',f"{r['recognition_old_seconds']:.3f}秒 → {r['recognition_new_seconds']:.3f}秒"],
 ['旧/新版文字阶段',f"{r['prior_text_module_seconds']:.3f}秒 → {r['revised_text_module_seconds']:.3f}秒（同题保存笔记）"],
 ['最后恢复执行轮',f"{r['recovery_attempt_seconds']:.3f}秒，未重新录音或推理"],
 ['本轮含失败、修复及反馈等待',f"{r['session_including_failures_and_repairs_seconds']:.3f}秒；不是正常做题速度"]],[195,295])
text('本题提交：'+r['choice']+'。理由：'+r['rationale'])
text('所有选择依据当前题声音观察，不默认平局，不按历史A/B次数轮换；音高起伏、平稳、普通停顿或更有能量本身不等于优缺点。')
page('最后恢复执行轮：每个阶段')
table([['阶段','UTC起止','秒']]+r['phase_rows'],[235,175,80])
text('选项确认、理由定位和慢速输入合计约95秒；不能全称为纯键盘输入。完整扫描提速在上一轮单独实测；本轮恢复页首及扫描证据约12.6秒，不拿恢复时间冒充新扫描。')
text('原A/B重新采集时，页面覆盖均100%；A为0-59秒，B为0-58秒，实际WAV分别62.110与62.250秒，包含起播前录音。耳机输出loopback，非麦克风。')
text('真实音频阶段内部计时约'+f"{r['audio_stage_internal_seconds']:.3f}"+'秒，旧文字阶段36.235秒；新版只重做一次修订规则的主调用7.250秒，复用了已核验音频笔记，非又完整播放录音一遍。')
text('新版主调用内部：加载4.062秒，读提示0.563秒，生成2.411秒。保留每条事实与原ID，去掉重复窗口元数据；仍同一固定模型、GPU、原音频精度。')
page('固定生产流程与结构记忆')
for value in [
 '1. 先识别题型：读清晰页首、按重叠窗口滚到实际页尾，绑定当前Prompt＋Run。组合关键词至少60%，额外维度按真实字段分流。Start/Play/Resume只是状态。',
 '2. 布局记忆只限定搜索范围与常用滚动跨度，不缓存题号、答案或可直接点击的旧坐标。已有完整题号就不重复上滚；同帧布局稳定时第二次题号只做局部读取。',
 '3. 录音先于Start/Play，A录完接B，已经自动播放不重复点击。有效连续声音覆盖至少60%可分析，缺失部分不编造；网页首听解锁另记。',
 '4. GPU听音与完整表单定位并行。Gemma-4 E2B提供当前音频笔记；AnyAudio-Judge只提供断句线索；Qwen2.5 14B固定原A后原B，一次输出选择、依据和理由。',
 '5. 等待期间网页短听已保存同题A/B；结果就绪取消后续短听。v2依用户要求不额外停播。已完成结果恢复时不再加载模型。',
 '6. 核题号改变页面位置后拒绝旧表单几何，重新读当前四选项、理由下限和Submit。选中按钮的标签与填充分别确认，不把漏读标签当未选。',
 '7. 保护已有内容；慢速物理输入。完成后单次Submit，必须确认真正换题。结果不确定或当前题绑定变化就保留现场，不默认Both Good。']:
 text(value)
text('滚动观察：真实移动后稳定1.2秒即可读，不再固定至少4秒；已见页尾的边界探测预算4秒。起播观察间隔0.2秒，录音观察间隔0.35秒，连续10秒无进展保留故障。没有总长另加25秒的固定尾等。')
page('口语理由：A / B 的备选表达')
text('每题只取有实际依据的1-2点：节奏停顿、接话回应、重音/语调、语气情绪、发音或漏词。以下是条件范例，不是本题听感，不逐题照抄，不注入整份词库增加模型负担。')
for choice,items in [
 ('A',['A leaves room between phrases. B runs the words together.','The replies in A come in at the right time; B leaves long gaps.','A sounds reassuring here, while B puts too much stress on the words.','B drops the ends of a few words, so A is easier to follow.']),
 ('B',['B keeps the pace moving. A drags out a few phrases.','The pauses in B fit the questions and replies better.','A sounds too flat for this exchange. B gives the words more feeling.','B says the words clearly, while A rushes through some of them.'])]:
 text(choice+'：')
 for item in items:text(item)
text('避免只写natural、consistent、better；不用delivery、prosody等术语或attention、enjoyment等空泛评价。相同观察可换开头、先后顺序和句长，不为变化编造问题，不为相似句式单独停题。')
page('口语理由：Both Good / Both Bad')
for choice,items in [
 ('Both Good：两边各自有优点，且无明确相对优势',['Both keep an easy pace, and the replies fit together well.','The pauses and word stress work well in both versions.','A is calmer and B is livelier, but both fit what they are saying.','Both say the words clearly without rushing through the lines.']),
 ('Both Bad：两边各自有真实问题，且无明确相对优势',['Both leave long gaps inside phrases, so the speech keeps breaking up.','The replies sound stiff in both, with pauses that make the exchange drag.','A rushes the words and B stretches them out; neither flows well.','Words get cut off in both versions, making parts hard to follow.'])]:
 text(choice)
 for item in items:text(item)
text('这些句子都依赖相应真实观察。分段窗口边界裁切不能当原录音截断；单纯长短、语气平稳或音高起伏不作输赢依据。Both指A/B版本，不是两位说话者；本地只修正指代，不改选择、依据或听感。')
text('A、B、Both Good和Both Bad不设比例配额。某一项连续出现可以有真实依据，不能靠轮换选项制造多样性。')
page('现场故障：以后怎么避免重犯')
table([['实际问题','修正及证据'],
 ['缩小识别漏掉锚点，反复向上空滚','缺标题回退原尺寸；局部到整体识别。缺锚点不默认向上；实际失败图GPU回放方向down，完整字段与50字符下限通过。'],
 ['核题号后回到页首，却沿用表单旧缓存','v2缓存复用须重读当前真实语义控件。页首拒绝旧坐标，保留已核验schema作上下文，再向下找当前表单。'],
 ['Both Good选中后漏读标签','保存原Both Gghd/Ggnd读数。实际控件边框内两尺度读取一致才接受已核验变体；不猜A/B字母、不按序号补选项。'],
 ['灰色填充V236仍被判unknown','v2独立检查宽面积灰底、低白底和其余三项clear。实际选择前none、选择后Both Good selected；与模型想选哪项无关。'],
 ['新单次结果被旧换序提交条件拦住','仅已授权v2单项表单接受同题哈希/实现、一次AB、完整GPU驻留和具体理由的有效候选，不伪称通过换序或准确率资格。'],
 ['启动50秒、理由太泛','扫描49.797→24.937秒；具体维度压进同一次调用，紧凑事实保留原ID。新版主调用7.250秒，无默认追加模型。']],[155,335])
text('验证：51项v2专项检查通过；本轮完整历史回归'+('通过' if r['validation']['original_full_regression_current'] else '尚待完成')+'，含三道真实GPU OCR＋虚拟输入回放。历史检查涵盖785个唯一测试，共用组有6项跳过。实际导航反例与中性按钮选中前后回放均通过。')
text('本轮开发回归耗时'+str(r['validation']['original_regression_seconds'])+'秒，不计入做题速度。原版871个基线文件SHA256未变；完整源码哈希与收据在机器报告中保留。')
text('最后一轮成功不抹掉此前失败。完整尝试、原始截图/录音、原OCR读数、代码SHA256及模型响应均保存在本地；新题不会复用旧题答案。')
page('实际题型截图：页首与完整表单')
text('同题原始截图，只提供页面结构与字段证据，不代替音频听感。')
picture(r['fresh_scan_folder']+'/v2_page_00_top.png',height=260)
picture(r['fresh_scan_folder']+'/v2_page_bottom.png',height=260)
text('实际要求：Overall Preference四选一＋Rationale至少50字符，1-2句；不按音色喜好或音质选胜者。')
page('实际结果：已提交并确认换题')
text('完成窗口与真实新题画面。新题16453547 / 35387仍为0%，未继续播放。')
picture('artifacts/v2_gui_next_question_20261205.png',height=285)
picture('artifacts/v2_gui_completion_20261205.png',width=240,height=275)
text('本轮证明当前题的修复后恢复提交成功；尚未证明全新题从Start首听到提交连续零故障。不能保证未来所有页面没有新反例。')
out=ROOT/r['pdf'];out.parent.mkdir(exist_ok=True,parents=True)
def footer(canvas,doc):
 canvas.setFont('CN',8);canvas.drawString(42,23,'2026-12-05 · v2 在线更新与故障手册');canvas.drawRightString(553,23,str(doc.page))
SimpleDocTemplate(str(out),pagesize=(595,842),leftMargin=42,rightMargin=42,topMargin=42,bottomMargin=42).build(story,onFirstPage=footer,onLaterPages=footer)
doc=pdfium.PdfDocument(str(out));render=ROOT/'tmp/pdfs/v2_online_update';render.mkdir(parents=True,exist_ok=True)
for i,p in enumerate(doc):p.render(scale=1.3).to_pil().save(render/f'page_{i+1}.png')
print(json.dumps({'pdf':str(out),'pages':len(doc),'sha256':hashlib.sha256(out.read_bytes()).hexdigest()},ensure_ascii=False))
