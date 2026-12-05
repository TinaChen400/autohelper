"""Dated full flow plus screenshots and measured single-pass timing."""
import hashlib,json,sys
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,Table,TableStyle,Image
from reportlab.lib.styles import ParagraphStyle
from PIL import Image as PILImage
import pypdfium2 as pdfium
ROOT=Path(__file__).resolve().parents[1]
receipt=json.loads((ROOT/'artifacts/v2_single_comparison_20261205_final/single_comparison_receipt.json').read_text(encoding='utf-8'))
pdfmetrics.registerFont(TTFont('CN','C:/Windows/Fonts/msyh.ttc'))
body=ParagraphStyle('body',fontName='CN',fontSize=10.5,leading=18,spaceAfter=10)
title=ParagraphStyle('title',parent=body,fontSize=21,leading=30,spaceAfter=20)
story=[]
def text(value,heading=False):story.append(Paragraph(escape(str(value)),title if heading else body))
def page(name):
    if story:story.append(PageBreak())
    text(name,True)
def table(rows):
    t=Table([[Paragraph(escape(str(x)),body) for x in row] for row in rows],colWidths=[235,255])
    t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.4,'#bbbbbb'),('BACKGROUND',(0,0),(-1,0),'#e2eff4')]))
    story.append(t)
page('整体偏好理由题：单次主比较版')
text('2026-12-05 | codex/overall-v2-20261204 | 原版与旧PDF保留')
text('新规则已接入：始终原A在前、原B在后；主模型一次输出整体偏好、依据和简短理由。无默认换序、冲突复查、多模型投票或E4B接力。')
text('实际状态：Prompt16453612 / Run34150，保存音频笔记的最终版真实GPU文字推理已通过，结果B；未执行本版在线回填或提交，不称整题自动通过。')
text('1. GPU读取页首、重叠中屏与页尾，绑定完整题号。组合关键词匹配至少60%；实际额外评分字段优先分流。布局比例只提示搜索范围，点击必须定位真实标签和控件。')
text('2. 先启动录音，再点真实Start listening / Play A。按真实状态接B；已自动播放不重复点。网页首听解锁与录音覆盖分别记录。A/B有效连续录音各至少60%且有声音，缺失部分不编造。')
text('3. A/B录音保存后，后台GPU听音分析与完整表单定位并行。Gemma-4 E2B提供听感笔记；AnyAudio-Judge 7B提供断句线索；Qwen2.5 14B据同题证据比较，不直接听音。')
text('4. Qwen固定原AB一次生成比较和理由。A/B有实际优势才选；Both Good/Bad须两边各自依据；Unknown、调用失败或证据不符保留错误，不默认平局，不自动再比较。')
text('5. 结果就绪取消后续网页短听；按用户v2要求可保留当前网页播放。保护现有用户内容，选择并慢速输入理由，单次Submit后确认真实换题。')
page('215.7秒：实测能省多少')
table([['阶段 / 口径','秒'],['旧模型总时长（现场记录）','215.704'],['其中旧文字模块（多次比较及复查）','105.313'],['最终版文字模块（真实GPU一次调用）',f"{receipt['review_seconds']:.3f}"],['文字阶段减少',f"{receipt['text_module_seconds_saved']:.3f}"],['其余阶段不变时的模型总时长估算',f"{receipt['projected_model_seconds_with_same_upstream']:.3f}"]])
text('最终版一次调用内部：加载6.067秒，读提示0.777秒，生成2.659秒。总模块9.875秒还包含本地核验与卸载等工作。完整GPU驻留约10.28GB，无CPU模型回退。')
text('开发初版测量为11.875秒（加载8.329秒）；随后补齐理由来源与实际选项约束，再测最终版9.875秒。两次是两个开发版本各一次，不是生产流程默认多次比较。')
text('重要口径：本次重新运行Qwen，复用哈希核验的E2B听音笔记与断句缓存。120.266秒是阶段替换估算，未重新计时完整录音、全音频推理、输入与提交。')
text('辅助分析：AnyAudio断句检查两段调用合计15.251秒，不含加载。仅提供短语中断线索，不是偏好票；未检出中断不等于Both Good。当前保留，未把这15.251秒算成节省。')
text('最终候选：B。理由：'+receipt['text'])
text('源码绑定：'+receipt['implementation_sha256'])
page('预加载、等待与故障恢复')
text('可以预加载，但本版尚未接入录音期间预加载或跨题模型常驻。当前Qwen一次调用已经同时出比较和理由，任务结束明确卸载。不能把预加载计划写成已经生效。')
text('这台显卡12GB；Qwen约10.28GB，音频阶段曾峰值约9.23GB，无法一起常驻。应分阶段释放与加载，确保每题清除旧题号、音频、上下文和答案。GPU不可用就明确停止，不退回CPU模型。')
text('适合下一步单独验证：录音期间提前加载音频模型，音频阶段释放后再加载Qwen。加载可以与别的工作重叠，但不会缩短纯推理；当前Qwen加载只约6-8秒，不能据此承诺再省上百秒。')
text('0.2秒为起播观察间隔，0.35秒为录音期间观察间隔，期间网页持续播放；并非每轮额外停止音频。起播最多5次，每次预算10秒；连续10秒无进展保留故障与录音。没有总长另加25秒的固定尾等。')
text('12次只用于异常计时读数的新帧复核，不是重复点击Start。按钮失败先记原因，再重新定位或等待真实状态变化；不在同一失败坐标盲点。')
text('表单定位：保存页首和真实页尾，四选项、理由字段及下限分别局部GPU识别；Compare标题可在视窗外。页尾未到时先继续下滚，不能看到sticky Submit就误向上。已有同题录音与结果不因找框失败而重录。')
text('验证：44项v2专项测试、785项原有检查和三道真实GPU OCR历史表单回放通过，含单次AB、Unknown不重试、GPU驻留、实际选项及变题拒绝加载。完整GPU回归耗时315.640秒，是开发检查时长，不是做题耗时。原版871个基线文件未变。当前没有本版在线提交成功证据。')
text('测试恢复记录：首次通用回归漏设GPU OCR开关，历史截图检查走CPU，已停止自有进程并保留日志；随后明确设置AUTOHELPER_GPU_OCR=1重跑。新增固定入口scripts/check_v2_original_regressions.py，自动设置GPU开关后执行原有完整检查，避免依赖终端环境。原始流程与模型计时记录不覆盖。')
source=ROOT/'artifacts/conversation_auto/20261205_121021_065723'
for label,name in [('页首截图：识别题型与播放区','v2_page_00_top.png'),('中屏截图：实际四选项与理由区','v2_page_04_middle.png'),('页尾截图：确认完整实际表单','v2_page_bottom.png')]:
    page(label)
    text('历史同题真实截图，非新指令、非录音证据；截图的播放状态不代表本次模型测量时的在线页面状态。')
    image=PILImage.open(source/name);w,h=image.size;scale=min(490/w,530/h)
    story.append(Image(str(source/name),width=w*scale,height=h*scale))
    text('Prompt16453612 / Run34150。实际字段：Overall Preference四选一＋Rationale至少50字符。不能仅凭标题、Start或Play按钮推断题型。')
out=ROOT/'output/pdf/task_type_handbook_2026-12-05_v2_single_pass.pdf'
def footer(canvas,doc):
    canvas.setFont('CN',8);canvas.drawString(42,23,'2026-12-05 · v2 固定AB单次主比较');canvas.drawRightString(553,23,str(doc.page))
SimpleDocTemplate(str(out),pagesize=(595,842),leftMargin=42,rightMargin=42,topMargin=42,bottomMargin=42).build(story,onFirstPage=footer,onLaterPages=footer)
doc=pdfium.PdfDocument(str(out));render=ROOT/'tmp/pdfs/v2_single_pass';render.mkdir(parents=True,exist_ok=True)
for i,p in enumerate(doc):p.render(scale=1.3).to_pil().save(render/f'page_{i+1}.png')
print(json.dumps({'pdf':str(out),'pages':len(doc),'sha256':hashlib.sha256(out.read_bytes()).hexdigest()},ensure_ascii=False))
