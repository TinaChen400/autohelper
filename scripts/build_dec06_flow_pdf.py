"""Render full dated workflow receipt plus unchanged screenshots."""
from pathlib import Path
from xml.sax.saxutils import escape
import re,json,sys
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image
from reportlab.lib.styles import ParagraphStyle
import pypdfium2 as pdfium
from PIL import Image as PILImage,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
NO_SUBMIT='--no-submit' in sys.argv
CLEAN='--clean' in sys.argv
pdfmetrics.registerFont(TTFont('CN','C:/Windows/Fonts/msyh.ttc'))
body=ParagraphStyle('body',fontName='CN',fontSize=9,leading=14,spaceAfter=7,wordWrap='CJK')
heading=ParagraphStyle('heading',parent=body,fontSize=14,leading=20,spaceBefore=13,spaceAfter=10,keepWithNext=True)
title=ParagraphStyle('title',parent=body,fontSize=18,leading=25,spaceAfter=16)
def para(x,style=body):return Paragraph(escape(re.sub(r'`([^`]+)`',r'\1',x)),style)
story=[];rows=[]
def flush():
    if not rows:return
    widths=[95,260,150] if len(rows[0])==3 else [175,330]
    table=Table([[para(c) for c in row] for row in rows],colWidths=widths,repeatRows=1,hAlign='LEFT')
    table.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.35,'#b7c5ce'),('BACKGROUND',(0,0),(-1,0),'#e6f0f4'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
    story.append(table);story.append(Spacer(1,8));rows.clear()
md=ROOT/('docs/task_type_handbook/v2_runtime/NEW_QUESTION_NO_SUBMIT_2026-12-06.md' if NO_SUBMIT else 'docs/task_type_handbook/v2_runtime/CURRENT_RETEST_AND_FLOW_2026-12-06.md')
if CLEAN:md=ROOT/'docs/task_type_handbook/v2_runtime/CLEAN_FRESH_NATURAL_TYPING_2026-12-06.md'
for line in md.read_text(encoding='utf-8').splitlines():
    if line.startswith('|'):
        cells=[v.strip() for v in line.strip('|').split('|')]
        if not all(re.fullmatch('[-:]+',v) for v in cells):rows.append(cells)
        continue
    flush()
    if not line:continue
    if line.startswith('# '):story.append(para(line[2:],title))
    elif line.startswith('## '):story.append(para(line[3:],heading))
    else:story.append(para(line))
flush()
snapshots=[('conversation_auto/20261206_101132_312022/v2_page_00_top.png','首次新题：16454615 / 35387，Start与A/B零点。'),('dec06_new_question_filled_no_submit.jpg','最终实际页面：A已选、理由167字符，Submit可用但没有点击。') ] if NO_SUBMIT else [('conversation_auto/20261206_091448_696568/v2_page_00_top.png','本题重测前页首：已播放的Play A／B状态，不是新题首听。'),('conversation_auto/20261206_091448_696568/v2_page_bottom.png','同题页尾：实际单项Overall Preference与Rationale字段；不靠页首推测代替表单。'),('dec06_current_completed_gui.jpg','实际完成助手：本题恢复提交成功；不是全新题无故障验收。'),('dec06_current_next_question.jpg','实际换题截图：16454615 / 35387，A/B零点且未播放。未继续下一题。')]
if CLEAN:snapshots=[('conversation_auto/20261206_104056_466427/v2_page_00_top.png','新分配题16453709 / 35387：Start与A/B零点，不复用此前题目。'),('dec06_clean_fresh_filled_no_submit.jpg','实际完成页面：B已选，89字符完整理由，未点Submit。')]
for name,caption in snapshots:
    story.append(PageBreak());story.append(para(caption,heading))
    p=ROOT/'artifacts'/name;w,h=PILImage.open(p).size;scale=min(505/w,650/h)
    story.append(Image(str(p),w*scale,h*scale))
story.append(PageBreak());story.append(para('最终生产源码指纹与结果边界',heading))
r=json.loads((ROOT/('artifacts/dec06_new_question_no_submit_report.json' if NO_SUBMIT else 'artifacts/dec06_current_retest_and_flow.json')).read_text(encoding='utf-8'))
if CLEAN:r=json.loads((ROOT/'artifacts/dec06_clean_fresh_run_report.json').read_text(encoding='utf-8'))
for k,v in r['source_sha256'].items():story.append(para(k+'：'+v))
story.append(para('本轮是全新录音和模型分析，连续运行至回填完成，按用户要求未提交。不是此前同题重测；平台刷新后分配了另一题。机器报告：artifacts/dec06_clean_fresh_run_report.json。' if CLEAN else '本题未提交；最终恢复填写不能替代新题连续无故障验收。完整机器报告保存在artifacts/dec06_new_question_no_submit_report.json。' if NO_SUBMIT else '原始在线提交使用此前固定AB协议v1及其绑定策略；本次离线新规则协议v2，不能将后者冒充前者的在线实测。完整机器报告保存在artifacts/dec06_current_retest_and_flow.json。'))
out=ROOT/('output/pdf/task_type_handbook_2026-12-06_v2_new_question_no_submit.pdf' if NO_SUBMIT else 'output/pdf/task_type_handbook_2026-12-06_v2_current_retest_and_flow.pdf');out.parent.mkdir(parents=True,exist_ok=True)
if CLEAN:out=ROOT/'output/pdf/task_type_handbook_2026-12-06_v2_clean_fresh_natural_typing.pdf'
def footer(c,d):
    c.setFont('CN',8);c.drawString(45,25,'V2 / 2026-12-06 / 仅本地保存 / 原版不变');c.drawRightString(550,25,str(d.page))
SimpleDocTemplate(str(out),pagesize=(595,842),leftMargin=45,rightMargin=45,topMargin=40,bottomMargin=43).build(story,onFirstPage=footer,onLaterPages=footer)
pdf=pdfium.PdfDocument(str(out));render=ROOT/('artifacts/dec06_no_submit_pdf_review' if NO_SUBMIT else 'artifacts/dec06_flow_pdf_review');render.mkdir(parents=True,exist_ok=True)
if CLEAN:render=ROOT/'artifacts/dec06_clean_fresh_pdf_review';render.mkdir(parents=True,exist_ok=True)
for i,p in enumerate(pdf):p.render(scale=1.2).to_pil().save(render/f'page_{i+1:02}.png')
for start in range(0,len(pdf),6):
    sheet=PILImage.new('RGB',(900,450*((min(6,len(pdf)-start)+1)//2)),'#d0d5db');draw=ImageDraw.Draw(sheet)
    for j in range(start,min(start+6,len(pdf))):
        im=PILImage.open(render/f'page_{j+1:02}.png');im.thumbnail((430,420));x=(j-start)%2*450+10;y=(j-start)//2*450+20;sheet.paste(im,(x,y));draw.text((x,y-15),str(j+1),fill='black')
    sheet.save(render/f'contact_{start//6+1}.png')
print(json.dumps({'pdf':str(out),'pages':len(pdf),'review':str(render)},ensure_ascii=False))
