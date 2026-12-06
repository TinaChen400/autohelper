"""Local incident supplement, with the original failure screenshot."""
from pathlib import Path
from xml.sax.saxutils import escape
import re,json,sys
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,PageBreak,Image
from reportlab.lib.styles import ParagraphStyle
from PIL import Image as PILImage
import pypdfium2 as pdfium

ROOT=Path(__file__).resolve().parents[1]
DASHBOARD='--dashboard' in sys.argv
CONTROLS='--controls' in sys.argv
EMPTY_AUDIO='--empty-audio' in sys.argv
CASUAL='--casual-rationale' in sys.argv
pdfmetrics.registerFont(TTFont('CN','C:/Windows/Fonts/msyh.ttc'))
body=ParagraphStyle('body',fontName='CN',fontSize=10,leading=17,spaceAfter=9,wordWrap='CJK')
heading=ParagraphStyle('heading',parent=body,fontSize=15,leading=22,spaceBefore=12,keepWithNext=True)
story=[]
document='COMPACT_DASHBOARD_2026-12-06.md' if DASHBOARD else 'CHOICE_ACKNOWLEDGEMENT_2026-12-06.md'
if CONTROLS:document='SUBTYPES_AND_CONTROLS_2026-12-06.md'
if EMPTY_AUDIO:document='EMPTY_AUDIO_AND_MISSING_RECEIPT_2026-12-06.md'
if CASUAL:document='WORDING_BLOCKS_VALID_CHOICE_2026-12-06.md'
for line in (ROOT/'docs/task_type_handbook/v2_runtime'/document).read_text(encoding='utf-8').splitlines():
    if not line:continue
    line=re.sub(r'`([^`]+)`',r'\1',line).replace('**','')
    story.append(Paragraph(escape(line.lstrip('# ')),heading if line.startswith('#') else body))
snapshots=[('artifacts/dec06_v2_compact_dashboard.jpg','新版紧凑窗口：正式连续，当前待命，未开始答题')] if DASHBOARD else [
    ('tests/fixtures/dec06_v2_choice_ack/stop.png','实际故障现场：B仍选中，A仅悬停，理由尚未回填'),
    ('artifacts/dec06_choice_ack_recovery_filled.jpg','修复后恢复回填：实际 A 已选，129 字符理由，未提交')]
if CONTROLS:snapshots=[('artifacts/dec06_v2_subtypes_controls.jpg','子题型待核验与“接着做”：当前待命，尚无本次运行资料，暂停和接着做均禁用')]
if EMPTY_AUDIO:snapshots=[('artifacts/dec06_empty_audio_failure.png','用户保存的原始失败截图：26秒是恢复尝试耗时，缺失的是恢复记录，录音仍保留')]
if CASUAL:snapshots=[('artifacts/dec06_wording_failure.png','用户保存的旧题措辞阻塞截图：不是当前新题，不作为新题答案')]
for name,caption in snapshots:
    story.append(PageBreak());story.append(Paragraph(caption,heading))
    p=ROOT/name;w,h=PILImage.open(p).size;scale=min(505/w,650/h)
    story.append(Image(str(p),w*scale,h*scale))
out=ROOT/('output/pdf/task_type_handbook_2026-12-06_v2_compact_dashboard.pdf' if DASHBOARD else 'output/pdf/task_type_handbook_2026-12-06_v2_choice_ack.pdf')
if CONTROLS:out=ROOT/'output/pdf/task_type_handbook_2026-12-06_v2_subtypes_controls.pdf'
if EMPTY_AUDIO:out=ROOT/'output/pdf/task_type_handbook_2026-12-06_v2_empty_audio_repair.pdf'
if CASUAL:out=ROOT/'output/pdf/task_type_handbook_2026-12-06_v2_casual_rationale.pdf'
def footer(c,d):
    c.setFont('CN',8);c.drawString(45,25,'V2 / 2026-12-06 / 故障与修复补充 / 原版不变');c.drawRightString(550,25,str(d.page))
SimpleDocTemplate(str(out),pagesize=(595,842),leftMargin=45,rightMargin=45,topMargin=40,bottomMargin=43).build(story,onFirstPage=footer,onLaterPages=footer)
render=ROOT/('artifacts/dec06_compact_dashboard_pdf_review' if DASHBOARD else 'artifacts/dec06_choice_ack_pdf_review');render.mkdir(parents=True,exist_ok=True)
if CONTROLS:render=ROOT/'artifacts/dec06_subtypes_controls_pdf_review';render.mkdir(parents=True,exist_ok=True)
if EMPTY_AUDIO:render=ROOT/'artifacts/dec06_empty_audio_pdf_review';render.mkdir(parents=True,exist_ok=True)
if CASUAL:render=ROOT/'artifacts/dec06_casual_rationale_pdf_review';render.mkdir(parents=True,exist_ok=True)
pdf=pdfium.PdfDocument(str(out))
for i,page in enumerate(pdf):page.render(scale=1.1).to_pil().save(render/f'page_{i+1}.png')
print(json.dumps({'pdf':str(out),'pages':len(pdf),'render':str(render)},ensure_ascii=False))
