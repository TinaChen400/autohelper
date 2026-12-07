"""Render the dated incident supplement; never touch a live desktop."""
from pathlib import Path
from xml.sax.saxutils import escape
import json,re,sys
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,PageBreak,Image
from reportlab.lib.styles import ParagraphStyle
from PIL import Image as PILImage
import pypdfium2 as pdfium
ROOT=Path(__file__).resolve().parents[1]
pdfmetrics.registerFont(TTFont('CN','C:/Windows/Fonts/msyh.ttc'))
body=ParagraphStyle('body',fontName='CN',fontSize=10,leading=17,spaceAfter=8,wordWrap='CJK')
head=ParagraphStyle('head',parent=body,fontSize=14,leading=20,keepWithNext=True)
story=[]
phone='--phone' in sys.argv
typing='--typing' in sys.argv
blocked='--blocked' in sys.argv
relaxed='--relaxed' in sys.argv
recovery='--recovery' in sys.argv
selected='--selected' in sys.argv
if relaxed or recovery:body.leading=16;body.spaceAfter=7
if recovery:body.leading=15;body.spaceAfter=6
text_only=phone or typing or blocked or relaxed or recovery
if selected:body.leading=15;body.spaceAfter=6;text_only=True
documents=['docs/releases/V2_PHONE_ALERTS_2026-12-07.md','docs/task_type_handbook/v2_runtime/PHONE_ALERTS_2026-12-07.md'] if phone else ['docs/releases/V2_PATCH_2026-12-07.md','docs/task_type_handbook/v2_runtime/FORM_AND_AUDIO_PROTOCOL_2026-12-07.md']
if typing:documents=['docs/releases/V2_TYPING_2026-12-07.md','docs/task_type_handbook/v2_runtime/TYPING_2026-12-07.md']
if blocked:documents=['docs/releases/V2_RATIONALE_FOCUS_2026-12-07.md','docs/task_type_handbook/v2_runtime/SILENT_RATIONALE_AND_FOCUS_2026-12-07.md']
if relaxed:documents=['docs/releases/V2_RELAXED_WORDING_2026-12-07.md','docs/task_type_handbook/v2_runtime/RELAXED_WORDING_2026-12-07.md']
if recovery:documents=['docs/releases/V2_RECOVERY_SOURCE_2026-12-07.md','docs/task_type_handbook/v2_runtime/EMPTY_RECOVERY_SOURCE_2026-12-07.md']
if selected:documents=['docs/releases/V2_SELECTED_FORM_2026-12-07.md','docs/task_type_handbook/v2_runtime/SELECTED_FORM_CONTEXT_2026-12-07.md']
for name in documents:
 if story:story.append(PageBreak())
 for line in (ROOT/name).read_text(encoding='utf-8').splitlines():
  if line.strip():
   line=re.sub(r'\[([^]]+)\]\([^)]+\)',r'\1',line).replace('`','').replace('**','')
   story.append(Paragraph(escape(line.lstrip('# ')),head if line.startswith('#') else body))
for f,caption in ([] if text_only else [('1_v2_stop.png','第一次：悬停提示后未读全表单，B尚未选中。'),
                  ('2_v2_stop.png','第二次：B实际已选中，随后表单轮廓计算异常。')]):
 story.append(PageBreak());story.append(Paragraph(caption,head))
 p=ROOT/'tests/fixtures/dec07_v2_hover_selection'/f
 w,h=PILImage.open(p).size;scale=min(505/w,650/h);story.append(Image(str(p),w*scale,h*scale))
if not text_only:
 story.append(PageBreak());story.append(Paragraph('第三次：观察内容完整，但旧程序因格式不符拒绝。',head))
 p=ROOT/'tests/fixtures/dec07_v2_audio_prose/failure_ui.png'
 w,h=PILImage.open(p).size;scale=min(505/w,650/h);story.append(Image(str(p),w*scale,h*scale))
out=ROOT/('output/pdf/task_type_handbook_2026-12-07_v2_phone.pdf' if phone else 'output/pdf/task_type_handbook_2026-12-07_v2_patch.pdf')
if typing:out=ROOT/'output/pdf/task_type_handbook_2026-12-07_v2_typing.pdf'
if blocked:
 for name,caption in [('tests/fixtures/dec07_v2_placeholder_ate/form.png','旧题实际理由框：灰色提示仍在，模型与 B 选择已就绪。'),('tests/fixtures/dec07_v2_context_wait/failure_ui.png','用户保存的启动失败截图：焦点或鼠标权限超时，不是模型错误。')]:
  story.append(PageBreak());story.append(Paragraph(caption,head))
  p=ROOT/name;w,h=PILImage.open(p).size;scale=min(505/w,650/h);story.append(Image(str(p),w*scale,h*scale))
 out=ROOT/'output/pdf/task_type_handbook_2026-12-07_v2_rationale_focus.pdf'
if relaxed:
 story.append(PageBreak());story.append(Paragraph('旧题待复核反例：选择 A 已保留，文案被风格检查阻塞。',head))
 p=ROOT/'tests/fixtures/dec07_v2_locked_reason/failure_ui.png'
 w,h=PILImage.open(p).size;scale=min(505/w,650/h);story.append(Image(str(p),w*scale,h*scale))
 out=ROOT/'output/pdf/task_type_handbook_2026-12-07_v2_relaxed_wording.pdf'
if recovery:
 story.append(PageBreak());story.append(Paragraph('原始失败：空失败目录被当作录音恢复来源，缺少 A_playback.json。',head))
 p=ROOT/'tests/fixtures/dec07_v2_empty_recovery/failure_ui.png'
 w,h=PILImage.open(p).size;scale=min(505/w,650/h);story.append(Image(str(p),w*scale,h*scale))
 out=ROOT/'output/pdf/task_type_handbook_2026-12-07_v2_recovery_source.pdf'
def footer(c,d):
 c.setFont('CN',8);c.drawString(45,25,'V2 / 2026-12-07 / 仅离线修复与验收');c.drawRightString(550,25,str(d.page))
if selected:
 story.append(PageBreak());story.append(Paragraph('原始保存截图：Conversation B 已选中，理由框尚为空。',head))
 p=ROOT/'tests/fixtures/dec07_v2_selected_form_context/selected_B.png'
 w,h=PILImage.open(p).size;scale=min(505/w,650/h);story.append(Image(str(p),w*scale,h*scale))
 out=ROOT/'output/pdf/task_type_handbook_2026-12-07_v2_selected_form.pdf'
SimpleDocTemplate(str(out),pagesize=(595,842),leftMargin=45,rightMargin=45,topMargin=40,bottomMargin=43).build(story,onFirstPage=footer,onLaterPages=footer)
render=ROOT/('artifacts/dec07_phone_pdf_review' if phone else 'artifacts/dec07_patch_pdf_review');render.mkdir(exist_ok=True)
if typing:render=ROOT/'artifacts/dec07_typing_pdf_review';render.mkdir(exist_ok=True)
if blocked:render=ROOT/'artifacts/dec07_rationale_focus_pdf_review';render.mkdir(exist_ok=True)
if relaxed:render=ROOT/'artifacts/dec07_relaxed_wording_pdf_review';render.mkdir(exist_ok=True)
if recovery:render=ROOT/'artifacts/dec07_recovery_source_pdf_review';render.mkdir(exist_ok=True)
if selected:render=ROOT/'artifacts/dec07_selected_form_pdf_review';render.mkdir(exist_ok=True)
pdf=pdfium.PdfDocument(str(out))
for i,page in enumerate(pdf):page.render(scale=1).to_pil().save(render/f'page_{i+1}.png')
print(json.dumps({'pdf':str(out),'pages':len(pdf),'render':str(render)}))
