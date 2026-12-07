"""Build the December 7 final V2 summary without touching the desktop."""
from pathlib import Path
from xml.sax.saxutils import escape
import json,re
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,PageBreak,Image,Spacer
from reportlab.lib.styles import ParagraphStyle
from PIL import Image as PILImage
import pypdfium2 as pdfium
ROOT=Path(__file__).resolve().parents[1]
pdfmetrics.registerFont(TTFont('CN','C:/Windows/Fonts/msyh.ttc'))
body=ParagraphStyle('body',fontName='CN',fontSize=10,leading=15,spaceAfter=7,wordWrap='CJK')
heading=ParagraphStyle('heading',parent=body,fontSize=13,leading=19,spaceBefore=5,spaceAfter=9,keepWithNext=True,textColor='#16345b')
title=ParagraphStyle('title',parent=heading,fontSize=18,leading=24,spaceAfter=15)
small=ParagraphStyle('small',parent=body,fontSize=9,leading=13)
text=(ROOT/'docs/releases/V2_FINAL_2026-12-07.md').read_text('utf-8')
sections=re.split(r'^## ',text,flags=re.M)
story=[]
def add(block):
 for line in block.splitlines():
  if not line.strip():continue
  if line.startswith('# '):story.append(Paragraph(escape(line[2:]),title))
  else:story.append(Paragraph(escape(line),body))
def section(i):
 head,content=sections[i].split('\n',1);story.append(Paragraph(escape(head),heading));add(content)
add(sections[0]);section(1)
story.append(PageBreak());section(2);section(3);section(4)
story.append(PageBreak());section(5)
story.append(Paragraph('原始反例：恢复指向空目录',heading))
p=ROOT/'tests/fixtures/dec07_v2_empty_recovery/failure_ui.png';w,h=PILImage.open(p).size;scale=min(440/w,360/h)
story.append(Image(str(p),w*scale,h*scale))
story.append(Spacer(1,8));story.append(Paragraph('此截图只记录旧故障，不是新指令。修复后以同题真实录音与播放证明选择恢复来源；选中后表单上下文的独立截图和逐次 PDF 仍保留在手册中。',small))
def footer(canvas,doc):
 canvas.setFont('CN',8);canvas.setFillColorRGB(.35,.4,.47)
 canvas.drawString(43,24,'V2 今日最终汇总 / 2026-12-07 / Europe-London')
 canvas.drawRightString(552,24,str(doc.page))
out=ROOT/'output/pdf/task_type_handbook_2026-12-07_v2_final.pdf'
SimpleDocTemplate(str(out),pagesize=(595,842),leftMargin=43,rightMargin=43,topMargin=38,bottomMargin=43).build(story,onFirstPage=footer,onLaterPages=footer)
render=ROOT/'artifacts/dec07_final_pdf_review';render.mkdir(exist_ok=True)
pdf=pdfium.PdfDocument(str(out))
for i,page in enumerate(pdf):page.render(scale=1.2).to_pil().save(render/f'page_{i+1}.png')
print(json.dumps({'pdf':str(out),'pages':len(pdf),'render':str(render)}))
