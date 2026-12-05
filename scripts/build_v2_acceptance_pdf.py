"""Render the dated v2 implementation receipt, preserving earlier PDFs."""
from pathlib import Path
import json,sys
from xml.sax.saxutils import escape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,PageBreak
from reportlab.lib.styles import ParagraphStyle
import pypdfium2 as pdfium
from PIL import Image as PILImage
ROOT=Path(__file__).resolve().parents[1]
pdfmetrics.registerFont(TTFont('CN','C:/Windows/Fonts/msyh.ttc'))
s=ParagraphStyle('body',fontName='CN',fontSize=10,leading=17,spaceAfter=9)
t=ParagraphStyle('title',parent=s,fontSize=20,leading=28,spaceAfter=20)
report=json.loads((ROOT/(sys.argv[1] if len(sys.argv)>1 else 'artifacts/v2_acceptance.json')).read_text(encoding='utf-8'))
folder=ROOT/report['onsite_folder'];story=[]
def text(x,title=False):story.append(Paragraph(escape(str(x)),t if title else s))
def picture(path):
    image=PILImage.open(path);w,h=image.size;scale=min(500/w,480/h)
    story.append(Image(str(path),width=w*scale,height=h*scale))
text('整体偏好理由题 · v2 实测流程卡',True)
text(report.get('document_date','2026-12-05')+' | 独立分支 codex/overall-v2-20261204。原版及基线 PDF 保留。')
text('验证结果：'+json.dumps(report['outcome'],ensure_ascii=False))
text('计时：'+json.dumps(report['timing'],ensure_ascii=False))
text('选择原则：有实际差异支持时选 A/B；Both Good 或 Both Bad 必须有两边各自依据，不默认平局，不设选项配额。')
text('固定流程：GPU 整页识别 → 同题首听录 A/B → GPU 音频分析与表单定位并行 → 选择＋慢速输入理由 → 单次提交 → 实际换题确认。')
text('识别采用多个关键词组合，阈值60%；额外评分维度按真实字段分流。录音至少60%连续覆盖且有声音；覆盖不足不称完整。布局比例只做搜索提示，实际点击必须匹配真实控件。')
text('起播最多5次，每次3秒观察预算，间隔0.2秒；连续10秒无进展保留故障。后台结果就绪取消后续短听，不要求额外暂停，不做最终理由 OCR 读回。')
text('模型：Gemma-4 E2B 读取当题音频；AnyAudio-Judge 7B 提供断句线索；Qwen2.5 14B 比较听感并写理由。OCR 神经网络 CUDA 推理，CPU 仍承担形状处理、录音和界面控制。')
story.append(PageBreak());text('整页证据：页首',True);picture(folder/'v2_page_00_top.png')
text('先绑定 Prompt＋Run；Start listening / Play / Pause 是播放状态，不是题型。')
story.append(PageBreak());text('整页证据：页尾',True);picture(folder/'v2_page_bottom.png')
text('页中重叠截图、原始 OCR、匹配分组和实际锚点保存在本题 v2_page_scan.json。整页扫描后回到同题已核验位置，再启动播放。')
story.append(PageBreak());text('理由写法与恢复规则',True)
rules=json.loads((ROOT/'assets/task_type_snapshots/overall_v2_rationale_rules.json').read_text(encoding='utf-8'))
text('8种结构：先偏好后差异、先差异后偏好、直接对比、轻微偏好、共同具体优点、共同具体缺点、不同优点下的平局、语气与内容适配。仅为措辞建议。')
for k,v in rules['topics'].items():text(k+'：'+', '.join(v))
text('不得编造听感、复用其他题答案或以纯时长判偏好。已有用户文字和选择继续保护。每次失败、停止、恢复与成功方法写入 handbook；有效同题录音可按题号和哈希恢复，不重跑整题。')
story.append(PageBreak());text('表单找不到：通用恢复卡',True)
text('已知原因：评分行和理由出现时，sticky Submit 也常驻可见，但真正页尾尚在下方。旧逻辑误向上滚，造成连续定位失败。')
for line in (ROOT/'docs/task_type_handbook/v2_runtime/FORM_RECOVERY.md').read_text(encoding='utf-8').splitlines():
    if line[:1].isdigit():text(line)
text('回归：'+json.dumps(report['validation'],ensure_ascii=False))
text('范围：仅报告已记录的验证阶段；本版当前现场提交尚未完成，不能保证未来所有页面零故障。详见本分支 handbook 和证据 JSON 中的源码 SHA256。')
out=ROOT/report.get('pdf_name','output/pdf/task_type_handbook_2026-12-05_v2_status.pdf');out.parent.mkdir(parents=True,exist_ok=True)
SimpleDocTemplate(str(out),pagesize=(595,842),leftMargin=42,rightMargin=42,topMargin=42,bottomMargin=42).build(story)
doc=pdfium.PdfDocument(str(out));thumbs=[]
render=ROOT/'tmp/pdfs/v2_verified';render.mkdir(parents=True,exist_ok=True)
for i,page in enumerate(doc):
    image=page.render(scale=1.3).to_pil();image.save(render/f'page_{i+1}.png');image.thumbnail((397,562));thumbs.append(image.copy())
contact=PILImage.new('RGB',(397*2,562*((len(thumbs)+1)//2)),'#cccccc')
for i,image in enumerate(thumbs):contact.paste(image,((i%2)*397,(i//2)*562))
contact.save(render/'contact.png');print(out);print('pages',len(doc))
