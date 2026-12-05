"""Render the dated v2 implementation receipt, preserving earlier PDFs."""
from pathlib import Path
import json,sys
from xml.sax.saxutils import escape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,PageBreak,Table,TableStyle,Flowable
from reportlab.lib.utils import ImageReader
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

class EvidenceDetail(Flowable):
    """PDF clipping preserves the original image and its original pixels."""
    def __init__(self,path,box):
        Flowable.__init__(self);self.path=path;self.box=box
        self.original=PILImage.open(path).size
        self.scale=min(1.25,490/box[2]);self.width=box[2]*self.scale;self.height=box[3]*self.scale
    def draw(self):
        x,y,w,h=self.box;ow,oh=self.original;scl=self.scale;c=self.canv
        c.saveState();clip=c.beginPath();clip.rect(0,0,self.width,self.height);c.clipPath(clip,stroke=0,fill=0)
        c.drawImage(ImageReader(str(self.path)),-x*scl,-(oh-y-h)*scl,width=ow*scl,height=oh*scl)
        c.restoreState()
text('整体偏好理由题 · v2 实测流程卡',True)
text(report.get('document_date','2026-12-05')+' | 独立分支 codex/overall-v2-20261204。原版及基线 PDF 保留。')
outcome=report['outcome']
identity=outcome.get('当前新题') or outcome.get('题号')
if identity:text('本题：Prompt '+str(identity.get('prompt'))+' / Run '+str(identity.get('run')))
text('实际结果：'+str(outcome.get('实际状态') or outcome.get('实际提交结果') or outcome))
for key,value in report['timing'].items():
    if isinstance(value,(float,int)):text(key+'：'+f'{value:.3f}')
    else:text(key+'：'+str(value))
if report.get('supervised_previous_question'):
    previous=report['supervised_previous_question']
    text('上一题已提交：Prompt '+previous['old_identity']['prompt']+' / Run '+previous['old_identity']['run']+'；已确认换到 '+previous['new_identity']['prompt']+'。')
    text('实际提交：'+previous['choice']+'。理由：'+previous['rationale'])
    text('上一题为助手接管提交，不能记成自动分支通过；原题18692142在重开时已不在页面，不能宣称提交了该题原有文字。')
text('选择原则：有实际差异支持时选 A/B；Both Good 或 Both Bad 必须有两边各自依据，不默认平局，不设选项配额。')
text('固定流程：GPU 整页识别 → 同题首听录 A/B → GPU 音频分析与表单定位并行 → 选择＋慢速输入理由 → 单次提交 → 实际换题确认。')
text('识别采用多个关键词组合，阈值60%；额外评分维度按真实字段分流。录音至少60%连续覆盖且有声音；覆盖不足不称完整。布局比例只做搜索提示，实际点击必须匹配真实控件。')
text('起播最多5次，每次10秒观察预算（含远程响应延迟），间隔0.2秒；连续10秒无进展保留故障。后台结果就绪取消后续短听，不要求额外暂停，不做最终理由 OCR 读回。')
text('模型分工：Gemma-4 E2B 读取当题音频；AnyAudio-Judge 7B 提供断句线索；Qwen2.5 14B 比较听感并写理由。具体执行与设备以本题运行记录为准。OCR 神经网络 CUDA 推理，CPU 仍承担形状处理、录音和界面控制。')
if report.get('model_rows'):
    story.append(PageBreak());text('每个阶段使用什么模型',True)
    text('以下以本题真实运行记录为准。未单独计时的部分明确标出，不把相减估算冒充独立推理时间。Qwen读取听音笔记，不直接听音；断句模型不是偏好投票。')
    data=[[Paragraph(escape(str(x)),s) for x in row] for row in [['阶段','模型','实际设备','计时与结果']]+report['model_rows']]
    table=Table(data,colWidths=[110,125,115,140],repeatRows=1)
    table.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.4,'#bbbbbb'),('BACKGROUND',(0,0),(-1,0),'#e2eff4')]))
    story.append(table)
if report.get('phase_rows'):
    story.append(PageBreak());text(report.get('phase_title','完整一题：各阶段实测耗时'),True)
    text(report.get('timing_note','后台模型与表单定位、网页短听重叠；不能把重叠时长重复相加。'))
    data=[[Paragraph(str(x),s) for x in row] for row in [['阶段','起止（秒）','耗时（秒）']]+report['phase_rows']]
    table=Table(data,colWidths=[260,120,110],repeatRows=1)
    table.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.4,'#bbbbbb'),('BACKGROUND',(0,0),(-1,0),'#e2eff4'),('LEFTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7)]))
    story.append(table)
if report.get('attempt_rows'):
    story.append(PageBreak());text('现场失败与恢复记录',True)
    text('以下为每次尝试起止日志的实际秒数；修改、诊断及人工等待未计入单次尝试，但包含在现场总经过中。所有原始错误、截图和录音保留。')
    text('表中保留当时的原始停止消息。“题号变化”等文字可能来自OCR波动，不代表已证实真实换题；已查明原因与恢复方法见后面的恢复卡。')
    data=[[Paragraph(escape(str(x)),s) for x in row] for row in [['尝试','秒','实际结果']]+report['attempt_rows']]
    table=Table(data,colWidths=[40,70,380],repeatRows=1)
    table.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.4,'#bbbbbb'),('BACKGROUND',(0,0),(-1,0),'#e2eff4')]))
    story.append(table)
story.append(PageBreak());text('整页证据：页首',True);picture(folder/'v2_page_00_top.png')
text('先绑定 Prompt＋Run；Start listening / Play / Pause 是播放状态，不是题型。')
initial=folder/'v2_initial_observation.json'
if initial.exists():
    observed=json.loads(initial.read_text(encoding='utf-8'))
    candidates=[r['box'] for r in observed.get('lines',[]) if 'prompt' in r.get('text','').lower() and 'run' in r.get('text','').lower() and r.get('box')]
    fresh=folder/'v2_recovery_current_top.png'
    if candidates and fresh.exists():
        points=[p for q in candidates for p in q];left=min(p[0] for p in points)-8;top=min(p[1] for p in points)-8
        right=max(p[0] for p in points)+8;bottom=max(p[1] for p in points)+8
        text('本轮重新读取的题号局部（原图在PDF内裁切显示，未改写像素）：')
        story.append(EvidenceDetail(fresh,(left,top,right-left,bottom-top)))
text('整页截图保留原分辨率，可放大查看。恢复轮复用的同题首听前整页证据不代表本轮重新进行了首听。')
story.append(PageBreak());text('整页证据：页尾',True);picture(folder/'v2_page_bottom.png')
text('页中重叠截图、原始 OCR、匹配分组和实际锚点保存在本题 v2_page_scan.json。整页扫描后回到同题已核验位置，再启动播放。')
submitted_example=ROOT/'artifacts/v2_supervised_current_filled.png'
if report.get('supervised_previous_question') and submitted_example.exists():
    story.append(PageBreak());text('实际控件布局：已提交示例',True);picture(submitted_example)
    text('上一题16454186 / 34150的提交前画面，只演示同类题布局。新题不复用这题的录音、偏好或理由。该次为助手接管，不作为自动分支通过证据。')
    text('从上到下：Overall Preference四选项 → 至少50字符的Rationale → Cannot evaluate原因区 → Submit ratings。布局只帮助搜索，实际操作仍定位当前题真实控件。')
story.append(PageBreak());text('理由写法与恢复规则',True)
rules=json.loads((ROOT/'assets/task_type_snapshots/overall_v2_rationale_rules.json').read_text(encoding='utf-8'))
text('8种结构：先偏好后差异、先差异后偏好、直接对比、轻微偏好、共同具体优点、共同具体缺点、不同优点下的平局、语气与内容适配。仅为措辞建议。')
for k,v in rules['topics'].items():text(k+'：'+', '.join(v))
text('不得编造听感、复用其他题答案或以纯时长判偏好。已有用户文字和选择继续保护。每次失败、停止、恢复与成功方法写入 handbook；有效同题录音可按题号和哈希恢复，不重跑整题。')
text('远程显示：原始比例下黑边不属于页面。依据实际画面边界定位滚动区域；不改变截图坐标映射。题号使用与实际显示尺度对应的GPU读取，多帧完整Prompt＋Run绑定，不按相似度改数字。')
text('输入恢复：已观察到远程丢失按键释放导致连字。v2每个字符只按下一次，额外发送释放，仍保留词间和标点慢速停顿。只可修正助手本轮自有文字，用户文字不覆盖。')
story.append(PageBreak());text('等待时间、起波与回到A怎么看',True)
text('0.2秒：起播状态读取之间的等待。0.35秒：录音期间读取网页进度之间的等待。一次循环还包含截图和GPU推理；音频在网页持续播放，不是每次轮询都让音频额外等这些时间。')
text('Start或Play点击后的观察预算10秒，依据本机真实数秒远程响应延迟调整。最多5次起播尝试，只有重新定位或真实状态变化才继续，不在同一失败位置反复点。播放中计时连续10秒无进展则保留故障。')
text('12次仅用于读数倒退或跳进时的新帧异常复核，不是点击Start十二次。通常一轮读取即可。没有“总时长再加25秒”的固定尾部等待。')
text('题型组合匹配至少60%，额外评分维度仍否决本分支。A/B各自实际录音至少60%且有声音；只分析提供的真实区间，不编造缺失内容。网页首听100%解锁与助手是否录到完整音频是两件事。')
text('分析期间网页A/B每次短听3–7秒，是已经保存录音后的复听，不是重新做第一题，也不保存成新的评分录音。GPU同时分析本题已有文件。已绑定题号和哈希的有效证据保留，结果就绪取消后续短听。')
text('日志phase区分“识别恢复”“录音”“分析中网页复听”“表单回填”。同题恢复不重算成新题；实际换题才建立新题绑定。用户文字和选择始终单独保护。')
story.append(PageBreak());text('这次查明的问题与固定恢复方法',True)
for line in [
    '1. 题号局部框逐轮缩小：固定首次真实定位的区域，下一帧GPU重新读数字。区域缓存不是题号缓存，不修改数字。',
    '2. Start可见而A被底部栏遮挡：同题小幅滚动，定位真实A按钮与零点；题号滚出视野时保留有界自有滚动范围，人工介入或完整不同题号立即失效。',
    '3. 按键已发送但画面仍旧：等待实际状态，不把一秒旧帧当作按钮无响应；点击前位置变化先取消，重新定位后再操作。',
    '4. Pause与计时粘连、冒号遗漏：标题、按钮、计时分开局部读取；计时两尺度一致、总长匹配才接受。仅容许标点遗漏，不把O等字母改成数字。',
    '5. 表单已可见却反复滚动：保留长Rationale标题；实际四选项、理由下限和页脚齐全时读取，Compare标题可在视窗外；其他题型不套单项模板。',
    '6. 远程连字：每字符仅按下一次，冗余释放，保留词间和标点慢速停顿；只修正助手自有文字，已有用户文字不清空。',
    '7. 模型顺序偏差：AB与BA都选第二段，映射回原A/B后冲突。保留不提交，不默认平局；本次E4B诊断也未解决，当前仍待实际听感。']:
    text(line)
story.append(PageBreak());text('表单找不到：通用恢复卡',True)
text('已知原因：评分行和理由出现时，sticky Submit 也常驻可见，但真正页尾尚在下方。旧逻辑误向上滚，造成连续定位失败。')
for line in (ROOT/'docs/task_type_handbook/v2_runtime/FORM_RECOVERY.md').read_text(encoding='utf-8').splitlines():
    if line[:1].isdigit():text(line)
text('回归：'+json.dumps(report['validation'],ensure_ascii=False))
text(report.get('scope_statement','范围：仅报告已记录的验证阶段；本版当前现场提交尚未完成，不能保证未来所有页面零故障。详见本分支 handbook 和证据 JSON 中的源码 SHA256。'))
out=ROOT/report.get('pdf_name','output/pdf/task_type_handbook_2026-12-05_v2_status.pdf');out.parent.mkdir(parents=True,exist_ok=True)
def footer(canvas,doc):
    canvas.setFont('CN',8);canvas.drawString(42,23,report.get('document_date','2026-12-05')+' · v2 现场记录')
    canvas.drawRightString(553,23,str(doc.page))
SimpleDocTemplate(str(out),pagesize=(595,842),leftMargin=42,rightMargin=42,topMargin=42,bottomMargin=42).build(story,onFirstPage=footer,onLaterPages=footer)
doc=pdfium.PdfDocument(str(out));thumbs=[]
render=ROOT/'tmp/pdfs/v2_verified';render.mkdir(parents=True,exist_ok=True)
for i,page in enumerate(doc):
    image=page.render(scale=1.3).to_pil();image.save(render/f'page_{i+1}.png');image.thumbnail((397,562));thumbs.append(image.copy())
contact=PILImage.new('RGB',(397*2,562*((len(thumbs)+1)//2)),'#cccccc')
for i,image in enumerate(thumbs):contact.paste(image,((i%2)*397,(i//2)*562))
contact.save(render/'contact.png');print(out);print('pages',len(doc))
