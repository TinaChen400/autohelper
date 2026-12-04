"""Build the offline screenshot handbook; does not access UI or load models."""
from pathlib import Path
import hashlib, json, shutil
from xml.sax.saxutils import escape
from PIL import Image as PILImage
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
import pypdfium2 as pdfium
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
ASSET=ROOT/'assets/task_type_snapshots/overall_preference_rationale'
OUT=ROOT/'output/pdf'; TMP=ROOT/'tmp/pdfs/task_type_handbook'
for d in (ASSET,OUT,TMP):d.mkdir(parents=True,exist_ok=True)
inputs={
 'page.png':Path('C:/Users/hc400/AppData/Local/Temp/codex-clipboard-0a7fefbf-2952-4849-afa0-b087ccfb1572.png'),
 'failure.png':Path('C:/Users/hc400/AppData/Local/Temp/codex-clipboard-c0037227-cec8-4ecf-8646-cb2417b815fc.png')}
for name,src in inputs.items():
 if not (ASSET/name).exists():shutil.copy2(src,ASSET/name)
im=PILImage.open(ASSET/'page.png')
im.crop((665,190,1715,785)).save(ASSET/'header_players_detail.png')
im.crop((675,798,1710,1228)).save(ASSET/'form_detail.png')

pdfmetrics.registerFont(TTFont('CN','C:/Windows/Fonts/msyh.ttc'))
pdfmetrics.registerFont(TTFont('CNBold','C:/Windows/Fonts/msyhbd.ttc'))
styles={
 'title':ParagraphStyle('title',fontName='CNBold',fontSize=23,leading=33,textColor=colors.HexColor('#153654'),spaceAfter=14),
 'sub':ParagraphStyle('sub',fontName='CNBold',fontSize=14,leading=22,textColor=colors.HexColor('#176b83'),spaceBefore=12,spaceAfter=8),
 'body':ParagraphStyle('body',fontName='CN',fontSize=10,leading=17,spaceAfter=8,wordWrap='CJK'),
 'small':ParagraphStyle('small',fontName='CN',fontSize=8,leading=13,spaceAfter=7,wordWrap='CJK'),
 'cell':ParagraphStyle('cell',fontName='CN',fontSize=9,leading=15,wordWrap='CJK')}
story=[]; source=[]
def p(text,kind='body'):
 story.append(Paragraph(escape(text).replace('\n','<br/>'),styles[kind]));source.append(text+'\n')
def title(n,text):
 if n>1:story.append(PageBreak())
 p(f'{n:02d}  {text}','title')
def image(name,width,maxheight):
 path=ASSET/name; w,h=PILImage.open(path).size; ratio=min(width/w,maxheight/h)
 story.append(Image(str(path),width=w*ratio,height=h*ratio));story.append(Spacer(1,9))
 source.append(f'![{name}](../../assets/task_type_snapshots/overall_preference_rationale/{name})\n')
def table(headers,rows,widths):
 data=[[Paragraph(escape(str(x)),styles['cell']) for x in row] for row in [headers]+rows]
 t=Table(data,colWidths=widths,hAlign='LEFT')
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dfedf3')),('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.4,colors.HexColor('#cbd9df')),('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
 story.append(t);story.append(Spacer(1,9))
 source.append('\n'+' | '.join(headers)+'\n'+'\n'.join(' | '.join(map(str,r)) for r in rows)+'\n')

title(1,'题型截图与流程手册')
p('整体偏好理由题 · 首份登记 · 2026-12-04','sub')
p('用途：把真实页面、识别条件、模型分工和恢复边界放在一起。以后每种题型按相同格式登记；本版仅完整收录这一种题型，不代表全部题型已完成审计。')
image('page.png',499,292)
p('图 1  用户提供的原始页面截图。Prompt #18691647 / Run #34859。','small')
table(['这张图证明什么','这张图不能证明什么'],[
 ['页面是无参考对话 A/B；实际表单只有 Overall Preference 与 Rationale。','不能证明助手录到了声音，也不能证明模型已分析完成。'],
 ['A 显示 1:04/1:04，B 显示 0:59/0:59，均标有 Heard in full。','网页完成播放不等于本机系统输出录音有效。'],
 ['题型固定名称：单项整体偏好＋理由题。','相同标题或 Play/Pause 状态不能单独决定题型。']], [249,250])
p('范围：仅使用保存截图、日志和源码。未读取当前网页、未启动 OCR 或音频模型；本手册是文档交付，不是修复通过或在线执行成功报告。','small')

title(2,'识别卡：看到什么才确认')
image('header_players_detail.png',499,292)
p('图 2  页首说明与 A/B 播放器局部放大；完整题号见图 1。','small')
image('form_detail.png',499,210)
p('图 3  实际完整表单：四个偏好选项，理由至少 50 字符。','small')
p('确认顺序','sub')
p('① 绑定 Prompt＋Run 和本题像素。② 根据实际说明初判无参考对话。③ 网页完整听录 A→B。④ 录音与起止证据通过后，核验实际只有 overall＋rationale，才确认生产分支。')
p('重要提醒：题号识别、播放器识别、完整表单核验、有效录音和模型结果是五种独立状态。首听前的题型初判不能冒充最终字段确认。')

title(3,'执行卡：从识别到回填')
table(['阶段','内部行为与通过条件'],[
 ['01 绑定本题','读取完整题号与实际说明；缓存局部像素、控件布局。内容或题号变化时重新核验。'],
 ['02 环境检查','核验 CUDA 音频环境；就绪仅表示环境可用，不表示模型已完成推理。'],
 ['03 完整录 A','本题 64 秒。网页播放，本机系统输出回环录音；核验起点、连续进度及终点。'],
 ['04 验证 A','文件必须已保存、有非零信号，长度与完整播放证据一致。失败即离开当前流程，不进入 B。'],
 ['05 完整录 B','本题 59 秒；采用同样的完整性检查。不能凭网页 Heard in full 跳过录音。'],
 ['06 核验表单','实际字段绑定本题；缺字段或出现独立维度时按实际题型处理。'],
 ['07 后台分析','断句线索→完整音频分段笔记→文字正反比较→理由。网页 A/B 短听与分析并行。'],
 ['08 结果衔接','结果就绪取消后续短听；确认网页暂停；校验题号、音频哈希、证据与版本。'],
 ['09 回填与提交','选择整体偏好；保护已有文字，慢速逐字输入并最终读回。提交服从当次授权。']], [93,406])
p('恢复分支','sub')
p('有效同题录音、笔记与结果通过核验时可恢复；静音或不完整录音不能复用。当前外层恢复仍会新建流程对象并重新进入题号核验，因此用户会看到入口状态再次出现。')
p('结果后的额外导航：当前代码仍有题号验证与向下滚动定位评分区，优先缓存复用，失败时可能追加识别。本题尚未到达该路径。','small')

title(4,'模型卡与时间卡')
table(['组件','设备 / 输入','职责'],[
 ['RapidOCR＋图像处理','CPU，OCR 最多 4 线程','题号、标签、计时文字；像素、按钮图标、波形几何识别。未启用 GPU OCR。'],
 ['AnyAudio-Judge 7B','GPU / 完整 A、B','先检查断句与短语中断线索；不能替代整体偏好。可复用绑定有效的同题证据。'],
 ['Gemma-4 E2B','GPU / 全音频分段','默认每段最多 27 秒；覆盖全部音频，交替处理 A/B 片段，生成具体听感笔记。'],
 ['Qwen2.5 14B','本机文字推理路径 / 笔记','不直接听录音；文字正反比较、必要证据复核、选择与简短理由。实际 GPU 驻留须以运行证据为准。'],
 ['Gemma-4 E4B','明确启用的离线诊断','这类已登记题型默认不自动追加 E4B 或完整音频 AB/BA 比较。']], [100,151,248])
table(['时间设置','实际含义'],[
 ['完整播放','A 64 秒＋B 59 秒，另加定位、保存等耗时；不含模型分析。'],
 ['播放观察','循环等待约 0.35 秒，另加识别耗时；15 秒无进展报错；播放期限为该段时长＋25 秒。'],
 ['起播核验','最多 12 次，每次间隔 0.2 秒，另加识别耗时；重新定位后最多另试两次。'],
 ['分析期间短听','每段 3–7 秒；段间 0.4–1.2 秒；首轮从起点，后续可随机；只通过网页播放。'],
 ['模型时间上限','总分析进程上限 900 秒；主要 Qwen 文字请求 70 秒。均为超时限额，不是固定停顿。'],
 ['恢复与人工操作','错误恢复等待 2、4、6…秒，封顶 15 秒；人工鼠标停稳 1.2 秒后再核验。'],
 ['理由输入','物理按键慢速输入，有词间及标点停顿；总耗时依文本和输入计划变化，不固定。']], [107,392])

title(5,'故障卡：为什么又回第一题')
image('failure.png',250,244)
p('图 4  用户提供的失败界面。81 秒是界面显示的本次尝试耗时，不是模型推理耗时。','small')
table(['时间（日志 UTC）','本题实际经历'],[
 ['21:42:43 → 21:43:59','核对题号，开始录 A，录音全静音失败。'],
 ['21:44:01 → 21:45:13','新建恢复流程，再核对题号、再录 A，仍全静音。'],
 ['21:45:17 → 21:46:21','再次恢复，此次因窗口遮挡中断。遮挡不是前两次静音失败的起因。'],
 ['21:46:27 → 21:47:48','再核对题号、录 A；全静音达到同类错误 3 次上限，停止。']], [133,366])
p('已核验结论','sub')
p('最后一次 whole.wav 保存成功，72.2 秒、16 位双声道，PCM 全为 0；设备为“扬声器 (3- iKF V12 USB)”。没有有效 A，也未进入 B 和模型推理。远端声音传输、静音或输出路由哪一项造成无信号，现有材料不能确定。')
p('界面误解来自两个实现：① 每次恢复新建 ConversationAuto 并重新 run()；② 每次发送 conversation_reset，题数等于起始数＋已完成数。本题未完成，计数一直为第 1 题。')
p('现状：同类错误 3 次或总失败 5 次停止。全静音当前被当作普通可恢复错误，导致重复等待整段 A。建议：及早检测无信号、保留阶段、分开显示识别/录音/模型状态。这些建议尚未实施。','small')

title(6,'保存位置与后续登记规范')
p('以后每种题型保存一张“截图＋流程卡”','sub')
p('一型一档：固定名称与代码 profile；原始页首截图和完整表单截图；示例 Prompt/Run；识别条件及易混题型；录音顺序与模型分工；等待/重试/停止条件；实际案例和验证范围。新题复用流程，不能复用别题答案或听感。')
p('本次文件','sub')
p('可读文档：docs/task_type_handbook/overall_preference_rationale.md\n总索引：docs/task_type_handbook/README.md\n原始截图与局部图：assets/task_type_snapshots/overall_preference_rationale/\n机器登记：assets/task_type_snapshots/overall_preference_rationale.json\n本手册：output/pdf/task_type_handbook.pdf','small')
p('证据与版本','sub')
p('流程依据：conversation_auto.py、isolated_ocr.py、conversation_listening.py、conversation_replay.py、conversation_pipeline.py、direct_delivery_notes.py、gemma_audio_probe.py、overall_delivery_review.py、paired_preference_check.py、conversation_rationale.py、human_mouse.py。','small')
p('案例目录：artifacts/conversation_auto/20261204_214243_832667、20261204_214401_186866、20261204_214517_765574、20261204_214627_308425。重点材料：events.jsonl、continuous_recovery.json、capture_A/capture_status.json、capture_A/whole.wav。','small')
files=['conversation_auto.py','isolated_ocr.py','audio_lab/direct_delivery_notes.py','audio_lab/overall_delivery_review.py']
hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
for name,digest in hashes.items():p(name+'\nSHA256 '+digest,'small')
p('版本界限：2026-12-04 工作区源码快照；包含既有未提交修改。当前源码流程说明与历史实际执行分开记录。文档更新不改变运行行为，也不代表已完成音频回归或在线验证。','small')

pdf=OUT/'task_type_handbook.pdf'
def footer(c,doc):
 c.setStrokeColor(colors.HexColor('#d4e0e5'));c.line(48,43,547,43)
 c.setFont('CN',8);c.setFillColor(colors.HexColor('#657b89'))
 c.drawString(48,29,'AUTOHELPER · 题型截图手册 · 2026-12-04 · 离线材料')
 c.drawRightString(547,29,str(doc.page))
SimpleDocTemplate(str(pdf),pagesize=(595.28,841.89),rightMargin=48,leftMargin=48,topMargin=42,bottomMargin=57).build(story,onFirstPage=footer,onLaterPages=footer)
docs=ROOT/'docs/task_type_handbook';docs.mkdir(parents=True,exist_ok=True)
(docs/'overall_preference_rationale.md').write_text('# 整体偏好理由题：截图与流程卡\n\n'+'\n'.join(source),encoding='utf-8')
(ASSET/'evidence_manifest.json').write_text(json.dumps({'date':'2026-12-04','prompt':'18691647','run':'34859','scope':'offline_documentation_only','source_sha256':hashes,'images':{n:hashlib.sha256((ASSET/n).read_bytes()).hexdigest() for n in inputs}},ensure_ascii=False,indent=2),encoding='utf-8')
reader=PdfReader(str(pdf)); assert len(reader.pages)==6,len(reader.pages)
assert '整体偏好' in ''.join(p.extract_text() for p in reader.pages)
doc=pdfium.PdfDocument(str(pdf))
thumbs=[]
for i in range(len(doc)):
 image=doc[i].render(scale=1.25).to_pil().convert('RGB');image.save(TMP/f'page-{i+1}.png')
 image.thumbnail((397,562));thumbs.append(image)
sheet=PILImage.new('RGB',(397*3,562*2),'#d8e1e8')
for i,img in enumerate(thumbs):sheet.paste(img,((i%3)*397,(i//3)*562))
sheet.save(TMP/'contact-sheet.png')
print(json.dumps({'pdf':str(pdf),'pages':len(reader.pages),'preview':str(TMP/'contact-sheet.png')},ensure_ascii=False))
