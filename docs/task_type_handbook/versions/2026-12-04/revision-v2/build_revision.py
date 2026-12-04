"""Render the user's proposed v2 workflow. Documentation only."""
from pathlib import Path
from xml.sax.saxutils import escape
import hashlib,json
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from PIL import Image as PILImage
import pypdfium2 as pdfium
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
ASSET=ROOT/'assets/task_type_snapshots/overall_preference_rationale'
TMP=ROOT/'tmp/pdfs/task_type_handbook_v2';TMP.mkdir(parents=True,exist_ok=True)
pdfmetrics.registerFont(TTFont('CN','C:/Windows/Fonts/msyh.ttc'))
pdfmetrics.registerFont(TTFont('CB','C:/Windows/Fonts/msyhbd.ttc'))
styles={k:ParagraphStyle(k,fontName='CB' if k in ('title','sub') else 'CN',fontSize=size,leading=lead,spaceAfter=8,wordWrap='CJK',textColor=colors.HexColor('#153654')) for k,size,lead in [('title',22,31),('sub',13,21),('body',10,17),('small',8,13),('cell',9,15)]}
story=[];md=['# 整体偏好理由题 · 2026-12-04 v2\n\n状态：用户拟改流程，尚未实施到程序。\n']
def p(s,k='body'):
 story.append(Paragraph(escape(s).replace('\n','<br/>'),styles[k]));md.append(s+'\n')
def title(s):
 if story:story.append(PageBreak())
 p(s,'title')
def table(head,rows,widths):
 data=[[Paragraph(escape(str(s)),styles['cell']) for s in row] for row in [head]+rows]
 t=Table(data,colWidths=widths)
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e2eff4')),('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.4,colors.HexColor('#ccdbe1')),('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
 story.extend([t,Spacer(1,10)]);md.append(' | '.join(head)+'\n'+'\n'.join(' | '.join(r) for r in rows)+'\n')
title('01  新版流程卡')
p('整体偏好理由题 · 2026-12-04 · v2','sub')
p('按用户本轮要求整理的目标流程。原版 v1 固定保留；本版只修改流程设计和文档，不代表程序已经按新流程运行，不授权当前在线操作。')
p('实现约束：后续基于当前版本另建 Git 分支和独立工作目录开发 v2；保留当前分支、现有模式和启动位置。本轮只登记设计，尚未创建或切换开发分支。','small')
img=PILImage.open(ASSET/'form_detail.png');w,h=img.size
story.append(Image(str(ASSET/'form_detail.png'),width=499,height=499*h/w))
p('页面依据：用户原截图，Prompt #18691647 / Run #34859。实际表单为 Overall Preference＋Rationale。截图提供字段证据，不能提供听感。','small')
table(['顺序','v2 目标行为'],[
 ['1 先认题型','先看说明中的关键含义与相关标签；知道比较什么、预计填什么、内容大概是什么。不逐字匹配，不先跑完整页面核对。'],
 ['2 直接开始录音','不把音频环境预检设为独立步骤。定位到 Start listening 就启动；已手动播放或已有进度时，定位真实播放控件，回零后重播。'],
 ['3 录 A，再录 B','尽量从起点录到结束；允许大部分录音进入分析。不再给 A/B 各加独立完整性检查关卡。定位、起播、录音保存仍保留。'],
 ['4 三路并行','A/B 可用后：表单核实、GPU 后台分析、网页短听同时推进，不串行等待表单逐字读全。'],
 ['5 结果就绪即回填','无需先停止网页播放；直接选择 Overall Preference，慢速输入理由。'],
 ['6 填完即提交','取消最终 OCR 读回和重复答案核验；输入动作完成后直接衔接 Submit。']], [94,405])

title('02  识别与录音规则')
p('题型采用组合匹配，不采用整段精确匹配','sub')
table(['证据组','识别方法草案'],[
 ['比较对象','组合识别 A/B、versions/conversation、Speaker 等含义。允许大小写、空白、标点与常见 OCR 错误；不能只靠标题或一个词。'],
 ['任务目标','捕捉整体比较、偏好、judge how it is spoken 等相关语义，与比较对象共同支持候选题型。'],
 ['预计回填','找到 Overall Preference 或 Rationale 的部分标签就增加支持，不要求说明和字段每个字都一样。'],
 ['冲突信息','reference / who is speaking / Persona、其他独立评分维度出现时，做局部核实，避免误套本题型。单个歧义词本身不应触发整页循环。'],
 ['实际表单','录完后与分析并行核实字段；部分可读且相互支持即可继续分析，信息不足不反复回到入口。明确冲突时才更正分支。']], [95,404])
p('用户确定门槛：题型组合匹配度达到 60% 即可继续，不要求逐字一致。按相关关键词和语义证据组计算，不是整页字符相同比例，也不是模型正确率。各组计分权重、冲突处理细节与局部读取次数仍待实现确定；明确其他题型要求时不能仅凭共有词套用。','small')
p('播放与录音','sub')
p('Start listening 可用：定位后点击启动录音流程。A/B 已有进度或手动播过：按当前播放器状态处理，定位真实播放头并回到起点，再重播相应 A 或 B；不是盲目连续点击 Play，也不额外完整播放一遍才开始录音。')
p('保留题号和文件关联、真实起播定位与录音保存，但这些是随流程保存的元数据，不作为用户可见的“页面核对”前置大步骤。')
p('用户确定门槛：A、B 各自录到预计时长的至少 60%，并确实包含该段声音，即可进入分析，不再要求完整录完。覆盖率按实际采到的本题播放区间计算，录制前等待和重复录制不能凑比例；不要求有声采样占 60%。本例 A 至少 38.4 秒、B 至少 35.4 秒。实际缺失区间须记录，不能声称完整听录或编造未录到的听感。完全没有录音或全静音则报告无有效音频，避免重复整段空录。')
p('音频环境：取消独立预检和每题重复准备；录音或 GPU 调用真实失败时直接报告具体错误并停止，不先跑诊断。听得到网页声音与录到系统输出仍是不同状态。','small')

title('03  并行结构与模型')
p('先有本题 A/B 录音，再并行推进三个任务','sub')
table(['并行分支','工作内容','完成后'],[
 ['表单线程','只读局部标签、选择项和理由框；宽松匹配确认实际字段，定位回填控件。','与候选题型相符就提供控件位置；明确冲突才改分支。'],
 ['GPU 分析线程','读取本题录音生成证据、选择和理由。模型按显存顺序调度。','发布结果；不等待网页短听完成。'],
 ['网页短听线程','网页 A/B 定位、起播和短听，不保存第二份录音，不本地复播。','结果就绪撤销后续短听动作；不要求把已播放的音频暂停才回填。']], [84,262,153])
p('新版要求所有页面 OCR 推理走 GPU，包括题型、题号、播放器文字和表单标签的检测及识别，不静默回退 CPU。当前旧代码仍是 CPU OCR，新分支需验证实际执行设备；GPU OCR 不可用时明确报告。截图、文件保存和控制调度仍需少量 CPU。三个工作分支并行不代表多个大模型同时占满 GPU；OCR 与音频模型须协调显存。网页操作也须协调，避免短听滚动/抢焦点破坏回填。','small')
table(['模型','本版处理'],[
 ['Gemma-4 E2B','保留主音频听感模型角色，GPU 分析；只依据实际收到的音频，不编造缺失段。'],
 ['Qwen2.5 14B','保留根据听感笔记比较并生成理由的角色；文字模型不直接听音。GPU 使用须有实际运行证据。'],
 ['AnyAudio-Judge 7B','原流程有断句线索步骤；本轮未明确决定删除或保留。列为提速评估项，尚未改模型配置。'],
 ['Gemma-4 E4B','维持本题型不默认追加的规则；不自动串联耗时复核。']], [117,382])
p('后台怎么更快','sub')
p('本轮已确定：表单核实与分析、短听并行；不等逐字表单确认；不设额外录音检查关卡；结果就绪直接回填；取消最终读回。')
p('GPU OCR 已确定为新版要求。待评估后再定：是否移除断句专项模型、缩减文字正反比较、模型常驻、分段流水处理。不能把这些尚未选定的方案当成本轮已批准实现。并行能省掉串行等待，但不会自动减少模型本身的推理量。')

title('04  等待、衔接与变更边界')
table(['节点','v2 等待规则'],[
 ['认识题型','组合匹配度达到 60% 就继续；不设逐字一致门槛。计分权重与局部读取次数待定。'],
 ['音频环境','删除独立预检等待；实际调用不可用就停止并报告。'],
 ['录 A/B','A/B 各自覆盖至少 60% 且有该段声音即可分析；本例 A 至少 38.4 秒、B 至少 35.4 秒。不是到达门槛就必须立刻截断录音。'],
 ['表单核实','与 GPU 分析同步；字段部分可读不阻挡开始分析。'],
 ['网页短听','沿用每段 3–7 秒、间隔 0.4–1.2 秒作为暂存设置，本轮未要求调整这些数值；不保存短听录音。'],
 ['后台分析','要求提速，但没有指定新的超时上限。旧代码 900 秒仅是旧超时配置，不能当新目标耗时。'],
 ['结果到回填','取消等待网页暂停；结果就绪后撤销后续短听操控并交还页面操作权，当前音频可继续播。'],
 ['回填到提交','输入完成直接 Submit，不再最终 OCR 读回。慢速逐字输入和已有用户文字保护，本轮未取消。']], [110,389])
p('提交后的状态','sub')
p('不增加提交前答案复核。是否成功提交、是否换题属于提交后的状态，不能仅凭点击就宣称成功；本轮未明确修改这部分。人工停止、已有文字保护和不跨题套答案仍保留。')
p('相对 v1 的明确改变','sub')
p('删：完整页面核对前置步骤、独立环境预检、A/B 独立完整性门槛、结果后强制暂停、最终 OCR 读回。\n改：题型组合匹配；允许大部分录音；表单核实与 GPU 分析、网页短听并行；结果直接回填，填完直接提交。\n留：真实控件定位、起播和保存；本题音频依据；已有文字与人工操作保护。')
p('版本状态：本 PDF 为 2026-12-04 v2 用户要求整理稿。未修改生产代码、未进行线上执行或模型提速测试。原版及 SHA256 清单在相邻 baseline-v1 目录。','small')

title('05  播放观察、对齐与重试')
table(['旧术语','实际含义与新版处理'],[
 ['观察间隔 0.35 秒','读一次播放器状态后，等待约 0.35 秒再读；音频一直正常播放。这不是暂停或漏录 0.35 秒。旧代码另有识别耗时；新版优先局部像素/进度变化，需读文字时使用 GPU OCR。'],
 ['无进展 15 秒','指页面计时或真实播放头连续没有前进，不是音频中的停顿。新版先采用 10 秒，属于用户允许的 5–10 秒范围；不把单次静止截图当作卡住。'],
 ['总长＋25 秒','旧版是一次完整播放观察循环的截止上限，不是播完再等 25 秒；用于防止播放/远程画面卡住后永远等下去。新版取消它作为完整采集门槛，改用 10 秒无进展与可用覆盖率处理。'],
 ['最多观察 12 次','旧版点击后每隔 0.2 秒尝试读取状态，确认成功立即退出；不是起播成功后还强制检查 12 次，也不是点 12 下。新版保留 0.2 秒观察间隔，改用单次起播观察时间预算，不以固定次数作为必须完成的步骤。']], [113,386])
p('A/B 录音对齐：比较相应内容，不强求秒数相同','sub')
p('A/B 各自至少 60% 是可用门槛，不能把不同内容的两个片段硬比。优先从两边零点采集，并记录实际播放区间、缺口和说话轮次；语速不同，不能把 A 的第 30 秒自动等同于 B 的第 30 秒。按对应语句或轮次对齐可用部分，结论只覆盖实际收到的内容。')
p('若两边覆盖错位，就优先补录缺失的对应片段，不整题重来。当前没有指定额外 ASR 模型或“共同内容覆盖率”数字；这两项不能悄悄新增为强制耗时关卡。','small')
p('起播恢复草案：按原因重试，保留成功路径','sub')
p('拟定上限：每个播放器最多 5 次起播尝试；每次点击后观察预算先设 3 秒，0.2 秒为采样间隔，成功即退出。这两个值是本轮助手建议，待用户调整，不是旧代码实测。观察到已播放时不得再次点成暂停。')
p('每次记录：本题与播放器、当时按钮/计时/波形状态、实际动作、失败原因、耗时和局部截图；失败分类为未响应、定位不明、遮挡、失焦、画面不更新、无有效音频等，不混成同一个报错。明确人工接管时停止自动点击。')
p('成功也记录：第几次成功、有效按钮/播放头与画面证据、使用的恢复动作。以后同布局优先尝试已验证方法，但仍看当前真实控件，不跨题复用坐标或答案。用完 5 次仍失败，保留现场退出，不无限重试。')
p('播放卡住后：先保存已采录音与覆盖信息；两边满足 60% 且对应内容可比时继续分析，不因没到末尾一律丢弃；不足时仅补缺口。不能将局部录音的结论写成已经完整听录。','small')

pdf=HERE/'task_type_handbook_2026-12-04_v2.pdf'
def footer(c,d):
 c.setFont('CN',8);c.setFillColor(colors.HexColor('#657b89'));c.drawString(48,28,'AUTOHELPER · 2026-12-04 v2 · 拟改流程 / 尚未实施');c.drawRightString(547,28,str(d.page))
SimpleDocTemplate(str(pdf),pagesize=(595.28,841.89),leftMargin=48,rightMargin=48,topMargin=42,bottomMargin=54).build(story,onFirstPage=footer,onLaterPages=footer)
(HERE/'overall_preference_rationale.md').write_text('\n'.join(md),encoding='utf-8')
r=PdfReader(str(pdf));assert len(r.pages)==5,len(r.pages)
d=pdfium.PdfDocument(str(pdf));sheet=PILImage.new('RGB',(1191,1124),'#e1e7ec')
for i in range(len(d)):
 im=d[i].render(scale=1.25).to_pil().convert('RGB');im.save(TMP/f'page-{i+1}.png');im.thumbnail((397,562));sheet.paste(im,((i%3)*397,(i//3)*562))
sheet.save(TMP/'contact-sheet.png')
(HERE/'REVISION.md').write_text('# 2026-12-04 v2\n\n已按用户要求更新为宽松识别、取消环境预检、允许部分录音、三路并行、播放中回填、填完直接提交。\n\n用户补充：题型组合匹配门槛 60%；A/B 各自录音覆盖至少 60% 且包含本题声音即可分析。达到门槛不代表必须截断录音，不能宣称完整听录。\n\n实现约束：后续从当前版本另建 codex/ 前缀 Git 分支及独立工作目录实现；不得影响当前分支、运行模式和启动位置。基线应包括当时已保存的相关未提交修改，不能仅从 HEAD 创建而遗漏当前内容；隔离和备份完成后再改代码。本轮未创建或切换分支。\n\n状态：流程设计稿，尚未实施到生产代码。计分权重、新超时与模型提速方案仍待定。\n\n原 baseline-v1 未改动。\n',encoding='utf-8')
print(json.dumps({'pdf':str(pdf),'pages':len(r.pages),'sha256':hashlib.sha256(pdf.read_bytes()).hexdigest()},ensure_ascii=False))
with (HERE/'REVISION.md').open('a',encoding='utf-8') as f:
 f.write('\n追加：新版所有页面 OCR 推理必须 GPU，不静默回退 CPU；无播放进展先用 10 秒；不以完整总长＋25 秒阻挡可用的 60% 录音。新增 A/B 内容对齐和失败/成功日志规则。起播每段最多 5 次、每次观察预算 3 秒为助手建议，待用户调整。\n')
