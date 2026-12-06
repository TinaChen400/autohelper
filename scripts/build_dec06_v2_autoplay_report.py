"""Dated failure/repair record: deliberately never labels recovery a fresh pass."""
import sys,json,hashlib
from pathlib import Path
from xml.sax.saxutils import escape
ROOT=Path(__file__).resolve().parents[1]
def main():
 read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
 folder=ROOT/'artifacts/conversation_auto/20261206_084106_668379'
 first=read(folder/'first_attempt_failed_report.json');replay=read(ROOT/'artifacts/dec06_v2_autoplay_replay.json')
 regression=read(ROOT/'artifacts/original_audio_regression_check/report.json')
 units=(ROOT/'artifacts/dec06_v2_autoplay_unit_tests.log').read_text(encoding='utf-8-sig')
 assert regression['passed'] and regression['source_unchanged_during_check']
 assert replay['passed'] and replay['source_sha256']['v2_autoplay.py']==hashlib.sha256((ROOT/'v2_autoplay.py').read_bytes()).hexdigest()
 assert replay['source_sha256']['conversation_v2.py']==hashlib.sha256((ROOT/'conversation_v2.py').read_bytes()).hexdigest()
 assert 'Ran 75 tests' in units and 'OK' in units
 report={'date':'2026-12-06','scope':'first online new question failed; subsequent user choice offline repair only',
  'first_online_attempt':first,'fresh_new_question_end_to_end_passed':False,'repaired_online_verified':False,
  'offline_fix_passed':True,'gpu_original_frame_replay':replay,'unit_tests_passed':75,
  'full_original_regression_passed':True,'full_original_regression_seconds':regression['elapsed_seconds'],
  'current_page_preserved':True,'no_further_playback_input_or_submission':True,
  'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['conversation_v2.py','v2_autoplay.py','tests/test_v2_autoplay.py']}}
 target=ROOT/'artifacts/dec06_v2_autoplay_final_report.json';target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 handbook=ROOT/'docs/task_type_handbook/v2_runtime/ONLINE_FRESH_2026-12-06.md'
 text=handbook.read_text(encoding='utf-8');text=text.replace('完整原有音频回归正在执行：`artifacts/dec06_v2_autoplay_original_regressions.log`，最终状态待追加。',
  f"完整原有音频回归已通过，耗时{regression['elapsed_seconds']:.2f}秒：`artifacts/dec06_v2_autoplay_original_regressions.log`。这是整套回归耗时，不是做题耗时。最终机器报告`artifacts/dec06_v2_autoplay_final_report.json`保存源码SHA256。原图回放及75项专项均通过；修复后线上未运行。")
 handbook.write_text(text,encoding='utf-8')
 latest=ROOT/'docs/task_type_handbook/v2_runtime/LATEST_RUN.json';r=read(latest)
 r.update(state='offline_B_autoplay_fix_verified_after_failed_fresh_online_attempt',fresh_new_question_end_to_end_passed=False,
  live_start_under_ten_seconds_verified=True,gui_start_to_actual_first_progress_seconds=first['start_to_first_progress_seconds'],
  unit_tests_passed=75,latest_full_regression_log='artifacts/dec06_v2_autoplay_original_regressions.log',
  full_original_regression_seconds=regression['elapsed_seconds'],repaired_online_verified=False,
  next_action='User chose preserve page and offline repair only. Restart V2 to load new code before a future explicitly authorized online test.',
  latest_repair_source_sha256=report['source_sha256'],today_final_report=str(target.relative_to(ROOT)))
 latest.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
 from reportlab.pdfbase import pdfmetrics
 from reportlab.pdfbase.ttfonts import TTFont
 from reportlab.platypus import SimpleDocTemplate,Paragraph,PageBreak,Table,TableStyle,Image
 from reportlab.lib.styles import ParagraphStyle
 from PIL import Image as PILImage
 import pypdfium2 as pdfium
 pdfmetrics.registerFont(TTFont('CN','C:/Windows/Fonts/msyh.ttc'))
 body=ParagraphStyle('body',fontName='CN',fontSize=10,leading=17,spaceAfter=10)
 title=ParagraphStyle('title',parent=body,fontSize=20,leading=28,spaceAfter=15);story=[]
 def p(s,large=False):story.append(Paragraph(escape(s),title if large else body))
 p('V2 首听自动接播修复',True);p('2026-12-06 | 新题首轮失败，后续仅离线修复 | 原版不改')
 p('Prompt16453790 / Run35387，未使用恢复参数。点助手开始到网页首次读到1秒进度：9.477秒，起播低于10秒。但A后B自动接播交接失败，整体未通过；未分析、回填或提交。')
 rows=[['阶段','实际结果'],['结构识别','真实GPU OCR 1.969秒'],['核心流程→Start按下','5.760秒'],['点助手开始→实际1秒进度','9.477秒'],['A录音到保存','63.279秒；网页0-59秒，覆盖100%'],['B录音到失败','5.465秒；未完整录下'],['分析／回填／提交／换题','未到达，不编造耗时'],['核心流程→失败','71.789秒']]
 t=Table([[Paragraph(escape(x),body) for x in row] for row in rows],colWidths=[205,290]);t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.3,'#bbbbbb'),('BACKGROUND',(0,0),(-1,0),'#e2eff4')]));story.append(t)
 p('原因：首次只点Start，A后网页自动播B。旧代码见到短暂的B0秒Play便准备手动点B；落键前B已自动播放，保护取消重复点击，却将正常交接当成整题失败。没有实际发送这次B点击，也不是用户失焦或模型失败。')
 p('修复：首听B只开录音并等待自动接播，不点Play B、不回零、不暂停。真实观察到0秒且录音在运行才保留零点证据；缺少零点就如实记录部分覆盖。10秒未自动启动则保留错误，不盲点。')
 p(f"离线验证：75项V2专项、原图真实GPU OCR回放、完整历史回归通过（{regression['elapsed_seconds']:.2f}秒，为回归测试总耗时）。修复后的线上流程尚未重试。")
 story.append(PageBreak());p('原始反例与固定规则',True)
 for name in ['B_zero.png','B_autoplay.png']:
  path=ROOT/'tests/fixtures/dec06_v2_b_autoplay'/name;w,h=PILImage.open(path).size;s=min(495/w,240/h);story.append(Image(str(path),width=w*s,height=h*s))
 p('上：B零点Play；下：B已自动播放4秒。两张原图保留哈希，截图仅证明控件状态，不代替声音判断。修复回放使用虚拟时间和输入，不能称线上成功。')
 p('用户最终选择保持当前页面、先完成离线修复。因此本轮不再播放、回填、提交或换下一题。首轮失败、当前题未来重跑和下一题新题验收必须分别记录。下一次需重新启动V2进程，加载修复代码。')
 p('手册：docs/task_type_handbook/v2_runtime/ONLINE_FRESH_2026-12-06.md。最终机器报告：artifacts/dec06_v2_autoplay_final_report.json。原图和离线专项：tests/fixtures/dec06_v2_b_autoplay/、tests/test_v2_autoplay.py。')
 output=ROOT/'output/pdf/task_type_handbook_2026-12-06_v2_autoplay_fix.pdf'
 def footer(c,d):c.setFont('CN',8);c.drawString(42,23,'2026-12-06 · V2首听自动接播修复');c.drawRightString(553,23,str(d.page))
 SimpleDocTemplate(str(output),pagesize=(595,842),leftMargin=42,rightMargin=42,topMargin=42,bottomMargin=42).build(story,onFirstPage=footer,onLaterPages=footer)
 dest=ROOT/'tmp/pdfs/dec06_v2_autoplay';dest.mkdir(parents=True,exist_ok=True);doc=pdfium.PdfDocument(str(output))
 for i,page in enumerate(doc):page.render(scale=1.1).to_pil().save(dest/f'page_{i+1}.png')
 print(json.dumps({'offline_fix_passed':True,'fresh_online_passed':False,'pdf':str(output),'pages':len(doc)},ensure_ascii=False))
if __name__=='__main__':main()
