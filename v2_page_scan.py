"""Before playback: retain clear top/bottom and overlapping long-page views."""
import hashlib,json,time,shutil
from pathlib import Path
import cv2,numpy as np
from rating_reader import question_marker
from v2_policy import recognize
from v2_layout import read_view,observed_anchors

def body_same(before,after):
    if before.shape!=after.shape:return False
    h,w=before.shape[:2]
    a=before[int(h*.15):int(h*.92),int(w*.12):int(w*.96)]
    b=after[int(h*.15):int(h*.92),int(w*.12):int(w*.96)]
    a=cv2.resize(a,(400,300));b=cv2.resize(b,(400,300))
    delta=np.abs(a.astype(np.int16)-b.astype(np.int16))
    return float(delta.mean())<.65 and float((delta.max(axis=2)>20).mean())<.003

def scan(flow,max_views=24):
    began=time.monotonic();flow.mouse.check()
    image=flow.grab(flow.hwnd)[0]
    flow.scroll_page(image,down=False,notches=24)
    flow.mouse.wait_observation(.2)
    view=read_view(flow)
    for _ in range(3):
        if {'prompt','run'}<=dict(question_marker(view[1])).keys():break
        flow.scroll_page(view[0],down=False,notches=24);view=read_view(flow)
    identity=question_marker(view[1])
    if not {'prompt','run'}<=dict(identity).keys():raise RuntimeError('v2 顶部截图未读清完整题号，保存现场，不猜题号。')
    views=[];texts=[];dimensions=set();stable=0;bottom=False;down_notches=0;scroll_moved=False
    def save(current,position):
        image,lines,players=current;index=len(views)
        path=flow.folder/f'v2_page_{index:02d}_{position}.png'
        if not cv2.imwrite(str(path),image):raise RuntimeError('v2 页面截图保存失败')
        anchors,keys=observed_anchors(image,lines,players);dimensions.update(keys)
        texts.extend(t for _,t,s in lines if s>=.6)
        views.append({'index':index,'position':position,'image':path.name,
                      'image_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                      'anchors':anchors,'dimensions':keys,'observed_lines':[{'text':t,'score':float(s)} for _,t,s in lines],'text':[t for _,t,s in lines if s>=.6]})
    save(view,'top');previous=view[0]
    while len(views)<max_views:
        flow.mouse.check();flow.scroll_page(previous,down=True,notches=4);down_notches+=4
        flow.mouse.wait_observation(.2)
        current=read_view(flow)
        marker=question_marker(current[1])
        if marker and dict(marker)!=dict(identity):raise RuntimeError('v2 整页扫描期间题号变化，保留现场。')
        unchanged=body_same(previous,current[0]);scroll_moved=scroll_moved or not unchanged;stable=stable+1 if unchanged else 0
        save(current,'middle')
        if stable>=2 and scroll_moved:
            bottom=True;views[-1]['position']='bottom'
            shutil.copy2(flow.folder/views[-1]['image'],flow.folder/'v2_page_bottom.png')
            break
        previous=current[0]
    evidence=recognize(' '.join(texts))
    conflicts=dimensions-{'overall'}
    if conflicts:evidence.update(accepted=False,independent_dimensions=sorted(conflicts))
    report={'identity':dict(identity),'top_saved':True,'bottom_reached':bottom,'views':views,
            'recognition':evidence,'down_notches':down_notches,'seconds':time.monotonic()-began,
            'page_was_played':False,'click_coordinates_are_observed_not_ratios':True}
    (flow.folder/'v2_page_scan.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    flow.log('full_page_scan_completed',identity_scanned=dict(identity),top_saved=True,bottom_reached=bottom,
             views=len(views),seconds=report['seconds'],recognition=evidence)
    if not bottom:raise RuntimeError('v2 已保存多屏，但未确认滚到页尾；不把第一屏当完整题型。')
    if not evidence['accepted']:raise RuntimeError('v2 整页要求未匹配单项整体偏好理由题或有其他评分维度，保留现场。')
    flow.scroll_page(current[0],down=False,notches=max(24,down_notches+8))
    flow.mouse.wait_observation(.2);restored=read_view(flow)
    if dict(question_marker(restored[1]))!=dict(identity):raise RuntimeError('v2 扫描后返回顶部题号未恢复，未按旧位置点击。')
    flow.v2_scan_report=report;flow.expected_start_identity=tuple(identity)
    (flow.folder/'v2_initial_observation.json').write_text(json.dumps({'identity':list(identity),
        'lines':[{'text':t,'score':float(s),'box':np.asarray(q).tolist()} for q,t,s in restored[1]],
        'full_page_scan_text':texts,'schema_guard_complete':False},ensure_ascii=False),encoding='utf-8')
    return restored
