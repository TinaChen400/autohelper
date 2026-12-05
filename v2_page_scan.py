"""Before playback: retain clear top/bottom and overlapping long-page views."""
import hashlib,json,time,shutil
from pathlib import Path
import cv2,numpy as np
from rating_reader import question_marker
from v2_policy import recognize,phrase_match
from v2_layout import read_view,observed_anchors

def body_same(before,after):
    if before.shape!=after.shape:return False
    h,w=before.shape[:2]
    a=before[int(h*.15):int(h*.92),int(w*.12):int(w*.96)]
    b=after[int(h*.15):int(h*.92),int(w*.12):int(w*.96)]
    a=cv2.resize(a,(400,300));b=cv2.resize(b,(400,300))
    delta=np.abs(a.astype(np.int16)-b.astype(np.int16))
    return float(delta.mean())<2.0 and float((delta.max(axis=2)>20).mean())<.008

def scan(flow,max_views=24):
    began=time.monotonic();flow.mouse.check()
    image=flow.grab(flow.hwnd)[0]
    reader=getattr(getattr(flow,'detector',None),'read_question_marker',None)
    visible=reader(image,fresh=True) if callable(reader) else ()
    already_top=isinstance(visible,(tuple,list)) and {'prompt','run'}<=dict(visible).keys()
    if not already_top:
        flow.scroll_page(image,down=False,notches=24)
        flow.mouse.wait_observation(.2)
    else:flow.log('initial_header_visible_no_redundant_scroll',identity_read=dict(visible))
    view=header_view(flow)
    for _ in range(3):
        if {'prompt','run'}<=dict(question_marker(view[1])).keys():break
        flow.scroll_page(view[0],down=False,notches=6);view=header_view(flow)
    identity=question_marker(view[1])
    if not {'prompt','run'}<=dict(identity).keys():raise RuntimeError('v2 顶部截图未读清完整题号，保存现场，不猜题号。')
    from v2_scan_resume import restore as restore_scan
    if restore_scan(flow,identity,view,began):return view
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
    save(view,'top');previous=view[0];previous_lines=view[1]
    while len(views)<max_views:
        flow.mouse.check();flow.v2_bottom_probe=bool(views and phrase_match(' '.join(views[-1]['text']),'cannot evaluate this pair')>=.8)
        try:flow.scroll_page(previous,down=True,notches=6)
        finally:flow.v2_bottom_probe=False
        down_notches+=6
        flow.mouse.wait_observation(.2)
        current=read_view(flow)
        marker=question_marker(current[1])
        if marker and dict(marker)!=dict(identity):
            # A header cut by scrolling can contain only Run or lose a leading
            # digit. Scanning sends no answer/play actions; verify full identity
            # again at the restored top before doing either.
            reader=getattr(getattr(flow,'detector',None),'read_question_marker',None)
            confirmed=reader(current[0],fresh=True) if callable(reader) else ()
            flow.log('scrolled_marker_rechecked',observed=dict(marker),confirmed=dict(confirmed or ()),expected=dict(identity))
            if isinstance(confirmed,(tuple,list)) and {'prompt','run'}<=dict(confirmed).keys() and dict(confirmed)!=dict(identity):
                raise RuntimeError('v2 整页扫描期间完整题号变化，保留现场。')
        unchanged=body_same(previous,current[0]);scroll_moved=scroll_moved or not unchanged;stable=stable+1 if unchanged or labels_same(view[1] if len(views)==1 else previous_lines,current[1]) else 0
        save(current,'middle')
        footer_text=' '.join(t for _,t,score in current[1] if score>=.6)
        footer_seen=phrase_match(footer_text,'cannot evaluate this pair')>=.8 and phrase_match(footer_text,'submit ratings')>=.8
        if stable>=1 and unchanged and scroll_moved and footer_seen:
            bottom=True;views[-1]['position']='bottom'
            shutil.copy2(flow.folder/views[-1]['image'],flow.folder/'v2_page_bottom.png')
            break
        previous=current[0];previous_lines=current[1]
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
    restored=restore_top(flow,current[0],identity,max(24,down_notches+8))
    flow.v2_scan_report=report;flow.expected_start_identity=tuple(identity)
    (flow.folder/'v2_initial_observation.json').write_text(json.dumps({'identity':list(identity),
        'lines':[{'text':t,'score':float(s),'box':np.asarray(q).tolist()} for q,t,s in restored[1]],
        'full_page_scan_text':texts,'schema_guard_complete':False},ensure_ascii=False),encoding='utf-8')
    return restored


def restore_top(flow,image,identity,notches):
    """Re-read actual header after bounded, differently sized wheel bursts."""
    for attempt,count in enumerate((notches,6,6,6),1):
        flow.scroll_page(image,down=False,notches=count)
        flow.mouse.wait_observation(.35)
        restored=header_view(flow,expected_identity=identity);image=restored[0]
        marker=question_marker(restored[1])
        flow.log('scan_top_restore_observed',attempt=attempt,notches=count,observed_identity=dict(marker))
        if dict(marker)==dict(identity):return restored
        if marker and any(k in dict(identity) and dict(identity)[k]!=v for k,v in marker):
            raise RuntimeError('v2 返回页首时题号变化，未继续旧题。')
        cv2.imwrite(str(flow.folder/f'v2_top_restore_{attempt}.png'),image)
    raise RuntimeError('v2 扫描后返回顶部题号未恢复，已保留有界滚动证据，未按旧位置点击。')


def header_view(flow,expected_identity=None):
    detector=getattr(flow,'detector',None)
    reader=getattr(detector,'read_question_marker',None)
    votes={}
    expected=dict(expected_identity) if expected_identity else None
    source=getattr(flow,'scan_resume_source',None) or getattr(flow,'capture_resume_source',None) or getattr(flow,'resume_source',None)
    if expected is None and isinstance(source,(str,Path)):
        path=Path(source)/'identity.json'
        if path.exists():expected=dict(json.loads(path.read_text(encoding='utf-8')))
    previous=None
    for attempt in range(5 if callable(reader) else 2):
        if previous is not None and callable(getattr(flow,'grab',None)) and isinstance(previous[0],np.ndarray):
            fresh=flow.grab(flow.hwnd)[0]
            image,lines,players=(fresh,previous[1],previous[2]) if body_same(previous[0],fresh) else read_view(flow)
        else:image,lines,players=read_view(flow)
        previous=(image,lines,players)
        if callable(reader):
            marker=reader(image,fresh=True)
            if isinstance(marker,(tuple,list)) and {'prompt','run'}<=dict(marker).keys():
                actual=getattr(detector,'last_marker_lines',())
                if actual:lines=[r for r in lines if not question_marker([r])]+list(actual)
                key=tuple(sorted(dict(marker).items()));votes[key]=votes.get(key,0)+1
                if votes[key]>=2 and (expected is None or dict(marker)==expected):
                    flow.log('header_identity_consensus',identity_read=dict(marker),votes=votes[key],frames=attempt+1)
                    return image,lines,players
        if not callable(reader) and {'prompt','run'}<=dict(question_marker(lines)).keys():return image,lines,players
        if attempt==0 and callable(reader):
            flow.log('header_retry_without_scroll',reason='allow_remote_surface_to_settle_before_new_frame')
            flow.mouse.wait_observation(.8)
        elif callable(reader):flow.mouse.wait_observation(.2)
    if callable(reader):
        flow.log('header_identity_inconclusive',readings=[{'identity':dict(k),'votes':v} for k,v in votes.items()])
        return image,[r for r in lines if not question_marker([r])],players
    return image,lines,players


def labels_same(before,after):
    from rating_reader import dimension_key,is_overall_rationale_heading
    def positions(lines):
        found={}
        for q,t,score in lines:
            if score<.6:continue
            key='overall' if dimension_key(t)=='overall' else 'rationale' if is_overall_rationale_heading(t) else None
            if key:
                x,y=np.asarray(q).min(axis=0);found.setdefault(key,[]).append((float(x),float(y)))
        return found
    a=positions(before);b=positions(after)
    return all(len(a.get(k,[]))==len(b.get(k,[]))==1 and abs(a[k][0][0]-b[k][0][0])<=6 and abs(a[k][0][1]-b[k][0][1])<=4 for k in ('overall','rationale'))
