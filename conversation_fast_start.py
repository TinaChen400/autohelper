"""Bounded reference-page startup and same-question A -> B handover."""
import json
import time
from pathlib import Path
import numpy as np


def merge_local_lines(lines,local,box):
    if box is None:return lines
    left,top,right,bottom=box
    return [row for row in lines if not (left<=np.asarray(row[0])[:,0].mean()<right
        and top<=np.asarray(row[0])[:,1].mean()<bottom)]+list(local)


def known_rule_text(image,box):
    """Reuse the registered rubric only when its complete native pixels match."""
    import hashlib
    import cv2
    root=Path(__file__).resolve().parent
    try:
        path=root/'assets/reference_persona_header_v1.png'
        meta=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        if (list(image.shape)!=meta['image_shape']
                or hashlib.sha256(path.read_bytes()).hexdigest()!=meta['template_sha256']):return None
        # OCR text bounds can move by a pixel on identical imagery. The
        # registered full rubric pixels, not those bounds, authorize reuse.
        template=cv2.imread(str(path));left,top,right,bottom=meta['crop']
        if template is not None and np.array_equal(template,image[top:bottom,left:right]):return meta['text']
    except (OSError,ValueError,KeyError):pass
    return None


def reference_start_view(flow):
    from conversation_auto import player_rows
    from conversation_reference import persona_header_profile
    from rating_reader import question_marker
    began=time.monotonic()
    image=None
    short=[]
    lines=[];frames=[]
    badge_rescue_attempted=False
    def audit(reason,success=False):
        from audio_lab.durable_io import write_json
        import cv2,hashlib
        if not isinstance(getattr(flow,'folder',None),Path):return
        write_json(flow.folder/'fast_start_diagnostics.json',{
            'state':'ready' if success else 'fallback','reason':reason,
            'elapsed_seconds':round(time.monotonic()-began,3),
            'top_navigation_notches':list(navigation),'frame_count':len(frames),
            'weak_badge_rescue_attempted':badge_rescue_attempted,
            'reference_rubric_verified':success or getattr(flow,'reference_start_blocked',False),
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'lines':[{'quad':np.asarray(q).tolist(),'text':t,'score':float(s)}
                     for q,t,s in (short if isinstance(short,(tuple,list)) else [])]})
        if not success and image is not None:
            cv2.imwrite(str(flow.folder/'fast_start_failed.png'),image)
            for index,frame in enumerate(frames):
                cv2.imwrite(str(flow.folder/f'fast_start_failed_step_{index}.png'),frame)
    def fail(reason):audit(reason);return None
    navigation=[]
    for attempt in range(3):
        flow.mouse.check()
        image=flow.grab(flow.hwnd)[0]
        frames.append(image)
        short=flow.detector.ui_lines(image[:round(image.shape[0]*.6)],max_aspect=18)
        if not isinstance(short,(tuple,list)):return fail('invalid_short_read')
        if {'prompt','run'}<=dict(question_marker(short)).keys():break
        rescue=getattr(flow.detector,'partial_marker_consensus',None)
        recovered=rescue(image,short) if callable(rescue) else None
        if isinstance(recovered,(tuple,list)) and {'prompt','run'}<=dict(question_marker(recovered)).keys():
            short=list(short)+list(recovered)
            break
        import re
        weak_badge=any(s>=.6 and np.asarray(q)[:,1].mean()<image.shape[0]*.35
            and re.search(r'\bpr[a-z]{0,6}\s*#\s*\d{5,}',t,re.I) for q,t,s in short)
        if weak_badge and not badge_rescue_attempted:
            badge_rescue_attempted=True
            reader=getattr(flow.detector,'read_question_marker',None)
            marker=reader(image,fresh=True) if callable(reader) else None
            refined=getattr(flow.detector,'last_marker_lines',None)
            if (isinstance(marker,(tuple,list)) and {'prompt','run'}<=dict(marker).keys()
                    and isinstance(refined,(tuple,list)) and question_marker(refined)==marker):
                short=list(short)+list(refined)
                break
        if attempt==2:return fail('badge_missing_after_bounded_top_navigation')
        # A bottom-page start must not OCR the whole transcript before going up.
        # AweSun may coalesce the first wheel burst, leaving the reference
        # panel visible while the badge is just above the viewport. A bounded
        # short correction is cheaper than abandoning this task for top().
        notches=24 if attempt==0 else 6
        navigation.append(notches)
        flow.scroll_page(image,down=False,notches=notches)
    headings=[int(np.asarray(q)[:,1].min()) for q,t,s in short
              if s>=.8 and t.lower().replace(' ','')=='conversationa']
    if not headings:return fail('A_heading_missing')
    end=min(headings)
    if not any('reference' in t.lower() or 'who is speaking' in t.lower() for _,t,s in short if s>=.75):
        from conversation_task_profile import no_reference_start_profile
        header=flow.detector.ui_lines(image[:end],max_aspect=120)
        profile=no_reference_start_profile(header)
        if profile:
            lines=merge_local_lines(short,header,(0,0,image.shape[1],end))
            players=player_rows(short,image)
            if 'A' in players:
                from player_pixel_cache import remember
                for player in players.values():remember(flow,image,player,state_verified=True)
                from audio_lab.durable_io import write_json
                write_json(flow.folder/'no_reference_start_observation.json',{
                    **profile,'elapsed_seconds':round(time.monotonic()-began,3),
                    'identity':question_marker(lines),'form_navigation_before_play':False})
                return image,lines,players
    import re
    titles=[np.asarray(q) for q,t,s in short if s>=.8 and
            re.sub('[^a-z]','',t.lower())=='whoisspeakingreferencevoices']
    if end<=0:return fail('invalid_A_heading')
    if len(titles)!=1:
        from conversation_reference import reference_panel_read
        local,box=reference_panel_read(flow.detector,image,short)
        short=merge_local_lines(short,local,box)
        titles=[np.asarray(q) for q,t,s in short if s>=.8 and
                re.sub('[^a-z]','',t.lower())=='whoisspeakingreferencevoices']
    if len(titles)!=1:return fail('reference_title_missing_after_local_read')
    x,y=titles[0].min(axis=0);r,b=titles[0].max(axis=0)
    # The identity rubric is immediately above the reference panel. Decode
    # only that strip; the long playback instructions and transcript are not
    # needed for this explicit variant's recognition.
    top=max(0,int(y-12*(b-y)));left=max(0,int(x-2*(b-y)))
    if not any('speaker2reference' in re.sub('[^a-z0-9]','',t.lower()) for _,t,s in short if s>=.75):
        # A single-speaker declaration is above the shared identity rubric.
        # Its absence from the short control OCR cannot imply two speakers.
        top=0
    bottom=min(end,int(y))
    cached=known_rule_text(image,(left,top,image.shape[1],bottom)) if top>0 else None
    if cached:
        quad=np.array([[left,top],[image.shape[1],top],[image.shape[1],bottom],[left,bottom]])
        lines=list(short)+[(quad,cached,1.)]
    else:
        instructions=flow.detector.ui_lines(image[top:bottom,left:],max_aspect=120)
        if not isinstance(instructions,(tuple,list)):return fail('invalid_rubric_read')
        lines=list(short)+[(np.asarray(q)+[left,top],t,s) for q,t,s in instructions]
    if not persona_header_profile(lines):
        from conversation_reference import reference_panel_read
        local,box=reference_panel_read(flow.detector,image,lines)
        lines=merge_local_lines(lines,local,box)
    profile=persona_header_profile(lines)
    if not profile:return fail('identity_rubric_not_verified')
    required=set(profile['reference_required'])
    flow.reference_start_blocked=True
    players=player_rows(lines,image)
    if 'A' not in players:
        heading=next(np.asarray(q) for q,t,s in short if s>=.8 and t.lower().replace(' ','')=='conversationa')
        x,y=heading.min(axis=0);r,b=heading.max(axis=0)
        left_a=max(0,int(x)-12);top_a=max(0,int(y)-6)
        bottom_a=min(image.shape[0],int(b+9*(b-y)))
        right_a=min(image.shape[1],int(x+max(320,(b-y)*22)))
        local=flow.detector.ui_lines(image[top_a:bottom_a,left_a:right_a],max_aspect=18)
        mapped=[(np.asarray(q)+[left_a,top_a],t,s) for q,t,s in local]
        lines=merge_local_lines(lines,mapped,(left_a,top_a,right_a,bottom_a))
        players.update(player_rows(mapped,image))
    if not required<=players.keys():
        from conversation_reference import reread_reference_rows
        players.update(reread_reference_rows(flow.detector,image,lines))
    if not required<=players.keys():return fail('native_reference_controls_incomplete')
    from player_pixel_cache import remember
    from player_clock_templates import teach
    for player in players.values():
        remember(flow,image,player,state_verified=True)
        teach(flow,image,player,lines)
    from audio_lab.durable_io import write_json
    write_json(flow.folder/'fast_start_observation.json',{
        'elapsed_seconds':round(time.monotonic()-began,3),
        'instruction_crop':[left,top,image.shape[1],bottom],'transcript_ocr':False,
        'registered_rule_pixels_reused':cached is not None,
        'top_navigation_notches':navigation,
        'weak_badge_rescue_attempted':badge_rescue_attempted,
        'player_names':list(players),'identity':question_marker(lines)})
    flow.reference_start_blocked=False
    audit('ready',success=True)
    return image,lines,players


def completed_a_unchanged(flow):
    if getattr(flow,'persona_fast_path',False) is not True:return False
    proof=getattr(flow,'completed_a_scope',None)
    epoch=getattr(getattr(flow,'mouse',None),'interference_count',None)
    return (getattr(flow,'persona_fast_path',False) is True and isinstance(proof,dict)
        and type(epoch) is int and proof['epoch']==epoch
        and proof['identity']==tuple(flow.identity)
        and proof['revision']==getattr(flow,'player_action_revisions',{}).get('A',0)
        and getattr(flow,'completed_player_epochs',{}).get('A')==epoch)


def restore_reference_anchors(flow,initial,epoch):
    """After owned down/up navigation, reuse only identical native row pixels."""
    if type(epoch) is not int or epoch!=getattr(getattr(flow,'mouse',None),'interference_count',None):return
    old,lines,players=initial
    image=flow.grab(flow.hwnd)[0]
    if image.shape!=old.shape or not flow.same_identity_pixels(image):return
    from player_pixel_cache import region,remember
    restored=[]
    required=[name for name in ('Reference1','Reference2') if name in players]
    for name in required:
        player=players.get(name)
        if player is None:continue
        x,y,r,b=region(old,player)
        if np.array_equal(old[y:b,x:r],image[y:b,x:r]):
            remember(flow,image,player,state_verified=True)
            restored.append(name)
    local_reads=False
    if len(restored)<len(required):
        # Remote compression/scroll settling invalidates exact pixels even
        # when the same native controls remain present. Re-read their panel
        # once instead of entering find()'s full-page relocation loop.
        import cv2
        from conversation_reference import reference_panel_read,reference_rows
        local,box=reference_panel_read(flow.detector,image,lines)
        fresh=reference_rows(local,image)
        local_reads=True
        for name,player in fresh.items():
            expected=players.get(name)
            if expected is None or player['timer'][1]!=expected['timer'][1]:continue
            remember(flow,image,player,state_verified=True)
            if name not in restored:restored.append(name)
    from audio_lab.durable_io import write_json
    write_json(flow.folder/'reference_anchor_restore.json',{
        'identity':flow.identity,'restored':restored,'local_panel_read':local_reads,
        'basis':'fresh_native_panel_ocr' if local_reads else 'fresh_identical_native_row_pixels'})


def prepare_successor(flow,player):
    epoch=getattr(flow.mouse,'interference_count',None)
    if getattr(flow,'persona_fast_path',False) is not True or type(epoch) is not int:return
    flow.successor_hint={'identity':tuple(flow.identity),'epoch':epoch,
        'revision':getattr(flow,'player_action_revisions',{}).get('B',0),'total':player['timer'][1]}


def locate_successor(flow):
    """Fresh B pixels, at most one downward navigation, never rediscover A."""
    began=time.monotonic()
    hint=getattr(flow,'successor_hint',None)
    if not completed_a_unchanged(flow) or not isinstance(hint,dict):return None
    def valid():
        return (completed_a_unchanged(flow) and hint['identity']==tuple(flow.identity)
            and hint['epoch']==getattr(flow.mouse,'interference_count',None)
            and hint['revision']==getattr(flow,'player_action_revisions',{}).get('B',0))
    for attempt in range(2):
        if not valid():return None
        image,lines,players=flow.quick_dialogue_view()
        if not valid():return None
        # A fresh explicit different badge always cancels this hint.
        from rating_reader import question_marker,marker_matches
        marker=question_marker(lines)
        if marker and not marker_matches(flow.identity,marker):return None
        player=players.get('B')
        if player is not None:
            if player['timer'][1]!=hint['total']:return None
            bx,by,bw,bh=player['button']
            if by+bh<=image.shape[0]*.82:
                from audio_lab.durable_io import write_json
                write_json(flow.folder/'B_handover.json',{
                    'elapsed_seconds':round(time.monotonic()-began,3),
                    'A_relocated':False,'identity':flow.identity,'B_timer':player['timer'],
                    'downward_scrolls':attempt,'fresh_B_state':True})
                return image,player
        if not attempt:flow.scroll_page(image,down=True,notches=6)
    return None


def warm_ocr():
    from isolated_ocr import shared_ocr
    import cv2
    engine=shared_ocr()
    sample=np.full((1200,1920,3),255,np.uint8)
    for index,text in enumerate(('Prompt #12345678 Run #12345','Speaker 1 reference',
            'Speaker 2 reference','Conversation A','Play A','0:14 / 0:14',
            'This task is about who is speaking. Compare the same authentic person.')):
        cv2.putText(sample,text,(120,120+index*48),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),1)
    engine.ui_lines(sample,max_aspect=120)
    # Badge verification uses the recognition-only path at independent scales.
    badge=sample[90:132,110:490]
    for scale in (2,3,4):engine(cv2.resize(badge,None,fx=scale,fy=scale),use_det=False,use_cls=False)


def prewarm(app):
    """No page access, input or recording: initialize OCR and audio imports."""
    import threading
    import subprocess
    root=Path(__file__).resolve().parent
    app.conversation_prewarm_state='warming'
    def work():
        from audio_lab.durable_io import write_json
        report={'page_access':False,'recording_started':False}
        began=time.monotonic()
        try:
            warm_ocr()
            report['ocr_ready']=True
        except Exception as exc:report['ocr_error']=str(exc)
        try:
            from v2_policy import enabled
            if enabled():report['audio_preflight_skipped_by_v2']=True
            else:
                probe=subprocess.run([str(root/'audio_lab/.venv/Scripts/python.exe'),'-c',
                      'import soundcard as sc; assert sc.default_speaker() is not None'],
                      cwd=root,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=15,
                      creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                report['audio_import_ready']=probe.returncode==0
        except Exception as exc:report['audio_error']=str(exc)
        report['elapsed_seconds']=round(time.monotonic()-began,3)
        write_json(root/'artifacts/conversation_prewarm.json',report)
        app.conversation_prewarm_state='ready' if report.get('ocr_ready') else 'failed'
        def notify():
            from task_modes import CONVERSATION
            mode=getattr(app,'task_mode',None)
            if mode is not None and mode.get()==CONVERSATION and not getattr(app,'task_future',None):
                app.status.set('GPU OCR 已预热；v2 不执行音频环境预检。' if report.get('audio_preflight_skipped_by_v2') else '识别资源已预热，音频环境预检完成；可以开始新一轮。'
                    if report.get('ocr_ready') and report.get('audio_import_ready') else
                    '资源预热未全部完成；开始时会重新核验。')
        try:app.root.after(0,notify)
        except RuntimeError:pass  # The user may have closed the idle window.
    app.root.after(50,lambda:threading.Thread(target=work,daemon=True).start())
