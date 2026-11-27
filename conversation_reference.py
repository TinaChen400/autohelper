"""Reference-speaker conversation variant, separate from five-question judging."""
import json
from pathlib import Path
import re
import subprocess
import time

import cv2
import numpy as np


def is_reference_task(lines):
    text=' '.join(text.lower() for _,text,score in lines if score>=.75)
    return ('reference voices' in text or
            ('speaker 1 reference' in text and 'speaker 2 reference' in text) or
            ('who is speaking' in text and 'reference' in text))


def persona_header_profile(lines):
    """Recognize the explicit identity rubric, not the shared task title."""
    text=' '.join(text.lower() for _,text,score in lines if score>=.8)
    compact=re.sub(r'[^a-z0-9]','',text)
    if not all(s in compact for s in ('thistaskisaboutwhoisspeaking',
            'speaker1reference','sameauthenticperson')):
        return None
    single='singlespeaker' in compact
    if single and 'speaker2reference' in compact:
        raise RuntimeError('单人说明与第二段参考音冲突，需重新识别题型。')
    if not single and 'speaker2reference' not in compact:return None
    references=['Reference1'] if single else ['Reference1','Reference2']
    return {'id':'reference_persona_single_header_v1' if single else 'reference_persona_header_v1','reference_required':references,
            'capture_order':references+['A','B'],
            'criterion':'speaker_identity','confirm_outputs_after_listening':True}


def prepare_multifield_reference(flow):
    """Reference players describe inputs; only the full form defines outputs."""
    from conversation_form import KEYS,UnrecognizedRatingItems
    from conversation_form_prefetch import prepare
    from conversation_schema import SEVEN
    from audio_lab.durable_io import write_json
    observed=flow.folder/'last_observation.json'
    transcript=flow.folder/'rationale_transcript_observation.json'
    if observed.exists() and not transcript.exists():transcript.write_bytes(observed.read_bytes())
    try:prepare(flow,KEYS)
    except UnrecognizedRatingItems:raise
    except RuntimeError:
        if flow.event.is_set():raise
        return False
    bound=getattr(flow,'prefetched_form',None)
    if not isinstance(bound,tuple) or len(bound)!=2:
        # Missing inventory is not evidence for the old one-field task.
        image=flow.grab(flow.hwnd)[0]
        from conversation_form import checked_screen
        screen=checked_screen(flow.detector,image,keys=('speaker',))
        bound=flow.prefetched_form=flow.prefetch_template=(image,screen)
    keys={r['key'] for r in bound[1]['rows']}
    if keys=={'speaker'}:
        path=flow.folder/'task_variant.json'
        variant=json.loads(path.read_text(encoding='utf-8'))
        variant.update(variant='reference_persona',keys=['speaker'],rationale_required=False)
        write_json(path,variant)
        return False
    if keys!=set(SEVEN) or not bound[1].get('dynamic_schema_complete'):
        raise RuntimeError('参考音频下方还有其他评分项，未将多项表单当作单项音色题。')
    variant_path=flow.folder/'task_variant.json'
    variant=json.loads(variant_path.read_text(encoding='utf-8'))
    variant.update(variant='reference_conversation_seven',keys=list(SEVEN),rationale_required=True)
    write_json(variant_path,variant)
    flow.send('conversation_result',{'variant':'reference_conversation_seven',
        'required_keys':list(SEVEN),'judgments':{},'phase':'analyzing',
        'rationale_preview':'本题需要至少 50 字符的总体理由，等待完整七项听评。'})
    flow.status('已识别参考声音对话七项评分及总体理由：复用完整原音，按低负载顺序逐项分析。')
    return True


def complete_reference_identity(identity):
    fields=dict(identity or ())
    return {'prompt','run'}<=fields.keys() and all(
        str(fields[key]).isdigit() and len(str(fields[key]))>=5 for key in ('prompt','run'))


def reference_unresolved_message(result):
    if result.get('input_error'):
        return '参考声音输入检查未通过：'+str(result['input_error'])+'；原录音已保留。'
    if result.get('reference_input_issues'):
        names='、'.join(r['reference'] for r in result['reference_input_issues'])
        return names+' 参考录音内部声纹不稳定或有效语音不足，无法可靠归属说话人；需检查该段录音是否混入其他声音。原录音已保留。'
    if result.get('runtime_unavailable'):
        reason=(result.get('runtime') or {}).get('reason') or result.get('runtime_error') or '运行时不可用'
        cause='Windows 阻止模型 DLL（WinError 4551）' if '4551' in reason else reason[-400:]
        if '4551' in reason and '；CPU：' in reason:
            cause+='；CPU：'+reason.split('；CPU：',1)[1][-180:]
        if result.get('cpu_error'):cause+='；CPU：'+str(result['cpu_error'])[-180:]
        return '参考声音身份复核模型未运行：'+cause+'；尚无 A/B 结论，录音已保留。'
    return '参考声音对比未得到一致 A/B 结论；录音已保留，等待人工判断。'


def preflight_reference_review(flow,sources,root):
    # A reusable result may avoid inference entirely. Restoration below still
    # verifies its identity, policy and exact complete audio hashes.
    if flow.allow_candidate_auto_submit:return
    for source in sources:
        try:
            result=json.loads((source/'reference_result.json').read_text(encoding='utf-8'))
            if result.get('judgment') in ('A','B'):return
        except (OSError,ValueError):pass
    from audio_lab.runtime_health import require_reference_runtime
    from audio_lab.speaker_verification import BACKEND
    require_reference_runtime(root,backend=BACKEND)


def reference_consensus_submission_allowed(flow,result):
    """The automatic reference mode requires real same-question role reviews."""
    if not getattr(flow,'reference_consensus_auto_submit',False):return False
    if result.get('identity_backend')=='wavlm_speaker_verification_v1':
        return specialist_submission_allowed(flow,result)
    if (result.get('decision_basis')!='model_order_consensus' or result.get('judgment') not in ('A','B')
            or not result.get('sources_unchanged') or not result.get('complete_question_identity')
            or result.get('runtime_unavailable') or not (result.get('runtime') or {}).get('ready')
            or result.get('question_identity')!=[list(pair) for pair in flow.identity]):return False
    from audio_lab.reference_decision import reference_names
    import hashlib
    names=reference_names(flow.folder);checks=result.get('role_checks',[])
    expected={(role,order) for role in range(1,len(names)+1) for order in (('A','B'),('B','A'))}
    try:
        if dict(json.loads((flow.folder/'identity.json').read_text(encoding='utf-8')))!=dict(flow.identity):return False
        actual={(r['speaker'],tuple(r['order'])) for r in checks}
        if len(checks)!=len(expected) or actual!=expected or any(r['judgment']!=result['judgment'] for r in checks):return False
        return all(hashlib.sha256((flow.folder/(name+'.wav')).read_bytes()).hexdigest()==result['audio_sha256'].get(name)
                   for name in (*names,'A','B'))
    except (KeyError,TypeError,OSError,ValueError):return False


def specialist_submission_allowed(flow,result):
    from audio_lab.reference_gate import specialist_submission_allowed as validate
    return validate(flow,result)


def restore_reference_analysis(folder,sources,identity,allow_inference):
    """Reuse only the same question, revised policy, and exact complete WAVs."""
    import hashlib,shutil
    from audio_lab.reference_decision import reference_names
    folder=Path(folder);names=(*reference_names(folder),'A','B')
    settings=json.loads((folder/'task_variant.json').read_text(encoding='utf-8')) if (folder/'task_variant.json').exists() else {}
    hashes={n:hashlib.sha256((folder/(n+'.wav')).read_bytes()).hexdigest() for n in names}
    for source in sources:
        try:
            result=json.loads((source/'reference_result.json').read_text(encoding='utf-8'))
            old=json.loads((source/'identity.json').read_text(encoding='utf-8'))
            specialist=settings.get('identity_backend')=='wavlm_speaker_verification_v1'
            if specialist:
                from audio_lab.speaker_identity_review import implementation_digest,qualification
                if (result.get('pipeline_version')!=3 or result.get('identity_backend')!=settings['identity_backend']
                    or result.get('implementation_sha256')!=implementation_digest()
                    or not qualification(result.get('model_sha256'))['qualified']):continue
            if (dict(old)!=dict(identity) or result.get('pipeline_version')!=(3 if specialist else 2) or result.get('audio_sha256')!=hashes
                    or result.get('judgment') not in ('A','B') or not result.get('sources_unchanged')
                    or result.get('decision_basis')=='similarity_inference' and not allow_inference):continue
            for file in ('reference_result.json','reference_similarity_evidence.json','reference_role_review.json','reference_runtime.json'):
                if (source/file).exists():shutil.copyfile(source/file,folder/file)
            return result
        except (OSError,ValueError,TypeError):continue
    return None


def required_reference_names(lines):
    text=' '.join(text.lower() for _,text,score in lines if score>=.75)
    if re.search(r'single\s+speaker',text):
        if re.search(r'speaker\s*2\s*reference',text):
            raise RuntimeError('单人说明与第二段参考音冲突，需重新识别题型。')
        return ('Reference1',)
    return ('Reference1','Reference2')


def read_reference_schema(flow,initial_image=None):
    cached=getattr(flow,'reference_header_lines',None)
    if isinstance(cached,(tuple,list)) and persona_header_profile(cached):
        return required_reference_names(cached),cached
    if initial_image is not None:
        from rating_reader import question_marker,marker_matches
        lines=flow.detector.ui_lines(initial_image,max_aspect=64)
        text=' '.join(t.lower() for _,t,s in lines if s>=.75)
        if (complete_reference_identity(question_marker(lines)) and
                dict(flow.identity)==dict(question_marker(lines)) and
                ('two versions' in text or 'single speaker' in text) and
                ('speaker 1 reference' in text) and
                ('single speaker' in text or 'speaker 2 reference' in text)):
            return required_reference_names(lines),lines
    image=flow.grab(flow.hwnd)[0]
    flow.scroll_page(image,down=False,notches=24)
    flow.mouse.wait(.6)
    image,_,_=flow.observe()
    lines=flow.detector.ui_lines(image,max_aspect=64)
    return required_reference_names(lines),lines


def pause_dialogues_for_reference(flow):
    from conversation_auto import start_listening_button
    initial=getattr(flow,'reference_initial_view',None)
    fast=isinstance(initial,tuple) and len(initial)==3 and persona_header_profile(initial[1]) is not None
    epoch=getattr(getattr(flow,'mouse',None),'interference_count',None)
    image,lines,players=initial if fast else flow.observe()
    navigated=False;fallback_navigation=False
    if start_listening_button(lines,players) is not None:
        # A verified initial gate plus idle A at zero means the chained
        # dialogue has not started; do not scroll away just to find idle B.
        return
    for name in ('A','B'):
        player=players.get(name) if fast else None
        if fast and player is None:
            flow.scroll_page(image,down=True,notches=6)
            navigated=True
            image,lines,players=flow.quick_dialogue_view()
            player=players.get(name)
        if player is None:
            fallback_navigation=True
            image,player=flow.find(name)
        if player['control']=='pause':flow.click_player(image,player)
    if fast:
        if navigated or fallback_navigation:
            flow.scroll_page(image,down=False,notches=24 if fallback_navigation else 6)
        from conversation_fast_start import restore_reference_anchors
        restore_reference_anchors(flow,initial,epoch)


def load_reference(flow,name,image,player):
    """Capture the lazy-load playback once when its actual origin is seen."""
    from conversation_auto import NativeReferenceReadUnavailable
    first_pass=getattr(flow,'capture_native_first_pass',False) is True
    if first_pass:flow.start_capture(name,revision='load')
    started=time.monotonic();anchor=player
    try:
        flow.click_player(image,player)
        deadline=started+45
        while time.monotonic()<deadline:
            flow.mouse.wait_observation(.3) if first_pass else flow.mouse.wait(.5)
            image,player=flow.read_player(anchor) if first_pass else flow.find(name)
            elapsed,total=player['timer']
            if total>0:break
        else:raise RuntimeError(name+' 加载后仍未读到时长；录音保留。')
        if not 0<total<=120:raise RuntimeError('参考音时长不在支持范围。')
        if (first_pass and elapsed<=3 and player['control']=='pause'
                and time.monotonic()-started<=6):
            flow.durations[name]=total;flow.last_player=player
            flow.status(name+' 首次播放即完整录音，不再整段重播。')
            readings=[{'monotonic':time.monotonic(),'current':elapsed,'total':total,'control':player['control']}]
            readings.extend(flow.wait_end(player,recording=True,origin_confirmed=True,
                origin_reading={'current':0,'monotonic':started}))
            flow.finish_capture(name,total,readings,source='host_loopback_first_play')
            return image,player,True
        if first_pass:
            flow.stop_capture()
            flow.status(name+' 加载首帧未核验到开头，保留片段并改用完整重录。')
        return image,player,False
    except NativeReferenceReadUnavailable:
        if first_pass:flow.stop_capture()
        # An unreadable first-play icon never validates partial audio. Rebind
        # fresh metadata; the caller waits for the end before a clean replay.
        image,player=flow.find(name)
        if not 0<player['timer'][1]<=120:raise
        flow.status(name+' 首次播放控件暂未读清；已保留片段，重新核对后完整重录。')
        return image,player,False
    except Exception:
        if first_pass:flow.stop_capture()
        raise


def verify_reference_identity(flow):
    from rating_reader import question_marker,marker_matches
    from conversation_auto import QuestionChanged,require_task_page
    changed=None
    for attempt in range(4):
        image,lines,_=flow.top()
        require_task_page(lines)
        marker=question_marker(lines)
        if (complete_reference_identity(marker) and dict(flow.identity)==dict(marker)) or flow.same_identity_pixels(image):return image
        reader=getattr(flow.detector,'read_question_marker',None)
        fresh=reader(image,fresh=True) if callable(reader) else ()
        if isinstance(fresh,(list,tuple)) and complete_reference_identity(fresh):marker=fresh
        if complete_reference_identity(marker):
            if dict(flow.identity)==dict(marker):return image
            # A different Run alone may be a stable OCR error on the same
            # Prompt. Refuse the old result without starting duplicate work.
            if (dict(marker)['prompt']!=dict(flow.identity)['prompt']
                    and changed is not None and dict(changed)==dict(marker)):
                raise QuestionChanged('本题分析已保存；核验到新题，隔离旧答案并接续。')
            changed=marker
        else:changed=None
        flow.mouse.wait(.5)
    raise RuntimeError('当前题号暂未读清，本题结论和录音已保存，未把缺失题号当作换题。')


def reference_rows(lines,image):
    """Locate native audio icons from actual label/timer pixels, not page offsets."""
    if image is None:return {}
    items=[]
    for quad,text,score in lines:
        if score<.75:continue
        q=np.asarray(quad);x,y=q.min(axis=0);r,b=q.max(axis=0)
        items.append((text,(int(x),int(y),int(r-x),int(b-y))))
    result={}
    for text,header in items:
        label=re.fullmatch(r'speaker\s*\.?\s*([12])\s*\.?\s*reference',text.strip(),re.I)
        if not label:continue
        x,y,w,h=header
        timers=[]
        for value,box in items:
            # Pause bars can be recognized as I/II joined to the timer.
            # Accept that prefix only when fresh pixels independently show
            # the two actual pause bars below.
            match=re.fullmatch(r'\s*([Il|Ⅱ]{0,2})\s*(\d+):(\d{2})\s*/\s*(\d+):(\d{2})\s*',value)
            if match and x<=box[0]<=x+max(150,w*2) and y+h<box[1]<y+h+70:
                prefix=match[1];a,b,c,d=map(int,match.groups()[1:])
                if b<60 and d<60:timers.append(((a*60+b,c*60+d),box,prefix))
        if len(timers)!=1:continue
        timer,tbox,prefix=timers[0];tx,ty,tw,th=tbox
        # OCR may merge the two pause bars into the timer's left bound.
        # Keep the search in the native control area preceding timer digits.
        left=max(0,min(tx-55,x));right=max(tx-3,x+43);top=max(0,ty-7);bottom=min(image.shape[0],ty+th+7)
        gray=cv2.cvtColor(image[top:bottom,left:right],cv2.COLOR_BGR2GRAY)
        count,_,stats,_=cv2.connectedComponentsWithStats((gray<100).astype(np.uint8))
        icons=[]
        for ix,iy,iw,ih,area in stats[1:]:
            # A leading timer digit can be clipped by the icon search edge.
            # Such an incomplete component is not a second pause bar.
            if ix<=0 or ix+iw>=gray.shape[1]:continue
            if 1<=iw<=15 and 5<=ih<=22 and area>=5 and abs(top+iy+ih/2-(ty+th/2))<12:
                icons.append((left+int(ix),top+int(iy),int(iw),int(ih)))
        if not 1<=len(icons)<=2:continue
        bar_limit=max(5,round(image.shape[1]/320))
        if len(icons)==2 and not (all(b[2]<=bar_limit for b in icons)
                and abs(icons[0][1]-icons[1][1])<=3
                and abs(icons[0][3]-icons[1][3])<=3
                and abs(icons[0][0]-icons[1][0])<=bar_limit*3):continue
        if prefix and len(icons)!=2:continue
        bx=min(b[0] for b in icons);by=min(b[1] for b in icons)
        br=max(b[0]+b[2] for b in icons);bb=max(b[1]+b[3] for b in icons)
        name='Reference'+label[1]
        result[name]={'name':name,'header':header,'button':(bx,by,br-bx,bb-by),
                      'control':'pause' if len(icons)==2 else 'play '+name.lower(),
                      'timer':timer,'heard_full':timer[0]==timer[1] and timer[1]>0}
    return result


def reference_panel_read(detector,image,lines):
    """Reread the reference panel immediately above the first dialogue."""
    headings=[]
    for quad,text,score in lines:
        if score<.8 or not re.fullmatch(r'Conversation\s*A',text.strip(),re.I):continue
        q=np.asarray(quad)
        if any(np.max(np.abs(q.mean(axis=0)-old.mean(axis=0)))<4 for old in headings):continue
        headings.append(q)
    if len(headings)!=1:return [],None
    x,y=np.floor(headings[0].min(axis=0)).astype(int)
    _,bottom=np.ceil(headings[0].max(axis=0)).astype(int)
    height=bottom-y
    left=max(0,x-2*height)
    right=min(image.shape[1],image.shape[1]-left)
    top=max(0,y-14*height)
    role_tops=[float(np.asarray(q)[:,1].min()) for q,t,s in lines if s>=.75
        and re.match(r'Speaker\s*[12]\s*(?:ref|raf)',t.strip(),re.I)
        and float(np.asarray(q)[:,1].max())<y]
    if role_tops:
        role_y=min(role_tops)
        top=max(0,round(role_y-.75*(y-role_y)))
    crop=image[top:y,left:right]
    if not crop.size:return [],None
    enlarged=cv2.resize(crop,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
    mapped=[(np.asarray(quad)/2+[left,top],text,score)
            for quad,text,score in detector.ui_lines(enlarged) or []]
    from conversation_ocr import refine_timer_lines
    return refine_timer_lines(detector,image,mapped),(left,top,right,y)


def reread_reference_rows(detector,image,lines):
    mapped,_=reference_panel_read(detector,image,lines)
    return reference_rows(mapped,image)


def capture_reference(flow,name):
    image,player=flow.find(name)
    elapsed,total=player['timer']
    if total==0:
        flow.status(name+' 尚未加载：启动参考音并等待真实时长，不把 0:00 当作超长或空音频。')
        # Native audio uses preload=none: duration remains zero until Play.
        # Click once only, then observe metadata/progress before any replay.
        image,player,complete=load_reference(flow,name,image,player)
        if complete:return
        elapsed,total=player['timer']
    if not 0<total<=120:raise RuntimeError('参考音时长不在支持范围。')
    # Finish a partially heard native player once; then record its whole replay.
    if 0<elapsed<total or player['control']=='pause':
        if player['control']!='pause':flow.click_player(image,player)
        flow.wait_end(player)
    flow.record(name)


def run_reference(flow,initial_image=None):
    from audio_lab.durable_io import write_json
    from conversation_auto import ROOT
    from conversation_form import checked_screen,fill_and_submit
    from rating_reader import question_marker,marker_matches
    # The single-speaker declaration is a long instruction line and can be
    # above the A shortcut or filtered by ordinary player OCR aspect limits.
    flow.status('正在核对参考声音题型和当前录音状态。')
    references,schema_lines=read_reference_schema(flow,initial_image)
    header_profile=persona_header_profile(schema_lines)
    flow.persona_fast_path=header_profile is not None
    if header_profile:
        write_json(flow.folder/'reference_workflow.json',{
            **header_profile,'identity':flow.identity,'source':'bound_first_page_instructions'})
    write_json(flow.folder/'task_variant.json',{'variant':'reference_inputs_pending_form','keys':[],
        'gpu_required':getattr(flow,'gpu_required',False) is True,
        'identity':flow.identity,'reference_required':list(references),'identity_backend':'wavlm_speaker_verification_v1',
        'schema_text':[text for _,text,score in schema_lines if score>=.75],
        'allow_similarity_inference':bool(flow.allow_candidate_auto_submit),
        'reference_review_policy':'similarity_first' if flow.allow_candidate_auto_submit else 'model_then_similarity'})
    flow.send('conversation_result',{'variant':'reference_inputs_pending_form','phase':'capturing',
        'judgments':{},'required_keys':[],
        'rationale_preview':'正在核对实际评分表，是否需要 rationale 尚未确认。'})
    from conversation_resume import same_question_source,restore_latest_recording,same_question_recording_sources
    source=same_question_source(getattr(flow,'capture_resume_source',None),flow.identity)
    sources=same_question_recording_sources(flow.folder.parent,flow.identity,source,references,exclude=flow.folder)
    preflight_reference_review(flow,sources,ROOT)
    flow.status('页首已识别参考人物身份题：先依次听录参考声音、A、B，听完再核对实际评分表。'
        if header_profile else '先核对完整评分表，确定单项声音题或七项对话题，再采集和分析。')
    try:multifield=None if header_profile else prepare_multifield_reference(flow)
    except RuntimeError as exc:
        from conversation_form import UnrecognizedRatingItems
        if isinstance(exc,UnrecognizedRatingItems) or flow.event.is_set():raise
        multifield=None
        flow.status('评分区尚未完整显示：先完整采集以解锁表单，解锁后核验题型；未判作旧单项题。')
    flow.mark_phase('reference_capture')
    flow.status('参考声音题：完整采集一段参考音与 A/B，随后核对实际评分表。'
        if len(references)==1 else '参考声音与对话题：分别完整采集两段参考音与 A/B，随后核对实际评分表。')
    # Isolate playback only after the required reviewer is known to be usable.
    pause_dialogues_for_reference(flow)
    flow.reference_capture_scope=(tuple(flow.identity),getattr(flow.mouse,'interference_count',None))
    def reused(name):
        if not any((folder/(name+'.wav')).exists() for folder in sources):return False
        _,player=flow.find(name)
        total=player['timer'][1]
        restored=restore_latest_recording(flow.folder.parent,flow.folder,flow.identity,name,total,
            preferred=source,references=references,candidates=sources)
        if restored:
            flow.durations[name]=total
            flow.status(name+' 同题完整录音及原始采集哈希已核验复用，不重复录制。')
            return True
        return False
    for name in references:
        if not reused(name):capture_reference(flow,name)
    flow.reference_capture_scope=None
    flow.mark_phase('dialogue_capture')
    flow.ensure_listening_started()
    for name in ('A','B'):
        if not reused(name):flow.record(name)
    if multifield is None and not header_profile:
        # Initial questions can hide the form until both clips are heard.
        # This is a new completed-listening phase, not an unlimited retry.
        flow.form_prefetch_attempts=0
        multifield=prepare_multifield_reference(flow)
    if multifield:
        return flow.analyze_and_fill()
    flow.mark_phase('analysis')
    flow.status('完整录音已保存，正在按参考声音逐角色比较；不使用自然度或真人/AI评分。')
    analysis_sources=sources
    if getattr(flow,'gpu_required',False):
        analysis_sources=[]
        for source in sources:
            try:prior=json.loads((source/'reference_result.json').read_text(encoding='utf-8'))
            except (OSError,ValueError):continue
            if prior.get('device')=='cuda' or (prior.get('runtime') or {}).get('device')=='cuda':analysis_sources.append(source)
    result=restore_reference_analysis(flow.folder,analysis_sources,flow.identity,flow.allow_candidate_auto_submit)
    if result:
        flow.status('同题已完成参考声音分析且录音哈希一致，直接恢复回填核验，不重复模型分析。')
    else:
        if not flow.allow_candidate_auto_submit:
            from audio_lab.runtime_health import require_reference_runtime
            require_reference_runtime(ROOT,backend='wavlm_speaker_verification_v1')
        log=(flow.folder/'reference_pipeline.log').open('w',encoding='utf-8')
        # CPU computes speaker evidence; the same identity reviewer supports
        # CUDA first and CPU fallback without changing the consensus rules.
        from resource_limits import limited_command,worker_environment
        process=subprocess.Popen(limited_command([str(ROOT/'audio_lab/.venv/Scripts/python.exe'),
            str(ROOT/'audio_lab/reference_pipeline.py'),str(flow.folder)]),env=worker_environment(),stdout=log,stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        log.close()
        flow.send('conversation_model',getattr(process,'pid',None))
        driver=None
        try:
            if header_profile:
                from conversation_listening import background_replays
                from conversation_replay import ReplayDriver
                flow.analysis_process=process
                flow.rationale_short_listening=True
                driver=ReplayDriver(flow,background_replays(flow.durations))
                flow.replay_driver=driver
            from conversation_form_prefetch import prepare
            try:
                if header_profile:
                    multifield=prepare_multifield_reference(flow)
                elif not isinstance(getattr(flow,'prefetched_form',None),tuple):prepare(flow,('speaker',))
            except RuntimeError:
                if flow.event.is_set():raise
            started=time.monotonic();deadline=started+3480;next_progress=started
            while process.poll() is None:
                if driver is not None:
                    if not driver.pending:
                        driver.extend(background_replays(flow.durations))
                    from conversation_auto import AnalysisResultReady
                    try:driver.tick()
                    except AnalysisResultReady:break
                from worker_watch import pulse
                pulse('reference_voice_analysis')
                now=time.monotonic()
                if now>=next_progress:
                    detail='参考声音模型分析中'
                    try:
                        progress=json.loads((flow.folder/'analysis_progress.json').read_text(encoding='utf-8'))
                        if progress.get('phase')=='reference_identity_review':
                            detail=('参考声音 '+progress['device'].upper()+' 身份比较 · 角色 '+str(progress['speaker'])+
                                    ' · '+ '/'.join(progress['order'])+' 顺序')
                        elif progress.get('phase')=='reference_waiting_for_cpu':
                            detail='等待当前 CPU 听评任务结束后，继续参考声音复核'
                    except (OSError,ValueError,KeyError,TypeError):pass
                    flow.status(detail+' · '+str(int(now-started))+' 秒')
                    next_progress=now+3
                if flow.event.wait(.5):raise RuntimeError('参考声音分析已取消，录音保留。')
                if time.monotonic()>deadline:raise RuntimeError('参考声音分析超时，录音保留。')
            if process.returncode:raise RuntimeError('参考声音分析未完成，查看 reference_pipeline.log。')
        finally:
            if driver is not None:driver.stop_fast()
            if process.poll() is None:
                from model_process import stop_owned_tree
                stop_owned_tree(process)  # Includes the delegated CUDA reviewer on Esc/timeout.
        result=json.loads((flow.folder/'reference_result.json').read_text(encoding='utf-8'))
    # The header already establishes the identity-analysis rubric. Locate the
    # actual output form while that worker runs; a missing viewport must not
    # prevent analysis. Still require the real form before choosing any answer.
    if header_profile and multifield is None:
        multifield=prepare_multifield_reference(flow)
    if multifield:
        return flow.analyze_and_fill()
    flow.mark_phase('locate_form')
    choice=result['judgment']
    flow.send('conversation_result',{'variant':'reference_persona',
        'judgments':{'speaker':{'judgment':choice}},'report':str(flow.folder/'reference_result.json'),
        'rationale_preview':result.get('rationale_preview',''),
        'tentative':result.get('confidence')=='tentative','phase':'analyzed',
        'unresolved_message':reference_unresolved_message(result) if choice not in ('A','B') else None})
    if result.get('decision_basis')=='similarity_inference':
        flow.status(('GPU 复核不可用，仅按已授权的 CPU 声纹证据暂定 ' if result.get('runtime_unavailable') else
            '各角色参考声纹同向，快速推断倾向 ' if result.get('model_review_skipped') else
            '模型换序不一致；按参考声纹相似度推断倾向 ')+choice+'（不确定候选），继续单项回填。')
    if choice not in ('A','B'):
        message=reference_unresolved_message(result)
        flow.status(message)
        flow.send('conversation_result',{'variant':'reference_persona','judgments':{'speaker':{'judgment':'Unknown'}},
            'report':str(flow.folder/'reference_result.json'),'manual_submit_required':True,'unresolved_message':message})
        if result.get('runtime_unavailable'):
            from audio_lab.runtime_health import RuntimeUnavailable
            raise RuntimeUnavailable(message)
        return flow.wait_for_manual_submit()
    verify_reference_identity(flow)
    from conversation_form_prefetch import reuse
    bound=reuse(flow)
    if bound is None:
        image=flow.grab(flow.hwnd)[0]
        flow.scroll_page(image,down=True,notches=18)
        flow.mouse.wait(.2)
    for _ in range(18 if bound is None else 0):
        image,_,_=flow.observe()
        try:bound=(image,checked_screen(flow.detector,image,keys=('speaker',)));break
        except RuntimeError:flow.scroll_page(image,down=True,notches=3)
    if bound is None:raise RuntimeError('未完整识别 Persona Likeness 单项评分。')
    cv2.imwrite(str(flow.folder/'before_fill.png'),bound[0])
    flow.mark_phase('fill')
    def manual_conflict():
        nonlocal automatic
        automatic=False
        flow.status('已保留人工选择，等待你确认提交。')
    def attempt():
        with (flow.folder/'submit_attempt.json').open('x',encoding='utf-8') as out:
            json.dump({'answers':{'speaker':choice},'question':flow.identity,'outcome':'unknown'},out)
        flow.mark_phase('submit')
    automatic=bool(flow.submit and flow.allow_candidate_auto_submit) or reference_consensus_submission_allowed(flow,result)
    if result.get('identity_backend')=='wavlm_speaker_verification_v1':
        automatic=bool(flow.submit and flow.allow_candidate_auto_submit or getattr(flow,'reference_consensus_auto_submit',False)) and specialist_submission_allowed(flow,result)
    flow.status(fill_and_submit(flow.detector,lambda:flow.grab(flow.hwnd)[0],flow.mouse,bound,
        {'speaker':choice},attempt,submit=automatic,keys=('speaker',),diagnostics=flow.folder,fast=True,
        on_manual_conflict=manual_conflict))
    return flow.wait_for_manual_submit(after_automatic_submit=automatic)
