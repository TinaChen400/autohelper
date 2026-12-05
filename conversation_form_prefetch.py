"""Locate ratings during inference; reuse only after fresh identity verification."""
import time
from contextlib import nullcontext
import json
from pathlib import Path
import cv2
from conversation_form import checked_screen,check_bound
from rating_reader import marker_matches,question_marker,refresh_selections,submit_enabled

def ensure_analysis_observation(flow):
    """Materialize the legacy input from verified instructions on transcriptless pages."""
    from audio_lab.durable_io import write_json
    target=flow.folder/'rationale_transcript_observation.json'
    if target.exists():return target
    source=flow.folder/'question_instructions.json'
    try:observed=json.loads(source.read_text(encoding='utf-8'))
    except (OSError,ValueError) as exc:
        raise RuntimeError('分析输入未准备：缺少本题已核验的评分说明。') from exc
    if (observed.get('schema_guard_complete') is not True
            or dict(observed.get('identity') or ())!=dict(flow.identity or ())
            or not isinstance(observed.get('lines'),list) or not observed['lines']):
        raise RuntimeError('分析输入未准备：评分说明未完整绑定当前题号。')
    # This is observed form text, not an invented spoken transcript. The
    # historical filename is still read by the audio-analysis workers.
    write_json(target,{**observed,'observation_source':'bound_question_instructions',
                       'spoken_transcript_available':False})
    return target


def restore_cached_instructions(flow,source,screen):
    """Restore the short-listen gate from a verified same-question form only."""
    source=Path(source)
    folder=getattr(flow,'folder',None)
    if folder is None:return False
    target=Path(folder)/'question_instructions.json'
    if target.exists():return False  # Never replace conflicting or newer evidence.
    try:
        identity=json.loads((source/'identity.json').read_text(encoding='utf-8'))
        if not identity or dict(identity)!=dict(flow.identity):return False
        rows=screen['rows']
        if (len(rows)!=1 or rows[0]['key']!='overall'
                or screen.get('overall_only') is not True
                or screen.get('preference_scope') not in ('spoken_delivery','conversation_overall')
                or screen.get('rationale_required') is not True
                or screen.get('missing_or_conflicting') or screen.get('unrecognized_rows')
                or len(screen['submit_boxes'])!=1
                or not {'Response A','Response B'}.issubset(rows[0]['options'])):return False
        from audio_lab.durable_io import write_json
        write_json(target,{'identity':identity,'schema_guard_complete':True,
            'required_keys':['overall'],'rating_items':[{'key':'overall',
                'label':rows[0].get('name','Overall Preference'),
                'description':rows[0].get('description',''),'options':list(rows[0]['options'])}],
            'rationale_required':True,'single_narrator':screen.get('single_narrator',False),
            'preference_scope':screen['preference_scope'],
            'rationale_minimum_characters':screen.get('rationale_minimum_characters'),
            'observation_source':'verified_same_question_restored_form','source_folder':str(source),
            'lines':[{'text':rows[0].get('name','Overall Preference'),
                      'source':'verified_form_schema'}]})
        return True
    except (OSError,ValueError,KeyError,TypeError,AttributeError):return False


def restore_template(flow,source):
    """Caller has verified same-question recordings and review hashes."""
    source=Path(source)
    for stem in ('rating_form_cache','submit_validation_failure'):
        try:
            screen=json.loads((source/(stem+'.json')).read_text(encoding='utf-8'))
            image=cv2.imread(str(source/(stem+'.png')))
            from conversation_schema import supported
            dynamic=screen.get('dynamic_schema_complete') is True and supported(screen.get('dynamic_required_keys',[]))
            if (image is None or screen.get('missing_or_conflicting') or len(screen['submit_boxes'])!=1
                    or {r['key'] for r in screen['rows']} not in (
                        {'responsiveness','naturalness','overall','human_a','human_b'},
                        {'naturalness','overall','human_a','human_b'},
                        {'overall'}) and not dynamic):continue
            if len(screen['rows'])==1 and not dynamic and screen.get('overall_only') is not True:continue
            if len(screen['rows'])==1 and not dynamic and screen.get('preference_scope') not in ('spoken_delivery','conversation_overall'):continue
            screen.setdefault('guard_boxes',[])
            screen.setdefault('single_narrator',False)
            flow.prefetched_form=flow.prefetch_template=(image,screen)
            restore_cached_instructions(flow,source,screen)
            return True
        except (OSError,ValueError,KeyError,TypeError):continue
    return False


def prepare(flow,keys):
    if isinstance(getattr(flow,'prefetched_form',None),tuple):
        folder=getattr(flow,'folder',None)
        if folder is not None:restore_cached_instructions(flow,folder,flow.prefetched_form[1])
        return
    attempts=getattr(flow,'form_prefetch_attempts',0)
    if attempts>=3:return
    flow.form_prefetch_attempts=attempts+1
    flow.form_prefetch_attempted=True
    old_limit=getattr(flow.mouse,'context_wait_seconds',None)
    flow.mouse.context_wait_seconds=2.5
    try:return _prepare(flow,keys)
    finally:flow.mouse.context_wait_seconds=old_limit


def _prepare(flow,keys):
    began=time.monotonic()
    bound=getattr(flow,'player_layout_identity',None)==tuple(flow.identity or ())
    if getattr(flow,'v2_enabled',False):
        image,lines,_=flow.top()
        if not marker_matches(flow.identity,question_marker(lines)) and not flow.same_identity_pixels(image):return
    elif bound:
        image=flow.grab(flow.hwnd)[0]
        if not flow.same_identity_pixels(image):
            flow.scroll_page(image,down=False,notches=24)
            flow.mouse.wait(.2);image=flow.grab(flow.hwnd)[0]
        if not flow.same_identity_pixels(image):
            reader=getattr(flow.detector,'read_question_marker',None)
            marker=reader(image,fresh=True) if callable(reader) else ()
            if not isinstance(marker,(tuple,list)) or not marker_matches(flow.identity,marker):return
    else:
        image,lines,_=flow.top()
        if not marker_matches(flow.identity,question_marker(lines)) and not flow.same_identity_pixels(image):return
    # The unlocked form may already be visible below both players. Read that
    # frame first; navigate only after an actual incomplete-form observation.
    for attempt in range(12 if getattr(flow,'v2_enabled',False) else 3):
        image=flow.grab(flow.hwnd)[0]
        motion=getattr(flow,'activity_glide',None)
        if callable(motion):motion(image)
        try:
            activity=getattr(flow,'recognition_activity',None)
            with activity(image) if callable(activity) else nullcontext():
                try:
                    if getattr(flow,'v2_enabled',False):
                        from v2_form_binding import read as read_v2
                        scan=getattr(flow,'v2_scan_report',{})
                        actual=' '.join(x for view in scan.get('views',[]) for x in view.get('text',[]))
                        from v2_policy import phrase_match
                        scope='spoken_delivery' if phrase_match(actual,'judge how it is spoken')>=.8 else 'conversation_overall'
                        screen=read_v2(flow.detector,image,recognized_type=bool(scan.get('recognition',{}).get('accepted')),scope=scope)
                    else:screen=checked_screen(flow.detector,image,keys=keys)
                except RuntimeError:
                    # A complete bottom footer plus the explicit Persona row
                    # permits its real A/B schema; no title-based assumption.
                    native=flow.detector.rating_lines(image)
                    import re
                    text=re.sub('[^a-z]','',' '.join(t.lower() for _,t,s in native if s>=.75))
                    if 'personalikeness' not in text or 'cannotevaluatethispair' not in text:raise
                    screen=checked_screen(flow.detector,image,keys=('speaker',))
            if getattr(flow,'v2_enabled',False):
                from v2_fast_start import retain_actual_form
                retain_actual_form(flow,image,screen)
            flow.prefetched_form=(image,screen)
            flow.prefetch_template=(image,screen)
            flow.form_prefetch_seconds=time.monotonic()-began
            from audio_lab.durable_io import write_json
            if getattr(flow,'folder',None) is not None:
                write_json(flow.folder/'form_prefetch.json',{'prepare_seconds':flow.form_prefetch_seconds,
                    'keys':[row['key'] for row in screen['rows']],'identity':flow.identity,'prepared_during_analysis':True})
                source=flow.folder/'rationale_transcript_observation.json'
                initial=json.loads(source.read_text(encoding='utf-8')) if source.exists() else {'lines':[]}
                native=flow.detector.rating_lines(image)
                write_json(flow.folder/'question_instructions.json',{'identity':flow.identity,
                    'schema_guard_complete':True,'required_keys':[row['key'] for row in screen['rows']],
                    'rating_items':[{'key':row['key'],'label':row.get('name',''),
                                     'description':row.get('description',''),'options':list(row['options'])}
                                    for row in screen['rows']],
                    'rationale_required':screen.get('rationale_required',False),
                    'single_narrator':screen.get('single_narrator',False),
                    'preference_scope':screen.get('preference_scope','conversation_overall'),
                    'rationale_minimum_characters':screen.get('rationale_minimum_characters'),
                    'lines':initial.get('lines',[])+[{'text':text,'score':float(score)} for _,text,score in native]
                        +screen.get('complete_overall_card_instructions',[])})
                if callable(getattr(flow,'send',None)):
                    flow.send('conversation_result',{'judgments':{},'required_keys':[r['key'] for r in screen['rows']],
                                                     'phase':'analyzing'})
            flow.status('后台分析中：评分区已提前识别，结果出来后核对位置即可回填。')
            return
        except RuntimeError as exc:
            from conversation_form import UnrecognizedRatingItems
            if isinstance(exc,UnrecognizedRatingItems):
                from audio_lab.durable_io import write_json
                write_json(flow.folder/'unrecognized_rating_items.json',{
                    'identity':flow.identity,'rows':exc.rows,'state':'requires_item_specific_review',
                    'silently_omitted':False})
                flow.status(str(exc))
                raise
            if flow.event.is_set():raise
            # A sticky Submit is visible even while the rating row is still
            # below the conversation. Do not mistake that for overscrolling.
            native=flow.detector.rating_lines(image)
            down=ratings_below_view(native)
            if getattr(flow,'v2_enabled',False):
                from v2_form_navigation import action
                direction=action(native,default=down);down=direction=='down'
                cv2.imwrite(str(flow.folder/f'v2_form_retry_{attempt+1}.png'),image)
                flow.log('form_discovery_retry',error=str(exc),attempt=attempt+1,direction=direction)
                if direction=='read':flow.mouse.wait_observation(.2);continue
            flow.scroll_page(image,down=down,notches=6 if down else 2)


def ratings_below_view(lines):
    """Choose direction from actual page content, not the sticky Submit."""
    import re
    text=' '.join(t.lower() for _,t,s in lines if s>=.75)
    compact=re.sub('[^a-z]','',text)
    has_player=any(label in compact for label in ('conversationa','conversationb'))
    has_rating=any(label in compact for label in ('personalikeness','overallpreference',
        'conversationalsnaturalness','conversationalnaturalness','conversationalresponsiveness'))
    has_footer='cannotevaluatethispair' in compact
    return has_player and not has_rating and not has_footer


def reuse(flow):
    """Caller MUST verify this question's fresh header before calling."""
    began=time.monotonic()
    bound=getattr(flow,'prefetched_form',None)
    if not isinstance(bound,tuple) or len(bound)!=2:
        bound=getattr(flow,'prefetch_template',None)
    if not isinstance(bound,tuple) or len(bound)!=2:return None
    if not isinstance(getattr(flow,'prefetch_template',None),tuple):flow.prefetch_template=bound
    image=flow.grab(flow.hwnd)[0]
    if getattr(flow,'v2_enabled',False):
        # Badge verification can have scrolled back to the top. Similar white
        # pixels at old row positions do not prove the form is still visible.
        from v2_form_binding import reuse_current
        return reuse_current(flow,bound,image,began)
    try:
        previous=bound[1]
        screen={**previous,'rows':refresh_selections(image,previous['rows']),
            'submit_enabled':submit_enabled(image,previous['submit_boxes'])}
        check_bound(bound,image,screen)
    except (RuntimeError,ValueError):
        from conversation_form_tracking import relocate
        relocated=relocate(bound,image)
        if relocated is None:
            flow.prefetched_form=None
            return None
        moved,offset=relocated
        screen={**moved[1],'rows':refresh_selections(image,moved[1]['rows']),
            'submit_enabled':submit_enabled(image,moved[1]['submit_boxes'])}
        try:check_bound(moved,image,screen)
        except (RuntimeError,ValueError):
            flow.prefetched_form=None
            return None
        flow.prefetched_form=(image,screen)
        flow.form_tracked_offset=offset
    flow.status('评分区缓存已通过当前画面核验，省去重复文字识别。')
    from audio_lab.durable_io import write_json
    if getattr(flow,'folder',None) is not None:
        write_json(flow.folder/'form_prefetch_reuse.json',{'reuse_seconds':time.monotonic()-began,
            'fresh_header_verified_by_caller':True,'layout_verified':True,'ocr_repeated':False})
    return image,screen
