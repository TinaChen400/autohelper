"""Known-layout start: bind actual header/player now, full form after recording."""
import json,time,hashlib
from pathlib import Path
import cv2,numpy as np
from v2_layout import read_view,observed_anchors
from v2_policy import recognize

def entry_kind(players,gate):
    if not all(n in players for n in 'AB'):return None
    for name in 'AB':
        player=players[name];position,total=player.get('timer',(-1,0))
        if total<=0 or not 0<=position<=total:return None
        if player.get('control') not in ('play '+name.lower(),'pause','resume'):return None
    if gate is not None:
        return 'start_listening' if (players['A']['control']=='play a'
            and players['A']['timer'][0]==0 and players['B']['timer'][0]==0) else None
    return 'play_controls'

def try_start_view(flow):
    from rating_reader import question_marker
    from conversation_auto import start_listening_button
    began=time.monotonic();image,lines,players=read_view(flow)
    identity=flow.detector.read_question_marker(image,fresh=True)
    if set(dict(identity or ()))!={'prompt','run'}:return None
    score=recognize(' '.join(t for _,t,s in lines if s>=.6))
    if not score['accepted'] or not all(score['hits'][k] for k in ('pair','conversation','speakers','goal')):return None
    a=players.get('A',{})
    gate=start_listening_button(lines,players,minimum_confidence=.6)
    kind=entry_kind(players,gate)
    if kind is None:return None
    proof=getattr(flow.detector,'last_marker_lines',())
    if not proof:return None
    lines=[r for r in lines if not question_marker([r])]+list(proof)
    path=flow.folder/'v2_page_00_top.png'
    if not cv2.imwrite(str(path),image):raise RuntimeError('V2 起播前清晰原图未保存')
    anchors,dimensions=observed_anchors(image,lines,players)
    view={'index':0,'position':'top','image':path.name,'image_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
          'anchors':anchors,'dimensions':dimensions,'text':[t for _,t,s in lines if s>=.6],
          'observed_lines':[{'text':t,'score':float(s)} for _,t,s in lines]}
    report={'identity':dict(identity),'top_saved':True,'bottom_reached':False,'views':[view],
        'recognition':score,'seconds':time.monotonic()-began,'fast_start':True,
        'form_confirmation_deferred_until_recordings':True,'entry_kind':kind,
        'observed_player_states':{n:{'control':players[n]['control'],'timer':players[n]['timer'],
            'heard_full':bool(players[n].get('heard_full'))} for n in 'AB'},
        'page_was_played':any(players[n]['timer'][0]>0 or players[n].get('heard_full') or players[n]['control']=='pause' for n in 'AB'),
        'click_coordinates_are_observed_not_ratios':True}
    (flow.folder/'v2_page_scan.json').write_text(json.dumps(report,ensure_ascii=False),encoding='utf-8')
    (flow.folder/'v2_initial_observation.json').write_text(json.dumps({'identity':list(identity),
        'lines':[{'text':t,'score':float(s),'box':np.asarray(q).tolist()} for q,t,s in lines],
        'schema_guard_complete':False},ensure_ascii=False),encoding='utf-8')
    flow.v2_scan_report=report;flow.expected_start_identity=tuple(identity)
    points=np.concatenate([np.asarray(q) for q,t,s in proof]);x,y=np.floor(points.min(axis=0)).astype(int);r,b=np.ceil(points.max(axis=0)).astype(int)
    x,y=max(0,x),max(0,y);r,b=min(image.shape[1],r),min(image.shape[0],b)
    flow.v2_fast_identity_reference={'identity':tuple(identity),'box':(x,y,r,b),
        'pixels':image[y:b,x:r].copy(),'shape':image.shape,'lines':list(proof)}
    flow.log('fast_start_structure_bound',identity_scanned=dict(identity),seconds=report['seconds'],
             form_confirmation_pending=True,entry_kind=kind,unique_start_verified=gate is not None,
             A_zero_verified=a['timer'][0]==0)
    return image,lines,players

def retain_actual_form(flow,image,screen):
    """Retain the actual lower form after listening, not a first-screen guess."""
    from v2_subtypes import bind
    bind(flow,screen)
    if not getattr(flow,'v2_scan_report',{}).get('fast_start'):return
    if not screen.get('overall_only') or not screen.get('rationale_required'):
        raise RuntimeError('V2 快速预判与实际完整表单不符，未套用单项答案')
    from v2_result_form import retain_navigation
    retain_navigation(flow)
    path=flow.folder/'v2_actual_form.png';cv2.imwrite(str(path),image)
    from v2_scrollbar import bottom_evidence
    bottom=bottom_evidence(image)
    if bottom:cv2.imwrite(str(flow.folder/'v2_page_bottom.png'),image)
    row={'identity':dict(flow.identity),'actual_keys':[r['key'] for r in screen['rows']],
         'rationale_minimum':screen.get('rationale_minimum_characters'),'form_verified':True,
         'bottom_evidence':bottom,'image':path.name,'image_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    (flow.folder/'v2_actual_form_confirmation.json').write_text(json.dumps(row,ensure_ascii=False),encoding='utf-8')
    flow.log('deferred_actual_form_verified',actual_keys=row['actual_keys'],bottom_observed=bool(bottom))
