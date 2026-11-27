"""Explicit, temporary evaluation-only scope for a user-requested live run."""
import json
import time
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def evaluation_only(hwnd,root=ROOT,now=None):
    try:scope=json.loads((Path(root)/'artifacts/evaluation_validation_scope.json').read_text(encoding='utf-8'))
    except (OSError,ValueError):return False
    return (scope.get('active') is True and scope.get('mode')=='evaluation_only'
            and isinstance(hwnd,int) and scope.get('target_hwnd')==hwnd
            and isinstance(scope.get('expires_epoch'),(int,float))
            and (time.time() if now is None else now)<scope['expires_epoch'])


def partial_timer_probe(flow,readings,expected,tracker,root=ROOT):
    """One explicitly configured, recorded missing-duration sample in a live run."""
    if getattr(flow,'validation_probe_disabled',False):return None
    if not evaluation_only(getattr(flow,'hwnd',None),root):
        flow.validation_probe_disabled=True;return None
    scope=json.loads((Path(root)/'artifacts/evaluation_validation_scope.json').read_text(encoding='utf-8'))
    identity=scope.get('id','')
    if not scope.get('exercise_partial_timer_once') or not re.fullmatch('[a-f0-9]{32}',identity):return None
    path=Path(root)/'artifacts'/('evaluation_boundary_probe_'+identity+'.json')
    if path.exists():flow.validation_probe_disabled=True;return None
    for name in expected:
        reading=readings.get(name);segment=tracker.segments[name]
        if (reading and reading.state=='idle' and reading.current==0 and reading.total
                and not segment.started and not segment.done and segment.previous is None):
            from playback import Reading
            from audio_lab.durable_io import write_json
            record={'id':identity,'target':name,'session':flow.directory.name,'verified':False,
                    'probe_kind':'controlled_live_sample_duration_omission','original_total':reading.total,
                    'expected_segment_done':False,'injected_at':time.time()}
            write_json(path,record)
            readings[name]=Reading('idle',0,None)
            flow.validation_probe_disabled=True
            flow.log('validation_partial_timer_probe',**record)
            return path,record
    return None


def verify_partial_timer_probe(flow,probe,tracker):
    if probe is None:return
    path,record=probe;segment=tracker.segments[record['target']]
    if segment.started or segment.done or segment.previous is not None:
        raise RuntimeError('实测边界检查未通过：缺少总时长的零起点被错误当作有效播放证据。')
    from audio_lab.durable_io import write_json
    record={**record,'verified':True,'verified_at':time.time(),
            'observed_segment_started':segment.started,'observed_segment_done':segment.done}
    write_json(path,record)
    flow.log('validation_partial_timer_probe_verified',**record)


def prepare_live_tracker_probe(flow,expected,root=ROOT):
    if getattr(flow,'validation_probe_disabled',False):return
    if not evaluation_only(getattr(flow,'hwnd',None),root):return
    scope=json.loads((Path(root)/'artifacts/evaluation_validation_scope.json').read_text(encoding='utf-8'))
    identity=scope.get('id','')
    if not scope.get('exercise_partial_timer_once') or not re.fullmatch('[a-f0-9]{32}',identity):return
    if (Path(root)/'artifacts'/('evaluation_boundary_probe_'+identity+'.json')).exists():
        flow.validation_probe_disabled=True;return
    image,readings=flow.observe_players()
    if any(r.state=='active' for r in readings.values()):return
    from playback import RoundTracker
    tracker=getattr(flow,'tracker_type',RoundTracker)(expected,flow.known_readings)
    probe=partial_timer_probe(flow,readings,expected,tracker,root)
    if probe is None:return
    import cv2
    cv2.imwrite(str(flow.directory/'validation_boundary_idle_frame.png'),image)
    tracker.observe(readings,time.monotonic())
    verify_partial_timer_probe(flow,probe,tracker)
    # This same tracker continues through the actual subsequent Play action.
    flow.validation_prepared_tracker=(tuple(expected),tracker)
