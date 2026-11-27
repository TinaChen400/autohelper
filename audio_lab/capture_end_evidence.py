"""Re-read the actual saved chain-end frame; never rewrite the raw journal."""
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil
import wave
import re

ROOT=Path(__file__).resolve().parents[1]


def digest(path):return sha256(path.read_bytes()).hexdigest()


def frame_clock_matches(rows,at,duration,order):
    if not rows or not 0<=at<=duration:return False
    if abs(at-rows[-1]['audio_seconds'])<=1.5:return True
    if len(rows)<2 or not 0<=at-rows[-1]['audio_seconds']<=4:return False
    if not 0<rows[-1]['audio_seconds']-rows[-2]['audio_seconds']<=4:return False
    return all(row.get('readings',{}).get(n,{}).get('state')=='idle' for row in rows[-2:] for n in order)


def _terminal_field_agreement(detector,image,button,inset=False):
    """Independent literal fields with strong or sustained contrast agreement."""
    import cv2
    x,y,w,h=button
    result=[]
    for left,right in (((2.125,3.25),(3.71,5.32)) if inset else ((2.1,3.2),(3.71,5.32))):
        crop=image[max(0,y+round(h*(.15625 if inset else .125))):min(image.shape[0],y+round(h*.875)),
                   max(0,round(x+w*left)):min(image.shape[1],round(x+w*right))]
        if not crop.size:return None
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY);votes=[]
        for threshold in (190,194,198,202,206):
            binary=cv2.threshold(gray,threshold,255,cv2.THRESH_BINARY)[1]
            values,_=detector.ocr(cv2.resize(binary,None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST),use_det=False,use_cls=False)
            parsed=[]
            for text,score in values or []:
                match=re.fullmatch(r'(\d{1,2}):([0-5]\d)',re.sub(r'\s+','',text))
                if score>=.8 and match:parsed.append((int(match[1])*60+int(match[2]),score))
            if len(parsed)==1:votes.append(parsed[0])
        strong=[value for value,score in votes if score>=.9]
        if len(strong)>=2 and len(set(strong))==1:result.append(strong[0])
        elif len(votes)>=3 and len({v for v,_ in votes})==1:result.append(votes[0][0])
        else:return None
    return tuple(result)


def terminal_field_agreement(detector,image,button):
    # A single compressed border row can merge 9 into 0. Re-read a second
    # isolated crop of the same pixels, keeping literal syntax/confidence
    # gates for each field. Disagreeing successful crops fail closed.
    pairs=[_terminal_field_agreement(detector,image,button,inset) for inset in (False,True)]
    pairs=[pair for pair in pairs if pair is not None]
    return pairs[0] if pairs and len(set(pairs))==1 else None


def load_end_confirmation(folder,rows,metadata,duration):
    path=folder/'end_frame_confirmation.json'
    if not path.exists():return None
    try:
        value=json.loads(path.read_text(encoding='utf-8'))
        if dict(value['question_marker'])!=dict(metadata['question_marker']):return None
        if set(value['sha256']) not in ({'whole.wav','timeline.jsonl','capture_end_frame.png'},
                {'whole.wav','timeline.jsonl','capture_end_frame.png','origin_page.png'}):return None
        if value.get('observed_question_marker',value['question_marker'])!=value['question_marker']:
            if ('origin_page.png' not in value['sha256'] or
                    value.get('identity_evidence') not in ('saved_original_and_end_header_consensus',
                        'saved_origin_header_matching_transcript_and_response_waveforms')):return None
        if any(digest(folder/name)!=expected for name,expected in value['sha256'].items()):return None
        if not 0<=value['audio_seconds']<=duration:return None
        if not frame_clock_matches(rows,value['audio_seconds'],duration,metadata['player_order']):return None
        order=metadata['player_order']
        if any({r.get('readings',{}).get(n,{}).get('total') for r in rows}-{None,value['readings'][n]['total']} for n in order):return None
        if not all(value['readings'][n]['state']=='idle' and
                   value['readings'][n]['current']==value['readings'][n]['total'] and
                   value['readings'][n]['total']>0 for n in order):return None
        return value
    except (OSError,ValueError,KeyError,TypeError):return None


def confirm_saved_end_frame(folder,frame_path=None,detector=None):
    """Only a frame captured at this attempt's end can corroborate its end."""
    folder=Path(folder)
    def reject(reason,**details):
        (folder/'end_frame_rejection.json').write_text(json.dumps(
            {'reason':reason,**details},ensure_ascii=False,indent=2),encoding='utf-8')
        return False
    try:
        metadata=json.loads((folder/'session.json').read_text(encoding='utf-8'))
        if not {'prompt','run'}<=dict(metadata.get('question_marker',())).keys():return reject('missing_question_identity')
        status=json.loads((folder/'capture_status.json').read_text(encoding='utf-8'))
        rows=[json.loads(line) for line in (folder/'timeline.jsonl').read_text(encoding='utf-8').splitlines()]
        with wave.open(str(folder/'whole.wav'),'rb') as audio:duration=audio.getnframes()/audio.getframerate()
        start=datetime.fromisoformat(status['started_at']).timestamp()
        anchor=folder.parent.parent if folder.parent.name=='recovery_attempts' else folder
        if frame_path is None:
            if anchor.parent.resolve()!=ROOT/'audio_lab/sessions':return reject('unexpected_session_location')
            frames=list((ROOT/'artifacts'/anchor.name.removeprefix('integrated_')).glob('chain_end_*.png'))
            if not frames:return reject('missing_chain_end_frame')
            frames=[p for p in frames if frame_clock_matches(rows,int(p.stem.removeprefix('chain_end_'))/1e9-start,duration,metadata['player_order'])]
            if not frames:return reject('no_frame_for_this_attempt')
            frame_path=min(frames,key=lambda p:abs(int(p.stem.removeprefix('chain_end_'))/1e9-start-rows[-1]['audio_seconds']))
        frame_path=Path(frame_path)
        captured=int(frame_path.stem.removeprefix('chain_end_'))/1e9
        status=json.loads((folder/'capture_status.json').read_text(encoding='utf-8'))
        audio_seconds=captured-datetime.fromisoformat(status['started_at']).timestamp()
        rows=[json.loads(line) for line in (folder/'timeline.jsonl').read_text(encoding='utf-8').splitlines()]
        if not frame_clock_matches(rows,audio_seconds,duration,metadata['player_order']):return reject('frame_clock_mismatch',frame_seconds=audio_seconds,journal_seconds=rows[-1]['audio_seconds'])
        import cv2
        from vision import Detector
        from playback import read_players
        image=cv2.imread(str(frame_path))
        if image is None:return reject('unreadable_frame')
        detector=detector or Detector()
        marker=detector.read_question_marker(image)
        identity_source=None
        identity_method='saved_original_and_end_header_consensus'
        if dict(marker)!=dict(metadata['question_marker']):
            source=anchor/'page.png'
            origin=cv2.imread(str(source)) if source.exists() else None
            observed=dict(detector.read_question_marker(image,fresh=True))
            end_consensus=getattr(detector,'last_marker_consensus',False) is True
            original=dict(detector.read_question_marker(origin,fresh=True)) if origin is not None else {}
            original_consensus=getattr(detector,'last_marker_consensus',False) is True
            same_audio=False
            identity_detail={}
            if origin is not None and original_consensus:
                # A mistyped initial OCR digit is not a new task. Require both
                # saved headers, matching transcript and both response waveforms.
                from audio_lab.task_context import waveform_profiles
                import numpy as np
                old_targets,_,_=detector.detect(origin)
                new_targets,_,_=detector.detect(image)
                order=metadata['player_order']
                if {'Input','A','B'}<=old_targets.keys() and {'Input','A','B'}<=new_targets.keys():
                    old=waveform_profiles(origin,old_targets,order)
                    new=waveform_profiles(image,new_targets,order)
                    def transcript(frame,players):
                        x,y,w,h=players['Input'].button
                        top=y+h+5;bottom=players['A'].label[1]-8
                        return frame[top:bottom,max(0,x-20):players['B'].label[0]+600]
                    a,b=transcript(origin,old_targets),transcript(image,new_targets)
                    text_same=False
                    if a.size and b.size:
                        def words(crop):
                            values=detector.ui_lines(crop,max_aspect=200)
                            text=' '.join(t for q,t,s in sorted(values,key=lambda v:(round(np.asarray(v[0])[:,1].min()/8),np.asarray(v[0])[:,0].min())) if s>=.9)
                            return re.findall(r'[a-z0-9]+',text.lower())
                        left,right=words(a),words(b)
                        text_same=len(left)>=5 and left==right
                        identity_detail={'origin_words':left,'end_words':right}
                    same_audio=text_same and all(np.std(old[n])>0 and np.std(new[n])>0 and
                        np.corrcoef(old[n],new[n])[0,1]>=.8 for n in ('A','B'))
            from question_identity import one_digit_edit
            expected=dict(metadata['question_marker'])
            corrected_origin=(original.get('run')==expected.get('run') and
                one_digit_edit(original.get('prompt',''),expected.get('prompt','')) and same_audio)
            # A cursor/tooltip may cover Prompt in the end frame. Never fill
            # that digit: bind the complete original header, unchanged Run and
            # matching transcript and both response silhouettes. Conflicts fail.
            occluded_end=(set(observed)=={'run'} and observed.get('run')==original.get('run')
                and original==expected and original_consensus and same_audio)
            if not (occluded_end or end_consensus and original_consensus
                    and set(original)=={'prompt','run'} and original==observed
                    and (original.get('prompt')==expected.get('prompt') or corrected_origin)):
                return reject('question_identity_mismatch',observed=marker,expected=metadata['question_marker'],identity_detail=identity_detail)
            identity_source=source
            if occluded_end or corrected_origin:
                identity_method='saved_origin_header_matching_transcript_and_response_waveforms'
        targets,_,_=detector.detect(image)
        order=metadata['player_order']
        if not set(order)<=targets.keys():return reject('missing_players',observed=list(targets),expected=order)
        readings=read_players(detector,image,{n:targets[n] for n in order},verify_terminal=True)
        from playback import Reading
        for n in order:
            known={r.get('readings',{}).get(n,{}).get('total') for r in rows}-{None}
            reading=readings[n]
            if len(known)!=1 or reading.state!='idle':continue
            total=next(iter(known))
            if reading.current==reading.total==total:continue
            pair=terminal_field_agreement(detector,image,targets[n].button)
            if pair and pair[0]==pair[1]==total:
                readings[n]=Reading('idle',*pair)
                if not hasattr(detector,'timer_corrections'):detector.timer_corrections={}
                detector.timer_corrections[n]={'confirmed':pair,'method':'separate_field_contrast_agreement'}
        if any({r.get('readings',{}).get(n,{}).get('total') for r in rows}-{None,readings[n].total} for n in order):
            return reject('duration_disagrees_with_capture_journal',readings={n:asdict(r) for n,r in readings.items()})
        if not all(r.state=='idle' and r.total and r.current==r.total for r in readings.values()):return reject('terminal_reading_unconfirmed',readings={n:asdict(r) for n,r in readings.items()})
        shutil.copy2(frame_path,folder/'capture_end_frame.png')
        value={'method':'saved_same_attempt_end_frame_ocr_consensus','question_marker':metadata['question_marker'],
               'observed_question_marker':marker,
               'source_frame':str(frame_path),'audio_seconds':audio_seconds,
               'readings':{n:asdict(r) for n,r in readings.items()},
               'ocr_corrections':getattr(detector,'timer_corrections',{}),
               'sha256':{name:digest(folder/name) for name in ('whole.wav','timeline.jsonl','capture_end_frame.png')}}
        if identity_source:
            shutil.copy2(identity_source,folder/'origin_page.png')
            value['sha256']['origin_page.png']=digest(folder/'origin_page.png')
            value['identity_evidence']=identity_method
        (folder/'end_frame_confirmation.json').write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
        return True
    except (OSError,ValueError,KeyError,TypeError,wave.Error) as exc:
        try:return reject('end_frame_exception',error=type(exc).__name__,detail=str(exc))
        except OSError:return False
