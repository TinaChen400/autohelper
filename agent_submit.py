"""One current-question submit authorized by an online agent, never a model vote."""
import hashlib,json,time
from pathlib import Path

CLAIMS_ROOT=Path(__file__).resolve().parent/'artifacts/agent_submit_claims'

def claim_path(approved):
    binding={'question_identity':approved['question_identity'],'audio_sha256':approved['audio_sha256']}
    key=hashlib.sha256(json.dumps(binding,sort_keys=True).encode('utf-8')).hexdigest()
    return CLAIMS_ROOT/(key+'.json')


def authorization(folder,identity,now=None):
    from agent_review_display import load_review
    folder=Path(folder);now=time.time() if now is None else now
    try:
        row=json.loads((folder/'agent_submit_authorization.json').read_text(encoding='utf-8'))
        review=load_review(folder,identity)
        if (review is None or review['stage']=='submitted' or row.get('basis')!='online_agent_current_question_submit'
                or row.get('question_identity')!=[list(pair) for pair in identity]
                or row.get('audio_sha256')!=review['audio_sha256']
                or row.get('review_sha256')!=hashlib.sha256((folder/'agent_online_review.json').read_bytes()).hexdigest()
                or not now<=row.get('expires_epoch',0)<=now+600
                or row.get('text')!=review['text']):return None
        answers=row.get('answers',{})
        if not isinstance(answers,dict) or answers.get('overall')!=review['choice']:return None
        for key,value in review.get('criterion_choices',{}).items():
            if key in ('responsiveness','naturalness') and answers.get(key)!=value:return None
        for key,value in answers.items():
            if value not in (('AI','真人') if key in ('human_a','human_b') else ('A','B','Both Good','Both Bad')):return None
        if (folder/'submit_attempt.json').exists() or (folder/'agent_submit_consumed.json').exists():return None
        if claim_path(row).exists():return None
        return row
    except (OSError,ValueError,TypeError,KeyError):return None


def perform(flow):
    if not getattr(flow,'agent_assisted_submit',False):return False
    folder=Path(flow.folder);approved=authorization(folder,flow.identity)
    if approved is None:return False
    try:
        rationale=json.loads((folder/'overall_rationale.json').read_text(encoding='utf-8'))
        if (rationale.get('state')!='filled_verified' or rationale.get('text')!=approved['text']
                or rationale.get('identity')!=[list(pair) for pair in flow.identity]):return False
        image=flow.grab(flow.hwnd)[0]
        from conversation_form import checked_screen,observed_screen,fill_and_submit
        from rating_reader import judgment_name
        screen=None
        # The already-read form is stronger than repeatedly OCRing white
        # letters on selected controls. Revalidate every label and option
        # stroke, relocate rows and read fresh selection pixels.
        try:
            import cv2
            from conversation_form_tracking import after_verified_input
            if all((folder/name).is_file() for name in ('rating_form_cache.png','rating_form_cache.json','identity.json')):
                template=cv2.imread(str(folder/'rating_form_cache.png'))
                cached=json.loads((folder/'rating_form_cache.json').read_text(encoding='utf-8'))
                saved=json.loads((folder/'identity.json').read_text(encoding='utf-8'))
                if template is not None and saved==[list(pair) for pair in flow.identity]:
                    screen=after_verified_input(template,cached,image)
        except (OSError,ValueError,KeyError):pass
        if screen is None:
            try:screen=checked_screen(flow.detector,image)
            except RuntimeError:screen=observed_screen(image,flow.detector.rating_lines(image))
        if screen is None or not screen.get('submit_enabled'):return False
        answers=approved['answers']
        if len(screen['rows'])!=len(answers) or {r['key'] for r in screen['rows']}!=set(answers):return False
        if any(r['selection_state']!='selected' or judgment_name(r['selected'])!=answers[r['key']] for r in screen['rows']):return False
        from conversation_rationale import locate,field_text,readback_matches,field_character_count
        field=locate(flow.detector.rating_lines(image),image,flow.detector)
        if field is None:return False
        observed=field_text(flow.detector,image,field,expected=approved['text'])
        count=field_character_count(flow.detector,image,field) if not readback_matches(approved['text'],observed) else None
        if not readback_matches(approved['text'],observed,actual_count=count):return False
        def consume():
            if authorization(folder,flow.identity)!=approved:
                raise RuntimeError('同题提交授权在核验期间已变化或过期，未点击。')
            CLAIMS_ROOT.mkdir(parents=True,exist_ok=True)
            with claim_path(approved).open('x',encoding='utf-8') as out:
                json.dump({'authorization':approved,'folder':str(folder),'claimed_epoch':time.time(),
                           'outcome':'click_outcome_unknown_until_verified'},out,ensure_ascii=False)
            # No inferred or model-wide approval: bind this exact reviewed
            # decision, recording, text and single click before SendInput.
            with (folder/'agent_submit_consumed.json').open('x',encoding='utf-8') as out:
                json.dump({'authorization':approved,'consumed_epoch':time.time(),'actor':'online_agent'},out,ensure_ascii=False)
            with (folder/'submit_attempt.json').open('x',encoding='utf-8') as out:
                json.dump({'answers':answers,'question':flow.identity,'outcome':'unknown','actor':'online_agent'},out,ensure_ascii=False)
            flow.mark_phase('submit');flow.status('在线听评已确认本题，评分与文字核验完成，单次提交并接续下一题。')
        fill_and_submit(flow.detector,lambda:flow.grab(flow.hwnd)[0],flow.mouse,(image,screen),answers,consume,
                        submit=True,allow_partial=False,diagnostics=folder,fast=True)
        return True
    except (OSError,ValueError,RuntimeError) as exc:
        (folder/'agent_submit_blocked.json').write_text(json.dumps({'reason':str(exc),'no_model_qualification_upgrade':True}),encoding='utf-8')
        # A click with an unknown outcome must only be observed, never retried.
        return (folder/'submit_attempt.json').exists()
