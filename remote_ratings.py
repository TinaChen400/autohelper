"""Screenshot rating fill, review window, guarded submit and observation."""
from dataclasses import dataclass
from pathlib import Path
import queue
import threading
import time
import random
import cv2

from rating_reader import read_rating_screen,refine_rating_options,refresh_selections,judgment_name,submit_enabled,enclosed_form_boxes,marker_changed
from vision import scene_difference


class RatingRecheck(RuntimeError):
    """Pre-press manual choice/uncertainty; no mouse-down has occurred."""


class SubmissionIncomplete(RuntimeError):
    def __init__(self,missing):
        self.missing=missing
        super().__init__('原题仍有未选必填项，补选后重新提交：'+'/'.join(missing))


def merge_current_row_geometry(previous,fresh):
    """Refresh rows actually reread without dropping other verified controls."""
    by_key={row['key']:row for row in fresh}
    merged=[]
    for old in previous:
        new=by_key.get(old['key'])
        if new is None:merged.append(old);continue
        if any(abs(a-b)>8 for a,b in zip(old['label_box'][:2],new['label_box'][:2])):
            raise RuntimeError('重新识别的评价行位置已变化，未沿用旧位置。')
        merged.append(new)
    return merged


class ReviewPending(RuntimeError):
    """No new evidence to generate; observe this form without replaying it."""


class JustificationBlocked(ReviewPending):
    """Repeated pre-input checks failed; preserve the modal and stop retries."""


def preference_conflict(choices):
    factor=choices.get('factor');overall=choices.get('overall')
    preferred=choices.get(factor)
    return bool(overall in ('A','B') and preferred in ('A','B') and overall!=preferred)


def consistent_preference(judgments,choices,sources):
    """Return corrections to assistant-owned overall/factor choices only."""
    overall=choices.get('overall');factor=choices.get('factor')
    model=judgments.get('overall',{})
    factor=factor or model.get('dominant_factor')
    corrections={}
    if sources.get('overall')=='model_auto' and choices.get(factor) in ('A','B'):
        overall=choices[factor]
        if overall!=choices.get('overall'):corrections['overall']=overall
    if sources.get('factor')=='model_auto' and choices.get(factor) in ('A','B') and choices[factor]!=overall:
        weights={key:strength for key,_,strength in model.get('evidence',{}).get('contrasts',[])}
        supported=[key for key in ('quality','speaker','pronunciation','naturalness') if choices.get(key)==overall]
        if supported:
            factor=max(supported,key=lambda key:weights.get(key,0))
            corrections['factor']=factor
    return corrections


def same_layout(before,after,rows,guard_boxes=(),*,label_limit=4):
    if before.shape!=after.shape: return False
    for row in rows:
        x,y,w,h=row['label_box']
        if scene_difference(before[y:y+h,x:x+w],after[y:y+h,x:x+w])>label_limit: return False
    for x,y,w,h in guard_boxes:
        if scene_difference(before[y:y+h,x:x+w],after[y:y+h,x:x+w])>.15: return False
    return bool(rows)


def option_for_judgment(row,judgment):
    return next((name for name in row['options'] if judgment_name(name)==judgment),None)


def ordered_rows(rows):
    return sorted(rows,key=lambda row:(row['label_box'][1],row['label_box'][0]))


def submission_missing_rows(before,current):
    expected={r['key'] for r in before if r.get('selection_state')=='selected'}
    visible=[r for r in current if r['key'] in expected]
    if not visible or any(r.get('selection_state')=='ambiguous' for r in visible):return []
    # A newly loaded task clears every answer. A rejected incomplete form
    # retains some answers and leaves only the missing rows blank.
    if not any(r.get('selection_state')=='selected' for r in visible):return []
    return sorted(r['key'] for r in visible if r.get('selection_state')=='none')


def hidden_earlier_row(rows,record,judgments,observed_keys=None):
    order=['quality','speaker','pronunciation','naturalness','overall','factor']
    visible={row['key'] for row in rows}
    if not visible:return None
    first=min(order.index(key) for key in visible if key in order)
    known=record.data.get('remote_ratings',{})
    for key in order[:first]:
        if key=='speaker' and judgments.get(key,{}).get('judgment')=='不适用':continue
        if key in judgments and (known.get(key,{}).get('judgment') in (None,'需复核')
                                  or observed_keys is not None and key not in observed_keys):
            return key
    return None


def needs_form_footer(screen,record):
    """Find the bottom of an unverified compact form before seeking old rows."""
    keys={row['key'] for row in screen['rows']}
    return (bool(keys) and keys<={'naturalness','overall'} and not screen.get('submit_boxes')
            and not record.data.get('form_schema'))


def choose_action(row,judgments,attempted):
    key=row.get('key')
    if key in attempted or row.get('selection_state')!='none': return None
    judgment=judgments.get(key,{}).get('judgment') if key!='factor' else judgments.get('overall',{}).get('dominant_factor')
    allowed=('quality','speaker','pronunciation','naturalness') if key=='factor' else ('A','B','Both Good','Both Bad','不适用')
    if key in ('reference_delivery_match','naturalness_five_level','scene_fit_five_level'):
        from reference_delivery import options_for
        allowed=options_for(key)
    if judgment not in allowed: return None
    option=option_for_judgment(row,judgment)
    if not option: return None
    return key,judgment,option


def missing_visible_controls(rows,judgments,complete_scan=True):
    """Retry OCR holes inside the visible form before navigating elsewhere."""
    order=['quality','speaker','pronunciation','naturalness','overall','factor']
    keys={row['key'] for row in rows}
    indices=[order.index(key) for key in keys if key in order]
    holes={key for key in set(judgments)|{'factor'} if key not in keys and key in order
           and indices and complete_scan and min(indices)<order.index(key)<max(indices)
           and judgments.get(key,{}).get('judgment')!='不适用'}
    for row in rows:
        wanted=(judgments.get('overall',{}).get('dominant_factor') if row['key']=='factor'
                else judgments.get(row['key'],{}).get('judgment'))
        if wanted in ('A','B','Both Good','Both Bad','不适用','quality','speaker','pronunciation','naturalness') and option_for_judgment(row,wanted) is None:
            holes.add(row['key'])
    return sorted(holes)


def rating_pause(row,judgments,rng,long_audio=False):
    """A bounded reading pause; uncertain evidence gets a little more time."""
    key=row.get('key')
    item=judgments.get('overall' if key=='factor' else key,{})
    evidence=item.get('evidence',{})
    a,b=evidence.get('A'),evidence.get('B')
    close=isinstance(a,(int,float)) and isinstance(b,(int,float)) and abs(a-b)<(.02 if key=='speaker' else .15)
    longer=close or long_audio and key in ('pronunciation','overall','factor')
    return rng.uniform(.45,.85) if longer else rng.uniform(.2,.5)


def short_ready_task(flow,judgments):
    readings=getattr(flow,'known_readings',{})
    durations=[getattr(readings.get(name),'total',None) for name in ('A','B')]
    return (all(value is not None and 0<value<=12 for value in durations)
            and all(judgments.get(key,{}).get('judgment') in ('A','B','Both Good','Both Bad','不适用')
                    for key in ('quality','speaker','pronunciation','naturalness','overall'))
            and not any(item.get('uncertainty')=='high_uncertainty' for item in judgments.values()))


def retry_candidates(first,second,judgments,counts,manual_keys):
    """Two clear empty observations, never a selected/ambiguous/manual row."""
    prior={row['key']:row for row in first}
    return [row for row in second if row['key'] not in manual_keys
            and counts.get(row['key'],0)<3
            and prior.get(row['key'],{}).get('selection_state')=='none'
            and row['selection_state']=='none'
            and choose_action(row,judgments,set()) is not None]


def rating_completion(record,screen):
    judgments=record.data.get('form_judgments') or (record.data.get('model') or {}).get('judgments',{})
    if not judgments:return None
    chosen={key:value['judgment'] for key,value in record.data.get('remote_ratings',{}).items() if value['judgment']!='需复核'}
    if 'observed_keys' in screen:
        chosen={key:value for key,value in chosen.items() if key in screen['observed_keys']}
    for row in screen['rows']:
        if row.get('selection_state')!='selected':chosen.pop(row['key'],None)
        elif row.get('selected'):chosen[row['key']]=judgment_name(row['selected'])
    required=set(record.data.get('form_schema',{}).get('required_keys',set(judgments)|{'factor'}))
    if judgments.get('speaker',{}).get('judgment')=='不适用' and 'speaker' not in {row['key'] for row in screen['rows']}:
        required.discard('speaker')
    return {'all_required_observed':not (required-chosen.keys()),'submit_enabled_observed':screen.get('submit_enabled',False),
            'missing':sorted(required-chosen.keys()),'submitted_by_assistant':False}


def judgments_for_form(judgments,schema,*,flow=None):
    """Preserve original model results; restrict votes to verified form fields."""
    required=set(schema['required_keys'])
    revised={key:dict(value) for key,value in judgments.items() if key in required}
    if schema.get('basis')=='overall_preference_with_rationale':
        if getattr(flow,'detailed_rationale_required',False) is True:
            from audio_lab.original_rationale import load
            prepared=load(flow.audio_folder)
            if prepared is not None:
                revised['overall']={'judgment':prepared['winner'],'reason':prepared['text'],
                    'source':'current_complete_audio_observations','form_scope':'overall_preference_with_rationale',
                    'evidence':{'audio_sha256':prepared['audio_sha256'],'supporting_quotes':prepared['supporting_quotes']},
                    'uncertainty':'model_observations_not_human_verified'}
                return revised
        delivery=judgments.get('naturalness',{})
        if not delivery and judgments.get('overall',{}).get('form_scope')=='overall_preference_with_rationale':
            delivery=judgments['overall']
        if delivery.get('method')=='user_authorized_weak_variety_v1':
            raise ReviewPending('旧结果包含历史换边选择；请从本题原始自然度结果恢复，未沿用旧选项。')
        if delivery.get('judgment') not in ('A','B'):
            raise ReviewPending('这题只比较说话方式，现有自然度结果无法二选一；已保留录音。')
        revised['overall']=dict(delivery)
        if flow is not None:revised['overall']['form_scope']='overall_preference_with_rationale'
        return revised
    if schema.get('basis')=='complete_bordered_persona_form':
        if revised.get('speaker',{}).get('judgment') not in ('A','B'):
            raise ReviewPending('Persona Likeness 尚无有效 A/B 模型判断；保留录音等待复核。')
        return revised
    overall=dict(revised.get('overall',{}))
    if 'factor' not in required:
        # Overall remains holistic: retain quality/pronunciation evidence used
        # by the model even though those dimensions have no separate controls.
        if schema.get('basis')=='complete_bordered_instruction_form':
            missing=[key for key in required if revised.get(key,{}).get('judgment') not in schema['option_values'][key]]
            if missing:raise ReviewPending('当前表单缺少可用评价依据：'+','.join(sorted(missing))+'；保留录音，不代用自然度或旧主导因素。')
        elif any(revised.get(key,{}).get('judgment') not in ('A','B') for key in required):
            raise RuntimeError('双音频二选一表单缺少有效模型判断，保留结果等待恢复。')
        overall.pop('dominant_factor',None)
        revised['overall']=overall
        return revised
    allowed=set(schema['factor_keys'])
    if overall.get('dominant_factor') not in allowed:
        contrasts=[item for item in overall.get('evidence',{}).get('contrasts',[])
                   if item[0] in allowed and item[1] in ('A','B')]
        if not contrasts:raise RuntimeError('本题实际主导因素缺少有效模型依据，保留结果等待恢复。')
        factor,winner,strength=max(contrasts,key=lambda item:item[2])
        overall.update(judgment=winner,dominant_factor=factor,
                       reason='按当前完整表单中可选维度的最强模型差异重新比较',
                       evidence={**overall.get('evidence',{}),'form_contrasts':contrasts,'dominant_strength':strength})
    revised['overall']=overall
    return revised


@dataclass
class SelectionTracker:
    expected: dict
    require_click_evidence: bool=False

    def __post_init__(self):
        self.samples={}
        self.previous={}

    def observe(self,rows,manual_clicks=None):
        observations={}
        for row in rows:
            key=row.get('key')
            if not key: continue
            state=row.get('selection_state')
            value=judgment_name(row['selected']) if state=='selected' else '需复核' if state=='none' else None
            if value is None:
                self.samples.pop(key,None);continue
            old,count=self.samples.get(key,(None,0))
            count=count+1 if old==value else 1
            self.samples[key]=(value,count)
            if count<2: continue
            if value=='需复核' and key not in self.previous and key not in self.expected: continue
            clicked=(manual_clicks or {}).get(key)
            source=('model_auto' if self.expected.get(key)==value and clicked!=value else
                    'human_remote' if not self.require_click_evidence or clicked==value or
                        value=='需复核' and key in (manual_clicks or {}) else 'existing_remote')
            item={'judgment':value,'source':source}
            if self.previous.get(key)!=item:
                observations[key]=item
                self.previous[key]=item
        return observations


class RatingController:
    def __init__(self,flow):
        self.flow=flow
        self.record=flow.comparison_record
        manual={key for key,value in self.record.data.get('remote_ratings',{}).items() if value['source']!='model_auto'}
        self.expected={action['dimension']:action['judgment'] for action in self.record.data.get('auto_actions',[]) if action['dimension'] not in manual}
        self.attempted=set()
        self.attempt_counts={}
        self.rng=getattr(flow,'rng',None) or random.Random()
        self.input_revision=getattr(flow.mouse,'interference_count',0) if hasattr(flow,'mouse') else 0
        self.tracker=SelectionTracker(self.expected,getattr(flow,'strict_source_attribution',False) is True)

    def evidence(self,image,prefix):
        path=self.flow.audio_folder/f'{prefix}_{time.time_ns()}.png'
        cv2.imwrite(str(path),image)
        return path

    def store(self,image,rows):
        if getattr(self.flow,'require_current_rating_scan',False) is True:
            self.observed_keys=getattr(self,'observed_keys',set())|{row['key'] for row in rows}
        observations=self.tracker.observe(rows)
        latest={action['dimension']:action['state'] for action in self.record.data.get('auto_actions',[])}
        observations={key:value for key,value in observations.items()
                      if not (value['judgment']=='需复核' and latest.get(key) in ('planned','unverified')
                              and self.record.data.get('remote_ratings',{}).get(key,{}).get('judgment') in (None,'需复核'))}
        # Observe every fresh frame above, including the two-sample counter.
        # Persist only changed judgments/attribution or an unfinished journal.
        observations={key:value for key,value in observations.items() if
            any(self.record.data.get('remote_ratings',{}).get(key,{}).get(field)!=value.get(field)
                for field in ('judgment','source')) or latest.get(key) in ('planned','unverified')}
        if observations:
            evidence=self.evidence(image,'remote_choice')
            self.record.save_remote(observations,evidence)
            for key,value in observations.items():
                if value['source']=='model_auto' and latest.get(key) in ('planned','unverified'):
                    self.record.save_auto_action(key,value['judgment'],'verified',evidence)

    def publish(self,screen,image):
        callback=getattr(self.flow,'publish_rating_screen',None)
        if callback:callback(screen,image)

    def completion(self,screen):
        if getattr(self.flow,'require_current_rating_scan',False) is True:
            screen={**screen,'observed_keys':getattr(self,'observed_keys',set())}
        return rating_completion(self.record,screen)

    def guard_question(self):
        guard=getattr(self.flow,'guard_rating_action',None)
        if guard:guard()

    def apply_row(self,image,row,judgments,defer_verification=False,retry=False):
        prior=self.record.data.get('remote_ratings',{}).get(row['key'],{})
        replacement=None
        if row.get('selection_state')=='selected' and prior.get('source')=='model_auto':
            proposed=choose_action({**row,'selection_state':'none'},judgments,set())
            if proposed and judgment_name(row['selected'])!=proposed[1]:replacement=row['selected']
        action=choose_action({**row,'selection_state':'none'} if replacement else row,
                             judgments,set() if retry or replacement else self.attempted)
        if action is None: return image
        key,judgment,option=action
        if self.attempt_counts.get(key,0)>=3:return image
        if retry and (getattr(self.flow.mouse,'interference_count',0)!=self.input_revision or
                getattr(self.flow,'repair_empty_required',False) is not True and
                self.record.data.get('remote_ratings',{}).get(key,{}).get('source')=='human_remote'):
            return image
        self.attempted.add(key)
        evidence=self.evidence(image,'before_auto_rating')
        # Journal before mouse-down: a crash must not turn our click into a
        # supposedly independent human label when the recording is reopened.
        self.record.save_auto_action(key,judgment,'planned',evidence)
        def before_press():
            self.guard_question()
            latest=self.flow.snapshot()
            if retry and getattr(self.flow.mouse,'interference_count',0)!=self.input_revision:
                raise RatingRecheck('人工操作后已取消本次补点，先复查当前网页选择。')
            if scene_difference(image,latest)>2:
                raise RuntimeError('评价按下前画面变化，取消代选，请核对当前题目。')
            current=refresh_selections(latest,[row])[0]
            if (replacement and (current['selection_state']!='selected' or current['selected']!=replacement)) or (
                    not replacement and current['selection_state']!='none'):
                raise RatingRecheck('你已选择或选项状态变化，取消本项代选，保留网页上的选择。')
        text_box=row['options'][option]
        candidate=row.get('selection_evidence',{}).get(option,{}).get('button_box',text_box)
        # A detected border must contain the text and exclude neighboring
        # options. Otherwise use the smaller text interior for this click.
        x,y,w,h=candidate
        tx,ty,tw,th=text_box
        isolated=all(name==option or bx>=x+w or bx+bw<=x or by>=y+h or by+bh<=y
                     for name,(bx,by,bw,bh) in row['options'].items())
        box=candidate if isolated and x<=tx and y<=ty and x+w>=tx+tw and y+h>=ty+th else text_box
        # Fast motion changes travel/settle time only. The same before_press
        # identity, focus, interference and blank-selection checks still run.
        self.flow.mouse.click_box(box,image.shape,before_press=before_press,quick=True)
        self.attempt_counts[key]=self.attempt_counts.get(key,0)+1
        if getattr(self.flow,'submit_without_rating_recheck',False) is True:
            self.record.save_auto_action(key,judgment,'sent_unverified',evidence)
        self.flow.log('model_rating_click',dimension=key,judgment=judgment,
                      click=getattr(self.flow.mouse,'last_click',None))
        if replacement:self.flow.log('model_rating_correction',dimension=key,before=judgment_name(replacement),after=judgment)
        if retry:self.flow.log('model_rating_retry',dimension=key,attempt=self.attempt_counts[key],reason='两次核对均为空选')
        self.expected[key]=judgment
        longest=max((getattr(r,'total',0) or 0 for r in getattr(self.flow,'known_readings',{}).values()),default=0)
        pause=0 if getattr(self.flow,'direct_result_fill',False) is True else rating_pause(row,judgments,self.rng,long_audio=longest>=15)
        self.flow.log('rating_reading_pause',dimension=key,seconds=round(pause,3))
        self.flow.mouse.wait(pause)
        if defer_verification:
            # Independent rating rows can be clicked consecutively. Before
            # each press, still check that row is blank and the page is stable.
            # Keep the planned journal until the shared two-frame verification.
            return self.flow.snapshot()
        # Move off the button before checking its appearance; hover is not a
        # selected state, and the remote pointer can cover the text/border.
        # Clear hover near the row rather than traversing the whole page to a
        # fixed parking point after every choice.
        label=row['label_box']
        rng=getattr(self.flow,'rng',None)
        fraction=rng.uniform(.45,.58) if rng else .52
        self.flow.mouse.move((image.shape[1]*fraction,label[1]+label[3]/2),image.shape,quick=True)
        deadline=time.monotonic()+1
        matched=0
        while time.monotonic()<deadline:
            latest=self.flow.snapshot()
            if not same_layout(image,latest,[row]): break
            current=refresh_selections(latest,[row])[0]
            matched=matched+1 if current['selected']==option and current['selection_state']=='selected' else 0
            if matched>=2:
                self.expected[key]=judgment
                self.tracker.previous[key]={'judgment':judgment,'source':'model_auto'}
                self.record.save_remote({key:self.tracker.previous[key]},self.evidence(latest,'auto_rating_verified'))
                self.record.save_auto_action(key,judgment,'verified',evidence)
                return latest
            self.flow.mouse.wait(.12)
        self.record.save_auto_action(key,judgment,'unverified',self.evidence(latest,'auto_rating_unverified'))
        # Unconfirmed clicks remain attributable to the assistant. Do not retry
        # toggles or mislabel a delayed remote render as the user's choice.
        self.expected[key]=judgment
        self.flow.remote_status=f'{row["name"]} 已点选但未看清选中状态；请在网页核对，不重复点击。'
        return latest

    def recover_rows(self,image,screen,judgments):
        """Bounded read/retry after the shared verification, with no submit path."""
        rows=screen['rows']
        for recovery in range(2):
            missing=self.completion({**screen,'rows':rows})['missing']
            missing=[key for key in missing if any(r['key']==key and
                choose_action({**r,'selection_state':'none'},judgments,set()) for r in rows)]
            if not missing:break
            revision=getattr(self.flow.mouse,'interference_count',0)
            self.flow.mouse.move((image.shape[1]*self.rng.uniform(.4,.6),
                                  image.shape[0]*self.rng.uniform(.08,.12)),image.shape)
            self.flow.mouse.wait(self.rng.uniform(.25,.45))
            latest=self.flow.snapshot()
            if not same_layout(image,latest,rows,screen.get('guard_boxes',())):
                raise RuntimeError('补点核对时页面变化，停止本题。')
            first=refresh_selections(latest,rows)
            # Re-detect unclear text/borders once per recovery pass. A fresh
            # OCR result supplies actual geometry, never a guessed offset.
            if (any(row['key'] in missing and row['selection_state']=='ambiguous' for row in first)
                    or getattr(self.flow,'require_current_rating_scan',False) is True):
                refreshed=read_rating_screen(self.flow.detector,latest)
                expected=dict(getattr(self.flow,'question_marker',()))
                if marker_changed(expected,refreshed.get('question_marker',())):
                    raise RuntimeError('补点前题目编号变化，停止本题。')
                rows=merge_current_row_geometry(rows,refreshed['rows'])
                first=refresh_selections(latest,rows)
                # same_layout above still proves the retained rows. A dark
                # selected label omitted by fresh OCR does not erase its row.
                screen={**screen,'rows':rows}
                if refreshed.get('submit_boxes'):screen['submit_boxes']=refreshed['submit_boxes']
            self.store(latest,first)
            self.flow.mouse.wait(self.rng.uniform(.25,.45))
            second_image=self.flow.snapshot()
            if not same_layout(latest,second_image,rows,screen.get('guard_boxes',())):
                raise RuntimeError('补点按下前页面变化，停止本题。')
            second=refresh_selections(second_image,rows)
            self.store(second_image,second)
            image=second_image
            if getattr(self.flow.mouse,'interference_count',0)!=revision:
                self.flow.log('rating_retry_skipped',reason='复查期间人工仍在操作，等待下一次复查')
                rows=second
                continue
            # Two current observations after the normal mouse guard has
            # waited for release/stability. Selected or manually cleared rows
            # remain protected; moving the pointer alone must not disable all
            # remaining empty rows for the rest of this question.
            if revision!=self.input_revision:
                self.flow.log('rating_manual_input_rechecked',revision=revision)
                self.input_revision=revision
            empty={row['key'] for row in second if row['selection_state']=='none'} if getattr(self.flow,'repair_empty_required',False) is True else set()
            manual={k for k,v in self.record.data.get('remote_ratings',{}).items() if v['source']!='model_auto' and k not in empty}
            candidates=ordered_rows(retry_candidates(first,second,judgments,self.attempt_counts,manual))
            for row in candidates:
                try:image=self.apply_row(image,row,judgments,defer_verification=True,retry=True)
                except RatingRecheck as exc:
                    self.flow.log('rating_row_recheck',dimension=row['key'],reason=str(exc))
                    image=self.flow.snapshot()
                    if not same_layout(second_image,image,rows,screen.get('guard_boxes',())):
                        raise RuntimeError('人工操作后评价布局变化，停止本题。') from exc
            rows=second
            self.flow.mouse.move((image.shape[1]*self.rng.uniform(.055,.075),
                                  image.shape[0]*self.rng.uniform(.4,.6)),image.shape)
            for sample in range(2):
                self.flow.mouse.wait(.25)
                latest=self.flow.snapshot()
                if not same_layout(image,latest,rows):raise RuntimeError('补点后页面变化，停止本题。')
                rows=refresh_selections(latest,rows)
                self.store(latest,rows)
                image=latest
            self.flow.log('rating_recovery_check',pass_number=recovery+1,remaining=self.completion({**screen,'rows':rows})['missing'])
        return image,{**screen,'rows':rows,'submit_enabled':submit_enabled(image,screen['submit_boxes'])}

    def reconcile_preferences(self,image,screen,judgments,verified_frame=False):
        schema=self.record.data.get('form_schema')
        if schema and 'factor' not in schema['required_keys']:
            judgments=judgments_for_form(judgments,schema,flow=self.flow)
        if verified_frame:
            # The shared verification just supplied two current observations.
            # Reuse its rows for pure consistency logic, not another screenshot.
            rows=screen['rows']
        else:
            rows=refresh_selections(image,screen['rows'])
            self.store(image,rows)
            self.flow.mouse.wait_observation(.12)
            latest=self.flow.snapshot()
            if not same_layout(image,latest,rows,screen.get('guard_boxes',())):
                raise RuntimeError('评价一致性核对时页面变化，重新识别当前题。')
            image=latest;rows=refresh_selections(image,rows);self.store(image,rows)
        remote=self.record.data.get('remote_ratings',{})
        choices={key:item['judgment'] for key,item in remote.items()}
        sources={key:item['source'] for key,item in remote.items()}
        for row in rows:
            if row.get('selection_state')=='selected':choices[row['key']]=judgment_name(row['selected'])
        if schema and 'factor' not in schema['required_keys']:
            choices={key:value for key,value in choices.items() if key in schema['required_keys']}
        corrections=consistent_preference(judgments,choices,sources)
        revised={key:dict(value) for key,value in judgments.items()}
        for key,value in corrections.items():
            if key=='factor':revised.setdefault('overall',{})['dominant_factor']=value
            else:revised.setdefault(key,{})['judgment']=value
        for row in rows:
            if row['key'] in corrections:
                image=self.apply_row(image,row,revised)
                rows=refresh_selections(image,rows)
                choices[row['key']]=judgment_name(next(r for r in rows if r['key']==row['key'])['selected'])
        conflicts=preference_conflict(choices)
        self.record.update(preference_consistency={'checked_at':time.time(),'choices':choices,
            'consistent':not conflicts,'corrections':corrections})
        self.flow.log('preference_consistency',consistent=not conflicts,corrections=corrections,choices=choices)
        return image,{**screen,'rows':rows},conflicts

    def run(self):
        flow=self.flow
        while not flow.analysis_done.is_set():
            flow.status('等待后台分析；模型结果就绪后立即核对并填写评价。')
            activity=getattr(flow,'recovery_wait_step',None)
            if callable(activity):activity(allow_preview=False)
            flow.mouse.wait(.25)
        flow.status('模型结果已出，正在填写整体偏好与理由。')
        verify=getattr(flow,'verify_analysis_ready',None)
        if callable(verify):verify()
        early=getattr(flow,'rating_observer',None)
        began=time.monotonic()
        if early:
            early.stopped.set()
            flow.rating_observer=None
        flow.log('rating_phase_timing',phase='observer_stop',seconds=round(time.monotonic()-began,3))
        if getattr(flow,'remote_submitted',False) or getattr(flow,'remote_question_changed',False):
            flow.status('本题已经提交或页面已换题，保留记录，不再代选。');return
        identity=getattr(flow,'ensure_rating_identity',None)
        if identity:identity()
        judgments=(self.record.data.get('model') or {}).get('judgments',{})
        if not any(item.get('judgment') in ('A','B','Both Good','Both Bad','不适用') for item in judgments.values()):
            flow.remote_status='没有可代选的模型结果；'+(self.record.data.get('model') or {}).get('reason','请查看录音与分析状态。')
            flow.status(flow.remote_status)
            # Continue read-only human feedback without scrolling/clicking a
            # form that has no model votes available.
            if getattr(flow,'last_image',None) is not None:
                observer=RemoteRatingObserver(flow,{'rows':[],'submit_boxes':[]},flow.last_image,{})
                flow.rating_observer=observer;observer.start()
            return
        # Move the verified audio controls toward the upper part of the view
        # before OCR. This is navigation only: every option is located anew.
        # Scanning at each tiny wheel movement dominated the old fill time.
        targets=getattr(flow,'targets',{})
        if targets and not (getattr(flow,'direct_result_fill',False) is True and enclosed_form_boxes(flow.snapshot())):
            began=time.monotonic()
            image=flow.snapshot()
            bottom=max(t.button[1]+t.button[3] for t in targets.values())
            height=max(t.button[3] for t in targets.values())
            notches=max(0,min(12,round((bottom-image.shape[0]*.20)/max(1,height*2))))
            navigation=getattr(flow,'navigation_scroll',flow.mouse.scroll)
            if notches:navigation(image.shape,down=True,notches=notches)
            if getattr(flow,'fast_navigation',False) is True and not enclosed_form_boxes(flow.snapshot()):
                # A clipped form needs more navigation, not a full OCR pass.
                # This bounded visual check never supplies option coordinates.
                navigation(image.shape,down=True,notches=6)
            flow.log('rating_phase_timing',phase='navigation',seconds=round(time.monotonic()-began,3))
        stationary=0
        layout_retries=0
        review_done=False
        short_ready=short_ready_task(flow,judgments)
        review_planned=(not short_ready and getattr(flow,'mid_rating_review_enabled',False) is True
                        and self.rng.random()<.35)
        flow.log('rating_path_selected',short_ready=short_ready,mid_review_planned=review_planned)
        for step in range(flow.settings.max_scrolls+1):
            if getattr(flow,'fast_navigation',False) is True:
                # The wheel anchor can hover over Response B and obscure its
                # label in the remote image. Clear it before every OCR pass.
                shape=flow.last_image.shape
                flow.mouse.move((shape[1]*flow.rng.uniform(.055,.075),
                                 shape[0]*flow.rng.uniform(.4,.6)),shape,quick=True)
                flow.mouse.wait(.1)
            image=flow.snapshot()
            began=time.monotonic()
            cached=getattr(flow,'cached_rating_screen',None)
            screen=cached(image) if callable(cached) else None
            if screen is None:screen=read_rating_screen(flow.detector,image)
            self.publish(screen,image)
            flow.log('rating_phase_timing',phase='recognition',seconds=round(time.monotonic()-began,3),step=step)
            expected=getattr(flow,'question_marker',())
            if marker_changed(expected,screen.get('question_marker',())):
                flow.remote_question_changed=True
                flow.remote_status='题目编号变化，已停止代选，保留上一题记录。';return
            rows=ordered_rows(screen['rows'])
            if screen.get('unrecognized_rows'):
                labels='、'.join(row['name'] for row in screen['unrecognized_rows'])
                self.record.update(unsupported_rating_items=screen['unrecognized_rows'])
                raise ReviewPending('本题包含尚无可靠评价依据的新项目：'+labels+'。已保留录音；暂停自动填写，不能按旧表等待主导因素。')
            if needs_form_footer(screen,self.record):
                flow.log('rating_footer_navigation',visible_keys=sorted(row['key'] for row in rows))
                flow.mouse.scroll(image.shape,down=True,notches=2)
                continue
            schema=screen.get('form_schema')
            if any(row['key']=='instruction_following' for row in rows) and schema is None:
                raise ReviewPending('已识别声音与风格评价行，但尚未读全表单边框、选项和提交按钮；保留录音等待完整核对，不沿用旧主导因素。')
            if schema and schema!=self.record.data.get('form_schema'):
                # Absence is accepted only after two complete current frames.
                confirmation_image=image;confirmation=screen
                if 'speaker' not in schema.get('required_keys',[]) or schema.get('basis')=='complete_bordered_persona_form':
                    flow.mouse.wait(.15)
                    confirmation_image=flow.snapshot()
                    if (getattr(flow,'direct_result_fill',False) is True
                            and scene_difference(image,confirmation_image)<.15
                            and same_layout(image,confirmation_image,rows)):
                        confirmation={**screen,'rows':refresh_selections(confirmation_image,rows)}
                    else:
                        confirmation=read_rating_screen(flow.detector,confirmation_image)
                if confirmation.get('form_schema')==schema and same_layout(image,confirmation_image,rows):
                    judgments=judgments_for_form(judgments,schema,flow=flow)
                    self.record.update(form_schema=schema,form_judgments=judgments)
                    from form_schema_memory import remember_verified_form
                    try:signature=remember_verified_form(Path(__file__).resolve().parent,schema,getattr(flow,'order',()))
                    except OSError:signature=None
                    if signature:self.record.update(semantic_form_signature=signature)
                    flow.log('rating_form_verified',**schema)
                    image,screen=confirmation_image,confirmation
                    rows=ordered_rows(screen['rows'])
            elif self.record.data.get('form_judgments'):
                if (getattr(flow,'detailed_rationale_required',False) is True and schema
                        and schema.get('basis')=='overall_preference_with_rationale'):
                    judgments=judgments_for_form(judgments,schema,flow=flow)
                    self.record.update(form_judgments=judgments)
                else:judgments=self.record.data['form_judgments']
            if (getattr(flow,'direct_result_fill',False) is True
                    and (screen.get('form_schema') or self.record.data.get('form_schema',{})).get('rationale_required')):
                from legacy_rationale import cached_field,prepare_field
                if cached_field(flow,image) is None:prepare_field(flow,image,screen)
            for recognition_retry in range(2):
                absent=missing_visible_controls(rows,judgments,getattr(flow,'require_current_rating_scan',False) is True)
                if not absent:break
                flow.log('rating_option_ocr_recheck',dimensions=absent,attempt=recognition_retry+1)
                flow.mouse.wait(.25)
                image=flow.snapshot()
                screen=read_rating_screen(flow.detector,image)
                self.publish(screen,image)
                rows=ordered_rows(screen['rows'])
            absent=missing_visible_controls(rows,judgments,getattr(flow,'require_current_rating_scan',False) is True)
            if absent:
                rows=refine_rating_options(flow.detector,image,rows,absent)
                absent=missing_visible_controls(rows,judgments,getattr(flow,'require_current_rating_scan',False) is True)
                flow.log('rating_targeted_recheck',remaining=absent)
            if absent and getattr(flow,'strict_rating_order',False) is True:
                evidence=self.evidence(image,'rating_options_missing')
                flow.log('rating_options_missing_evidence',missing=absent,evidence=str(evidence),
                         rows=rows,requested={key:judgments.get(key,{}) for key in absent})
                flow.log('rating_order_recheck',missing=absent,reason='当前可见必填项尚未完整识别')
                raise RuntimeError('评价项尚未完整识别：'+'/'.join(absent)+'；保留本题录音，先重新识别这些项。')
            if not rows:
                if step==flow.settings.max_scrolls or stationary>=2: break
                flow.mouse.scroll(image.shape,down=True,notches=flow.rng.randint(1,3))
                after=flow.snapshot()
                stationary=stationary+1 if scene_difference(image,after)<.5 else 0
                continue
            earlier=hidden_earlier_row(rows,self.record,judgments,
                getattr(self,'observed_keys',set()) if getattr(flow,'require_current_rating_scan',False) is True else None) if getattr(flow,'strict_rating_order',False) is True else None
            if earlier:
                flow.log('rating_order_navigation',missing=earlier)
                flow.mouse.scroll(image.shape,down=False,notches=2)
                continue
            flow.mouse.wait(.12)
            latest=flow.snapshot()
            if not same_layout(image,latest,rows):
                self.evidence(image,'rating_layout_before');self.evidence(latest,'rating_layout_after')
                flow.log('rating_layout_recheck',attempt=layout_retries+1)
                layout_retries+=1
                if layout_retries<=2:continue
                flow.remote_status='评价区域连续变化，已停止代选；请重新查看当前题目。';return
            layout_retries=0
            rows=refresh_selections(latest,rows)
            self.store(image,screen['rows']);self.store(latest,rows)
            image=latest
            began=time.monotonic()
            return_to_form=False
            for row in rows:
                try:
                    image=self.apply_row(image,row,judgments,defer_verification=True)
                    # Unclear rows still block strict-order filling; ordinary
                    # clicks are verified together after leaving the final button.
                    if row.get('selection_state')=='ambiguous' and getattr(flow,'strict_rating_order',False) is True:
                        checked=refresh_selections(image,[row])[0]
                        if checked['selection_state']!='selected':
                            image,recovered=self.recover_rows(image,{**screen,'rows':[row]},judgments)
                            if recovered['rows'][0]['selection_state']!='selected':
                                raise RuntimeError(f'{row["name"]} 尚未确认选中，停止后续评价和提交。')
                except RatingRecheck as exc:
                    flow.log('rating_row_recheck',dimension=row['key'],reason=str(exc))
                    image=flow.snapshot()
                    if not same_layout(latest,image,rows,screen.get('guard_boxes',())):
                        raise RuntimeError('人工操作后评价布局变化，停止本题。') from exc
                    if getattr(flow,'strict_rating_order',False) is True:
                        image,recovered=self.recover_rows(image,{**screen,'rows':[row]},judgments)
                        if recovered['rows'][0]['selection_state']!='selected':
                            raise RuntimeError(f'{row["name"]} 还未确认选中，先重新识别本项。')
                if review_planned and not review_done and len(self.attempted)>=2 and step<flow.settings.max_scrolls:
                    # Confirm prior selections before navigating away. Never
                    # reuse form coordinates after returning from the players.
                    review_done=True
                    flow.mid_rating_review()
                    self.tracker.samples.clear()
                    return_to_form=True
                    break
            if return_to_form:continue
            flow.log('rating_phase_timing',phase='click_dispatch',seconds=round(time.monotonic()-began,3),step=step)
            if (getattr(flow,'direct_result_fill',False) is True and len(rows)==1
                    and self.record.data.get('form_schema',{}).get('rationale_required')):
                # Go straight from the real selected paint to the already
                # prepared field. No parking move, second whole-form OCR or
                # separate recovery round between the choice and typing.
                deadline=time.monotonic()+1.5
                while True:
                    latest=flow.snapshot()
                    current=refresh_selections(latest,rows)
                    if current[0].get('selection_state')=='selected':
                        self.store(latest,current)
                        from legacy_rationale import complete
                        image,screen=complete(self,latest,{**screen,'rows':current},judgments)
                        rows=screen['rows'];self.store(image,rows)
                        self.publish(screen,image);flow.send('dimensions',rows)
                        flow.log('rating_direct_rationale_completed',step=step)
                        if getattr(flow,'auto_submit',False) is True and screen.get('submit_enabled'):
                            self.press_submit(image,screen,verify_answers=False)
                            return
                        break
                    if time.monotonic()>=deadline:break
                    flow.mouse.wait(.04)
                if current[0].get('selection_state')=='selected':break
            if (getattr(flow,'submit_without_rating_recheck',False) is True
                    and getattr(flow,'auto_submit',False) is True
                    and self.submit_dispatched_ratings(image,{**screen,'rows':rows})):
                return
            verification_began=time.monotonic()
            if getattr(flow,'fast_navigation',False) is True:
                flow.mouse.move((image.shape[1]*flow.rng.uniform(.055,.075),
                                 image.shape[0]*flow.rng.uniform(.4,.6)),image.shape,quick=True)
            # Delayed remote paints are checked together, rather than blocking
            # the next independent row for three seconds after every click.
            deadline=time.monotonic()+3
            while True:
                latest=flow.snapshot()
                if not same_layout(image,latest,rows):
                    raise RuntimeError('最终核对时评价区域变化，已停止本题。')
                rows=refresh_selections(latest,rows)
                self.store(latest,rows)
                image=latest
                # Require two current observations, including when resuming a
                # record that already contains a previously verified choice.
                # A stable human override is also resolved and never retried.
                pending={row['key'] for row in rows if row['key'] in self.expected
                         and (row['selection_state']!='selected'
                              or self.tracker.samples.get(row['key'],(None,0))[1]<2)}
                if not pending or time.monotonic()>=deadline:break
                flow.mouse.wait(.12)
            flow.log('rating_phase_timing',phase='click_and_verify',seconds=round(time.monotonic()-began,3),step=step)
            flow.log('rating_phase_timing',phase='selection_verification',seconds=round(time.monotonic()-verification_began,3),step=step)
            recovery_began=time.monotonic()
            image,screen=self.recover_rows(image,{**screen,'rows':rows},judgments)
            rows=screen['rows']
            flow.log('rating_phase_timing',phase='recovery',seconds=round(time.monotonic()-recovery_began,3),step=step)
            if (self.record.data.get('form_schema',{}).get('rationale_required')
                    and len(rows)==1 and rows[0].get('selection_state')=='selected'):
                from legacy_rationale import complete
                image,screen=complete(self,image,screen,judgments)
                rows=screen['rows']
                if getattr(flow,'direct_result_fill',False) is True and getattr(flow,'auto_submit',False) is True and screen.get('submit_enabled'):
                    self.press_submit(image,screen,verify_answers=False)
                    return
            # recover_rows already read these exact pixels and Submit state.
            # A second read of the same screenshot adds no new evidence.
            self.publish(screen,image)
            flow.send('dimensions',screen['rows'])
            flow.log('rating_page',step=step,dimensions=screen['rows'],submit_visible=bool(screen['submit_boxes']))
            if step==flow.settings.max_scrolls or stationary>=2: break
            if screen['submit_boxes']:
                # A taller/new layout may hide upper required rows after the
                # initial scroll. Recover them instead of claiming completion.
                missing=self.completion(screen)['missing']
                order=['quality','speaker','pronunciation','naturalness','overall','factor']
                visible=[order.index(r['key']) for r in rows if r.get('key') in order]
                hidden=[order.index(key) for key in missing if key in order and key not in self.attempted]
                if not visible or not hidden or min(hidden)>=min(visible):break
                flow.mouse.scroll(image.shape,down=False,notches=3)
            else:
                flow.mouse.scroll(image.shape,down=True,notches=flow.rng.randint(3,5))
            after=flow.snapshot()
            stationary=stationary+1 if scene_difference(image,after)<.5 else 0
        if not screen['rows']:
            flow.remote_status='未看清评价区域，已保存模型结果；本轮未代选。';return
        verified=len({item['dimension'] for item in self.record.data.get('auto_actions',[]) if item['state']=='verified'})
        completion=self.completion(screen)
        if getattr(flow,'require_current_rating_scan',False) is True:
            screen={**screen,'observed_keys':getattr(self,'observed_keys',set())}
        missing=completion['missing']
        ready=completion['all_required_observed'] and completion['submit_enabled_observed']
        conflict=False
        if ready:
            image,screen,conflict=self.reconcile_preferences(image,screen,judgments,verified_frame=True)
            ready=ready and not conflict
        # After the review window, Submit still reconciles on fresh frames.
        self.record.update(rating_completion=completion)
        from audio_lab.performance import write_performance
        if (flow.audio_folder/'pipeline_status.json').exists() and (flow.directory/'events.jsonl').exists():
            timing=write_performance(flow.audio_folder,flow.directory)
            if timing:self.record.update(performance=timing)
        flow.remote_status=((f'本题必填项已选齐并核对（本轮代选 {verified} 项）；立即 Submit，无需确认。'
            if getattr(flow,'auto_submit',False) else '本题必填项已选齐并核对；当前验证模式不会自动提交。') if ready else
            f'本轮确认代选 {verified} 项；尚未核对齐：'+('/'.join(sorted(missing)) or 'Submit 未启用')+'。已保存依据，不会提交。')
        observer=RemoteRatingObserver(flow,screen,image,self.expected)
        flow.rating_observer=observer
        observer.start()
        flow.status(flow.remote_status)
        unresolved=[key for key in missing if judgments.get(key,{}).get('judgment')=='需复核']
        model=self.record.data.get('model') or {}
        errors=model.get('pipeline',{}).get('stage_errors',{})
        if unresolved and errors:
            # A failed/missing input is recoverable work, not a completed
            # independent review. Let the supervisor re-read this question
            # and rebuild from saved audio instead of waiting for the user.
            raise RuntimeError('评价尚未生成完整，正在恢复：'+'；'.join(f'{key}: {value}' for key,value in errors.items()))
        if conflict or unresolved and getattr(flow,'bounded_review',False) is True:
            flow.pending_review=True
            flow.remote_status=('最终偏好与主导因素不一致，保留人工选择，等待核对。' if conflict else
                '已有证据仍无法判断：'+('/'.join(sorted(unresolved)))+'；保留录音与已选项，等待这些项确认。')
            raise ReviewPending(flow.remote_status)
        if ready and getattr(flow,'auto_submit',False):
            self.submit_after_review(observer)

    def submit_dispatched_ratings(self,image,screen):
        """User policy: once required clicks are sent, submit without rereading votes."""
        if self.flow.remote_submitted:return True
        schema=self.record.data.get('form_schema',{})
        if schema.get('rationale_required'):return False
        required=set(schema.get('required_keys',()))
        if not required or len(screen.get('submit_boxes',[]))!=1:return False
        choices={k:v.get('judgment') for k,v in self.record.data.get('remote_ratings',{}).items()}
        for row in screen['rows']:
            if row.get('selection_state')=='selected':choices[row['key']]=judgment_name(row.get('selected') or '')
        last={a['dimension']:a for a in self.record.data.get('auto_actions',[])}
        sent={k:v for k,v in self.expected.items() if self.attempt_counts.get(k,0)>0 or
              last.get(k,{}).get('state') in ('sent_unverified','verified')}
        # A persisted pre-click plan is not evidence that its click was sent.
        choices.update(sent)
        if not all(choices.get(k) not in (None,'需复核','') for k in required):return False
        rows=[]
        for row in screen['rows']:
            if row['key'] in sent:
                rows.append({**row,'selected':option_for_judgment(row,sent[row['key']]),
                             'selection_state':'dispatched','selection_evidence':{'source':'click_dispatch_unverified'}})
            else:rows.append(row)
        self.record.update(direct_submission_choices={k:choices[k] for k in required},
            rating_completion={'all_required_dispatched':True,'selection_readback':False,'missing':[]})
        self.flow.status('选项已点完，直接 Submit。')
        self.flow.log('direct_submit_after_dispatch',choices={k:choices[k] for k in required},selection_readback=False)
        self.press_submit(image,{**screen,'rows':rows},verify_answers=False)
        return True

    def submit_after_review(self,observer):
        flow=self.flow
        flow.remote_status='答案已选齐，立即 Submit。'
        flow.status(flow.remote_status)
        flow.log('submit_review_wait',seconds=0)
        observer.stopped.set()
        observer.thread.join(timeout=5)
        observer.input_thread.join(timeout=5)
        if observer.thread.is_alive() or observer.input_thread.is_alive():
            raise RuntimeError('答案观察尚未停止，未自动提交。')
        if flow.remote_submitted:return
        return self.press_submit(observer.image,{**observer.screen})

    def press_submit(self,previous,screen,verify_answers=True):
        flow=self.flow
        if flow.remote_submitted:return
        if flow.remote_question_changed:
            raise RuntimeError('提交前页面已变化，未自动提交。')
        flow.mouse.check()
        image=flow.snapshot()
        if not same_layout(previous,image,screen['rows'],screen.get('guard_boxes',())):
            raise RuntimeError('提交前评价布局变化，未自动提交。')
        # The form was completed immediately before this call. Reuse that
        # evidence; do not restart selection recovery or preference review.
        rows=screen['rows']
        boxes=screen['submit_boxes']
        if len(boxes)!=1:raise RuntimeError('Submit 按钮未唯一确认，未自动提交。')
        def before_press():
            self.guard_question()
            latest=flow.snapshot()
            if not same_layout(image,latest,rows,screen.get('guard_boxes',())) or not submit_enabled(latest,boxes):
                raise RuntimeError('Submit 点击前页面变化或按钮未启用，未提交。')
            if verify_answers and any(a.get('selected')!=b.get('selected') or b.get('selection_state')!='selected'
                   for a,b in zip(rows,refresh_selections(latest,rows))):
                raise RuntimeError('答案仍在变化，未自动提交。')
            note=getattr(flow,'note_submission',None)
            if note:note('assistant',{**screen,'rows':rows},latest,
                         'verified_auto_submit_press' if verify_answers else 'direct_submit_after_click_dispatch')
        flow.mouse.click_box(boxes[0],image.shape,before_press=before_press)
        flow.submitted_image=image.copy()
        flow.submitted_screen={**screen,'rows':rows}
        flow.remote_submitted=True
        if not callable(getattr(flow,'note_submission',None)):
            self.record.save_remote({},self.evidence(image,'auto_submit'),submit_clicked=True,confirm_auto=False)
        self.record.update(submission_observation={**self.record.data.get('submission_observation',{}),
            'actor':'assistant','note':'助手点击 Submit；等待新题刷新确认处理结果。'})
        self.record.update(rating_completion={**self.record.data.get('rating_completion',{}),'submitted_by_assistant':True})
        flow.log('auto_submit_clicked')


class RemoteRatingObserver:
    """No mouse/keyboard injection; cached row pixels avoid repeated OCR."""
    def __init__(self,flow,screen,image,expected):
        self.flow=flow;self.screen=screen;self.image=image
        self.tracker=SelectionTracker(dict(expected),getattr(flow,'strict_source_attribution',False) is True)
        self.clicks=queue.Queue()
        self.manual_clicks={}
        self.detector=None
        self.geometry=None
        self.stopped=threading.Event()
        self.guard=threading.Lock()
        self.thread=threading.Thread(target=self.run,daemon=True)
        self.input_thread=threading.Thread(target=self.watch_clicks,daemon=True)

    def start(self):
        self.input_thread.start();self.thread.start()

    def watch_clicks(self):
        from assistant import u,client
        from dynamic_app import foreground
        from human_mouse import HumanMouse
        held=False
        while not self.stopped.wait(.02) and not self.flow.event.is_set():
            if u.GetAsyncKeyState(0x1B)&0x8000:
                self.flow.event.set();self.stopped.set()
                self.flow.remote_status='已停止网页答案观察（Esc）。'
                return
            down=bool(u.GetAsyncKeyState(0x01)&0x8000)
            if down and not held and foreground(self.flow.hwnd):
                x,y,w,h=client(self.flow.hwnd)
                px,py=HumanMouse.position()
                with self.guard:
                    if self.geometry==(x,y,w,h):
                        shape=self.image.shape
                        point=((px-x)/w*shape[1],(py-y)/h*shape[0])
                        self.clicks.put((point,time.monotonic(),self.screen))
            held=down

    @staticmethod
    def inside(point,box,pad=0):
        x,y,w,h=box;px,py=point
        return x-pad<=px<=x+w+pad and y-pad<=py<=y+h+pad

    def run(self):
        flow=self.flow
        last_evidence=flow.audio_folder/'page.png'
        try:
            while not self.stopped.is_set() and not flow.event.is_set():
                submitted=False
                while not self.clicks.empty():
                    point,clicked,screen=self.clicks.get_nowait()
                    if screen.get('submit_enabled') and any(self.inside(point,box,8) for box in screen['submit_boxes']): submitted=True
                    for row in screen['rows']:
                        for option,box in row['options'].items():
                            if self.inside(point,box,3): self.manual_clicks[row['key']]=judgment_name(option)
                if submitted:
                    pending={key:value for key,value in self.manual_clicks.items()
                             if self.tracker.previous.get(key,{}).get('judgment')!=value}
                    note=getattr(flow,'note_submission',None)
                    if callable(note):note('user',screen,self.image,'rating_observer_click')
                    else:flow.comparison_record.save_remote({},last_evidence,submit_clicked=True,confirm_auto=not pending)
                    if pending: flow.comparison_record.update(unverified_user_clicks=pending)
                    flow.remote_status='已观察到你点击 Submit，最后已看清的答案已记录；本题观察结束。'
                    flow.remote_submitted=True
                    flow.submitted_screen=screen
                    flow.submitted_image=self.image.copy()
                    break
                try:
                    image,geometry=flow.grab(flow.hwnd)
                except Exception:
                    # Read-only observation resumes when the selected window is
                    # visible again; it never reactivates or clicks the window.
                    self.stopped.wait(.25);continue
                if self.stopped.is_set() or flow.event.is_set():break
                if same_layout(self.image,image,self.screen['rows'],self.screen.get('guard_boxes',())):
                    screen={**self.screen,'rows':refresh_selections(image,self.screen['rows']),
                            'submit_enabled':submit_enabled(image,self.screen['submit_boxes'])}
                else:
                    if self.detector is None:
                        from vision import Detector
                        self.detector=Detector()
                    screen=read_rating_screen(self.detector,image)
                    if self.stopped.is_set() or flow.event.is_set():break
                    marker=screen.get('question_marker')
                    expected=getattr(flow,'question_marker',None)
                    if marker_changed(expected,marker):
                        flow.remote_question_changed=True
                        flow.remote_status='题目编号已变化，本题记录结束，未继承旧答案。';break
                    if not screen['rows']:
                        self.stopped.wait(.5);continue
                    self.tracker.samples.clear()
                previous=flow.comparison_record.data.get('remote_ratings',{})
                visible=[row for row in screen['rows'] if row['key'] in previous and previous[row['key']]['judgment']!='需复核']
                if len(visible)>=2 and all(row['selection_state']=='none' for row in visible):
                    flow.remote_question_changed=True
                    flow.remote_status='多项评价同时清空，可能已换题；本题观察结束，未继承旧答案。';break
                if self.stopped.is_set() or flow.event.is_set():break
                observations=self.tracker.observe(screen['rows'],self.manual_clicks)
                if observations:
                    last_evidence=flow.audio_folder/f'remote_human_{time.time_ns()}.png'
                    cv2.imwrite(str(last_evidence),image)
                    flow.comparison_record.save_remote(observations,last_evidence)
                    latest={action['dimension']:action['state'] for action in flow.comparison_record.data.get('auto_actions',[])}
                    for key,value in observations.items():
                        if value['source']=='model_auto' and latest.get(key) in ('planned','unverified'):
                            flow.comparison_record.save_auto_action(key,value['judgment'],'verified',last_evidence)
                    flow.remote_status=('已自动记录网页答案及分歧；你可直接修改，助手会自动 Submit，无需确认。'
                        if getattr(flow,'auto_submit',False) else '已记录网页答案；当前验证模式不会自动提交。')
                completion=rating_completion(flow.comparison_record,screen)
                if completion and completion!=flow.comparison_record.data.get('rating_completion'):
                    flow.comparison_record.update(rating_completion=completion)
                if completion and completion['all_required_observed'] and completion['submit_enabled_observed']:
                    flow.remote_status=('本题必填项已核对；3–5 秒后助手自动 Submit，你也可以提前提交。'
                        if getattr(flow,'auto_submit',False) else '本题必填项已核对；当前验证模式不会自动提交。')
                with self.guard: self.screen,self.image,self.geometry=screen,image,geometry
                publisher=getattr(flow,'publish_rating_screen',None)
                if publisher:publisher(screen,image)
                self.stopped.wait(.2)
        except Exception as exc:
            flow.remote_status='远程答案观察已停止：'+str(exc)
        finally:
            self.stopped.set()
