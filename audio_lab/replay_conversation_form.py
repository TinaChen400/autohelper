"""Offline rendered form: exercise OCR, click dispatch and submit verification.

No native mouse, window APIs, network or live browser is used.
"""
import json
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def replay_form(report_path,output_folder=None):
    import cv2
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from vision import Detector
    from conversation_form import KEYS,checked_screen,fill_and_submit
    from rating_reader import judgment_name
    from human_mouse import smooth_path,safe_click_point
    import random,math,time
    began=time.monotonic()
    report_path=Path(report_path).resolve()
    folder=Path(output_folder) if output_folder else report_path.parent/'form_replay'
    folder.mkdir(parents=True,exist_ok=True)
    report=json.loads(report_path.read_text(encoding='utf-8'))
    if report['state'] not in ('ready','candidate_ready'):
        result={'state':'blocked','reason':'model_result_not_ready','source_report':str(report_path),
            'physical_mouse_moved':False,'real_ui_operated':False,'real_submission':False,'simulated_submit_count':0}
        (folder/'offline_click_report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        return result
    reference=report.get('variant')=='reference_persona'
    answers=({'speaker':report['judgment']} if reference else
             {key:item['judgment'] for key,item in report['judgments'].items() if item.get('judgment')!='Unknown'})
    required=(('speaker',) if reference else tuple(k for k in KEYS if k in report.get('task_profile',{}).get('required_answers',KEYS)))
    if set(answers)!=set(required) or any(value not in ({'真人','AI'} if key.startswith('human_') else {'A','B'} if key=='speaker' else {'A','B','Both Good','Both Bad'}) for key,value in answers.items()):
        raise RuntimeError('当前模型没有五项合法且完整的判断，拒绝模拟提交。')
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
    titlefont=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',21)
    labels=dict(zip(KEYS,['Responsiveness to the Other Speaker','Conversational Naturalness','Overall Preference','Conversation A: human or AI?','Conversation B: human or AI?']))
    labels['speaker']='Persona Likeness'
    titles=[labels[k] for k in required]
    selected={}; controls={}; clicks=[]; submissions=[]; attempts=[]; motions=[]
    with_rationale=not reference and 'overall' in answers and report.get('task_profile',{}).get('rationale_required',True) and bool(report.get('five_field_review') or report.get('overall_delivery_review'))
    narrator=report.get('task_profile',{}).get('speaker_mode')=='single_narrator'
    if reference:
        from types import SimpleNamespace
        from conversation_reference import specialist_submission_allowed
        identity=json.loads((report_path.parent/'identity.json').read_text(encoding='utf-8'))
        if not specialist_submission_allowed(SimpleNamespace(folder=report_path.parent,identity=identity),report):
            raise RuntimeError('Actual reference submission checks rejected this result')
    if with_rationale:
        from conversation_comment_writer import listening_review
        from conversation_form import automatic_submission_allowed,apply_listening_review
        bound_review=listening_review(report_path.parent,report)
        if bound_review is None:
            raise RuntimeError('Saved five-field evidence failed identity/audio validation')
        report,answers=apply_listening_review(report,answers,bound_review)
    rationale=['']
    rng=random.Random(42)
    for i,key in enumerate(required):
        names=(['Human recording','AI-generated'] if key.startswith('human_') else ['Conversation A','Conversation B'] if key=='speaker' else ['Conversation A','Conversation B','Both Good','Both Bad'])
        for j,name in enumerate(names):
            x=(1000+j*160) if key.startswith('human_') else (680+j*160)
            controls[(key,name)]=(x,140+i*80,145,36)
    submit_box=(1160,790 if with_rationale else 600,145,40)
    def render():
        canvas=Image.new('RGB',(1400,870 if with_rationale else 700),'white'); draw=ImageDraw.Draw(canvas)
        draw.text((40,30),'Compare the two conversations',fill='black',font=titlefont)
        if narrator:draw.text((40,65),'This ad has a single narrator voice: judge it across the whole ad.',fill='black',font=font)
        draw.rectangle((30,15,1365,140+(len(required)-1)*80+70),outline='#d0d0d0',width=1)
        for i,title in enumerate(titles):draw.text((50,148+i*80),title,fill='black',font=font)
        for (key,name),(x,y,w,h) in controls.items():
            active=selected.get(key)==name
            draw.rounded_rectangle((x,y,x+w,y+h),radius=3,fill='#ed9629' if active else 'white',outline='#b7bec5',width=1)
            draw.text((x+w/2,y+h/2),name,anchor='mm',font=font,fill='white' if active else '#253044')
        if with_rationale:
            import textwrap
            draw.text((50,580),'Rationale for Overall Preference * (minimum 50 characters)',fill='black',font=font)
            draw.rectangle((50,615,810,735),outline='#aaaaaa',width=1)
            for i,line in enumerate(textwrap.wrap(rationale[0],width=78)):
                draw.text((62,628+i*25),line,fill='black',font=font)
            draw.text((50,755),'Cannot evaluate this pair?',fill='black',font=font)
        x,y,w,h=submit_box
        enabled=len(selected)==len(required) and (not with_rationale or len(rationale[0])>=50)
        draw.rounded_rectangle((x,y,x+w,y+h),radius=3,fill='#202428' if enabled else '#92969a')
        draw.text((x+w/2,y+h/2),'Submit ratings',anchor='mm',font=font,fill='white')
        return cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR)
    class OfflineMouse:
        position=(20,20)
        def wait(self,seconds):pass
        def wait_observation(self,seconds):pass
        def move(self,*args,**kwargs):pass
        def type_ascii(self,text,**kwargs):
            if not with_rationale:raise RuntimeError('No rationale field')
            rationale[0]=text
        def click_box(self,box,shape,before_press,**kwargs):
            point=safe_click_point(box,rng)
            duration=rng.uniform(.32,.65)+min(.35,math.dist(self.position,point)/2400)
            bend=min(18,math.dist(self.position,point)*.16)
            path=smooth_path(self.position,point,max(12,round(duration*60)),rng.uniform(-bend,bend),
                             easing=rng.choice(('smooth','gentle','cosine')))
            motions.append({'path':path,'duration_seconds':duration,'target_box':box,
                            'kind':'offline_original_human_mouse_trajectory'})
            self.position=point
            before_press()
            cx,cy=point
            if with_rationale and 50<=cx<=810 and 615<=cy<=735:
                clicks.append({'dimension':'rationale','kind':'offline_field_focus'});return
            for (key,name),(bx,by,bw,bh) in controls.items():
                if bx<=cx<=bx+bw and by<=cy<=by+bh:
                    selected[key]=name
                    clicks.append({'dimension':key,'judgment':judgment_name(name),'point':[cx,cy],'kind':'offline_simulated_click'})
                    cv2.imwrite(str(folder/('offline_step_%02d.png'%len(clicks))),render())
                    return
            bx,by,bw,bh=submit_box
            if bx<=cx<=bx+bw and by<=cy<=by+bh and len(selected)==len(required) and (not with_rationale or len(rationale[0])>=50):
                submissions.append(True);return
            raise RuntimeError('模拟点击落在未知或禁用控件。')
    detector=Detector()
    initial=render();ocr_began=time.monotonic()
    scan_keys=('speaker',) if reference else KEYS
    screen=checked_screen(detector,initial,keys=scan_keys)
    if not reference:
        from conversation_form import automatic_submission_allowed
        if report.get('five_field_review'):
            from audio_lab.five_field_review import load_review
            if load_review(report_path.parent,report) is None:raise RuntimeError('Bound adaptive result validation failed')
        if not automatic_submission_allowed(report,answers,screen,allow_candidates=True):
            raise RuntimeError('Production submission checks rejected this decoded form')
    recognition_seconds=time.monotonic()-ocr_began
    cv2.imwrite(str(folder/'offline_form_before.png'),initial)
    mouse=OfflineMouse();before_ready=None
    if with_rationale:
        from types import SimpleNamespace
        from conversation_rationale import complete
        review=report.get('five_field_review') or report['overall_delivery_review']
        flow=SimpleNamespace(folder=report_path.parent,identity=review['question_identity'],
            detector=detector,mouse=mouse,hwnd=0,grab=lambda hwnd:(render(),),status=lambda text:None,
            agent_assisted_submit=True)
        before_ready=lambda image,screen:complete(flow,report,answers,image,screen)
    fill_began=time.monotonic()
    fill_and_submit(detector,render,mouse,(initial,screen),answers,lambda:attempts.append(True),before_ready=before_ready,keys=scan_keys,fast=True)
    fill_seconds=time.monotonic()-fill_began
    final=render(); verified=checked_screen(detector,final,keys=scan_keys)
    observed={r['key']:judgment_name(r['selected']) for r in verified['rows'] if r['selection_state']=='selected'}
    if observed!=answers or len(submissions)!=1 or len(attempts)!=1:
        raise RuntimeError('离线五项回填或单次提交核验失败。')
    cv2.imwrite(str(folder/'offline_form_after.png'),final)
    result={'scope':'offline_rendered_form_using_actual_audio_model_answers','source_audio':str(report_path.parent),
            'source_report':str(report_path),
            'grading_validated':bool(report.get('validated_for_live_auto_submit')),
            'source_kind':report.get('source_kind','audio_model_candidates'),
            'model_answers':answers,'observed_answers':observed,'clicks':clicks,'rationale':rationale[0],
            'rationale_readback_verified':bool(with_rationale and rationale[0] and json.loads((report_path.parent/'overall_rationale.json').read_text(encoding='utf-8')).get('state')=='filled_verified'),
            'mouse_trajectories':motions,'physical_mouse_moved':False,
            'simulated_submit_count':len(submissions),'real_ui_operated':False,'real_submission':False,'state':'passed',
            'recognition_seconds':recognition_seconds,'fill_rationale_submit_seconds':fill_seconds,'total_seconds':time.monotonic()-began}
    (folder/'offline_click_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('report',type=Path,nargs='?',default=Path('artifacts/conversation_offline_full/conversation_judgments.json'))
    parser.add_argument('--output',type=Path);args=parser.parse_args()
    print(json.dumps(replay_form(args.report,args.output),ensure_ascii=True,indent=2))


if __name__=='__main__':main()
