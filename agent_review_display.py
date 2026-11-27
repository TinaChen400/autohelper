"""Mirror a question-bound online agent decision to the UI; never send input."""
import hashlib,json,re
from pathlib import Path

def review_payload(folder,row):
    folder=Path(folder)
    try:result=json.loads((folder/'conversation_review.json').read_text(encoding='utf-8'))
    except (OSError,ValueError):result={}
    judgments={key:dict(value) for key,value in result.get('judgments',{}).items()}
    judgments['overall']={'judgment':row['choice'],'source':'online_agent_review'}
    for key,value in row.get('criterion_choices',{}).items():
        if key in ('responsiveness','naturalness') and value in ('A','B','Both Good','Both Bad'):
            judgments[key]={'judgment':value,'source':'online_agent_review'}
    try:required=json.loads((folder/'submission_schema.json').read_text(encoding='utf-8'))['required_keys']
    except (OSError,ValueError,KeyError):
        try:
            schema=json.loads((folder/'question_instructions.json').read_text(encoding='utf-8'))
            required=(schema['required_keys'] if schema.get('schema_guard_complete') is True
                      and schema.get('identity')==row['question_identity'] else [])
        except (OSError,ValueError,KeyError):required=[]
    return {'judgments':judgments,'required_keys':required,
            'answers_present':[key for key in required if judgments.get(key,{}).get('judgment')
                               in ('A','B','Both Good','Both Bad','AI','真人')],
            'report':str(folder/'agent_online_review.json')}

def load_review(folder,identity):
    folder=Path(folder)
    try:
        row=json.loads((folder/'agent_online_review.json').read_text(encoding='utf-8'))
        if (row.get('basis')!='agent_online_audio_review' or row.get('automatic_submit_allowed') is not False
                or row.get('question_identity')!=[list(pair) for pair in identity]
                or row.get('choice') not in ('A','B','Both Good','Both Bad')
                or row.get('stage') not in ('selected','typing','filled','submitted')):return None
        text=row.get('text','')
        if (not isinstance(text,str) or not 50<=len(text)<=240 or not all(32<=ord(ch)<=126 for ch in text)
                or not 1<=len(re.findall(r'[.!?](?:\s|$)',text))<=2):return None
        hashes={name:hashlib.sha256((folder/(name+'.wav')).read_bytes()).hexdigest() for name in 'AB'}
        if row.get('audio_sha256')!=hashes:return None
        if row.get('source_notes_sha256')!=hashlib.sha256((folder/'direct_audio_sections.json').read_bytes()).hexdigest():return None
        return row
    except (OSError,ValueError,TypeError):return None

def install(app):
    seen=[None]
    def tick():
        try:
            flow=getattr(app,'conversation_workflow',None)
            folder=getattr(flow,'folder',None)
            if folder is not None and getattr(flow,'direct_audio_review',False):
                path=Path(folder)/'agent_online_review.json'
                if path.exists():
                    signature=(str(folder),hashlib.sha256(path.read_bytes()).hexdigest())
                    if signature!=seen[0]:
                        row=load_review(folder,getattr(flow,'identity',()))
                        if row:
                            seen[0]=signature
                            if row['stage']=='submitted':
                                # A verified agent acknowledgment only reveals
                                # the header; the worker must still verify a new ID.
                                flow.agent_submission_observed=True
                            from compact_ui import show_conversation_result
                            show_conversation_result(app,review_payload(folder,row))
                            label={'selected':'已选择，准备填写','typing':'正在逐字填写','filled':'已填写，正在提交','submitted':'已提交，接续下一题'}[row['stage']]
                            message='本题选择：'+row['choice']+' · '+label
                            for name in ('status','human_status','conversation_summary'):
                                variable=getattr(app,name,None)
                                if variable is not None:variable.set(message)
                            app.top_result.set(row['text'])
                            if row['stage']=='submitted':
                                from compact_ui import show_conversation_phase
                                show_conversation_phase(app,'next_question_verifying')
                                app.top_result.set('本题已提交，正在接续下一题。')
            app.root.after(700,tick)
        except Exception:
            if app.root.winfo_exists():app.root.after(700,tick)
    app.root.after(700,tick)
