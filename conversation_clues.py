"""Readable, source-bound clues; never starts inference or changes ratings."""
import json
from pathlib import Path

CRITERIA=(
 ('speaker','参考声音相似度','比较两位说话人与各自参考音的音色、口音和说话习惯。','reference|similarity'),
 ('pronunciation','发音与清晰度','比较词语是否清楚、发音是否自然，有无吞字、错读或截断。','pronunciation|articulation|garbled|cut.off|intelligib'),
 ('responsiveness','回应与衔接','比较接话是否合拍、对上一句的语气和情绪是否有回应。','react|response|transition|question|challeng'),
 ('naturalness','对话自然度','比较语调、停顿、节奏和情绪是否像自然交谈。','pitch|tone|pause|emphasis|delivery'),
 ('overall','总体偏好','综合本题要求比较；可根据具体片段形成轻微偏好，不以相同粗分代替比较。','pitch|tone|pause|emphasis|delivery'),
 ('human_a','A 真人或 AI','判断录音来源；不能仅凭自然或清晰就断定是真人。',''),
 ('human_b','B 真人或 AI','判断录音来源；与听感好坏分开判断。',''))

def build(folder,result):
    import re
    folder=Path(folder);notes={};warning=''
    try:
        from audio_lab.overall_delivery_review import current_sources
        _,_,notes,_=current_sources(folder,result)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        warning='本题音频笔记未通过录音绑定检查，不显示为可靠依据：'+str(exc)
    required=result.get('task_profile',{}).get('required_answers',list(result.get('judgments',{})))
    rows=['本题逐项判断与线索','以下为已保存音频模型的笔记，不是人工听音结论；引文也可能识别错误。',
          '时间为各自录音位置，A/B 的同一时间不保证对应同一句。']
    if warning:rows.append(warning)
    for key,title,meaning,pattern in CRITERIA:
        item=result.get('judgments',{}).get(key,{})
        choice=item.get('judgment','Unknown') if key in required else '本题不要求（辅助查看）'
        if choice=='Unknown':choice='暂无确定建议，可按下列片段自行判断'
        rows.extend(['',title+'：'+choice,'评什么：'+meaning])
        reason=item.get('reason','')
        if reason and not re.search(r'require_agent_review|did not pass|现有音频依据不足',reason):rows.append('现有理由：'+reason)
        if pattern:
            any_clue=False
            for name in 'AB':
                selected=[]
                for section in notes.get(name,[]):
                    sentences=re.split(r'(?<=[.!?])\s+',section.get('text',''))
                    hits=[s for s in sentences if re.search(pattern,s,re.I)]
                    if hits:
                        original=' '.join(hits[:2])
                        glossary=(('level','语调较平'),('upward inflection','尾音上扬'),('assertive','语气坚定'),
                            ('hesitant','有犹豫语气'),('apologetic','带歉意'),('self-deprecating','自嘲语气'),
                            ('energetic','语气有活力'),('incredulous','带惊讶或质疑'),('challenging','带挑战语气'),
                            ('confrontational','带对抗语气'),('reflective','思考式语气'),('noticeable pauses','有明显停顿'))
                        gloss=[cn for en,cn in glossary if en in original.lower()]
                        selected.append(f"{name} {section.get('start',0):g}–{section.get('end',0):g} 秒："
                            +('笔记关键词：'+'、'.join(gloss)+'。' if gloss else '')+'\n原始笔记：'+original)
                rows.extend(selected);any_clue=any_clue or bool(selected)
            if not any_clue:rows.append('已有笔记没有这一项的专项依据；不能用其他维度冒充。')
        else:rows.append('需专门的来源判断依据；语调笔记不能证明真人或 AI。')
    return '\n'.join(rows)+'\n'

def from_report(report):
    path=Path(report)
    result=json.loads(path.read_text(encoding='utf-8'))
    text=build(path.parent,result)
    (path.parent/'criterion_clues.txt').write_text(text,encoding='utf-8')
    return text
