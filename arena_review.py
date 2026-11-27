"""Deterministic playbooks and observed-result summaries for Arena."""
import re

PLAYBOOKS = {
    '课程网站': (
        ('首页和导航', '从标志回首页。试轮播下一组、再上一组；核对搜索和课程入口。', ('Learnly',)),
        ('课程列表', '打开 Explore Courses；选一个分类，再加难度，记录结果数，最后重置。', ('Explore Courses', 'Reset Filters')),
        ('课程详情', '进一门课，依次检查 Overview、Curriculum、Reviews，再试从详情进课时。', ('Overview', 'Curriculum', 'Reviews', 'Start First Lesson')),
        ('课时与测验', '试播放、时间戳、字幕和倍速。退出课时回课程，打开测验并观察选中状态。', ('Back to Course', 'Preview Quiz')),
        ('学习记录', '试 My Learning → Resume。记录进入的课时，再沿面包屑返回。', ('My Learning', 'Resume')),
    ),
    '骰子游戏': (
        ('开局与人数', '从人数选择开六人局，核对六列和新局是否重置。若直接显示棋盘，先找人数控件。', ('Start Game', 'New Game')),
        ('骰杯与首掷', '拖动骰杯并松开，确认触发掷骰并出现五颗骰子。另起一轮复测。', ('Roll Dice', 'Shake Cup!')),
        ('保留和重掷', '保留同点骰子，逐次比较点数。重掷两次，确认不能第四次掷。', ('Roll Unheld Dice', 'Roll (2 left)', 'Roll (1 left)')),
        ('记分与换人', '点当前玩家的可用分格，记录得分和下一位。再重复一轮。', ()),
        ('Yahtzee 动画', '保留同点骰子尝试五颗同点；只有实际触发后才记录动画结果。', ()),
    ),
    '3D 场景': (
        ('初始体验', '在未操作时观察首屏。动画作品多等一个循环，记录关键阶段与镜头。', ('Reset', 'Reset Ride')),
        ('镜头和探索', '试两个镜头预设、拖动视角和滚轮；记录如何回到起始镜头。', ('Boulevard Hero', 'Plaza / Tower', 'Free Fly')),
        ('场景控件', '改变灯光、雪量、人群，或烟花类型、时间倍率和发射频率。各试两档，再恢复。', ()),
        ('拍照模式', '开启后核对面板隐藏，再用页面提示的退出键或入口恢复。', ('Photo Mode', 'Exit Photo Mode')),
        ('交付和显示', '如有要求，查看文件列表和手机尺寸。记录是否实测过独立运行。', ()),
    ),
    '烟花体验': (
        ('发射和爆开', '观察筒内开场、升空、爆开中心、余烬下降和下一轮发射。', ('Reset Ride',)),
        ('探索和控制', '核对慢放、自由飞行、烟花类型、镜头预设和拍照模式。', ('Reset Ride',)),
    ),
    '通用交互': (
        ('初始画面', '核对需求指定的首屏与输入素材，记录 A/B 的初始状态。', ()),
        ('核心路径', '从实际控件进入，观察结果，沿页面提供的入口返回；重复验证关键动作。', ('Play', 'Start', 'Start Game', 'Reset')),
        ('逐项对照', '按右侧每条标准记录 A/B 各自的可观察结果。尚未验证的项目留空。', ()),
    ),
}


def pick_playbook(prompt):
    value = prompt.casefold()
    if 'paper' in value and re.search(r'\bexplainer\b|\bexplain\b',value) and (
            'animation' in value or 'interactive' in value):
        return '论文动画讲解'
    if 'obstacle' in value and re.search(r'\bendless\b|\bdodg\w*\b|\bsurviv\w*\b',value):
        return '闯关与生存游戏'
    if 'attention' in value and ('heatmap' in value or 'attention visualizer' in value) and (
            'token' in value or 'qwen' in value):
        return '注意力可视化'
    if re.search(r'\b(?:rotating|video|texture)\s+cube\b', value) and (
            'video' in value and ('faces' in value or '.mp4' in value)):
        return '视频立方体'
    if any(key in value for key in ('ride the firework', 'pyrotechnic', 'time dilation' )):
        return '烟花体验'
    if 'yahtzee' in value or ('dice' in value and 'reroll' in value):
        return '骰子游戏'
    if any(key in value for key in ('three.js', 'firework', 'camera preset', '3d scene')):
        return '3D 场景'
    if 'learnly' in value or ('course' in value and ('lesson' in value or 'curriculum' in value)):
        return '课程网站'
    return '通用交互'


def merge_visible_text(previous, current):
    """Join scrolling OCR pages at their last visible shared line."""
    previous = previous.splitlines()
    current = current.splitlines()
    key = lambda line: ''.join(c for c in line.casefold() if c.isalnum())
    old, new = list(map(key, previous)), list(map(key, current))
    for size in range(min(len(old), len(new)), 0, -1):
        if old[-size:] == new[:size] and any(len(line) >= 12 for line in new[:size]):
            return '\n'.join(previous + current[size:])
    if old == new:
        return '\n'.join(previous)
    return '\n'.join(previous + ([''] if previous else []) + current)


def recommendation(result):
    return {'符合': 'Good', '不符合': 'Bad'}.get(result, '待复查')


def walk_explainer_pages(page, buttons, targets, read, press, on_page):
    """Verify each visual transition before allowing another click."""
    for target in targets:
        current,total=page
        direction='next' if target>current else 'previous'
        label=direction.title()
        if abs(target-current)!=1 or not 1<=target<=total:
            return f'页码 {current}/{total} 的下一目标 {target} 无效。'
        box=buttons.get(direction)
        if not box:
            return f'第 {current}/{total} 页未唯一识别 {label}。'

        def verify():
            fresh,visible=read()
            candidate=visible.get(direction)
            if fresh!=page or not candidate or any(abs(a-b)>5 for a,b in zip(box,candidate)):
                raise ValueError(f'点击前第 {current}/{total} 页或 {label} 位置变化。')

        try:
            press(box,verify)
        except ValueError as exc:
            return str(exc)
        page,buttons=read()
        if page!=(target,total):
            actual=f'{page[0]}/{page[1]}' if page else '未识别'
            return f'点击 {label} 后预期第 {target}/{total} 页，实际页码 {actual}，已停止。'
        on_page(label,page)
    return None

# Actions are scoped to the preview. The criteria select the applicable routes.
# A missing label skips the step; labels never come directly from page instructions.
AUTO_ROUTES = {
    '论文动画讲解': ((r'.*', (
        ('review_tab', 'Preview', '打开讲解预览'),
        ('explainer', None, '试用讲解控件并观察状态'),
    )),),
    '闯关与生存游戏': ((r'.*', (
        ('review_tab', 'Preview', '打开运行预览'),
        ('flight', None, '试飞、观察碰撞并测试重新开始'),
    )),),
    '注意力可视化': ((r'.*', (
        ('review_tab', 'Preview', '打开运行预览'),
        ('attention_prompt', r'(?:basic|factual).*capital of France.*', '事实回忆'),
        ('attention_prompt', r'(?:in.context|induction).*Apple ball cat.*', '重复序列'),
        ('attention_prompt', r'(?:multi.step|reasoning).*Alice has 5 apples.*', '算术推理'),
        ('review_tab', 'Files', '核对交付文件'),
        ('review_tab', 'Preview', '返回运行预览'),
    )),),
    '视频立方体': ((r'.*', (
        ('video_cube', None, '观察立方体与检查 Files'),
    )),),
    '烟花体验': (
        (r'implementation|experience|content|behavior|camera|motion|animation', (
            ('click', r'Reset(?:\s*Ride)?', '回到发射起点'),
            ('observe', 14, '观察升空、爆开与余烬'),
        )),
        (r'interactive|stateful|control', (
            ('click', r'Free[- ]Fly(?:\s*:?\s*(?:On|Off))?', '试自由飞行'),
            ('observe', 3, '查看自由飞行状态'),
        )),
    ),
    '课程网站': (
        (r'home|carousel|navigation', (
            ('click', r'Learnly', '回首页'), ('observe', 4, '观察首页'),
            ('scroll', True, '向下浏览首页内容'), ('scroll', False, '恢复首页位置'),
            ('click', r'Explore\s*Courses', '进入课程列表'),
        )),
        (r'filter|course listing', (
            ('click', r'Development|Design', '试分类筛选'),
            ('click', r'Beginner', '试难度筛选'),
            ('click', r'Reset\s*Filters', '恢复筛选'),
        )),
        (r'curriculum|details|lesson|transcript|quiz', (
            ('click', r'UX\s*Foundations(?::\s*Research\s*to\s*Prototype)?|Complete\s*Web\s*Development\s*Bootcamp', '进入可唯一识别的课程'),
            ('click', r'Curriculum', '打开课程大纲'), ('click', r'Reviews', '打开课程评价'),
            ('click', r'Start\s*First\s*Lesson', '进入第一课'), ('observe', 4, '观察课时'),
            ('click', r'Back\s*to\s*Course', '返回课程详情'),
            ('click', r'Preview\s*Quiz', '打开测验预览'), ('observe', 3, '观察测验'),
            ('click', r'Back\s*to\s*Course', '退出测验'),
        )),
        (r'learning|resume|navigation', (
            ('click', r'My\s*Learning', '查看学习记录'),
            ('click', r'Resume', '继续唯一可见课程'),
            ('click', r'Back\s*to\s*Course', '返回课程'),
        )),
    ),
    '骰子游戏': (
        (r'yahtzee|player|dice|roll|scor', (
            ('click', r'Start\s*Game', '开始游戏'),
            ('click', r'Roll\s*Dice|Shake\s*Cup!?', '首次掷骰'),
            ('observe', 2, '等骰子停稳'),
            ('click', r'Roll\s*Unheld\s*Dice|Roll\s*\(2\s*left\)', '第一次重掷'),
            ('observe', 2, '等骰子停稳'),
            ('click', r'Roll\s*Unheld\s*Dice|Roll\s*\(1\s*left\)', '第二次重掷'),
            ('observe', 2, '核对重掷上限'),
        )),
    ),
    '3D 场景': (
        (r'implementation|experience|content|behavior|camera|motion|animation', (
            ('click', r'Reset(?:\s*Ride)?', '重置到开场'),
            ('observe', 14, '观察初始镜头和动画阶段'),
        )),
        (r'interactive|stateful|camera|explor|control', (
            ('click', r'Plaza\s*/?\s*Tower|Plaza\s*Tower', '试广场镜头'),
            ('click', r'Warm', '试暖色灯光'), ('observe', 7, '观察变化'),
            ('click', r'Multicolor|Multicolour', '恢复多色灯光'),
            ('click', r'Boulevard\s*Hero', '返回主镜头'),
        )),
    ),
    '通用交互': (
        (r'interactive|stateful|game|play|start', (
            ('click', r'Play|Start\s*Game', '试明确的开始入口'),
            ('observe', 8, '观察预览响应'),
        )),
        (r'layout|responsive|website|page|scroll', (
            ('scroll', True, '向下浏览预览'), ('observe', 4, '观察下方内容'),
            ('scroll', False, '恢复预览位置'),
        )),
    ),
}

PLAYBOOKS['视频立方体'] = (
    ('视频立方体', '进入预览，分时记录各面与视频进度，再检查 Files 和可读源码。',
     ('Enter Experience',)),
)

PLAYBOOKS['注意力可视化'] = (
    ('模型与三条样例', '先读样例提示与模型卡。逐一运行事实、重复序列、算术提示，记录模型加载、逐 token 输出和热图更新。', ('Generate',)),
    ('点选与聚合', '点已生成 token，并切换完整注意力层、单头和替代聚合。对照坐标标签、热图差异和行归一化诊断。', ()),
    ('交付核验', '打开 Files 核对 index.html 和说明；确认浏览器独立运行、没有后端和伪造热图。', ()),
)

PLAYBOOKS['闯关与生存游戏'] = (
    ('操作与重开', '先核对指定素材。启动后按要求检查移动、分数和失败状态，再试重开。', ('Start Flight', 'Start Game', 'Restart', 'Play Again')),
    ('补充核验', '另外核对触屏、背景循环、刷新后的排行榜、音效和持续游玩。', ()),
)

PLAYBOOKS['论文动画讲解'] = (
    ('要求与素材', '先读论文与指定参考视频，区分论文原始结果和作品自己的演示。', ()),
    ('动画与证据', '播放后分时检查流程、状态变化和实证数据，再检查来源说明及交付文件。', ('Play Explainer',)),
)


def flight_suggestion(criterion, observations):
    """Only recommend a rating when the collected evidence covers the criterion."""
    text=criterion.casefold()
    if re.search(r'storage|reload|persist|leaderboard',text):
        return '待复核', '本轮没有刷新页面，未核实本地保存。'
    if re.search(r'sound|audio|mute',text):
        return '待复核', '没有可核验的音频记录或静音状态。'
    if re.search(r'minutes|game.breaking|polish',text):
        return '待复核', '本轮是短时试飞，未覆盖标准要求的持续游玩。'
    if re.search(r'restart|game.over|score',text) and observations.get('restart_clicked'):
        return '待复核', '已点击重开并保存前后画面；需核对最终分数、重置和道具计分。'
    if re.search(r'control|touch|keyboard',text) and observations.get('keys_sent'):
        return '待复核', '已发送界面标明的移动键并保存画面；移动效果和触屏操作待核对。'
    if re.search(r'background|loop',text):
        return '待复核', '已采集场景画面；需对照输入视频并确认循环接缝。'
    if re.search(r'collision|collect|obstacle',text):
        return '待复核', '保存了试飞画面；碰撞、拾取和难度变化需对照画面确认。'
    return '待复核', '已采集短时试玩画面，尚无覆盖本项全部要求的证据。'


def explainer_suggestion(criterion, evidence):
    text=criterion.casefold()
    if re.search(r'empirical|paper.reported|claims?|evaluated cells|results',text):
        cue='观察结尾、证据与导出'
        missing='需对照论文确认数字归属，并核对来源说明。'
    elif re.search(r'visual|motion|reference|pacing|composition',text) and not re.search(r'optimization|state changes',text):
        cue='观察开场是否转入讲解'
        missing='需对照参考视频核对动效、排版和节奏。'
    else:
        cue='观察流程图和状态变化'
        missing='需逐项确认候选编辑、验证、接受或拒绝及导出。'
    observation=next((entry.split('。画面读到：',1)[1][:220] for entry in evidence
                      if cue in entry and '。画面读到：' in entry),None)
    return '待复核', (f'画面读到：{observation}。' if observation else '尚未采到本项对应的画面。')+missing


def input_inventory(prompt, visible):
    """Only entries in the asset list can become click targets."""
    named = re.findall(r'\b[a-z0-9_][a-z0-9_.-]*\.(?:mp4|webm|pdf|md|txt|png|jpe?g|webp)\b',
                       prompt.casefold())
    visible = tuple(visible)
    return tuple(dict.fromkeys([name for name in named if name in visible] + list(visible)))


def next_review_stage(action, succeeded, cancelled):
    if not succeeded or cancelled:
        return None
    return {'bind':'read','read':'autoA','autoA':'autoB'}.get(action)


def preview_candidates(prompt, criteria, labels):
    """Choose reversible preview controls from the current observed labels."""
    scope=' '.join((prompt,*criteria))
    allowed=(
        (r'play|video|animation|demo|visualiz',r'(?:Play|Pause|Resume|Start) (?:Demo|Animation|Video|Tour|Visualization|Preview)'),
        (r'filter|sort|search',r'(?:Show|Hide|Clear|Reset|Apply) Filters|Sort by (?:Name|Date|Price)'),
        (r'lesson|stage|step|tutorial|walkthrough',r'(?:Next|Previous|Back to) (?:Step|Stage|Lesson|Overview)'),
        (r'chart|diagram|grid|layer|overlay',r'(?:Show|Hide|Toggle) (?:Grid|Legend|Labels|Overlay)'),
    )
    visible=[' '.join(label.split()) for label in labels]
    return tuple(dict.fromkeys(label for label in visible if visible.count(label)==1 and
        any(re.search(cue,scope,re.I) and re.fullmatch(pattern,label,re.I) for cue,pattern in allowed)))


def auto_route(profile, criteria, prompt=''):
    scope = ' '.join((prompt, *criteria))
    steps = [step for cue, group in AUTO_ROUTES[profile] if re.search(cue, scope, re.I)
             for step in group]
    # Unknown works can still be reviewed. These are exact, reversible
    # preview controls, activated only when the task calls for that behavior.
    if profile=='通用交互':
        for cue, pattern, name in (
            (r'filter|search|sort', r'Filters?|Sort|Reset Filters', '试筛选或排序'),
            (r'animation|video|timeline|play', r'Play|Play Animation|Start Demo|Enter Experience', '试播放或进入体验'),
            (r'restart|reset|replay', r'Restart|Reset|Play Again|Try Again', '试重开'),
            (r'navigation|back|return', r'Back|Back to Home|Home', '试返回'),
        ):
            if re.search(cue,scope,re.I):
                steps.extend((('click',pattern,name),('observe',4,'观察'+name)))
    if not steps:
        steps=[('observe',4,'观察初始布局和可见内容')]
    if steps[0][:2]!=('review_tab','Preview'):
        steps.insert(0,('review_tab','Preview','打开作品预览'))
    if profile=='通用交互':
        steps.insert(1,('discovered',None,'按当前要求试用可见控件'))
    if (not any(kind=='video_cube' or value=='Files' for kind,value,_ in steps)
            and re.search(r'\b(?:files?|source|html|dependencies|standalone|deliverable)\b',scope,re.I)):
        steps.extend((('review_tab','Files','核对可见交付文件'),
                      ('review_tab','Preview','返回作品预览')))
    return tuple(steps)


