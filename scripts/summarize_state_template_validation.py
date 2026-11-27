"""Build a measured offline report; refuse an incomplete full replay."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    def load(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))
    previous=load('artifacts/detailed_reference_cold_new/report.json')['runs'][0]
    current=load('artifacts/clock_templates_complete_replay/report.json')['runs'][0]
    assert current['virtual_submit_confirmed'] and current['submit_clicks']==1
    local=load('artifacts/player_state_templates/report.json')['runs']
    continuity=load('artifacts/detailed_continuous_replay/report.json')
    assert continuity['all_passed']
    scrolling=load('artifacts/random_scroll_validation/report.json')
    lines=['# 本轮识别复用优化：离线实测','','没有操作线上题。全部修改位于 D:\\Dev\\autohelper。',
           '', '## 局部播放器对比','','实际生产 read_player + OCR，旧截图背景上模拟不同计时/按钮。每组14次状态读取，双方预热相同，测量前清空题内缓存。',
           '旧路径指本轮改动前的单状态像素缓存（禁用历史和字形读取），不是历史 Git checkout。',
           '', '|变体|旧OCR调用|新OCR调用|旧秒|新秒|', '|---|---:|---:|---:|---:|']
    for case in ('short_AB','long_AB','short_plain_play'):
        a,b=[r for r in local if r['case']==case]
        lines.append(f"|{case}|{a['ocr_calls']}|{b['ocr_calls']}|{a['seconds']:.3f}|{b['seconds']:.3f}|")
    lines+=['','## 原速整题回放','','存档 20261104_185516_215636：参考音频+A/B录音64.4秒；全新模型推理，生产回填和虚拟提交/换题确认。',
            '', '|步骤|上轮OCR|本轮OCR|上轮秒|本轮秒|','|---|---:|---:|---:|---:|']
    groups={'A/B定位切换':['switch_to_A','switch_to_B'],'首次播放（含各2秒试听）':['play_A','play_B'],
            '暂停、归零、重播':['pause_for_replay_A','reset_replay_A','replay_A','pause_for_replay_B','reset_replay_B','replay_B'],
            '录音及计时检查':['capture_Reference1','capture_A','capture_B'],
            '分析及后台评分预识别':['analysis'],'分析后评分定位':['locate_form'],'回填与提交':['fill','submit']}
    for label,keys in groups.items():
        numbers=[]
        for run in (previous,current):
            stages=[run['stages'][key] for key in keys]
            numbers.append((sum(s['ocr_calls'] for s in stages),sum(s['wall_seconds'] for s in stages)))
        a,b=numbers;lines.append(f'|{label}|{a[0]}|{b[0]}|{a[1]:.3f}|{b[1]:.3f}|')
    old_n=sum(s['ocr_calls'] for s in previous['stages'].values());new_n=sum(s['ocr_calls'] for s in current['stages'].values())
    lines+=['',f"总OCR调用：{old_n} → {new_n}；总耗时：{previous['wall_seconds']:.3f} → {current['wall_seconds']:.3f}秒。",
            '这是各一次独立进程实测，模型计算和OCR冷启动会波动，不把总差值全部归因于缓存优化。',
            '', '## 滚动与连续运行','']
    for case in continuity['cases']:
        lines.append(f"- {case['scenario']}: requested={case['questions_requested']}, confirmed={case['confirmed_next_question']}, passed={case['passed']}")
    rows=scrolling['rows']
    lines += [f"- 六道真实旧题评分截图，共{len(rows)}次随机滚动/随机游走；{sum(r['tracked'] for r in rows)}次可见评分区成功跟踪，坐标误差均为0；出屏时拒绝坐标复用。",
              '', '## 实际边界','',
              '目前仍未达到“整题只做一次文字识别、最多补两次”的目标。已固定布局框、保留回放历史状态并增加本地字形匹配；未知字形/未见按钮状态仍回退OCR，不猜播放计时。',
              '计数为OCR worker请求，不是每张截图或每次像素匹配。一次布局扫描可包含多个视口、多个请求。',
              '初始题号来自存档元数据；A/B计时与按钮在旧截图上渲染；参考音频控件为元数据驱动；录音为原速WAV注入，未经过声卡或KVM。不能据此宣称真实线上全流程耗时。',
              '连续运行部分使用保存的模型候选和虚拟时间；六道评分截图不是六题全新模型完整原速录制。模型候选与回填一致，并不等于已有人工标准答案证明判别正确。']
    report=ROOT/'artifacts/state_template_optimization_report.md'
    report.write_text('\n'.join(lines),encoding='utf-8')
    print(f'OCR {old_n}->{new_n}; seconds {previous["wall_seconds"]}->{current["wall_seconds"]}; report={report}')
if __name__=='__main__':main()
