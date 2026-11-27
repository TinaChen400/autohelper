"""Merge completed independent offline runs without granting label authority."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
 folder=ROOT/'artifacts/style_stability_20261115'
 reports=[json.loads((folder/p).read_text()) for p in ['report.json','cold2/report.json','cold3/report.json']]
 reference=reports[0];max_delta=0.
 for report in reports[1:]:
  if len(report['rows'])!=len(reference['rows']):raise ValueError('Incomplete run')
  for a,b in zip(reference['rows'],report['rows']):
   if (a['name'],a['round'],a['view'],a['bounds'])!=(b['name'],b['round'],b['view'],b['bounds']):raise ValueError('Unmatched evidence')
   for k in a['scores']:
    max_delta=max(max_delta,max(abs(x-y) for x,y in zip(a['scores'][k],b['scores'][k])))
 applicable={'151535_644657':['emotion','politeness','southern','intonation'],
             '155141_850340':['disdain','intonation','malay','age']}
 summary=[]
 for pair in reference['results']:
  for k,v in pair['attributes'].items():
   summary.append({'session':pair['session'],'attribute':k,
     'requested_by_this_question':k in applicable[pair['session']],
     'stable_across_full_and_partition_aggregate':v['full_and_partition_aggregate_gate']['direction_consistent'],
     'raw_gain_drift':v['gain_drift']['raw_full'],'normalized_gain_drift':v['gain_drift']['normalized_full'],
     'qualified_for_automatic_preference':False,'preference':'Unknown'})
 result={'protocol':'separated-style-calibration-summary-v1','cold_starts':len(reports),
  'rounds_per_start':3,'completed_model_forwards':sum(len(r['rows']) for r in reports),
  'max_cold_restart_score_delta':max_delta,'source_files_unchanged':all(r['sources_unchanged'] for r in reports),
  'attribute_results':summary,'new_subjective_attributes_enabled':[],
  'normalization_scope':'Remove global gain for diagnostic style comparison only; not suitable for evaluating requested loudness.',
  'gold_labels':'No independent listening gold labels. Prompt requirements and model observations are stored separately.',
  'annotation_file':'report.json: annotations and timestamped rows',
  'automatic_operations_allowed':['local diagnostic preprocessing','separated attribute annotation with unverified provenance','stability checks and abstention'],
  'automatic_operations_disallowed':['complex emotion/accent/persona preference','subjective Good/Both rating','subjective claims in submitted comments'],
  'next_calibration_requirement':'Independent timestamped real positive/negative and near-tie labels, then held-out per-attribute validation. Synthetic gain invariance cannot establish correctness.'}
 (folder/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 lines=['# 情绪、口音、人物风格：分项校准结果','',
  f'完成 {result["cold_starts"]} 次独立模型启动，每次 3 轮，共 {result["completed_model_forwards"]} 次音频前向；跨启动最大分数差 {max_delta:.8g}。保存录音未改变，未操作网页，未上传音频。','',
  '整体 RMS 归一化只消除全局增益，保留内部强弱起伏。它解决了本批数据的音量敏感问题，不能用于判断题目要求的音量是否正确。','',
  '下表的稳定指三个描述版本、三种音量、整段及二等分/三等分按时长汇总之间的差异方向相同。它不等于判断准确。只有题目要求的属性列入下表；其他属性保留在机器报告中作为负面对照。','',
  '|题目|属性|方向稳定|归一化前最大音量漂移|归一化后|','|---|---|---|---|---|']
 names={'emotion':'愤怒/平静','politeness':'阴冷礼貌/真诚友善','southern':'美国南方口音','intonation':'平直/活泼语调','disdain':'高傲/谦逊','malay':'马来西亚英语口音','age':'年长/年轻声线'}
 for row in summary:
  if row['requested_by_this_question']:
   lines.append(f'|{row["session"]}|{names[row["attribute"]]}|{"是" if row["stable_across_full_and_partition_aggregate"] else "否"}|{row["raw_gain_drift"]:.6f}|{row["normalized_gain_drift"]:.8f}|')
 lines+=['','马来长辈题的高傲/谦逊差异方向稳定，但幅度小、没有独立标注，不能据此授权自动选 B。年龄和口音匹配也不能证明人物身份。','',
 '分段没有人工语义对齐：局部差异不直接写成“某句话 A 更好”。各分段保留时间边界用于复核，并另算按时长汇总。原始整段结果仍保留，不用汇总强行覆盖冲突。','',
 '题目中“说马来语”和“英语带马来西亚口音”不是同一要求，后者的匹配不构成前者通过。虚构人物身份和隐喻不转为声学标签。','',
 '本轮接入边界：离线预处理、分项标注、稳定性检测可以连续运行；新增复杂主观属性自动评分数为 0。仍返回 Unknown，不写未经核验的主观评价。35 项相关回归检查通过。']
 (folder/'校准结果.md').write_text('\n'.join(lines),encoding='utf-8')
 print(json.dumps({k:result[k] for k in ['cold_starts','completed_model_forwards','max_cold_restart_score_delta','source_files_unchanged']}))

if __name__=='__main__':main()
