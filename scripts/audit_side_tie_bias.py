"""Separate presented-side bias, physical-recording preference and tie collapse."""
import json,sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
 from audio_lab.durable_io import write_json
 report={'mode_dimension_counts':{},'style_counterbalanced_trials':{},'independent_score_counts':{},
         'native_input_sent':False,'balanced_output_quotas_used':False,
         'limits':'Small, selected archive; marginal A/B proportions alone do not establish bias. Count controls separately from real unlabeled pairs.'}
 groups=defaultdict(Counter)
 for p in (ROOT/'audio_lab/sessions').glob('integrated_session_20261115*/evaluation_decisions.json'):
  d=json.loads(p.read_text(encoding='utf-8'))
  for key,row in d.get('judgments',{}).items():groups[key][row['judgment']]+=1
 report['mode_dimension_counts']={k:dict(v) for k,v in groups.items()}
 for method in ['3b','7b','gemma4-e4b','gemma4-e4b_grounded']:
  p=ROOT/'artifacts'/('style_gpu_20261115_'+method)/'report.json'
  d=json.loads(p.read_text(encoding='utf-8'));rows=d['controls']+[d['saved_voice_design']]
  presented=Counter();real_mapping=[];side_repeats=0;both_good_in_decisive_controls=0
  for row in rows:
   votes=row['orders'];presented.update(votes.values())
   first,reverse=votes['AB'],votes['BA'];mapped={'A':'B','B':'A'}.get(reverse,reverse)
   real_mapping.append({'case':row.get('case','saved_style'),'AB':first,'BA_mapped_to_original':mapped,'consistent':first==mapped})
   side_repeats+=first in ('A','B') and first==reverse
   if row.get('expected') in ('A','B'):both_good_in_decisive_controls+=sum(v=='Both Good' for v in votes.values())
  report['style_counterbalanced_trials'][method]={'presented_choice_counts':dict(presented),
       'same_display_side_after_swap':side_repeats,'both_good_on_known_non_tie_control_calls':both_good_in_decisive_controls,
       'counterbalanced_pairs':real_mapping,'controls_passed':d['all_controls_passed']}
 d=json.loads((ROOT/'artifacts/independent_style_calibration_20261115/report.json').read_text())
 report['independent_score_counts']=dict(Counter(str(a['score']) for rs in d['rounds'] for r in rs for a in r['annotations'].values()))
 report['strategy']='No tie when unsure: Unknown is a separate internal outcome; no A/B/Good quota or random preference. Qualified independent evidence must support a decision.'
 write_json(ROOT/'artifacts/side_tie_bias_20261115.json',report)
 print(json.dumps(report,ensure_ascii=False)[:4500])


if __name__=='__main__':main()
