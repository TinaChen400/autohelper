"""Conservative capability receipt for an experimental style encoder."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def summarize(report):
 rows={x['name']:x for x in report['rows']};pairs=[]
 for session in ['151535_644657','155141_850340']:
  attrs={}
  for k in report['captions']:
   a=rows[session+'_A']['attributes'][k];b=rows[session+'_B']['attributes'][k]
   delta=a['margin']-b['margin'];rewrite=a['paraphrase_margin']-b['paraphrase_margin']
   parts=[rows[session+'_A_part'+str(i)]['attributes'][k]['margin']-rows[session+'_B_part'+str(i)]['attributes'][k]['margin'] for i in [1,2,3]]
   attrs[k]={'A_margin':a['margin'],'B_margin':b['margin'],'A_minus_B':delta,'paraphrase_A_minus_B':rewrite,'segment_deltas':parts,
             'direction_stable_across_paraphrase_and_segments':all(delta*d>0 for d in [rewrite]+parts),
             'preference':'Unknown','qualified':False}
  pairs.append({'session':session,'attributes':attrs})
 gain={k:rows['gain_quarter']['attributes'][k]['margin']-rows['original']['attributes'][k]['margin'] for k in report['captions']}
 return {'protocol':'clsp-candidate-capability-v1','qualified_for_live_decisions':False,'qualified_for_comments':False,
         'automatic_preference':'Unknown','controls':report['controls'],'repeat_runs_per_real_recording':3,
         'max_repeat_embedding_delta':max(x['max_embedding_delta'] for x in report['repeat_checks']),
         'gain_only_margin_changes':gain,'real_pairs':pairs,'sources_unchanged':report['sources_unchanged'],
         'reason':'Tempo and pitch ordering work on transformations. Real nuanced differences are small, some change direction with wording or audio segment. No independent emotion/accent/persona gold labels. Raw encoder accepts silence/noise; speech validity must be established separately.',
         'next_method':'Separate speech validity, language, objective acoustics, accent and emotional delivery. Use timestamped independently labeled real contrasts before calibrating each attribute; leave unsupported persona metaphors unscored.'}

if __name__=='__main__':
 folder=ROOT/'artifacts/clsp_style_20261115'
 result=summarize(json.loads((folder/'report.json').read_text()))
 (folder/'capability.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 print(json.dumps({k:result[k] for k in ['qualified_for_live_decisions','max_repeat_embedding_delta','sources_unchanged']}))
