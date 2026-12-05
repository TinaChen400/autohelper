"""Real text-model policy controls, explicitly synthetic facts, NOT audio accuracy."""
import os,sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.environ['AUTOHELPER_WORKFLOW_V2']='1'
def main():
 from unittest.mock import patch
 from v2_single_comparison import evaluate
 positive='Both speakers pause after questions, put stress on contrasting words, and answer at the right time throughout the conversation.'
 weak='The replies repeatedly interrupt the other speaker mid-word, and long pauses split words in the middle of phrases.'
 slight='Both speakers put stress on contrasting words and use understandable phrasing. A few replies arrive slightly late after the other speaker has finished, weakening the conversational flow a little.'
 cases=[('A',positive,weak),('B',weak,positive),('A',positive,slight),('B',slight,positive),
        ('Both Good',positive,positive),('Both Bad',weak,weak)]
 target=ROOT/'artifacts'/('v2_synthetic_policy_controls_'+time.strftime('%Y%m%d_%H%M%S'));target.mkdir();rows=[]
 for index,(expected,a,b) in enumerate(cases):
  dest=target/str(index);dest.mkdir();packet={'recordings':{n:{'facts':[{'id':0,'text':text,'source':'synthetic_text_control'}]} for n,text in [('A',a),('B',b)]}}
  result={'inference_device':'cuda','task_profile':{'id':'multiturn_conversation_elo_delivery','scope':'spoken_delivery','required_answers':['overall']}}
  sources=({'prompt':'99999999','run':'99999'},{'A':'synthetic_A','B':'synthetic_B'},'synthetic','synthetic',packet)
  with patch('v2_single_comparison.sources',return_value=sources):row=evaluate(dest,result)
  rows.append({'expected':expected,'actual':row['choice'],'state':row['state'],'error':row.get('error'),'text':row.get('text')})
  (target/'report.json').write_text(json.dumps({'scope':'synthetic text policy controls; real Qwen GPU inference; not recorded audio or measured accuracy','passed':all(r['expected']==r['actual'] and r['state']=='ready' for r in rows),'cases':rows},ensure_ascii=False,indent=2),encoding='utf-8')
  print(json.dumps(rows[-1],ensure_ascii=False),flush=True)
 print('REPORT '+str(target/'report.json'))
if __name__=='__main__':main()
