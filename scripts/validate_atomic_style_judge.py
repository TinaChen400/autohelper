"""Atomic rubric protocol vs legacy prompt on saved speech and interventions."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
 import librosa,numpy as np
 from audio_lab.anyaudio_delivery_probe import AudioRubricReviewer
 from audio_lab.conversation_judge import audio_input
 from audio_lab.durable_io import write_json
 out=ROOT/'artifacts/atomic_style_judge_20261115';out.mkdir(exist_ok=True)
 judge=AudioRubricReviewer()
 base=audio_input(ROOT/'audio_lab/sessions/integrated_session_20261115_153954_180101/B.wav')
 slow=librosa.effects.time_stretch(base,rate=.65);fast=librosa.effects.time_stretch(base,rate=1.45)
 report={'controls':[],'style_items':[],'native_input_sent':False,'automatic_submission_qualified':False,
         'all_p_yes_values_are_uncalibrated':True,'rubric_source':'Explicit phrases in saved voice instructions; metaphors and exact age are excluded'}
 for protocol,questions in [('legacy',('Is spoken speech audible in this audio?','Is the speaking pace slow?','Is the speaking pace fast?')),
                            ('atomic_zh',('录音中能听到说话声吗？','说话的语速偏慢吗？','说话的语速偏快吗？'))]:
  for name,audio,expected in [('speech',base,True),('silence',np.zeros_like(base),False),('slow',slow,True),('fast',fast,False)]:
   question=questions[0] if name in ('speech','silence') else questions[1]
   result=judge.score(audio,question,protocol=protocol,dimension='人声' if name in ('speech','silence') else '语速')
   passed=result['answer_valid'] and (result['p_yes_uncalibrated']>=.5)==expected
   report['controls'].append({'protocol':protocol,'case':name,'expected_yes':expected,**result,'passed':passed})
   print(protocol,name,round(result['p_yes_uncalibrated'],3),passed,flush=True)
   write_json(out/'report.json',report)
 rubrics={
 '151535_644657':[
   ('pitch','very high','声音的音高明显偏高吗？'),
   ('timbre','bright','音色听起来明亮吗？'),
   ('pace','medium pace','说话的速度适中吗？'),
   ('emphasis','punchy, emphatic bursts','说话时强调是否鲜明有力？'),
   ('emotion','indignant','说话的情绪显得气愤不满吗？'),
   ('accent','Southern American drawl','能听出美国南部英语的拖长口音吗？')],
 '155141_850340':[
   ('pitch','high and ringing','声音的音高明显偏高吗？'),
   ('timbre','brassy and polished','音色听起来明亮而有金属质感吗？'),
   ('pace','slow','说话的语速偏慢吗？'),
   ('intonation','even and level','说话时音高保持平稳而少变化吗？'),
   ('emotion','Disdainful and haughty','说话的语气显得轻蔑傲慢吗？'),
   ('restraint','never shrill','声音是否没有尖厉刺耳的表现？')]}
 for suffix,items in rubrics.items():
  folder=ROOT/'audio_lab/sessions'/('integrated_session_20261115_'+suffix)
  hashes={n:hashlib.sha256((folder/(n+'.wav')).read_bytes()).hexdigest() for n in 'AB'}
  context=json.loads((folder/'task_context.json').read_text(encoding='utf-8'))['target_text']
  for order in ['AB','BA']:
   for name in order:
    audio=audio_input(folder/(name+'.wav'))
    for dimension,basis,question in items:
     if basis.lower() not in context.lower():raise ValueError('Rubric is not grounded in saved requirements')
     result=judge.score(audio,question,protocol='atomic_zh',dimension=dimension)
     report['style_items'].append({'source':suffix,'recording':name,'evaluation_order':order,'dimension':dimension,
                                  'basis':basis,'question':question,**result,'audio_sha256':hashes[name]})
    print(suffix,order,name,'complete',flush=True);write_json(out/'report.json',report)
  if any(hashlib.sha256((folder/(n+'.wav')).read_bytes()).hexdigest()!=h for n,h in hashes.items()):raise ValueError('Source changed')
 report['source_unchanged']=True
 write_json(out/'report.json',report)


if __name__=='__main__':main()
