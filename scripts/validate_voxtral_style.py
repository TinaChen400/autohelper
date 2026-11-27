"""Independent installed audio-QA backend on the same counterbalanced cases."""
import json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
 import librosa,numpy as np
 from audio_lab.voxtral_review import VoxtralReviewer
 from audio_lab.conversation_judge import audio_input
 from audio_lab.style_review import review_pair,split_voice_design
 from audio_lab.conversation_review import parse_choice
 from audio_lab.durable_io import write_json
 out=ROOT/'artifacts/voxtral_style_20261115';out.mkdir(exist_ok=True)
 engine=VoxtralReviewer(out/'model')
 base=audio_input(ROOT/'audio_lab/sessions/integrated_session_20261115_153954_180101/B.wav')
 slow=librosa.effects.time_stretch(base,rate=.65);fast=librosa.effects.time_stretch(base,rate=1.45)
 report={'controls':[],'saved_styles':[],'blind_notes':[],'native_input_sent':False,'automatic_submission_qualified':False}
 for name,spec,a,b,expected in [('slow','Speak very slowly and deliberately.',slow,fast,'A'),
                               ('fast','Speak very quickly and briskly.',slow,fast,'B'),
                               ('identical','Speak at a comfortable pace.',base,base,None)]:
  result=review_pair(engine,{'A':a,'B':b},spec,name)
  result.update(case=name,expected=expected,passed=result['judgment']==expected if expected else result['judgment'] not in ('A','B'))
  report['controls'].append(result);write_json(out/'report.json',report)
 for suffix in ('151535_644657','155141_850340'):
  p=ROOT/'audio_lab/sessions'/('integrated_session_20261115_'+suffix)
  c=split_voice_design(json.loads((p/'task_context.json').read_text(encoding='utf-8')))
  audios={n:audio_input(p/(n+'.wav')) for n in 'AB'}
  for n in 'AB':
   raw=engine.ask('blind_'+suffix+n,[audios[n]],
      'Describe only audible speaking delivery: emotional tone, pitch movement, pace and phrasing. '
      'Do not describe the story or infer a voice-design instruction. If an emotion is unclear, say so. '
      'Use CHOICE: Unknown, then your short observations.')
   report['blind_notes'].append({'source':suffix,'recording':n,'raw':raw,'verified':False})
  result=review_pair(engine,audios,c['voice_style_instructions'],suffix)
  report['saved_styles'].append({'source':suffix,**result});write_json(out/'report.json',report)
 report['all_controls_passed']=all(r['passed'] for r in report['controls'])
 write_json(out/'report.json',report)
 print('all_controls_passed',report['all_controls_passed'],flush=True)


if __name__=='__main__':main()
