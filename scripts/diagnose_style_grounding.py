"""Disentangle audio perception from instruction anchoring on frozen audio."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
 import numpy as np
 from audio_lab.style_review import GemmaStyleReviewer,split_voice_design
 from audio_lab.independent_style import annotate_single
 from audio_lab.conversation_judge import audio_input
 from audio_lab.durable_io import write_json
 source=ROOT/'audio_lab/sessions/integrated_session_20261115_155141_850340'
 out=ROOT/'artifacts/style_grounding_diagnosis_20261115';out.mkdir(exist_ok=True)
 engine=GemmaStyleReviewer(out/'model')
 audio=audio_input(source/'B.wav')
 context=split_voice_design(json.loads((source/'task_context.json').read_text(encoding='utf-8')))
 report={'native_input_sent':False,'source_sha256':hashlib.sha256((source/'B.wav').read_bytes()).hexdigest(),
         'blind_observations':[],'compliance_ablations':[],'automatic_submission_qualified':False}
 # The blind pass has no voice-design specification, so it cannot parrot it.
 for name,x in [('actual',audio),('silence',np.zeros_like(audio)),('reversed',audio[::-1].copy())]:
  for task,prompt in [('speech','Is intelligible spoken speech audible? Answer yes or no, then a short reason. Do not infer words from context.'),
                      ('transcript','Transcribe the first clearly audible sentence. If there is no intelligible speech, say NO INTELLIGIBLE SPEECH. Do not guess.')]:
   content=[{'type':'text','text':prompt},{'type':'audio','audio':x[:27*16000]}]
   raw=engine.generate_content(content)
   report['blind_observations'].append({'audio_condition':name,'task':task,'raw':raw})
   print(name,task,raw[:160].replace('\n',' '),flush=True)
   write_json(out/'report.json',report)
 for name,x,spec in [('actual_true',audio,context['voice_style_instructions']),
                     ('actual_opposite',audio,'Use a deep low masculine voice, shout loudly with exuberant joy and speak extremely quickly.'),
                     ('silence_true',np.zeros_like(audio),context['voice_style_instructions'])]:
  result=annotate_single(engine,x,spec)
  report['compliance_ablations'].append({'condition':name,**result})
  print(name,result['score'],flush=True);write_json(out/'report.json',report)
 report['source_unchanged']=hashlib.sha256((source/'B.wav').read_bytes()).hexdigest()==report['source_sha256']
 write_json(out/'report.json',report)


if __name__=='__main__':main()
