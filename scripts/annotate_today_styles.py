"""Measure and annotate saved requirements without inventing listening labels."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
 import librosa
 from audio_lab.conversation_judge import audio_input
 from audio_lab.task_context import normalize_voice_design
 from audio_lab.style_annotations import annotate_waveform,measured_pace_choice
 from audio_lab.style_review import tempo_evidence
 from audio_lab.durable_io import write_json
 out=ROOT/'artifacts/measured_style_annotations_20261115';out.mkdir(exist_ok=True)
 report={'annotations':[],'pace_controls':[],'native_input_sent':False,'human_labels_created':False,
         'scope':'measured pace and pitch only; no certified subjective style preference','automatic_submission_qualified':False}
 for p in sorted((ROOT/'audio_lab/sessions').glob('integrated_session_20261115*')):
  if not (p/'task_context.json').exists():continue
  c=normalize_voice_design(json.loads((p/'task_context.json').read_text(encoding='utf-8')))
  if not c.get('voice_style_instructions'):continue
  row={'source':str(p),'instructions':c['voice_style_instructions'],'target':c['target_text'],
       'complete_AB_files':all((p/(n+'.wav')).exists() for n in 'AB'),'verified_preference_label':None}
  if row['complete_AB_files']:
   hashes={n:hashlib.sha256((p/(n+'.wav')).read_bytes()).hexdigest() for n in 'AB'}
   row['measurements']={n:annotate_waveform(audio_input(p/(n+'.wav'))) for n in 'AB'}
   row['audio_sha256']=hashes
   durations={n:row['measurements'][n]['pace']['speech_extent_seconds'] for n in 'AB'}
   row['duration_ratio']=max(durations.values())/min(durations.values())
   row['pace_annotation']='No material duration difference at the predeclared 15% pace threshold' if row['duration_ratio']<1.15 else 'Duration differs; verify same spoken content before attributing pace'
   row['source_unchanged']=all(hashlib.sha256((p/(n+'.wav')).read_bytes()).hexdigest()==h for n,h in hashes.items())
  else:row['exclusion']='Incomplete saved recording; cannot calibrate a full-play judgment'
  report['annotations'].append(row);write_json(out/'report.json',report)
  print(p.name,'annotated',row['complete_AB_files'],flush=True)
 # Held-out perturbation strengths and loudness scaling test feature
 # behavior, not a learned human preference classifier.
 source=ROOT/'audio_lab/sessions/integrated_session_20261115_153954_180101/B.wav'
 base=audio_input(source)
 for round_id in range(3):
  for slow_rate,fast_rate in [(.65,1.45),(.8,1.2),(.85,1.15)]:
   slow=librosa.effects.time_stretch(base,rate=slow_rate);fast=librosa.effects.time_stretch(base,rate=fast_rate)
   slow=slow*(.6 if round_id==1 else 1);fast=fast*(.6 if round_id==2 else 1)
   features=tempo_evidence({'A':slow,'B':fast})
   for spec,expected in [('Speak very slowly and deliberately.','A'),('Speak very quickly and briskly.','B')]:
    choice=measured_pace_choice(spec,features,same_content_verified=True)
    swap=measured_pace_choice(spec,{'A':features['B'],'B':features['A']},same_content_verified=True)
    mapped={'A':'B','B':'A'}.get(swap,swap)
    report['pace_controls'].append({'round':round_id+1,'rates':[slow_rate,fast_rate],'instruction':spec,
            'choice':choice,'expected':expected,'swap_mapped':mapped,'passed':choice==expected==mapped})
 report['all_pace_controls_passed']=all(r['passed'] for r in report['pace_controls'])
 write_json(out/'report.json',report)
 print('pace_controls',len(report['pace_controls']),report['all_pace_controls_passed'],flush=True)


if __name__=='__main__':main()
