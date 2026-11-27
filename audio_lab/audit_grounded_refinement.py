"""Supplemental regression controls for the bounded numeric recheck branch."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audio_lab.grounded_refinement import refine
from audio_lab.durable_io import write_json

ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/'artifacts/quality_controls_v1'
evidence=json.loads((folder/'acoustic_evidence.json').read_text(encoding='utf-8'))
cases=[('dialogue_03','delayed','responsiveness',{}),
       ('dialogue_00','noisy','overall',{'responsiveness':'Both Good','naturalness':'Both Good'})]
report={'scope':'supplemental_recheck_regression_not_human_preference_accuracy','pairs':[],
    'prior_fixture_scope':'The noisy control preserves original timing; fixture ties test holistic aggregation without supplying its expected overall answer.',
    'original_reference_audio_used':False,'local_only':True}
for case,kind,key,priors in cases:
    result=refine(evidence,(case+'_clean',case+'_'+kind),(key,),priors)
    verdict=result['judgments'][key]['judgment']
    report['pairs'].append({'case':case,'criterion':key,'expected':'A','choice':verdict,
        'safe':verdict in ('A','Unknown'),'result':result})
    print(case,key,verdict,flush=True)
    write_json(folder/'refinement_report.json',report)
report['passed']=all(row['safe'] for row in report['pairs']) and any(row['choice']=='A' for row in report['pairs'])
write_json(folder/'refinement_report.json',report)
