"""Real OCR and virtual mouse checks for every rating option, never the desktop."""
from datetime import datetime
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audio_lab.replay_conversation_form import replay_form
from audio_lab.durable_io import write_json


def main():
    root=Path(__file__).resolve().parents[1]
    folder=root/'artifacts/conversation_controls_offline'/datetime.now().strftime('%Y%m%d_%H%M%S')
    folder.mkdir(parents=True)
    choices=['A','B','Both Good','Both Bad'];reports=[]
    for i in range(4):
        answers={'responsiveness':choices[i],'naturalness':choices[(i+1)%4],
            'overall':choices[(i+2)%4],'human_a':'真人' if i%2 else 'AI','human_b':'AI' if i%2 else '真人'}
        case=folder/str(i);case.mkdir()
        fixture={'state':'candidate_ready','source_kind':'synthetic_form_control_fixture',
            'validated_for_live_auto_submit':False,'judgments':{k:{'judgment':v} for k,v in answers.items()}}
        path=case/'fixture.json';write_json(path,fixture)
        result=replay_form(path)
        if result['state']!='passed' or result['simulated_submit_count']!=1:raise RuntimeError('Offline form control failed')
        reports.append(result)
    summary={'state':'passed','scope':'form_controls_only_not_audio_judgment_accuracy','cases':reports,
        'every_option_exercised':True,'total_simulated_submissions':sum(x['simulated_submit_count'] for x in reports),
        'physical_mouse_moved':False,'real_ui_operated':False,'real_submission':False}
    write_json(folder/'report.json',summary)
    print(json.dumps({'report':str(folder/'report.json'),'cases_passed':len(reports),'state':'passed'},indent=2))


if __name__=='__main__':main()
