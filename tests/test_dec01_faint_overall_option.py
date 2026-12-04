"""Real faint gold B label: read it locally, never infer by its position."""
import json,shutil,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import cv2,numpy as np
from vision import Detector
from rating_reader import read_rating_screen,inline_overall_options
from rationale_style import evidence_reason
FIXTURE=Path(__file__).parent/'fixtures/dec01_faint_overall_option'
class FaintOverallOptionTests(unittest.TestCase):
    def test_real_frame_reaches_selection_and_rationale_with_virtual_input(self):
        from scripts.replay_nov24_overall_form import main
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            folder=Path(tmp)
            for name in ('A.wav','B.wav','session.json','task_context.json'):
                shutil.copy2(FIXTURE/name,folder/name)
            shutil.copy2(FIXTURE/'evaluation_decisions.json',folder/'model_validation.json')
            main(folder,FIXTURE/'blank_form.png')
            report=json.loads((folder/'form_replay_report.json').read_text(encoding='utf-8'))
            self.assertTrue(report['rationale_verified'])
            self.assertEqual([a['type'] for a in report['actions']],['choice','field_focus','type'])
            self.assertFalse(report['desktop_input_sent'])

    def test_recognition_failure_precedes_manual_takeover(self):
        events=[json.loads(line) for line in (FIXTURE/'events.jsonl').read_text(encoding='utf-8').splitlines()]
        done=next(i for i,e in enumerate(events) if e['event']=='analysis_completed')
        failure=next(i for i,e in enumerate(events) if i>done and e['event']=='continuous_recovery')
        manual=next(i for i,e in enumerate(events) if i>done and e['event']=='manual_input_pause')
        self.assertLess(failure,manual)
        scans=[e for e in events[done:failure] if e['event']=='rating_phase_timing' and e.get('phase')=='recognition']
        self.assertEqual(len(scans),3)

    def test_unreadable_last_letter_is_never_inferred_from_right_hand_button(self):
        image=cv2.imread(str(FIXTURE/'blank_form.png'))
        anchor=np.array([[363,688],[470,688],[470,704],[363,704]])
        detector=SimpleNamespace(ocr=Mock(return_value=([('unclear',.99)],None)),
                                 ui_lines=Mock(return_value=[(np.array([[20,20],[100,20],[100,35],[20,35]]),'Rseponse D',.99)]))
        self.assertEqual(inline_overall_options(detector,image,[(anchor,'Overall Preference',.99)]),[])

    def test_user_tone_example_varies_only_with_present_observations(self):
        data={'delivery_observations':[{'side':'A','cue':'suitable_tone','verified':True},
            {'side':'B','cue':'exaggerated_tone','verified':True},{'side':'B','cue':'drawn_out','verified':True}]}
        recent=[]
        for _ in range(3):
            text=evidence_reason('A',{},data,recent=recent)
            self.assertNotEqual(text,'A has the right tone. B sounds exaggerated and drawn out.')
            self.assertNotIn(text,recent);recent.append(text)
        data['delivery_observations']=data['delivery_observations'][:1]
        text=evidence_reason('A',{},data)
        self.assertNotIn('exaggerated',text);self.assertNotIn('drawn out',text)
