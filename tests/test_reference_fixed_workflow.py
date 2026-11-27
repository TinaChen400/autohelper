"""Offline production orchestration; no desktop, audio device or model calls."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from conversation_reference import persona_header_profile, read_reference_schema, run_reference

HEADER='This task is about who is speaking. Judge the same, authentic person. Speaker 1 reference Speaker 2 reference'

def rows(text=HEADER):
    return [(np.zeros((4,2)),text,.99)]

class FixedReferenceWorkflowTests(unittest.TestCase):
    def test_saved_real_ocr_from_user_screenshot_recognizes_identity_rubric(self):
        evidence=Path(__file__).resolve().parents[1]/'artifacts/nov27_reference_persona_workflow/header_ocr.json'
        data=json.loads(evidence.read_text(encoding='utf-8'))
        observed=[(np.asarray(r['quad']),r['text'],r['score']) for r in data['lines']]
        self.assertEqual(persona_header_profile(observed)['criterion'],'speaker_identity')

    def test_preview_only_formats_roles_with_existing_support(self):
        from audio_lab.reference_pipeline import add_rationale_preview
        result=add_rationale_preview({'judgment':'B','role_checks':[
            {'speaker':1,'judgment':'B'},{'speaker':2,'judgment':'A'}]})
        self.assertEqual(result['rationale_preview'],'Speaker 1 sounds more like the reference voice in B.')
        self.assertNotIn('rationale_preview',add_rationale_preview({'judgment':'Unknown'}))
        self.assertNotIn('rationale_preview',add_rationale_preview({'judgment':'A','role_checks':[
            {'speaker':1,'judgment':'A'},{'speaker':1,'judgment':'B'}]}))

    def test_explicit_header_reuses_first_read_without_navigation_or_ocr(self):
        flow=SimpleNamespace(reference_header_lines=rows(),detector=Mock(),grab=Mock(),scroll_page=Mock())
        self.assertEqual(read_reference_schema(flow)[0],('Reference1','Reference2'))
        flow.detector.ui_lines.assert_not_called()
        flow.grab.assert_not_called()
        flow.scroll_page.assert_not_called()
        for text in ('Tts Multiturn Conversation Elo',HEADER.replace('who is speaking','overall preference'),
                     HEADER.replace('Speaker 2 reference','')):
            self.assertIsNone(persona_header_profile(rows(text)))

    def test_header_capture_then_actual_form_then_analysis_and_single_fill(self):
        self.exercise_workflow()

    def test_fresh_worker_short_listens_stop_before_fill(self):
        self.exercise_workflow(fresh=True)

    def test_missing_form_view_does_not_prevent_analysis_or_trigger_fill(self):
        self.exercise_workflow(fresh=True,delayed_form=True)

    def exercise_workflow(self,fresh=False,delayed_form=False):
        with tempfile.TemporaryDirectory() as tmp:
            order=[];image=np.zeros((40,40,3),np.uint8)
            flow=SimpleNamespace(folder=Path(tmp),identity=[['prompt','15097899'],['run','31462']],
                reference_header_lines=rows(),allow_candidate_auto_submit=True,submit=False,
                mouse=SimpleNamespace(interference_count=0),detector=Mock(),status=Mock(),send=Mock(),mark_phase=Mock(),
                ensure_listening_started=lambda:order.append('start_or_play_a'),
                record=lambda name:order.append(name),event=SimpleNamespace(is_set=lambda:False,wait=Mock(return_value=False)),
                durations={'A':93,'B':85},
                wait_for_manual_submit=Mock(),scroll_page=Mock(),grab=Mock())
            bound=(image,{'rows':[{'key':'speaker'}]})
            def form(f):
                if delayed_form and 'actual_form_failed' not in order:
                    order.append('actual_form_failed');raise RuntimeError('row below viewport')
                order.append('actual_form');f.prefetched_form=bound;return False
            def analyze(*args):
                if fresh:
                    (flow.folder/'reference_result.json').write_text(json.dumps({'judgment':'B'}))
                    return None
                order.append('saved_analysis');return {'judgment':'B'}
            process=Mock(returncode=0)
            process.poll.side_effect=[None,0,0]
            driver=Mock(pending=True)
            driver.tick.side_effect=lambda:order.append('local_short_listen')
            driver.stop_fast.side_effect=lambda:order.append('stop_short_listen')
            def launch(*args,**kwargs):
                order.append('worker_launch');return process
            def fill(*args,**kwargs):
                order.append('fill');self.assertEqual(args[4],{'speaker':'B'})
                self.assertFalse(kwargs['submit']);return 'verified'
            with patch('conversation_reference.prepare_multifield_reference',side_effect=form), \
                 patch('conversation_reference.preflight_reference_review'), \
                 patch('conversation_resume.same_question_recording_sources',return_value=[]), \
                 patch('conversation_reference.pause_dialogues_for_reference'), \
                 patch('conversation_reference.capture_reference',side_effect=lambda f,n:order.append(n)), \
                 patch('conversation_reference.restore_reference_analysis',side_effect=analyze), \
                 patch('conversation_reference.verify_reference_identity'), \
                 patch('conversation_reference.subprocess.Popen',side_effect=launch), \
                 patch('conversation_replay.ReplayDriver',return_value=driver), \
                 patch('conversation_reference.reference_consensus_submission_allowed',return_value=False), \
                 patch('conversation_form_prefetch.reuse',return_value=bound), \
                 patch('conversation_form.fill_and_submit',side_effect=fill):
                run_reference(flow)
            tail=['worker_launch','actual_form','local_short_listen','stop_short_listen','fill'] if fresh else ['saved_analysis','actual_form','fill']
            if delayed_form:tail=['worker_launch','actual_form_failed','local_short_listen','stop_short_listen','actual_form','fill']
            self.assertEqual(order,['Reference1','Reference2','start_or_play_a','A','B']+tail)
            flow.scroll_page.assert_not_called()
            flow.grab.assert_not_called()
            plan=json.loads((flow.folder/'reference_workflow.json').read_text())
            self.assertEqual(plan['capture_order'],['Reference1','Reference2','A','B'])
