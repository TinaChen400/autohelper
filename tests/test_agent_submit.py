import hashlib,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from agent_submit import authorization,perform


class AgentSubmitTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory(dir='artifacts');self.addCleanup(temporary.cleanup)
        replacement=patch('agent_submit.CLAIMS_ROOT',Path(temporary.name));replacement.start();self.addCleanup(replacement.stop)

    def test_verified_template_avoids_unreliable_repeated_full_form_ocr(self):
        import cv2
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            p=Path(tmp);identity,approved=self.prepare(p)
            image=np.full((700,1000,3),255,np.uint8)
            (p/'identity.json').write_text(json.dumps(identity))
            (p/'rating_form_cache.json').write_text('{}');cv2.imwrite(str(p/'rating_form_cache.png'),image)
            (p/'overall_rationale.json').write_text(json.dumps({'state':'filled_verified','text':approved['text'],'identity':identity}))
            flow=SimpleNamespace(agent_assisted_submit=True,folder=p,identity=identity,hwnd=1,
                grab=Mock(return_value=(image,None)),detector=Mock(),mouse=Mock(),mark_phase=Mock(),status=Mock())
            screen={'rows':[{'key':'overall','selected':'Response A','selection_state':'selected'}],'submit_enabled':True}
            with patch('agent_submit.authorization',return_value=approved),\
                 patch('conversation_form_tracking.after_verified_input',return_value=screen) as verified,\
                 patch('conversation_form.checked_screen',side_effect=RuntimeError('cannot OCR selected white letters')) as ocr,\
                 patch('conversation_rationale.locate',return_value=(10,10,500,80)),\
                 patch('conversation_rationale.field_text',return_value=approved['text']),\
                 patch('conversation_form.fill_and_submit',side_effect=lambda *a,**kw:a[5]()):
                self.assertTrue(perform(flow))
            verified.assert_called_once();ocr.assert_not_called()

    def test_normal_launcher_enables_authorized_evidence_checked_candidates(self):
        command=(Path(__file__).resolve().parents[1]/'start_integrated.bat').read_text()
        self.assertIn('--agent-assisted-submit',command)
        self.assertIn('--conversation-auto-submit',command)

    def prepare(self,p):
        identity=[['prompt','101'],['run','202']]
        for name in 'AB':(p/(name+'.wav')).write_bytes(name.encode())
        (p/'direct_audio_sections.json').write_text('{}')
        row={'basis':'agent_online_audio_review','automatic_submit_allowed':False,
             'question_identity':identity,'choice':'A','stage':'selected',
             'text':'A sounds more apologetic at the correction, which suits the exchange better.',
             'audio_sha256':{n:hashlib.sha256(n.encode()).hexdigest() for n in 'AB'},
             'source_notes_sha256':hashlib.sha256((p/'direct_audio_sections.json').read_bytes()).hexdigest()}
        (p/'agent_online_review.json').write_text(json.dumps(row))
        approved={'basis':'online_agent_current_question_submit','question_identity':identity,
                  'audio_sha256':row['audio_sha256'],'text':row['text'],'answers':{'overall':'A'},
                  'expires_epoch':1300,'review_sha256':hashlib.sha256((p/'agent_online_review.json').read_bytes()).hexdigest()}
        (p/'agent_submit_authorization.json').write_text(json.dumps(approved))
        return identity,approved

    def test_question_recordings_review_text_expiry_and_single_use_are_bound(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            p=Path(tmp);identity,approved=self.prepare(p)
            self.assertIsNotNone(authorization(p,identity,now=1000))
            self.assertIsNone(authorization(p,[['prompt','other']],now=1000))
            self.assertIsNone(authorization(p,identity,now=1400))
            (p/'agent_online_review.json').write_text((p/'agent_online_review.json').read_text()+' ')
            self.assertIsNone(authorization(p,identity,now=1000))
            self.prepare(p);(p/'B.wav').write_bytes(b'changed')
            self.assertIsNone(authorization(p,identity,now=1000))
            self.prepare(p);(p/'agent_submit_consumed.json').write_text('{}')
            self.assertIsNone(authorization(p,identity,now=1000))

    def test_no_agent_mode_or_no_current_authorization_sends_no_input(self):
        flow=SimpleNamespace(agent_assisted_submit=False,mouse=Mock())
        self.assertFalse(perform(flow));flow.mouse.assert_not_called()
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            flow.agent_assisted_submit=True;flow.folder=Path(tmp);flow.identity=[]
            self.assertFalse(perform(flow));flow.mouse.assert_not_called()

    def test_exact_verified_text_and_all_choices_are_required_before_one_click(self):
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            p=Path(tmp);identity,approved=self.prepare(p)
            (p/'overall_rationale.json').write_text(json.dumps({'state':'filled_verified','text':approved['text'],'identity':identity}))
            image=np.full((700,1000,3),255,np.uint8)
            flow=SimpleNamespace(agent_assisted_submit=True,folder=p,identity=identity,hwnd=1,
                                 grab=Mock(return_value=(image,None)),detector=Mock(),mouse=Mock(),mark_phase=Mock(),status=Mock())
            screen={'rows':[{'key':'overall','selected':'Response A','selection_state':'selected'}],'submit_enabled':True}
            with patch('agent_submit.authorization',return_value=approved),\
                 patch('conversation_form.checked_screen',return_value=screen),\
                 patch('conversation_rationale.locate',return_value=(10,10,500,80)),\
                 patch('conversation_rationale.field_text',return_value=approved['text']),\
                 patch('conversation_form.fill_and_submit',side_effect=lambda *a,**kw:a[5]()) as submit:
                self.assertTrue(perform(flow))
            self.assertTrue((p/'submit_attempt.json').exists())
            self.assertTrue((p/'agent_submit_consumed.json').exists())
            submit.assert_called_once()
            clone=p/'resumed_again';clone.mkdir();self.prepare(clone)
            self.assertIsNone(authorization(clone,identity,now=1000))
            screen['rows'][0]['selected']='Response B'
            with patch('agent_submit.authorization',return_value=approved),\
                 patch('conversation_form.checked_screen',return_value=screen),\
                 patch('conversation_form.fill_and_submit') as submit:
                self.assertFalse(perform(flow))
            submit.assert_not_called()
