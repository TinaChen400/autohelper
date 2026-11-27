import json
from pathlib import Path
import tempfile
import unittest
from audio_lab.conversation_quality_status import quality_status


class QualityStatusTests(unittest.TestCase):
    def test_no_control_files_never_qualifies_a_model(self):
        with tempfile.TemporaryDirectory() as root:
            result=quality_status(root)
        self.assertFalse(result['qualified'])
        self.assertEqual(result['baseline_controls']['7b']['state'],'no_complete_audit')

    def test_bigger_model_or_passed_controls_do_not_establish_task_accuracy(self):
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root)/'artifacts/conversation_quality_audit_7b';folder.mkdir(parents=True)
            (folder/'audit_report.json').write_text(json.dumps({'all_controls_passed':True,
                'paired_degradation_controls_passed':True,'auditory_control_both_orders_passed':True}),encoding='utf-8')
            result=quality_status(root)
        self.assertTrue(result['baseline_controls']['7b']['paired_degradation_controls_passed'])
        self.assertFalse(result['qualified'])
