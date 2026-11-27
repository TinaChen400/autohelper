import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from compact_ui import show_legacy_model_summary


class LegacySummaryTests(unittest.TestCase):
    def test_model_updates_stale_summary_and_rationale_phase(self):
        app=SimpleNamespace(top_result=Mock(),rationale_preview=Mock())
        data={'model':{'judgments':{'overall':{'judgment':'B'}}}}
        with tempfile.TemporaryDirectory() as directory:
            show_legacy_model_summary(app,data,directory)
            self.assertEqual(app.top_result.set.call_args.args[0],'模型整体偏好：B')
            self.assertIn('模型结果已出',app.rationale_preview.set.call_args.args[0])
            path=Path(directory)/'legacy_overall_rationale.json'
            path.write_text(json.dumps({'text':'Verified reason','state':'verified'}))
            show_legacy_model_summary(app,data,directory)
            self.assertIn('已填写并核验',app.rationale_preview.set.call_args.args[0])
            self.assertIn('Verified reason',app.rationale_preview.set.call_args.args[0])
