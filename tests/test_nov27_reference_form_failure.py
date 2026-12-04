"""Known live failure replay; reproducing it is not an end-to-end pass."""
import json
from pathlib import Path
import unittest
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock
import cv2
from conversation_form import checked_screen
from vision import Detector

class ReferenceFormIncidentTests(unittest.TestCase):
    def test_observed_option_aliases_require_the_persona_bottom_context(self):
        from conversation_form import persona_native_option_lines
        from tests.test_conversation_reference import line
        lines=[line('CorvorsationA',800,600),line('Cowersation S',950,600)]
        self.assertIs(persona_native_option_lines(lines,cv2.imread(str(
            Path(__file__).parent/'fixtures/nov27_reference_form_failure/user_bottom_view.png'))),lines)

    def test_real_failed_view_scrolls_down_to_user_bottom_and_binds_persona(self):
        from conversation_reference import prepare_multifield_reference
        folder=Path(__file__).parent/'fixtures/nov27_reference_form_failure'
        failed=cv2.imread(str(folder/'failed_form_view.png'))
        bottom=cv2.imread(str(folder/'user_bottom_view.png'))
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);(output/'task_variant.json').write_text('{}')
            identity=(('prompt','15097899'),('run','31462'))
            flow=SimpleNamespace(folder=output,identity=identity,player_layout_identity=identity,
                same_identity_pixels=Mock(return_value=True),hwnd=1,detector=Detector(),
                mouse=Mock(),event=Mock(),status=Mock(),send=Mock(),scroll_page=Mock(),
                grab=Mock(side_effect=[(failed,None),(failed,None),(bottom,None)]))
            flow.event.is_set.return_value=False
            self.assertFalse(prepare_multifield_reference(flow))
            # Read the current failed view first; only its actual missing
            # bottom fields authorize navigation. No initial blind scroll.
            self.assertEqual([c.kwargs['down'] for c in flow.scroll_page.call_args_list],[True])
            self.assertEqual([r['key'] for r in flow.prefetched_form[1]['rows']],['speaker'])

    def test_saved_live_view_reproduces_missing_persona_form(self):
        folder=Path(__file__).parent/'fixtures/nov27_reference_form_failure'
        failure=json.loads((folder/'failure.json').read_text(encoding='utf-8'))
        image=cv2.imread(str(folder/'failed_form_view.png'))
        self.assertIsNotNone(image)
        with self.assertRaises(RuntimeError) as raised:
            checked_screen(Detector(),image,keys=('speaker',))
        self.assertEqual(str(raised.exception),failure['error'])
