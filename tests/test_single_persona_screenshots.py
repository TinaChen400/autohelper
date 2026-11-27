import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import cv2
from vision import Detector
from conversation_reference import persona_header_profile,required_reference_names
from conversation_fast_start import reference_start_view

FIX=Path(__file__).parent/'fixtures/nov27_single_persona'

class SinglePersonaScreenshots(unittest.TestCase):
    def test_actual_locked_form_is_not_ready_for_filling(self):
        from conversation_form import checked_screen
        image=cv2.imread(str(FIX/'form.png'))
        with self.assertRaises(RuntimeError):
            checked_screen(Detector(),image,keys=('speaker',))

    def test_actual_header_uses_only_one_reference(self):
        image=cv2.imread(str(FIX/'header.png'));detector=Detector()
        with tempfile.TemporaryDirectory() as temp:
            flow=SimpleNamespace(folder=Path(temp),identity=(),detector=detector,hwnd=1,
                mouse=Mock(),grab=lambda h:(image,None),scroll_page=Mock())
            view=reference_start_view(flow)
            self.assertIsNotNone(view)
            profile=persona_header_profile(view[1])
            self.assertEqual(profile['capture_order'],['Reference1','A','B'])
            self.assertEqual(required_reference_names(view[1]),('Reference1',))
            self.assertIn('Reference1',view[2]);self.assertNotIn('Reference2',view[2])

    def test_missing_second_reference_alone_does_not_mean_single(self):
        def lines(text):return [(None,text,1.)]
        rubric='This task is about who is speaking Speaker 1 reference same authentic person'
        self.assertIsNone(persona_header_profile(lines(rubric)))
        with self.assertRaises(RuntimeError):
            persona_header_profile(lines(rubric+' single speaker Speaker 2 reference'))

if __name__=='__main__':unittest.main()
