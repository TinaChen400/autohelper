import cv2,json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock
import numpy as np
from conversation_auto import ConversationAuto


class ResumeBadgeTests(unittest.TestCase):
    def test_real_zero_eight_ocr_flip_reuses_identical_badge_not_a_digit_guess(self):
        fixtures=Path(__file__).parent/'fixtures'
        with tempfile.TemporaryDirectory(dir='artifacts') as tmp:
            p=Path(tmp);saved=[['prompt','16454048'],['run','31219']]
            (p/'identity.json').write_text(json.dumps(saved))
            (p/'bound_identity_pixels.png').write_bytes((fixtures/'resume_badge_bound.png').read_bytes())
            codec=cv2.imread(str(fixtures/'resume_badge_codec.png'))
            image=np.full((120,600,3),255,np.uint8);image[30:30+codec.shape[0],100:100+codec.shape[1]]=codec
            flow=ConversationAuto.__new__(ConversationAuto);flow.resume_source=p;flow.status=Mock()
            observed=(('prompt','16454848'),('run','31219'))
            self.assertEqual(flow.pin_saved_identity_pixels(image,observed),tuple(map(tuple,saved)))
            self.assertIn('same_bound_badge_pixels',flow.resume_identity_pixel_evidence['basis'])
            changed=image.copy();changed[39:47,207:210]=0
            self.assertEqual(flow.pin_saved_identity_pixels(changed,observed),observed)
            (p/'bound_identity_pixels.png').unlink()
            self.assertEqual(flow.pin_saved_identity_pixels(image,observed),observed)

