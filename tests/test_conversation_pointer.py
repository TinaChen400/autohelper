import unittest
import math
import numpy as np
from conversation_pointer import nearby_clear_point, playback_ready_point


class ConversationPointerTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((600, 1000, 3), 255, dtype=np.uint8)
        self.player = {'header': (100, 100, 700, 25), 'button': (100, 220, 80, 30)}

    def test_playback_pointer_stays_near_control_and_off_waveform(self):
        point = nearby_clear_point(self.image, self.player)
        self.assertIsNotNone(point)
        self.assertLess(math.dist(point, (140, 235)), 120)
        self.assertGreaterEqual(point[1] - 3, 256)

    def test_no_blank_space_does_not_trigger_arbitrary_move(self):
        self.assertIsNone(nearby_clear_point(np.zeros_like(self.image), self.player))

    def test_seek_approaches_play_directly(self):
        self.assertEqual(playback_ready_point(self.image, self.player), (140, 253))
