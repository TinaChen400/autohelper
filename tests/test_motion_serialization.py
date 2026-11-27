import random,threading,unittest
from unittest.mock import Mock,patch
from human_mouse import HumanMouse,Cancelled


class MotionSerializationTests(unittest.TestCase):
    def mouse(self):
        mouse=HumanMouse.__new__(HumanMouse)
        mouse.hwnd=1;mouse.geometry=(0,0,1000,800);mouse.expected=(20,20)
        mouse.rng=random.Random(2);mouse.gaze_lock=threading.RLock()
        mouse.event=Mock();mouse.event.wait.return_value=False
        mouse.check=Mock(return_value=False)
        return mouse

    def test_background_glide_cannot_race_an_active_move(self):
        mouse=self.mouse();entered=threading.Event();release=threading.Event();positions=[];errors=[]
        def position(*point):
            positions.append(point)
            if len(positions)==1:entered.set();release.wait(2)
            return True
        def run():
            try:mouse.move((600,400),(800,1000,3))
            except Exception as error:errors.append(error)
        api=Mock();api.SetCursorPos.side_effect=position
        with patch('human_mouse.u',api):
            worker=threading.Thread(target=run);worker.start()
            try:
                self.assertTrue(entered.wait(2))
                self.assertFalse(mouse.observation_glide((500,300),(800,1000,3)))
                api.GetForegroundWindow.assert_not_called()
            finally:release.set();worker.join(2)
        self.assertFalse(worker.is_alive());self.assertEqual(errors,[])
        self.assertEqual(positions[-1],(600,400));self.assertFalse(mouse.action_motion_active)
        self.assertGreater(mouse.check.call_count,20)

    def test_cancel_releases_motion_ownership(self):
        mouse=self.mouse();mouse.check.side_effect=Cancelled('stopped')
        with patch('human_mouse.u.SetCursorPos') as move:
            with self.assertRaises(Cancelled):mouse.move((600,400),(800,1000,3))
        move.assert_not_called();self.assertFalse(mouse.action_motion_active)
        self.assertTrue(mouse.gaze_lock.acquire(blocking=False));mouse.gaze_lock.release()
