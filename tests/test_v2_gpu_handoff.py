import json,tempfile,threading,time,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from v2_gpu_handoff import text_window,foreground_tick

class HandoffTests(unittest.TestCase):
    def test_live_worker_waits_for_owned_ocr_close_and_keeps_it_closed_until_done(self):
        identity={'prompt':'12345678','run':'12345'}
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root);(folder/'v2_live_gpu_handoff.json').write_text(json.dumps({'identity':identity}))
            entered=threading.Event();release=threading.Event();errors=[]
            def worker():
                try:
                    with text_window(folder,identity):entered.set();release.wait(2)
                except Exception as exc:errors.append(exc)
            thread=threading.Thread(target=worker);thread.start()
            deadline=time.monotonic()+2
            while not (folder/'v2_text_gpu_request.json').exists() and time.monotonic()<deadline:time.sleep(.01)
            flow=SimpleNamespace(folder=folder,identity=identity,detector=SimpleNamespace(ocr=Mock()),
                mouse=Mock(),log=Mock(),status=Mock(),replay_driver=None)
            self.assertFalse(entered.is_set());self.assertTrue(foreground_tick(flow))
            self.assertTrue(entered.wait(1));self.assertTrue(foreground_tick(flow))
            flow.detector.ocr.close.assert_called_once()
            release.set();thread.join(2);self.assertFalse(thread.is_alive());self.assertEqual(errors,[])
            self.assertFalse(foreground_tick(flow))

    def test_other_question_request_never_closes_ocr(self):
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root);(folder/'v2_text_gpu_request.json').write_text(json.dumps({'identity':{'prompt':'wrong'},'token':'old'}))
            flow=SimpleNamespace(folder=folder,identity={'prompt':'current'},detector=SimpleNamespace(ocr=Mock()))
            self.assertFalse(foreground_tick(flow));flow.detector.ocr.close.assert_not_called()
