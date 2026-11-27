"""A fully played bad response may contain legitimate silence at its end."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import wave

import numpy as np

from audio_lab.segment_session import segment, terminal_audio_end
from tests.test_observed_segments import capture, ROOT


def rewrite_audio(folder, transform):
    path=folder/'whole.wav'
    with wave.open(str(path),'rb') as audio:
        rate=audio.getframerate()
        data=np.frombuffer(audio.readframes(audio.getnframes()),dtype='<i2').copy()
    data=transform(data,rate)
    with wave.open(str(path),'wb') as audio:
        audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(rate)
        audio.writeframes(data.tobytes())


class TerminalSilenceTests(unittest.TestCase):
    def test_real_poor_b_is_not_rated_both_good_after_complete_capture(self):
        from audio_lab.decision_engine import quality_candidate
        case=json.loads((ROOT/'tests/fixtures/poor_b_45_seconds_quality.json').read_text(encoding='utf-8'))
        evidence=case['evidence']
        judgment,severity=quality_candidate(evidence['scores'],evidence['audio_metrics'])
        self.assertEqual(judgment['judgment'],case['expected_quality'])
        self.assertGreater(severity['B'],severity['A'])

    def test_complete_bad_response_keeps_its_full_duration_including_final_silence(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            folder=Path(temporary)
            capture(folder,('Input','A','B'),(6,4,12))
            def quiet_tail(data,rate):
                data[round((1+6+.12+4+.12+9)*rate):]=0
                return data
            rewrite_audio(folder,quiet_tail)
            hashes={name:sha256((folder/name).read_bytes()).hexdigest()
                    for name in ('whole.wav','timeline.jsonl')}
            result=segment(folder)
            begin,end=result['bounds_seconds']['B']
            self.assertAlmostEqual(end-begin,12,places=3)
            with wave.open(str(folder/'B.wav'),'rb') as audio:
                tail=np.frombuffer(audio.readframes(audio.getnframes()),dtype='<i2')
                self.assertTrue(np.all(tail[-2*audio.getframerate():]==0))
            self.assertEqual(hashes,{name:sha256((folder/name).read_bytes()).hexdigest()
                                     for name in hashes})

    def test_visual_completion_cannot_replace_missing_pcm(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
            folder=Path(temporary);capture(folder,('Input','A','B'),(6,4,12))
            def truncated(data,rate):
                stop=round((1+6+.12+4+.12+10)*rate)
                data[stop-rate:]=0
                return data[:stop]
            rewrite_audio(folder,truncated)
            with self.assertRaisesRegex(ValueError,'录音未覆盖完整时长'):segment(folder)
            self.assertFalse((folder/'clip_manifest.json').exists())

    def test_early_silence_without_independent_complete_play_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'末尾证据不足'):
            terminal_audio_end([(9,14)],14,0,12,complete=False)

    def test_observed_end_still_requires_recorded_quiet_tail(self):
        with self.assertRaisesRegex(ValueError,'末尾证据不足'):
            terminal_audio_end([(0,.5),(8,8.2)],14,1,12,complete=True)

    def test_actual_45_second_bad_response_and_retry_pass_without_raw_edits(self):
        source=ROOT/'audio_lab/sessions/integrated_session_20261014_204745_113105'
        if not (source/'whole.wav').exists():self.skipTest('local incident unavailable')
        for captured in (source,source/'recovery_attempts/failed_1'):
            with self.subTest(attempt=captured.name),tempfile.TemporaryDirectory(dir=ROOT/'artifacts') as temporary:
                folder=Path(temporary)
                for name in ('whole.wav','timeline.jsonl'):shutil.copy2(captured/name,folder/name)
                shutil.copy2(source/'session.json',folder/'session.json')
                hashes={name:sha256((folder/name).read_bytes()).hexdigest()
                        for name in ('whole.wav','timeline.jsonl')}
                result=segment(folder)
                begin,end=result['bounds_seconds']['B']
                self.assertAlmostEqual(end-begin,45,places=3)
                self.assertEqual(hashes,{name:sha256((folder/name).read_bytes()).hexdigest()
                                         for name in hashes})


if __name__=='__main__':unittest.main()
