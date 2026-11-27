import hashlib,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from conversation_auto import ConversationAuto
from conversation_rationale import localized_reason


class ParallelReplayTests(unittest.TestCase):
    def test_real_word_prosody_comment_identifies_actual_word_and_preserves_choice(self):
        from conversation_rationale import phrase_reason
        source=Path(__file__).resolve().parents[1]/'artifacts/conversation_auto/20261112_175544_991162'
        result=json.loads((source/'conversation_review.json').read_text(encoding='utf-8'))
        text=phrase_reason(source,result,{'overall':'B'})
        self.assertIn('"worse" a gentler lift',text)
        self.assertIn('trade back before this gets worse?',text)
        self.assertNotIn('human',text)
        self.assertIsNone(phrase_reason(source,result,{'overall':'A'}))
        result['audio_sha256']['A']='different'
        self.assertIsNone(phrase_reason(source,result,{'overall':'B'}))

    def test_saved_real_audio_supports_only_the_located_break_not_invented_quotes(self):
        source=Path(__file__).resolve().parents[1]/'artifacts/conversation_auto/20261112_171758_159505'
        result=json.loads((source/'conversation_review.json').read_text(encoding='utf-8'))
        text=localized_reason(source,result,{'overall':'A'})
        self.assertIn('0.8-second break',text)
        saved=json.loads((source/'rationale_local_evidence.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['audio_sha256'],result['audio_sha256'])
        self.assertGreaterEqual(saved['longest_internal_vad_gap']['B'][0]-.35,
                                saved['longest_internal_vad_gap']['A'][0])
        self.assertNotIn('turn',text.lower())

    def test_optional_replay_runs_before_form_scroll_and_model_remains_independent(self):
        flow=object.__new__(ConversationAuto)
        flow.background_listening=True;flow.replay_interrupted=False
        flow.replay_driver=SimpleNamespace(pending=True)
        flow.mouse=SimpleNamespace(context_wait_seconds=40)
        flow._analysis_tick=Mock()
        flow.load_judgment_replay_plan=Mock()
        flow.model_wait_motion=Mock()
        with patch('conversation_form_prefetch.prepare') as prepare:
            flow.analysis_tick();flow._analysis_tick.assert_called_once();prepare.assert_not_called()
            flow.model_wait_motion.assert_not_called()
            self.assertEqual(flow.mouse.context_wait_seconds,40)
            flow.replay_driver.pending=False
            flow.analysis_tick();prepare.assert_called_once()
            flow.model_wait_motion.assert_called_once()

    def test_ready_result_stops_owned_replay_instead_of_dropping_active_state(self):
        flow=object.__new__(ConversationAuto);flow.background_listening=True
        flow.replay_interrupted=False;flow.verify_replay_identity=Mock()
        flow.mouse=SimpleNamespace(context_wait_seconds=40)
        flow.replay_driver=SimpleNamespace(queue=[1],active=object(),stop=Mock(),progress=Mock())
        flow.status=Mock();flow.finish_replays(0)
        flow.replay_driver.stop.assert_called_once();self.assertEqual(flow.replay_driver.queue,[])
        flow.verify_replay_identity.assert_not_called()

    def test_optional_pause_failure_never_blocks_ready_results(self):
        flow=object.__new__(ConversationAuto);flow.background_listening=True;flow.replay_interrupted=False
        flow.mouse=SimpleNamespace(context_wait_seconds=40);flow.status=Mock()
        flow.replay_driver=SimpleNamespace(queue=[1],active=object(),
            stop=Mock(side_effect=AssertionError('slow stop must not run')),
            stop_fast=Mock(side_effect=RuntimeError('unknown optional player state')),progress=Mock())
        flow.finish_replays(0)
        self.assertIsNone(flow.replay_driver.active);self.assertEqual(flow.replay_driver.queue,[])
        self.assertEqual(flow.mouse.context_wait_seconds,40)

    def test_local_reason_requires_matching_hashes_and_actual_located_gap(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            for n in 'AB':(folder/(n+'.wav')).write_bytes(n.encode())
            hashes={n:hashlib.sha256(n.encode()).hexdigest() for n in 'AB'}
            segment={'start':1.,'end':8.,'text':'This is the same sufficiently long passage in each recording.'}
            result={'audio_sha256':hashes,'judgments':{'overall':{'reason':'consistent_local_evidence_review',
                'evidence':['A has fewer internal gaps.']}},'acoustic_evidence':{'audio_sha256':hashes,
                'conversation_context':{n:{'transcription':{'segments':[segment]}} for n in 'AB'},
                'acoustic_observations':{n:{'speech_activity':{'regions':[{'start':1,'end':3},
                    {'start':3.1 if n=='A' else 4,'end':8}]}} for n in 'AB'}}}
            text=localized_reason(folder,result,{'overall':'A'})
            self.assertIn('1.0-second break',text);self.assertNotIn(segment['text'],text)
            (folder/'B.wav').write_bytes(b'changed')
            self.assertIsNone(localized_reason(folder,result,{'overall':'A'}))

if __name__=='__main__':unittest.main()
