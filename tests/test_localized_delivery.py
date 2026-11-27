import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np

from audio_lab.localized_delivery import compare_local,digest,VERSION
from localized_justification import load_localized_evidence


class LocalizedAudioTests(unittest.TestCase):
    def pair(self):
        def tone(seconds):
            return (.08*np.sin(2*np.pi*180*np.arange(round(seconds*16000))/16000)).astype('float32')
        a=tone(2.9);a[13600:26400]=0
        b=tone(2.1)
        def words(times):
            return [{'text':word,'start':start,'end':end,'probability':.99}
                    for word,(start,end) in zip(('The','quick','brown','fox.'),times)]
        alignment={'A':{'words':words(((.1,.4),(.4,.8),(.8,2.3),(2.3,2.7)))},
                   'B':{'words':words(((.1,.4),(.4,.8),(.8,1.5),(1.5,1.9)))}}
        activity={'A':{'regions':[{'start':.1,'end':.85},{'start':1.65,'end':2.7}]},
                  'B':{'regions':[{'start':.1,'end':1.9}]}}
        return {'A':a,'B':b},alignment,activity,'The quick brown fox.'

    def test_real_pcm_gap_is_localized_even_when_word_alignment_absorbs_it(self):
        result=compare_local(*self.pair())
        self.assertEqual(result['state'],'supported')
        row=result['observations'][0]
        self.assertEqual(row['more_continuous'],'B')
        self.assertEqual(row['phrase'],'The quick brown fox.')
        self.assertAlmostEqual(row['pause']['seconds'],.8,places=2)
        self.assertGreaterEqual(row['pause']['start'],.85)
        self.assertLessEqual(row['pause']['end'],1.65)

    def test_reversing_audio_and_alignment_reverses_preference(self):
        audio,alignment,activity,target=self.pair()
        def reverse(items):return {'A':items['B'],'B':items['A']}
        result=compare_local(reverse(audio),reverse(alignment),reverse(activity),target)
        self.assertEqual(result['observations'][0]['more_continuous'],'A')

    def test_ocr_split_words_do_not_discard_exact_character_match(self):
        audio,alignment,activity,target=self.pair()
        self.assertEqual(compare_local(audio,alignment,activity,'The qui ck br own fox.')['state'],'supported')

    def test_small_asr_difference_does_not_discard_other_matched_phrases(self):
        audio,alignment,activity,target=self.pair()
        alignment['B']['words'].insert(0,{'text':'Well,','start':0.,'end':.05,'probability':.99})
        result=compare_local(audio,alignment,activity,target)
        self.assertEqual(result['state'],'supported')
        self.assertEqual(result['matched_word_count'],4)

    def test_one_ocr_typo_elsewhere_does_not_discard_verified_phrase(self):
        audio,alignment,activity,target=self.pair()
        # Keep the observed phrase exact, with a one-character OCR error in a
        # later word. That later word may not be quoted as acoustic evidence.
        for name in ('A','B'):
            end=alignment[name]['words'][-1]['end']
            audio[name]=np.pad(audio[name],(0,16000))
            alignment[name]['words'].append({'text':'afterwards','start':end+.05,'end':end+.5,'probability':.99})
        result=compare_local(audio,alignment,activity,'The quick brown fox. afterwbrds')
        self.assertEqual(result['state'],'supported')
        self.assertNotIn('afterwards',result['observations'][0]['phrase'])

    def test_ocr_typo_in_candidate_phrase_does_not_become_word_evidence(self):
        audio,alignment,activity,target=self.pair()
        result=compare_local(audio,alignment,activity,'The quick brbwn fox.')
        self.assertNotEqual(result['state'],'supported')

    def test_identical_recordings_do_not_invent_word_issues(self):
        audio,alignment,activity,target=self.pair()
        result=compare_local({n:audio['B'] for n in ('A','B')},
            {n:alignment['B'] for n in ('A','B')},{n:activity['B'] for n in ('A','B')},target)
        self.assertEqual(result['state'],'needs_review');self.assertFalse(result['observations'])

    def test_vad_gap_without_low_energy_is_rejected(self):
        audio,alignment,activity,target=self.pair()
        audio['A'][13600:26400]=.06
        self.assertFalse(compare_local(audio,alignment,activity,target)['observations'])

    def test_punctuation_in_target_or_transcript_is_not_a_defect(self):
        for source in ('target','asr'):
            audio,alignment,activity,target=self.pair()
            if source=='target':target='The quick, brown fox.'
            else:alignment['A']['words'][1]['text']='quick,'
            self.assertFalse(compare_local(audio,alignment,activity,target)['observations'])

    def test_uncertain_words_or_mismatched_transcript_do_not_localize(self):
        for change in ('low_confidence','missing_word','bad_timestamp'):
            audio,alignment,activity,target=self.pair()
            if change=='low_confidence':alignment['A']['words'][1]['probability']=.1
            if change=='missing_word':alignment['A']['words'].pop()
            if change=='bad_timestamp':alignment['A']['words'][1]['end']=float('nan')
            self.assertEqual(compare_local(audio,alignment,activity,target)['state'],'needs_review')


class BoundEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name)
        for name in ('A','B'):(self.folder/f'{name}.wav').write_bytes(name.encode())
        (self.folder/'task_context.json').write_text(json.dumps({'target_text':'The quick brown fox.'}))
        self.report={'version':VERSION,'state':'needs_review','reason':'no_clear_localized_difference',
            'audio_sha256':{n:digest(self.folder/f'{n}.wav') for n in ('A','B')},
            'implementation_sha256':digest(Path(__file__).resolve().parents[1]/'audio_lab/localized_delivery.py'),
            'target_text':'The quick brown fox.','observations':[]}
        self.flow=SimpleNamespace(audio_folder=self.folder,comparison_record=Mock(),status=Mock(),event=Mock())

    def save(self):
        (self.folder/'localized_delivery.json').write_text(json.dumps(self.report))

    def test_current_bound_report_is_used_without_repeating_inference(self):
        self.save()
        with patch('localized_justification.subprocess.Popen') as launch:
            result=load_localized_evidence(self.flow)
        self.assertEqual(result,self.report);launch.assert_not_called()

    def test_other_audio_text_or_version_is_never_used(self):
        for field in ('audio_sha256','target_text','implementation_sha256'):
            with self.subTest(field=field):
                report=copy.deepcopy(self.report);report[field]='stale'
                (self.folder/'localized_delivery.json').write_text(json.dumps(report))
                self.flow.localized_review_attempt=None
                with patch('localized_justification.subprocess.Popen') as launch,patch('model_process.wait_for_model'):
                    with self.assertRaises(ValueError):load_localized_evidence(self.flow)
                    self.assertEqual(launch.call_count,1)
                    with self.assertRaises(ValueError):load_localized_evidence(self.flow)
                    self.assertEqual(launch.call_count,1)

    def test_missing_audio_never_uses_saved_observations(self):
        self.save();(self.folder/'A.wav').unlink()
        with patch('localized_justification.subprocess.Popen') as launch,self.assertRaises(ValueError):
            load_localized_evidence(self.flow)
        launch.assert_not_called()

    def test_optional_local_review_does_not_launch_model_when_missing(self):
        with patch('localized_justification.subprocess.Popen') as launch,self.assertRaises(ValueError):
            load_localized_evidence(self.flow,allow_inference=False)
        launch.assert_not_called()


class JustificationUiTests(unittest.TestCase):
    def test_missing_reason_is_displayed_as_review_instead_of_waiting_for_next_question(self):
        from integrated_app import IntegratedApp
        app=object.__new__(IntegratedApp)
        flow=SimpleNamespace(justification_review_reason='正文词语对齐未通过，理由尚未填写。')
        with patch('compact_ui.show_health_alert') as show:
            app.update_health_alert(True,flow)
        alert=show.call_args.args[1]
        self.assertEqual(alert['title'],'理由未填写 · 等待复核')
        self.assertEqual(alert['detail'],flow.justification_review_reason)
        self.assertIn('尚未确认提交',alert['action'])


if __name__=='__main__':unittest.main()
