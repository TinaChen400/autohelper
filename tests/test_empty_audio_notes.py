import copy,json,shutil,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from audio_lab.overall_delivery_review import current_sources,EmptyAudioNotes,complete_cached
from audio_lab.audio_note_repair import repair_empty_notes
from audio_lab.direct_delivery_notes import describe_window

class EmptyAudioNoteTests(unittest.TestCase):
    source=Path(__file__).parent/'fixtures/nov28_empty_audio_note'
    def fake_runtime(self,reviewer):
        return patch.dict('sys.modules',{'audio_lab.gemma_audio_probe':SimpleNamespace(
            Reviewer=Mock(return_value=reviewer),chunks=lambda *a,**kw:[(81.,92.2,range(179200))]),
            'torch':SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False))})

    def setup_case(self,folder):
        for n in ('A.wav','B.wav','identity.json','conversation_review.json','direct_audio_sections.json'):
            shutil.copy2(self.source/n,folder/n)
        return json.loads((folder/'conversation_review.json').read_text(encoding='utf-8'))
    def test_real_failure_is_empty_tail_not_a_gap_and_repairs_only_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.setup_case(folder);original=copy.deepcopy(result)
            with self.assertRaises(EmptyAudioNotes) as failure:current_sources(folder,result)
            self.assertEqual(failure.exception.windows,[('A',3,81.0,92.2)])
            reviewer=Mock(model=SimpleNamespace(device='cuda:0'))
            reviewer.describe.return_value='Mock audio observation for retry path testing.'
            with self.fake_runtime(reviewer):
                repaired=repair_empty_notes(folder,result)
            self.assertEqual(reviewer.describe.call_count,1)
            self.assertEqual(len(reviewer.describe.call_args.args[0]),179200)
            for n in 'AB':
                for index,row in enumerate(original['audio_notes'][n]):
                    if (n,index)!=('A',3):self.assertEqual(row,repaired['audio_notes'][n][index])
            self.assertEqual(original['audio_sha256'],repaired['audio_sha256'])
            current_sources(folder,repaired)
            self.assertEqual(json.loads((folder/'before_empty_note_repair/conversation_review.json').read_text(encoding='utf-8')),original)
    def test_still_empty_retry_is_bounded_and_original_files_remain(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.setup_case(folder)
            before={n:(folder/n).read_bytes() for n in ('direct_audio_sections.json','conversation_review.json')}
            reviewer=Mock(model=SimpleNamespace(device='cuda:0'));reviewer.describe.side_effect=['','  ']
            with self.fake_runtime(reviewer),self.assertRaisesRegex(RuntimeError,'empty after two attempts'):
                repair_empty_notes(folder,result)
            self.assertEqual(reviewer.describe.call_count,2)
            for n,data in before.items():self.assertEqual((folder/n).read_bytes(),data)
    def test_bad_audio_binding_cannot_trigger_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.setup_case(folder);result['audio_sha256']['A']='bad'
            with self.fake_runtime(Mock()),self.assertRaisesRegex(ValueError,'哈希'):
                repair_empty_notes(folder,result)
    def test_a_real_coverage_gap_is_not_treated_as_an_empty_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.setup_case(folder)
            result['audio_notes']['A'][1]['start']=28.
            (folder/'direct_audio_sections.json').write_text(json.dumps(result['audio_notes']))
            with self.fake_runtime(Mock()),self.assertRaisesRegex(ValueError,'不连续'):
                repair_empty_notes(folder,result)

    def test_new_empty_output_is_retried_before_becoming_a_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            reviewer=Mock();reviewer.describe.side_effect=['','Actual nonempty test response']
            text=describe_window(reviewer,[], 'unchanged prompt',device='cuda',folder=Path(tmp),name='A',start=81.,end=92.2)
            self.assertEqual(text,'Actual nonempty test response')
            self.assertEqual(reviewer.describe.call_count,2)
            self.assertIn('same audio again',reviewer.describe.call_args.args[1])
    def test_completion_repairs_notes_before_text_reasoning(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.setup_case(folder)
            with patch('audio_lab.audio_note_repair.repair_empty_notes',return_value=result) as repair,patch('audio_lab.overall_delivery_review.finalize',return_value={'done':True}) as finalize:
                self.assertEqual(complete_cached(folder,'cpu'),{'done':True})
            repair.assert_called_once();finalize.assert_called_once()
