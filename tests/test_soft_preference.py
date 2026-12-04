"""An explicit low-confidence policy never claims AB/BA agreement."""
import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch
from tests import test_overall_delivery_bridge as bridge
from audio_lab.soft_preference import candidate,load,apply,resolve,PROTOCOL


class SoftPreferenceTests(unittest.TestCase):
    def test_nov28_pitch_wording_actual_drafts_keep_choice_and_evidence(self):
        import shutil
        fixture=Path(__file__).parent/'fixtures/nov28_pitch_wording_stop'
        for name in ('soft_preference_attempt.json','soft_preference_wording_repair.json','soft_preference_final_wording_repair.json'):
            with self.subTest(draft=name),tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)
                for n in ('A.wav','B.wav','identity.json','conversation_review.json','direct_audio_sections.json'):
                    shutil.copy2(fixture/n,folder/n)
                read=lambda n:json.loads((fixture/n).read_text(encoding='utf-8'))
                result=read('conversation_review.json');first=read('soft_preference_attempt.json')['candidate']
                if name!='soft_preference_attempt.json':first['text']=read(name)['text']
                original=copy.deepcopy(first)
                call=Mock(return_value={'message':{'content':json.dumps(first)}})
                row=resolve(folder,result,call=call)
                self.assertEqual(row['state'],'ready',row)
                self.assertEqual(row['choice'],original['choice'])
                self.assertEqual(row['evidence'],original['evidence'])
                self.assertEqual(row['text'],original['text'].replace('pitch variation','changes in pitch'))
                self.assertEqual(call.call_count,1)
                self.assertIsNotNone(load(folder,apply(result,row),row))

    def test_pitch_wording_preserves_negation_quantity_and_observation(self):
        from rationale_voice import plain_words
        for old,new in [('no pitch variation','no change in pitch'),
                        ('little pitch variation','little change in pitch'),
                        ('not much pitch variation','not much change in pitch'),
                        ('without pitch variation','without changes in pitch')]:
            self.assertEqual(plain_words(old),new)

    def test_nov28_original_draft_passes_equivalent_phrase_repair_without_new_claims(self):
        import shutil
        fixture=Path(__file__).parent/'fixtures/nov28_fixed_reason_wording'
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for name in ('A.wav','B.wav','identity.json','conversation_review.json','direct_audio_sections.json'):
                shutil.copy2(fixture/name,folder/name)
            result=json.loads((folder/'conversation_review.json').read_text(encoding='utf-8'))
            first=json.loads((fixture/'soft_preference_attempt.json').read_text(encoding='utf-8'))['candidate']
            call=Mock(return_value={'message':{'content':json.dumps(first)}})
            row=resolve(folder,result,call=call)
            self.assertEqual(row['state'],'ready',row)
            self.assertEqual(row['choice'],first['choice'])
            self.assertEqual(row['evidence'],first['evidence'])
            expected=first['text'].replace('delivery','speech').replace('confrontational tone','tone of an argument')
            self.assertEqual(row['text'],expected)
            self.assertEqual(call.call_count,1)
            from rationale_voice import plain_words
            self.assertEqual(plain_words('A does not have a very confrontational tone.'),
                             'A does not have a very confrontational tone.')

    def test_nov28_real_formal_word_and_overlong_fallback_get_fixed_choice_repair(self):
        import shutil
        fixture=Path(__file__).parent/'fixtures/nov28_fixed_reason_wording'
        for accepted in (True,False):
            with self.subTest(accepted=accepted),tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)
                for name in ('A.wav','B.wav','identity.json','conversation_review.json','direct_audio_sections.json'):
                    shutil.copy2(fixture/name,folder/name)
                read=lambda name:json.loads((fixture/name).read_text(encoding='utf-8'))
                result=read('conversation_review.json');first=read('soft_preference_attempt.json')['candidate']
                second=read('soft_preference_wording_repair.json')
                # Force both generated drafts to fail even after the safe phrase repair.
                first['text']+=' This is engaging.'
                second['text']+=' This is engaging.'
                final="I lean toward B for its rising pitch in the question; A has an accusatory tone." if accepted else second['text']
                call=Mock(side_effect=[{'message':{'content':json.dumps(first)}},
                    {'message':{'content':json.dumps({'text':second['text']})}},
                    {'message':{'content':json.dumps({'text':final})}}])
                row=resolve(folder,result,call=call)
                self.assertEqual(call.call_count,3)
                audit=json.loads((folder/'soft_preference_final_wording_repair.json').read_text(encoding='utf-8'))
                self.assertEqual(audit['fixed_choice'],first['choice'])
                self.assertEqual(audit['evidence'],first['evidence'])
                self.assertFalse(audit['audio_reanalysis'])
                self.assertTrue(any(x['characters']>180 for x in audit['rejected_reasons']))
                if accepted:
                    self.assertEqual(row['state'],'ready',row)
                    self.assertEqual(row['choice'],first['choice'])
                    self.assertEqual(row['evidence'],first['evidence'])
                    self.assertEqual(row['text'],final)
                    self.assertIsNotNone(load(folder,apply(result,row),row))
                else:
                    self.assertEqual(row['state'],'unresolved')
                    self.assertEqual(row['failure_kind'],'wording_validation')

    def test_nov27_real_draft_only_needs_ascii_apostrophe_not_new_listening_claims(self):
        import shutil
        source=Path(__file__).resolve().parents[1]/'artifacts/conversation_auto/20261127_222916_214479'
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for name in ('A.wav','B.wav','identity.json','conversation_review.json','direct_audio_sections.json'):
                shutil.copyfile(source/name,folder/name)
            result=json.loads((folder/'conversation_review.json').read_text(encoding='utf-8'))
            first=json.loads((source/'soft_preference_attempt.json').read_text(encoding='utf-8'))['candidate']
            call=Mock(return_value={'message':{'content':json.dumps(first)}})
            with patch('audio_lab.soft_preference.wording_context',return_value=[first['text'].replace('\u2019',"'")]*3):
                row=resolve(folder,result,call=call)
            self.assertEqual(row['state'],'ready',row)
            self.assertEqual(row['choice'],first['choice'])
            self.assertEqual(row['evidence'],first['evidence'])
            self.assertEqual(row['text'],first['text'].replace('\u2019',"'"))
            self.assertNotIn('too self-deprecating',row['text'])
            self.assertEqual(call.call_count,1)
            self.assertIsNotNone(load(folder,apply(result,row),row))

    def test_typography_normalization_preserves_negation_and_unknown_letters(self):
        from rationale_voice import plain_words
        self.assertEqual(plain_words('A isn\u2019t rushed; B\u2019s pauses are brief.'),"A isn't rushed; B's pauses are brief.")
        self.assertIn('\u00e9',plain_words('A says caf\u00e9.')) # No lossy ASCII deletion.

    def test_nov25_formal_word_stop_and_long_fallback(self):
        import shutil
        fixture=Path(__file__).parent/'fixtures/nov25_incredulous_wording_stop'
        for force_fallback in (False,True):
            with self.subTest(force_fallback=force_fallback),tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)
                for path in fixture.iterdir():
                    if path.suffix in ('.json','.wav'):shutil.copy2(path,folder/path.name)
                read=lambda name:json.loads((folder/name).read_text(encoding='utf-8'))
                result=read('conversation_review.json')
                first=read('soft_preference_attempt.json')['candidate']
                original=copy.deepcopy(first)
                if force_fallback:first['text']='A is more engaging and comfortable than B, so I prefer A.'
                call=Mock(side_effect=[{'message':{'content':json.dumps(first)}},
                    {'message':{'content':json.dumps({'text':first['text']})}}])
                row=resolve(folder,result,call=call)
                self.assertEqual(row['state'],'ready',row)
                self.assertEqual(row['choice'],original['choice'])
                self.assertEqual(row['evidence'],original['evidence'])
                self.assertNotIn('incredulous',row['text'])
                self.assertNotIn('delivery',row['text'])
                self.assertLessEqual(len(row['text']),180)
                self.assertIsNotNone(load(folder,apply(result,row),row))
                self.assertEqual(call.call_count,2 if force_fallback else 1)

    def test_both_bad_wording_failure_retries_without_changing_vote(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.fixture(folder)
            notes={n:[{'start':0,'end':4,'text':text}] for n,text in (
                ('A','Abrupt pauses break up the thought.'),
                ('B','Uneven speech pacing breaks up the reply.'))}
            (folder/'direct_audio_sections.json').write_text(json.dumps(notes))
            result['audio_notes']=notes
            first={'choice':'Both Bad','evidence':{n:{'fact_id':0} for n in 'AB'},
                   'text':'Both have poor prosody, with abrupt pauses and uneven pacing.'}
            final='A has abrupt pauses that break up the thought; B has uneven pacing that breaks up the reply.'
            call=Mock(side_effect=[{'message':{'content':json.dumps(first)}},
                                  {'message':{'content':json.dumps({'text':final})}}])
            row=resolve(folder,result,call=call)
            self.assertEqual(row['state'],'ready',row)
            self.assertEqual(row['choice'],'Both Bad')
            self.assertEqual(row['evidence'],first['evidence'])
            self.assertEqual(row['text'],final)
            self.assertEqual(call.call_count,2)

    def test_restored_authorized_question_skips_phrase_audio_review(self):
        from audio_lab.overall_delivery_review import complete_cached
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.fixture(folder)
            (folder/'conversation_review.json').write_text(json.dumps(result),encoding='utf-8')
            with patch('audio_lab.overall_delivery_review.finalize',return_value=result) as finish, \
                    patch('audio_lab.overall_delivery_review.request') as request:
                self.assertEqual(complete_cached(folder),result)
            finish.assert_called_once_with(folder,result)
            request.assert_not_called()

    def test_nov25_saved_audio_candidate_repairs_citation_without_rejudging(self):
        import shutil
        fixture=Path(__file__).parent/'fixtures/nov25_invalid_soft_fact'
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for path in fixture.iterdir():
                if path.suffix in ('.json','.wav'):shutil.copy2(path,folder/path.name)
            result=json.loads((folder/'conversation_review.json').read_text(encoding='utf-8'))
            original=json.loads((folder/'soft_preference_attempt.json').read_text(encoding='utf-8'))['candidate']
            call=Mock(return_value={'message':{'content':json.dumps(original)}})
            row=resolve(folder,result,call=call)
            self.assertEqual(row['state'],'ready',row)
            self.assertEqual(row['choice'],original['choice'])
            self.assertEqual(row['text'],original['text'])
            self.assertEqual(row['evidence']['B']['fact_id'],2)
            self.assertEqual(call.call_count,1)
            schema=call.call_args.args[1]['format']
            self.assertEqual(schema['properties']['evidence']['properties']['B']['properties']['fact_id']['enum'],[0,1,2])
            revised=apply(result,row)
            self.assertIsNotNone(load(folder,revised,row))

    def test_citation_repair_does_not_guess_ambiguous_or_missing_evidence(self):
        from audio_lab.soft_preference import bind_fact_ids
        row={'choice':'A','text':'A has natural speech and smooth pauses.',
             'evidence':{n:{'fact_id':-1} for n in 'AB'}}
        packet={'recordings':{n:{'facts':[{'id':0,'text':'natural speech with pauses'},
            {'id':1,'text':'natural speech with smooth pauses'}]} for n in 'AB'}}
        self.assertEqual(bind_fact_ids(row,packet),row)

    def test_current_notes_can_support_both_good_without_forcing_a_or_b(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.fixture(folder)
            notes={'A':[{'start':0,'end':4,'text':'The speech has coherent phrases.'}],
                   'B':[{'start':0,'end':4,'text':'The speech has smooth phrasing.'}]}
            (folder/'direct_audio_sections.json').write_text(json.dumps(notes))
            result['audio_notes']=notes
            call=Mock(return_value={'message':{'content':json.dumps({'choice':'Both Good',
                'evidence':{n:{'fact_id':0} for n in 'AB'},
                'text':'Both have coherent, smooth phrasing, so the chat is easy to follow in either one.'})}})
            row=resolve(folder,result,call=call)
            self.assertEqual(row['choice'],'Both Good')
            self.assertIn('Both Bad',call.call_args.args[1]['format']['properties']['choice']['enum'])

    def test_history_is_advisory_but_formal_reason_still_rejected(self):
        from audio_lab.soft_preference import fresh_plain_reason
        text='A sounds more relaxed in the reply, while B has abrupt pauses.'
        with tempfile.TemporaryDirectory() as tmp:
            with patch('audio_lab.soft_preference.wording_context',return_value=[text]):
                fresh_plain_reason(tmp,text,'A')
                audit=json.loads((Path(tmp)/'soft_preference_wording_history.json').read_text())
                self.assertTrue(audit['similar_to_recent'])
                self.assertTrue(audit['history_is_advisory'])
            with patch('audio_lab.soft_preference.wording_context',return_value=[]):
                fresh_plain_reason(tmp,text,'A')
                with self.assertRaises(ValueError):fresh_plain_reason(tmp,
                    'A has less exasperation in the reply, while B sounds abrupt.','A')

    def test_nov25_saved_history_stop_replays_without_new_model_or_vote(self):
        import shutil
        fixture=Path(__file__).parent/'fixtures/nov25_history_wording_stop'
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for path in fixture.iterdir():
                if path.suffix in ('.json','.wav'):shutil.copy2(path,folder/path.name)
            result=json.loads((folder/'conversation_review.json').read_text(encoding='utf-8'))
            original=json.loads((folder/'soft_preference_attempt.json').read_text(encoding='utf-8'))['candidate']
            recent=json.loads((folder/'recent_comments.json').read_text(encoding='utf-8'))
            call=Mock(return_value={'message':{'content':json.dumps(original)}})
            with patch('audio_lab.soft_preference.wording_context',return_value=recent):
                row=resolve(folder,result,call=call)
            self.assertEqual(row['state'],'ready',row)
            self.assertEqual(row['choice'],original['choice'])
            self.assertEqual(row['evidence'],original['evidence'])
            self.assertEqual(row['text'],original['text'])
            self.assertEqual(call.call_count,1)
            self.assertIsNotNone(load(folder,apply(result,row),row))
            audit=json.loads((folder/'soft_preference_wording_history.json').read_text())
            self.assertTrue(audit['similar_to_recent'])

    def test_wording_repair_preserves_choice_and_fact_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.fixture(folder)
            first={'choice':'A','evidence':{n:{'fact_id':0} for n in 'AB'},
                'text':'I prefer A because its coherent phrases have better prosody than the abrupt pauses in B.'}
            final="A has coherent phrases, while B has abrupt pauses that break up the thought."
            call=Mock(side_effect=[{'message':{'content':json.dumps(first)}},
                                   {'message':{'content':json.dumps({'text':final})}}])
            row=resolve(folder,result,call=call)
            self.assertEqual(row['choice'],'A');self.assertEqual(row['evidence'],first['evidence'])
            self.assertEqual(row['text'],final);self.assertEqual(call.call_count,2)

    def test_nov24_saved_failure_repair_keeps_actual_choice_and_selected_facts(self):
        fixture=json.loads((Path(__file__).parent/'fixtures/nov24_conversation_wording_failure.json').read_text(encoding='utf-8'))
        from audio_lab.overall_delivery_review import packet_for
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.fixture(folder)
            notes=fixture['direct_audio_sections.json']
            # Fixture audio durations must match the complete notes in current_sources.
            import wave
            for n in 'AB':
                with wave.open(str(folder/(n+'.wav')),'wb') as wav:
                    wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(100)
                    wav.writeframes(b'\x00\x00'*round(notes[n][-1]['end']*100))
            import hashlib
            result['audio_sha256']={n:hashlib.sha256((folder/(n+'.wav')).read_bytes()).hexdigest() for n in 'AB'}
            result['audio_notes']=notes
            result['section_coverage']={n:[{k:r[k] for k in ('start','end')} for r in notes[n]] for n in 'AB'}
            (folder/'direct_audio_sections.json').write_text(json.dumps(notes))
            first=fixture['soft_preference_attempt.json']['candidate']
            final="I prefer A's reflective, slightly amused tone; B sounds gentle and explanatory."
            call=Mock(side_effect=[{'message':{'content':json.dumps(first)}},
                                   {'message':{'content':json.dumps({'text':final})}}])
            row=resolve(folder,result,call=call)
            self.assertEqual(row['state'],'ready',row)
            self.assertEqual(row['choice'],first['choice'])
            self.assertEqual(row['evidence'],first['evidence'])
            payload=json.loads(call.call_args.args[1]['messages'][1]['content'])
            packet=packet_for(notes,{},('A','B'),result['task_profile']['scope'])
            self.assertEqual(payload['selected_audio_facts'],{n:packet['recordings'][n]['facts'][first['evidence'][n]['fact_id']] for n in 'AB'})
            self.assertIn('engaging',payload['failure'])
            call=Mock(side_effect=[{'message':{'content':json.dumps(first)}},
                {'message':{'content':json.dumps({'text':fixture['soft_preference_wording_repair.json']['text']})}}])
            fallback=resolve(folder,result,call=call)
            self.assertEqual(fallback['state'],'ready',fallback)
            self.assertEqual(fallback['choice'],first['choice'])
            self.assertEqual(fallback['evidence'],first['evidence'])
            self.assertEqual(fallback['method'],'fixed_choice_verbatim_audio_facts')
            self.assertNotIn('engaging',fallback['text'])

    def test_nov24_concrete_flat_delivery_is_not_generic_wording(self):
        from audio_lab.overall_delivery_review import concise_rationale_valid
        evidence=json.loads((Path(__file__).parent/'fixtures/nov24_concrete_delivery_failure.json').read_text(encoding='utf-8'))
        text=evidence['candidate']['text']
        self.assertTrue(concise_rationale_valid(text,evidence['candidate']['choice'],{}))
        self.assertFalse(concise_rationale_valid('A is more engaging and comfortable than B, so I prefer A.', 'A',{}))

    def passage_fixture(self,folder):
        result=self.fixture(folder)
        result['reasoning_profile']='independent_recording_rubrics'
        result['acoustic_evidence']={'state':'complete','audio_sha256':result['audio_sha256']}
        document={'state':'measured','audio_sha256':result['audio_sha256'],'observations':[{
            'id':'definition','kind':'passage_volume','phrase':'Support load is a simple idea',
            'full_passage':'Support load is a simple idea.',
            'checks':['matching_full_ASR_passage','immutable_PCM_hashes'],
            'facts':{'A':'A changes volume more through this line.','B':'B keeps volume more even.'}}]}
        (folder/'rationale_passage_review.json').write_text(json.dumps(document))
        return result

    def test_late_actual_form_replaces_legacy_tie_with_bound_slight_preference(self):
        from audio_lab.soft_preference import reconcile_late_form
        from conversation_form import overall_form_answers,apply_listening_review
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.passage_fixture(folder)
            result['judgments']['overall']['judgment']='Both Good'
            screen={'overall_only':True,'preference_scope':'spoken_delivery'}
            self.assertEqual(overall_form_answers(result,{'overall':'Both Good'},screen),{})
            call=Mock(return_value={'message':{'content':json.dumps({'choice':'A','cue_id':'definition',
                'text':"I slightly prefer A's more varied volume on 'Support load is a simple idea'; that variation appeals to me in this explanation."})}})
            revised=reconcile_late_form(folder,result,screen,authorized=True,call=call)
            self.assertEqual(revised['judgments']['overall']['judgment'],'A')
            row=revised['overall_delivery_review'];review=load(folder,revised,row)
            self.assertIsNotNone(review)
            revised,answers=apply_listening_review(revised,{},review)
            self.assertEqual(overall_form_answers(revised,answers,screen),{'overall':'A'})
            self.assertEqual(call.call_count,1)
            (folder/'A.wav').write_bytes(b'other question')
            self.assertIsNone(load(folder,revised,row))

    def test_late_review_failure_cannot_restore_coarse_both_good(self):
        from audio_lab.soft_preference import reconcile_late_form
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.passage_fixture(folder)
            result['judgments']['overall']['judgment']='Both Good'
            revised=reconcile_late_form(folder,result,{'overall_only':True},authorized=True,
                call=Mock(side_effect=TimeoutError('timeout')))
            self.assertEqual(revised['judgments']['overall']['judgment'],'Unknown')

    def fixture(self,folder):
        result=bridge.OverallDeliveryBridgeTests().fixture(folder)
        result['task_profile']['allow_low_confidence_preference']=True
        result['inference_device']='cuda'
        return result

    def row(self,folder,result):
        return candidate(folder,result,choice='A',evidence={n:{'fact_id':0} for n in 'AB'},
            text="I slightly prefer A because the coherent phrases flow better than B's abrupt pauses.")

    def test_explicitly_authorized_candidate_keeps_uncertainty_and_no_order_agreement(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.fixture(folder);row=self.row(folder,result)
            revised=apply(result,row)
            self.assertFalse(row['order_consistent']);self.assertTrue(row['low_confidence_estimate'])
            self.assertFalse(revised['validated_for_live_auto_submit'])
            self.assertEqual(revised['judgments']['overall']['uncertainty'],'low_confidence_estimate')
            self.assertIsNotNone(load(folder,revised,row))
            self.assertEqual(result['judgments']['overall']['judgment'],'Unknown')

    def test_permission_absent_still_rejects_soft_preference(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.fixture(folder)
            result['task_profile'].pop('allow_low_confidence_preference')
            with self.assertRaises(ValueError):self.row(folder,result)

    def test_invalid_fact_or_unsupported_reason_cannot_become_a_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.fixture(folder)
            for evidence,text in (({n:{'fact_id':99} for n in 'AB'},'I slightly prefer A because of the coherent phrases and abrupt pauses.'),
                                  ({n:{'fact_id':0} for n in 'AB'},'I slightly prefer A because it has perfect pronunciation and no clicking noise.')):
                with self.assertRaises(ValueError):candidate(folder,result,choice='A',evidence=evidence,text=text)

    def test_changed_audio_or_scope_invalidates_cached_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.fixture(folder);row=self.row(folder,result);revised=apply(result,row)
            revised['task_profile']['scope']='conversation_overall'
            self.assertIsNone(load(folder,revised,row))
            revised['task_profile']['scope']='spoken_delivery'
            (folder/'B.wav').write_bytes(b'changed')
            self.assertIsNone(load(folder,revised,row))

    def test_candidate_can_reach_existing_auto_gate_only_when_candidates_allowed(self):
        from conversation_form import apply_listening_review,automatic_submission_allowed
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.fixture(folder);row=self.row(folder,result);result=apply(result,row)
            result,answers=apply_listening_review(result,{},load(folder,result,row))
            screen={'overall_only':True,'preference_scope':'spoken_delivery','rows':[{'key':'overall'}]}
            self.assertTrue(automatic_submission_allowed(result,answers,screen,allow_candidates=True))
            self.assertFalse(automatic_submission_allowed(result,answers,screen,allow_candidates=False))
            self.assertEqual(result['judgments']['overall']['uncertainty'],'low_confidence_estimate')

    def test_one_reasoning_request_without_loading_another_audio_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.fixture(folder)
            call=Mock(return_value={'message':{'content':json.dumps({'choice':'A','evidence':{n:{'fact_id':0} for n in 'AB'},
                'text':"I slightly prefer A because the coherent phrases flow better than B's abrupt pauses."})}})
            row=resolve(folder,result,call=call)
            self.assertEqual(row['state'],'ready');self.assertEqual(call.call_count,1)
            self.assertEqual(call.call_args.args[1]['options']['num_thread'],2)

    def test_authorized_soft_path_does_not_enter_stronger_audio_loop(self):
        from audio_lab.overall_delivery_review import finalize
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);result=self.fixture(folder);row=self.row(folder,result)
            with patch('audio_lab.overall_delivery_review.evaluate',return_value={'state':'unresolved','choice':'Unknown'}), \
                    patch('audio_lab.soft_preference.resolve',return_value=row), \
                    patch('audio_lab.direct_overall_resolution.resolve') as stronger:
                revised=finalize(folder,result)
            stronger.assert_not_called();self.assertEqual(revised['judgments']['overall']['judgment'],'A')
            self.assertEqual(revised['overall_delivery_review']['protocol'],PROTOCOL)


if __name__=='__main__':unittest.main()
