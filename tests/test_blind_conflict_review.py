import json,unittest
from unittest.mock import patch
from audio_lab.blind_conflict_review import adjudicate,recording_payload


def evidence():
    e={'durations':{'A':20,'B':20},'utmos':{},'quality':{},'acoustic_observations':{},'conversation_context':{}}
    for name,mos in [('A',4),('B',2)]:
        e['utmos'][name]={'score':mos};e['quality'][name]={'MOS_SIG':mos}
        e['acoustic_observations'][name]={'speech_activity':{'speech_fraction':.8,'regions':[]},
            'internal_gap_count':3,'internal_gap_total_seconds':2,'max_internal_gap_seconds':1,'near_peak_fraction':0}
        e['conversation_context'][name]={'delivery_measurements':{'turns':[
            {'gap_after_previous_speaker_seconds':.3},{'gap_after_previous_speaker_seconds':.4}]}}
    return e


class BlindReviewTests(unittest.TestCase):
    def call(self,path,payload,**kwargs):
        data=json.loads(payload['messages'][1]['content'])
        score=3 if '"acoustic_mos_utmos": 4' in data['measurements'] else 1
        return {'message':{'content':json.dumps({k:{'score':score,'reason':'test observation','uncertainty':'medium'}
            for k in data['requested_criteria']})}}

    def test_swapped_inputs_reverse_preference_without_exposing_labels(self):
        e=evidence();keys=('responsiveness','naturalness','overall')
        normal=adjudicate(e,keys,call=self.call);swapped=adjudicate(e,keys,names=('B','A'),call=self.call)
        for key in keys:
            self.assertEqual(normal['judgments'][key]['judgment'],'A')
            self.assertEqual(swapped['judgments'][key]['judgment'],'B')
        self.assertEqual(recording_payload(e,'A',keys),recording_payload(
            {**e,'durations':{'B':20},'utmos':{'B':e['utmos']['A']},'quality':{'B':e['quality']['A']},
             'acoustic_observations':{'B':e['acoustic_observations']['A']},
             'conversation_context':{'B':e['conversation_context']['A']}},'B',keys))

    def test_identical_recording_has_no_directional_winner_and_only_one_call(self):
        calls=[]
        def call(*args,**kwargs):calls.append(1);return self.call(*args,**kwargs)
        r=adjudicate(evidence(),('overall',),names=('A','A'),call=call)
        self.assertEqual(r['judgments']['overall']['judgment'],'Both Good')
        self.assertEqual(len(calls),1)

    def test_missing_turns_cannot_be_replaced_by_silence_statistics(self):
        e=evidence();e['conversation_context']={}
        r=adjudicate(e,('responsiveness',),call=self.call)
        self.assertEqual(r['judgments']['responsiveness']['judgment'],'Unknown')

    def test_invalid_response_is_unknown_without_unbounded_retry(self):
        r=adjudicate(evidence(),('overall',),call=lambda *a,**k:{'message':{'content':'{}'}})
        self.assertEqual(r['judgments']['overall']['judgment'],'Unknown')

    def test_unresolved_naturalness_deduplicates_fidelity_only_difference(self):
        def unknown(*args,**kwargs):
            return {'message':{'content':json.dumps({'naturalness':{'score':-1,'reason':'missing rhythm evidence','uncertainty':'high'}})}}
        with patch('audio_lab.blind_conflict_review.assess',side_effect=[
                {'score':3,'uncertainty':'medium','reason':'supported delivery'},
                {'score':1,'uncertainty':'medium','reason':'repeated fragmentation'}]) as specialist:
            result=adjudicate(evidence(),('naturalness',),call=unknown)
        self.assertEqual(specialist.call_count,1)
        self.assertEqual(result['judgments']['naturalness']['judgment'],'Both Good')
