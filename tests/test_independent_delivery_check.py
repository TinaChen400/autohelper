import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from audio_lab.independent_delivery_check import observe,compare


class IndependentDeliveryTests(unittest.TestCase):
    def test_each_audio_chunk_is_heard_separately_without_pair_labels(self):
        reviewer=Mock();reviewer.describe.return_value='The pause after the question fits the reply; no clear problem.'
        chunks=lambda path:[(0.,2.,np.zeros(32000)),(2.,4.,np.zeros(32000))]
        with tempfile.TemporaryDirectory() as tmp,patch.dict('sys.modules',{'audio_lab.gemma_audio_probe':SimpleNamespace(chunks=chunks)}):
            notes=observe(reviewer,Path(tmp),mode='two_speaker',scope='spoken_delivery')
        self.assertEqual(reviewer.describe.call_count,4)
        self.assertEqual([r['end'] for r in notes['B']],[2.,4.])
        self.assertNotIn('Recording A',reviewer.describe.call_args.args[1])

    def test_text_order_checks_have_literal_full_coverage_and_bound_fact_ids(self):
        notes={n:[{'id':0,'start':0.,'end':4.,'samples':64000,'text':text}] for n,text in
               [('A','The reply sounds stiff.'),('B','The reply sounds relaxed.') ]}
        packets=[]
        def call(path,data,**kw):
            payload=json.loads(data['messages'][1]['content']);packets.append(payload)
            answer='B' if len(packets)==1 else 'A'
            return {'message':{'content':json.dumps({'choice':answer,'uncertainty':'low','evidence':{'A':0,'B':0},'text':answer+' has a relaxed reply.'})}}
        checks=compare(notes,call)
        from audio_lab.direct_overall_resolution import reconcile
        self.assertEqual(reconcile(checks),'B')
        self.assertEqual(packets[0]['recordings']['B'],packets[1]['recordings']['A'])
        self.assertEqual(checks[1]['coverage']['A'][0]['end'],4.)

    def test_missing_evidence_or_uncertainty_cannot_become_a_choice(self):
        notes={n:[{'id':0,'start':0.,'end':4.,'samples':64000,'text':'A clear question.'}] for n in 'AB'}
        call=lambda *a,**k:{'message':{'content':json.dumps({'choice':'A','uncertainty':'low','evidence':{'A':9,'B':0},'text':'A sounds better.'})}}
        with self.assertRaises(ValueError):compare(notes,call)
