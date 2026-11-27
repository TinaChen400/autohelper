import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from rating_reader import complete_form_schema
from remote_ratings import judgments_for_form, rating_completion, hidden_earlier_row, ReviewPending


class PersonaOnlyFormTests(unittest.TestCase):
    def schema(self, options=None, panel=(10,20,700,170)):
        rows=[{'key':'speaker','label_box':(30,100,150,20),
               'options':options or {'Response A':(450,100,80,25),'Response B':(550,100,80,25)}}]
        lines=[(np.zeros((4,2)),'Rate the Responses',.99)]
        with patch('rating_reader.enclosed_form_boxes',return_value=[panel]):
            return complete_form_schema(np.zeros((400,800,3),dtype=np.uint8),rows,[(300,250,120,25)],lines)

    def test_single_persona_uses_only_model_speaker_vote_and_completes(self):
        schema=self.schema()
        self.assertEqual(schema['required_keys'],['speaker'])
        votes=judgments_for_form({'speaker':{'judgment':'B'},'quality':{'judgment':'A'},
                                 'overall':{'judgment':'A','dominant_factor':'quality'}},schema)
        self.assertEqual(votes,{'speaker':{'judgment':'B'}})
        record=SimpleNamespace(data={'form_schema':schema,'remote_ratings':{},'model':{'judgments':votes}})
        rows=[{'key':'speaker','selection_state':'selected','selected':'Response B'}]
        self.assertIsNone(hidden_earlier_row(rows,record,votes))
        result=rating_completion(record,{'rows':rows,'submit_enabled':True})
        self.assertTrue(result['all_required_observed'])

    def test_unresolved_model_is_not_replaced_with_another_metric(self):
        with self.assertRaises(ReviewPending):
            judgments_for_form({'speaker':{'judgment':'需复核'},'overall':{'judgment':'A'}},self.schema())

    def test_incomplete_options_or_large_panel_are_not_single_persona_form(self):
        self.assertIsNone(self.schema({'Response A':(450,100,80,25)}))
        self.assertIsNone(self.schema(panel=(10,20,700,330)))
