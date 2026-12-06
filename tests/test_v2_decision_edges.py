import unittest
from v2_decision_edges import canonical

class EdgeTests(unittest.TestCase):
    def row(self,**changes):
        row={'comparison':'Actual comparison and contextual effect of the supplied traits.',
             'evidence':{n:{'fact_id':0} for n in 'AB'},'context_edge':'none','flow_edge':'none',
             'tradeoff_winner':'none','tie_choice':'Both Good','uncertainty':'low','text':'A and B both have well-timed pauses and answers here.'}
        row.update(changes);return row
    def test_single_small_contextual_edge_cannot_default_to_both_good(self):
        for version in 'AB':
            self.assertEqual(canonical(self.row(context_edge=version))['choice'],version)
    def test_flow_advantage_also_selects_either_side_without_quota(self):
        for version in 'AB':self.assertEqual(canonical(self.row(flow_edge=version))['choice'],version)
    def test_true_ties_and_missing_evidence_remain_distinct(self):
        for choice in ('Both Good','Both Bad','Unknown'):
            self.assertEqual(canonical(self.row(tie_choice=choice))['choice'],choice)
        self.assertEqual(canonical(self.row(context_edge='B',uncertainty='high'))['choice'],'Unknown')
    def test_real_opposed_advantages_require_explicit_tradeoff(self):
        for winner,choice in [('A','A'),('B','B'),('none','Both Good')]:
            self.assertEqual(canonical(self.row(context_edge='A',flow_edge='B',tradeoff_winner=winner))['choice'],choice)
    def test_invented_winner_and_invalid_fields_are_rejected(self):
        for row in [self.row(tradeoff_winner='B'),self.row(context_edge='A',tradeoff_winner='B'),self.row(context_edge='C')]:
            with self.assertRaises(ValueError):canonical(row)
