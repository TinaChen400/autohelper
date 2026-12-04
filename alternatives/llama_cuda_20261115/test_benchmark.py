import unittest
from benchmark import assess_orders


def answer(choice,valid=True,finish='stop'):
    return {'original_recording_choice':choice,'valid_answer':valid,'finish_reason':finish,'text':'evidence'}


class AcceptanceTests(unittest.TestCase):
    def test_swapped_positions_must_choose_same_physical_recording(self):
        consistent,passed=assess_orders({'AB':answer('A'),'BA':answer('B')},'A')
        self.assertFalse(consistent);self.assertFalse(passed)

    def test_valid_order_invariant_control_passes(self):
        self.assertEqual(assess_orders({'AB':answer('B'),'BA':answer('B')},'B'),(True,True))

    def test_empty_or_truncated_identical_answer_cannot_pass(self):
        for result in (answer('Unknown',False),answer('Unknown',finish='length')):
            consistent,passed=assess_orders({'AB':result,'BA':result},'tie')
            self.assertFalse(consistent);self.assertFalse(passed)

    def test_unknown_is_not_a_pass_on_known_interruption_control(self):
        consistent,passed=assess_orders({'AB':answer('Unknown'),'BA':answer('Unknown')},'A')
        self.assertTrue(consistent);self.assertFalse(passed)


if __name__=='__main__':unittest.main()
