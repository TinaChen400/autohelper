import unittest
from unittest.mock import Mock
from workflow import Workflow, ClickRecheck


class ClickRecheckTests(unittest.TestCase):
    def workflow(self):
        value = object.__new__(Workflow)
        value.targets = {'A': object()}
        value.snapshot = Mock(return_value=object())
        value.check_page = Mock()
        value.parked = Mock()
        value.mouse = Mock()
        value.log = Mock()
        value.status = Mock()
        return value

    def test_only_prepress_failure_is_retried_after_parking(self):
        value = self.workflow()
        value._click_once = Mock(side_effect=[ClickRecheck('pointer obscured'), None])
        value.click('A', fast=True)
        self.assertEqual(value._click_once.call_count, 2)
        value.parked.assert_called_once()

    def test_retries_are_bounded(self):
        value = self.workflow()
        value._click_once = Mock(side_effect=ClickRecheck('uncertain'))
        with self.assertRaisesRegex(RuntimeError, '两次核对'):
            value.click('A')
        self.assertEqual(value._click_once.call_count, 2)

    def test_postclick_or_page_failure_is_never_retried(self):
        value = self.workflow()
        value._click_once = Mock(side_effect=RuntimeError('page changed'))
        with self.assertRaisesRegex(RuntimeError, 'page changed'):
            value.click('A')
        self.assertEqual(value._click_once.call_count, 1)


class LockedPrerequisiteTests(unittest.TestCase):
    def test_consistent_locked_sibling_does_not_block_input(self):
        from workflow import other_players_quiet
        from playback import Reading
        readings={'Input':Reading('idle',22,22),'A':Reading('idle',0,28),'B':Reading('locked',None,None)}
        self.assertTrue(other_players_quiet(readings,readings,'Input'))
        for state in ('active','unknown'):
            latest={**readings,'B':Reading(state,None,None)}
            self.assertFalse(other_players_quiet(readings,latest,'Input'))
        self.assertFalse(other_players_quiet({**readings,'B':Reading('idle',0,30)},readings,'Input'))


class PlaybackPressLocationTests(unittest.TestCase):
    def test_press_region_stays_inside_circle_and_clear_of_central_glyph(self):
        from workflow import player_press_box
        for size in (12,18,30,48):
            x,y,w,h=player_press_box((100,200,size,size))
            for px in (x,x+w):
                for py in (y,y+h):
                    self.assertLess(((px-100-size/2)/(size/2))**2+
                                    ((py-200-size/2)/(size/2))**2,1)
            self.assertGreater(x,100+size*.75)
