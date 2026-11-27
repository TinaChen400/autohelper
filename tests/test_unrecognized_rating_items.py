import unittest
from rating_reader import dimensions_from_lines


def line(text,x,y,w=130):
    return ([(x,y),(x+w,y),(x+w,y+20),(x,y+20)],text,.99)


class UnrecognizedRatingTests(unittest.TestCase):
    def test_numbered_quick_replay_input_is_not_a_rating_criterion(self):
        rows=dimensions_from_lines([line('1 Input',80,180),line('2 Response A',480,180),
                                    line('3 Response B',640,180)],(700,1100,3),include_unrecognized=True)
        self.assertEqual(rows,[])

    def test_new_row_is_inventoried_with_actual_label_and_choices(self):
        lines=[]
        for y,label in ((200,'Conversational Naturalness *'),(300,'Emotional Appropriateness *'),(400,'Overall Preference *')):
            lines.append(line(label,80,y,280))
            for index,text in enumerate(('Conversation A','Conversation B','Both Good','Both Bad')):
                lines.append(line(text,480+index*135,y))
        rows=dimensions_from_lines(lines,(700,1100,3),include_unrecognized=True)
        self.assertEqual(len(rows),3)
        new=next(row for row in rows if row['key'].startswith('unrecognized:'))
        self.assertEqual(new['name'],'Emotional Appropriateness')
        self.assertEqual(set(new['options']),{'Response A','Response B','Both Good','Both Bad'})
        self.assertEqual(len(dimensions_from_lines(lines,(700,1100,3))),2)

    def test_incomplete_choice_pair_is_not_an_invented_new_rating(self):
        rows=dimensions_from_lines([line('New Criterion *',80,300),line('Conversation A',480,300)],
                                   (700,1100,3),include_unrecognized=True)
        self.assertEqual(rows,[])
