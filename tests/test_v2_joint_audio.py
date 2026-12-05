import json,unittest
from v2_joint_audio_notes import parse

class JointAudioTests(unittest.TestCase):
    def test_joint_observations_require_separate_roles_and_actual_contrast(self):
        row={'A':'A leaves space after the questions.','B':'B runs the reply into the question.',
             'contrast':'A separates the replies more clearly than B.'}
        self.assertEqual(parse(json.dumps(row)),row)
        self.assertEqual(parse('```json\n'+json.dumps(row)+'\n```'),row)
        with self.assertRaises(ValueError):parse(json.dumps({'A':row['A'],'B':row['B']}))
        with self.assertRaises(ValueError):parse(json.dumps({**row,'choice':'A'}))
        self.assertEqual(parse('\n'.join(k+': '+v for k,v in row.items())),row)
        from pathlib import Path
        retained=json.loads((Path(__file__).parent/'fixtures/dec05_v2_joint_protocol/labeled_audio_observations.json').read_text(encoding='utf-8'))['text']
        self.assertEqual(set(parse(retained)),{'A','B','contrast'})
        self.assertIn('more pointed',parse(retained)['contrast'])
        for bad in ['A: '+row['A']+'\nB: '+row['B'],
                    '\n'.join(k+': '+v for k,v in row.items())+'\nA: duplicate role',
                    'unexpected prefix\n'+'\n'.join(k+': '+v for k,v in row.items())]:
            with self.assertRaises(ValueError):parse(bad)
