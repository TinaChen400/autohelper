import unittest
from scripts.summarize_clsp_style import summarize

class CapabilityTests(unittest.TestCase):
 def test_repeatable_high_scores_do_not_qualify(self):
  rows=[]
  for session in ['151535_644657','155141_850340']:
   for side in ['A','B']:
    for suffix in ['', '_part1','_part2','_part3']:
     rows.append({'name':session+'_'+side+suffix,'attributes':{'emotion':{'margin':.9,'paraphrase_margin':.9}}})
  for name in ['original','gain_quarter']:rows.append({'name':name,'attributes':{'emotion':{'margin':.9}}})
  result=summarize({'rows':rows,'captions':{'emotion':[]},'controls':[{'passed':True}],
                    'repeat_checks':[{'max_embedding_delta':0}],'sources_unchanged':True})
  self.assertFalse(result['qualified_for_live_decisions'])
  self.assertFalse(result['qualified_for_comments'])
  self.assertEqual(result['automatic_preference'],'Unknown')
  self.assertFalse(result['real_pairs'][0]['attributes']['emotion']['direction_stable_across_paraphrase_and_segments'])

if __name__=='__main__':unittest.main()
