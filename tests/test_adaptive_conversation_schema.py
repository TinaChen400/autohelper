import unittest,itertools,copy
from unittest.mock import patch
import cv2,numpy as np
from conversation_form import bind_dynamic_form,matches_schema,KEYS
from conversation_schema import observed_profile

class AdaptiveConversationSchemaTests(unittest.TestCase):
    def test_all_31_known_subsets_click_only_visible_rows_then_submit_once(self):
        from conversation_form import fill_and_submit
        full=dict(responsiveness='A',naturalness='B',overall='A',human_a='真人',human_b='AI')
        for count in range(1,6):
            for subset in itertools.combinations(KEYS,count):
                with self.subTest(subset=subset):
                    image=np.full((700,1200,3),255,np.uint8);clicked=[];attempts=[]
                    rows=[{'key':key,'label_box':(20,50+i*65,200,20),
                           'options':{n:(500+j*140,50+i*65,120,25) for j,n in enumerate(
                               ['Human recording','AI-generated'] if key.startswith('human_') else ['Response A','Response B'])},
                           'selection_state':'none','selected':None} for i,key in enumerate(subset)]
                    screen={'rows':rows,'submit_boxes':[(900,600,100,25)],'submit_enabled':False,
                            'dynamic_schema_complete':True,'dynamic_required_keys':list(subset)}
                    def scan(*args,**kwargs):
                        screen['submit_enabled']=all(r['selected'] for r in rows)
                        return copy.deepcopy(screen)
                    class Mouse:
                        def wait(self,*args):pass
                        def move(self,*args,**kwargs):pass
                        def click_box(self,box,shape,before_press,**kwargs):
                            before_press();cx=box[0]+box[2]/2;cy=box[1]+box[3]/2
                            for row in rows:
                                for name,(x,y,w,h) in row['options'].items():
                                    if x<=cx<=x+w and y<=cy<=y+h:
                                        row.update(selected=name,selection_state='selected');clicked.append(row['key']);return
                            clicked.append('submit')
                    with patch('conversation_form.checked_screen',side_effect=scan):
                        fill_and_submit(None,lambda:image,Mouse(),(image,copy.deepcopy(screen)),full,lambda:attempts.append(1))
                    self.assertEqual(clicked,list(subset)+['submit'])
                    self.assertEqual(attempts,[1])

    def form(self,keys=('naturalness','overall'),bottom=310):
        image=np.full((800,1200,3),255,np.uint8)
        cv2.rectangle(image,(50,50),(1100,bottom),(100,100,100),1)
        rows=[{'key':key,'label_box':(70,140+i*80,200,20),
               'options':{'Response A':(650,140+i*80,90,25),'Response B':(760,140+i*80,90,25)}} for i,key in enumerate(keys)]
        lines=[(np.array([[70,70],[400,70],[400,95],[70,95]]),'Compare the two conversations',.99)]
        screen={'rows':rows,'submit_boxes':[(700,bottom+30,100,25)]}
        bind_dynamic_form(screen,image,lines)
        return screen

    def test_complete_two_or_one_row_form_is_accepted(self):
        for keys in (('naturalness','overall'),('naturalness',),('human_a','human_b')):
            screen=self.form(keys,bottom=280 if len(keys)==1 else 310)
            self.assertTrue(screen['dynamic_schema_complete'])
            self.assertEqual(screen['dynamic_required_keys'],list(keys))
            self.assertTrue(matches_schema(screen,KEYS))

    def test_unread_trailing_rows_and_new_criteria_are_not_guessed(self):
        self.assertNotIn('dynamic_schema_complete',self.form(bottom=650))
        self.assertNotIn('dynamic_schema_complete',self.form(('unrecognized:other',)))

    def test_open_panel_is_not_accepted_as_a_complete_smaller_form(self):
        screen=self.form();screen.pop('dynamic_schema_complete',None);screen.pop('dynamic_required_keys',None)
        image=np.full((800,1200,3),255,np.uint8)
        cv2.line(image,(50,50),(1100,50),(100,100,100),1)
        cv2.line(image,(50,50),(50,310),(100,100,100),1)
        cv2.line(image,(1100,50),(1100,310),(100,100,100),1)
        heading=(np.array([[70,70],[400,70],[400,95],[70,95]]),'Compare the two conversations',.99)
        bind_dynamic_form(screen,image,[heading])
        self.assertNotIn('dynamic_schema_complete',screen)

    def test_inventory_requires_identity_and_all_rows(self):
        identity=[['prompt','12345'],['run','12345']]
        observed={'identity':identity,'schema_guard_complete':True,'required_keys':['naturalness','overall'],
                  'rating_items':[{'key':k,'options':['Conversation A','Conversation B']} for k in ('naturalness','overall')]}
        self.assertEqual(observed_profile(observed,identity)['required_answers'],['naturalness','overall'])
        observed['rating_items'].pop()
        self.assertIsNone(observed_profile(observed,identity))
