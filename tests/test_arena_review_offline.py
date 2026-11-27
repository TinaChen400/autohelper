"""Replays the common Arena plan with virtual pages, without native input."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from arena_assessment import assess_preview, overall_suggestion, validate_findings
from arena_review import auto_route, input_inventory, next_review_stage, pick_playbook, preview_candidates


CASES = (
    ('课程网站','Build a course site with navigation, course filters and a lesson.',
     ('Navigation and course filters work.',),(), 'click'),
    ('骰子游戏','Build a Yahtzee dice game with rerolls and scoring.',
     ('Players can roll and score.',),(), 'click'),
    ('3D 场景','Build a Three.js 3D scene with interactive camera controls.',
     ('Camera motion and interaction are visible.',),('scene.png',), 'observe'),
    ('烟花体验','Ride the Firework with animated ascent and interactive controls.',
     ('The camera shows the pyrotechnic experience.',),(), 'observe'),
    ('视频立方体','A rotating cube with three video faces. See video_cube_demo.mp4.',
     ('All three video faces loop.', 'Use relative paths in the HTML.'),
     ('v1.mp4','v2.mp4','v3.mp4','video_cube_demo.mp4'), 'video_cube'),
    ('注意力可视化','Build a live Qwen attention visualizer with a token heatmap.',
     ('The heatmap updates during generation.',),('sample_prompts.md','reference.png'), 'attention_prompt'),
    ('闯关与生存游戏','Build an endless obstacle dodge game using background.mp4.',
     ('Restart after a crash.', 'Leaderboard persists across reloads.'),('background.mp4',), 'flight'),
    ('论文动画讲解','Build an interactive paper explainer animation using paper.pdf.',
     ('The optimization loop changes state.', 'Show paper-reported empirical results.'),
     ('paper.pdf','reference_motion.mp4'), 'explainer'),
    ('通用交互','Build a photo timeline with a filter and a return to home.',
     ('Filters and navigation work.', 'Deliver the source files.'),('sample.jpg',), 'click'),
)


class ArenaOfflineTests(TestCase):
    def test_arena_ocr_keeps_real_tab_misreads_and_deduplicates_strip_overlap(self):
        import numpy as np
        from arena_native import arena_region_lines, inspect

        def box(x,y,w,h):
            return np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])

        class Detector:
            def ui_lines(self,image,max_aspect):
                if image.shape[1]==2000:
                    return [(box(x*2,96,w*2,14),label,.96) for x,w,label in (
                        (30,70,'User request'),(370,60,'RespanseA'),(440,60,'Resporse B'),
                        (860,110,'Evaluation criteria'))] + [(box(60,130,220,14),'Read the prompt.',.96)]
                return []

        state=inspect(Detector(),np.zeros((600,1000,3),dtype=np.uint8))
        self.assertEqual(set(state[1]),{'A','B'})
        self.assertEqual(state[3],'Read the prompt.')

        class OverlapDetector:
            def ui_lines(self,image,max_aspect):
                local_y=93-int(image[0,0,0])
                return [(box(10,local_y,50,10),'boundary',.96)] if local_y>=0 else []

        image=np.broadcast_to(np.arange(180,dtype=np.uint8)[:,None,None],(180,90,3))
        lines=list(arena_region_lines(OverlapDetector(),image,(0,0,90,180),90,100))
        self.assertEqual(len(lines),1)
        self.assertEqual(lines[0][0][0].tolist(),[10,93])

    def test_each_recorded_family_and_unseen_task(self):
        for expected,prompt,criteria,files,kind in CASES:
            with self.subTest(profile=expected):
                profile=pick_playbook(prompt)
                self.assertEqual(profile,expected)
                route=auto_route(profile,criteria,prompt)
                self.assertIn(kind,[step[0] for step in route])
                self.assertEqual(route[0][:2],('review_tab','Preview'))
                self.assertNotIn('submit',[step[0] for step in route])
                inventory=input_inventory(prompt,files)
                self.assertCountEqual(inventory,files)
                stage='bind'
                actions=[]
                findings={}
                while stage:
                    actions.append(stage)
                    if stage=='read':
                        actions.extend(f'open:{name}' for name in inventory)
                    if stage in ('autoA','autoB'):
                        side=stage[-1]
                        sample_id=f'{side}1'
                        findings[side]=validate_findings(criteria,[{'id':sample_id,'label':'分时画面'}],
                            {'1':{'suggestion':'Good','reason':'虚拟画面明确显示目标状态。','evidence':[sample_id]}})
                        self.assertEqual(tuple(findings[side]),criteria)
                    stage=next_review_stage(stage,True,False)
                self.assertEqual([item for item in actions if not item.startswith('open:')],
                                 ['bind','read','autoA','autoB'])
                self.assertTrue(overall_suggestion(criteria,findings).startswith('总体建议：'))

    def test_attachments_and_unsafe_actions_are_not_invented(self):
        self.assertEqual(input_inventory('Use missing.mp4 and guide.pdf',['guide.pdf']),('guide.pdf',))
        self.assertIsNone(next_review_stage('autoA',False,False))
        self.assertIsNone(next_review_stage('read',True,True))
        self.assertNotIn('click',[kind for kind,_,_ in auto_route('通用交互',('Submit an order',))])
        labels=['Submit order','Play Animation','Next Stage','Toggle Grid','Show Filters','Show Filters']
        self.assertEqual(preview_candidates('Play the animation and try the timeline stage.',
                                            ('Stages and filters work.',),labels),
                         ('Play Animation','Next Stage'))

    def test_model_reports_are_scoped_and_incomplete_evidence_abstains(self):
        criteria=('The Start label is visible.', 'Sound is audible.', 'A leaderboard persists across reloads.')
        samples=[{'id':'A1','label':'启动后'}, {'id':'R1','label':'参考','reference':True}]
        answer=lambda ids:{'suggestion':'Good','reason':'证据。','evidence':ids}
        result=validate_findings(criteria,samples,{'1':answer(['A1']),'2':answer(['A1']),'3':answer(['A1'])})
        self.assertEqual([row['suggestion'] for row in result.values()],['Good','待复核','待复核'])
        for wrong in (['B1'],['R1'],[]):
            self.assertEqual(validate_findings(criteria,samples,{'1':answer(wrong)})[criteria[0]]['suggestion'],'待复核')
        behavior=('Navigation and filters work.',)
        self.assertEqual(validate_findings(behavior,samples,{'1':answer(['A1'])})[behavior[0]]['suggestion'],'待复核')
        negative={**answer(['A1']),'suggestion':'Bad'}
        self.assertEqual(validate_findings(behavior,samples,{'1':negative})[behavior[0]]['suggestion'],'待复核')
        paper=('Show two paper-reported results.', 'Animate the optimization loop with state changes.')
        samples[1]['label']='reference.mp4.png'
        result=validate_findings(paper,samples,{'1':answer(['A1','R1']),'2':answer(['A1'])})
        self.assertIn('论文原文',result[paper[0]]['reason'])
        self.assertIn('操作前后',result[paper[1]]['reason'])

    def test_local_model_request_uses_actual_images_and_schema(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/'sample.jpg'
            path.write_bytes(b'virtual-image')
            sample={'id':'A1','label':'观察结果','text':'Started','path':path}
            reply={'1':{'suggestion':'Good','reason':'可见已启动。','evidence':['A1']}}
            with patch('arena_assessment.request',side_effect=[
                {'models':[{'name':'gemma3:4b'}]}, {'message':{'content':json.dumps(reply)}}
            ]) as request:
                result=assess_preview('Test start.',('The Start label is visible.',),[sample],[])
            self.assertEqual(result['The Start label is visible.']['suggestion'],'Good')
            self.assertTrue(request.call_args.args[1]['messages'][1]['images'])

    def test_video_play_needs_a_unique_timer_and_triangle(self):
        import cv2
        import numpy as np
        from unittest.mock import Mock
        from arena_native import modal_video_state
        frame=np.full((800,1200,3),25,np.uint8)
        cv2.fillConvexPoly(frame,np.array([[400,593],[400,604],[410,598]]),(255,255,255))
        offset=np.array([348,320])
        timer=(np.array([[420,592],[490,592],[490,604],[420,604]])-offset)*2
        detector=Mock()
        detector.ui_lines.return_value=[(timer,'0:00 / 0:15',.95)]
        self.assertEqual(modal_video_state(detector,frame),((0,15),(400,593,11,12)))
        detector.ui_lines.return_value*=2
        self.assertEqual(modal_video_state(detector,frame),(None,None))
