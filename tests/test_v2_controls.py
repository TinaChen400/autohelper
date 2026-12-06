import tempfile,threading,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from v2_controls import pause,resume,sync
from v2_subtypes import classify,bind,registry

class ControlsTests(unittest.TestCase):
    def app(self,folder,busy=False):
        future=Mock();future.done.return_value=not busy
        flow=SimpleNamespace(folder=folder,event=threading.Event(),identity=(('prompt','12345'),('run','54321')))
        from task_modes import CONVERSATION
        mode=Mock();mode.get.return_value=CONVERSATION
        return SimpleNamespace(task_future=future,local_work_pending=lambda:busy,cancel=threading.Event(),
            conversation_workflow=flow,manual_takeover=Mock(),continue_round=Mock(),status=Mock(),
            task_mode=mode,pause_button=Mock(),continue_button=Mock(),start_button=Mock(),run_indicator=Mock(),v2_subtype=Mock())

    def test_pause_fences_input_before_takeover_io_and_does_not_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            app=self.app(Path(tmp),True)
            def takeover():
                self.assertTrue(app.cancel.is_set());self.assertTrue(app.conversation_workflow.event.is_set())
            app.manual_takeover.side_effect=takeover
            with patch('v2_handbook.record'):pause(app)
            app.continue_round.assert_not_called();self.assertTrue(app.v2_pause_requested)

    def test_resume_waits_for_old_worker_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            app=self.app(Path(tmp),True);resume(app);app.continue_round.assert_not_called()

    def test_resume_retains_completed_question_and_uses_existing_identity_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'conversation_review.json').write_text('{}')
            app=self.app(folder);resume(app);app.continue_round.assert_called_once()

    def test_resume_partial_capture_without_rerouting_to_new_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'A_playback.json').write_text('{}')
            app=self.app(folder);resume(app);app.continue_round.assert_called_once()

    def test_empty_session_does_not_pretend_resume_is_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            app=self.app(Path(tmp));resume(app);app.continue_round.assert_not_called()

    def test_other_modes_keep_original_controls_and_do_not_show_conversation_subtype(self):
        from task_modes import LEGACY
        with tempfile.TemporaryDirectory() as tmp:
            app=self.app(Path(tmp));app.task_mode.get.return_value=LEGACY
            pause(app);app.manual_takeover.assert_called_once();self.assertFalse(app.cancel.is_set())
            resume(app);app.continue_round.assert_called_once()
            sync(app);app.v2_subtype.set.assert_called_with('子题型：当前入口未登记')

    def test_conversation_only_retained_flow_enables_resume_even_without_legacy_flow(self):
        from task_modes import CONVERSATION
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'A_playback.json').write_text('{}')
            app=self.app(folder);app.task_mode.get.return_value=CONVERSATION
            app.audio_workflow=None;app.v2_pause_requested=True;sync(app)
            app.continue_button.configure.assert_called_with(text='接着做',state='normal')
            app.run_indicator.set.assert_called_with('已暂停')

class SubtypeTests(unittest.TestCase):
    def screen(self):
        return {'overall_only':True,'rationale_required':True,'rows':[{'key':'overall',
            'options':{k:(0,0,1,1) for k in ('Response A','Response B','Both Good','Both Bad')}}]}

    def test_only_registered_actual_schema_is_numbered(self):
        item=classify(self.screen());self.assertEqual(item['number'],1)
        self.assertEqual(item['id'],'overall_preference_rationale')
        self.assertIsNone(classify({'overall_only':True,'rationale_required':True,'rows':[]}))
        self.assertIsNone(classify({**self.screen(),'rationale_required':False}))

    def test_additional_dimension_does_not_reuse_subtype_one(self):
        screen=self.screen();screen['rows'].append({'key':'naturalness','options':{}})
        self.assertIsNone(classify(screen))

    def test_binding_is_persistent_and_scoped_to_current_question(self):
        with tempfile.TemporaryDirectory() as tmp:
            flow=SimpleNamespace(identity=(('prompt','12345'),('run','54321')),folder=Path(tmp),log=Mock())
            bind(flow,self.screen());self.assertTrue((Path(tmp)/'v2_task_subtype.json').exists())
            self.assertEqual(flow.v2_task_subtype['identity']['prompt'],'12345')
            bind(flow,self.screen());flow.log.assert_called_once()
            flow.identity=(('prompt','99999'),('run','54321'));bind(flow,self.screen())
            self.assertEqual(flow.v2_task_subtype['identity']['prompt'],'99999')

    def test_numbers_are_unique_and_unimplemented_subtypes_not_invented(self):
        items=registry()['subtypes'];self.assertEqual(len(items),len({i['number'] for i in items}))
        self.assertEqual([i['number'] for i in items if i['v2_enabled']],[1])
