import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from preference_variety import weak_choice,remember,recent_texts
from justification_content import brief_reason
from remote_ratings import judgments_for_form

class PreferenceVarietyTests(unittest.TestCase):
    def flow(self,root,name):
        folder=root/name;folder.mkdir()
        return SimpleNamespace(audio_folder=folder,preference_history_path=root/'history.json')

    def candidate(self,gap=.1):
        return {'judgment':'A','automatic_candidate':True,'method':'local-candidates-v6',
                'evidence':{'A':3.5,'B':3.5-gap}}

    def test_weak_repeat_keeps_audio_choice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);prior=self.flow(root,'one');flow=self.flow(root,'two')
            remember(prior,'A','Earlier reason.')
            source=self.candidate();result=weak_choice(source,flow)
            self.assertEqual(result['judgment'],'A')
            self.assertEqual(result,source)
            self.assertEqual(source['judgment'],'A')

    def test_strong_evidence_and_other_methods_are_not_rotated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);prior=self.flow(root,'one');flow=self.flow(root,'two')
            remember(prior,'A','Earlier reason.')
            for source in [self.candidate(.5),{**self.candidate(),'method':'direct_audio_abba'},
                           {**self.candidate(),'judgment':'Both Good'}]:
                self.assertEqual(weak_choice(source,flow),source)

    def test_resume_does_not_rechoose_when_history_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);prior=self.flow(root,'one');flow=self.flow(root,'two')
            remember(prior,'A','Earlier reason.')
            first=weak_choice(self.candidate(),flow)
            remember(self.flow(root,'other'),'B','Another reason.')
            self.assertEqual(weak_choice(self.candidate(),flow),first)

    def test_verified_history_survives_reopening_and_excludes_same_question(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);prior=self.flow(root,'one');flow=self.flow(root,'two')
            remember(prior,'A','Saved wording.')
            self.assertEqual(recent_texts(flow),('Saved wording.',))
            self.assertEqual(recent_texts(prior),())

    def test_form_never_rotates_audio_choice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);prior=self.flow(root,'one');flow=self.flow(root,'two')
            remember(prior,'A','Earlier reason.')
            source={'naturalness':self.candidate(),'overall':self.candidate()}
            form={'required_keys':['overall'],'basis':'overall_preference_with_rationale'}
            revised=judgments_for_form(source,form,flow=flow)
            self.assertEqual(revised['overall']['judgment'],'A')
            self.assertEqual(judgments_for_form(revised,form,flow=flow),revised)
            self.assertEqual(judgments_for_form(source,form)['overall']['judgment'],'A')

    def test_audio_only_changes_opening_and_content_even_when_label_changes(self):
        question='Explain your overall preference in at least 50 characters.'
        context={'context_variant':'audio_only','target_text':''}
        first=brief_reason({}, {'overall':'A'},question,context=context,minimum=50)
        second=brief_reason({}, {'overall':'B'},question,context=context,minimum=50,recent=[first])
        self.assertNotEqual(first.split()[:2],second.split()[:2])
        self.assertNotEqual(first.replace(' A ',' B '),second)
        self.assertGreaterEqual(len(second),50)

    def test_text_specific_fallback_stays_with_visible_passage_type(self):
        context={'target_text':'Join us today! Visit our event and get your tickets now.'}
        recent=[]
        for _ in range(4):
            text=brief_reason({}, {'overall':'B'},'Explain your overall preference.',context=context,recent=recent)
            self.assertNotIn('technical',text)
            self.assertNotIn('numbers',text)
            recent.append(text)
        self.assertEqual(len(set(recent)),4)

    def test_fifty_character_minimum_does_not_repeat_same_content_with_new_prefix(self):
        import re
        recent=[];contents=[]
        for winner in ('A','B','A','B'):
            text=brief_reason({}, {'overall':winner},'Explain your overall preference in at least 50 characters.',
                context={'target_text':'Join our weekend event. Bring a friend and get your tickets today!'},recent=recent,minimum=50)
            recent.append(text)
            text=re.sub(r'^(?:For me, |To my ear, |Personally, )','',text)
            contents.append(re.sub(r'\b[AB]\b','side',text))
        self.assertEqual(len(set(contents)),4)

if __name__=='__main__':unittest.main()


class HistoryIsolationTests(unittest.TestCase):
    def test_persisted_old_plan_does_not_override_current_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            flow=SimpleNamespace(audio_folder=Path(tmp),preference_history_path=Path(tmp)/'history.json')
            from preference_variety import key
            flow.preference_history_path.write_text(json.dumps({'rows':[{'key':'old','choice':'A'}],
                'plans':{key(flow):{'signature':['A',3.5,3.4],'choice':'B'}}}))
            candidate={'judgment':'A','automatic_candidate':True,'method':'local-candidates-v6',
                       'evidence':{'A':3.5,'B':3.4}}
            before=flow.preference_history_path.read_bytes()
            self.assertEqual(weak_choice(candidate,flow),candidate)
            self.assertEqual(flow.preference_history_path.read_bytes(),before)
            form={'required_keys':['overall'],'basis':'overall_preference_with_rationale'}
            self.assertEqual(judgments_for_form({'naturalness':candidate},form,flow=flow)['overall']['judgment'],'A')

    def test_legacy_rotated_result_cannot_be_resumed_without_raw_audio_vote(self):
        from remote_ratings import ReviewPending
        form={'required_keys':['overall'],'basis':'overall_preference_with_rationale'}
        old={'judgment':'B','method':'user_authorized_weak_variety_v1',
             'form_scope':'overall_preference_with_rationale'}
        with self.assertRaises(ReviewPending):judgments_for_form({'overall':old},form)
