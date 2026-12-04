"""Separate offline task-family checks; timings are not live task durations."""
import csv,io,json,subprocess,sys,time,unittest,uuid
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
GROUPS=[
 ('dual','自然度＋整体偏好双项',False,['test_dec02_dual_startup_timeout','test_dec02_dual_form','test_ab_naturalness_form','test_same_rating_dialog']),
 ('overall_reason','整体偏好＋理由',False,['test_overall_only_form','test_original_specific_rationale','test_legacy_rationale','test_direct_model_to_form','test_dec02_placeholder_media_loop']),
 ('reference_match','参考表达还原五档＋理由',True,['test_reference_delivery']),
 ('naturalness_five','无参考自然度五档＋理由',True,['test_reference_delivery.ReferenceDeliveryTests.test_no_reference_naturalness_has_its_own_scale_and_required_reason','test_reference_delivery.ReferenceDeliveryTests.test_naturalness_writer_with_saved_body_and_explicit_synthetic_footer']),
 ('scene_fit','场景语气适配五档＋理由',True,['test_dec02_scene_speed']),
 ('legacy_multi_ab','原有无参考综合多项',False,['test_remote_ratings']),
 ('legacy_multi_reference','原有带参考综合多项',False,['test_regional_players','test_player_structure_memory','test_legacy_summary']),
 ('instruction','原有指令遵循多项',False,['test_adaptive_style_schema']),
 ('speaker_only','原有单项音色相似度',False,['test_persona_only_form'])]

def child(target,selectors):
    times=[];recognition={}
    class Timed(unittest.TextTestResult):
        def startTest(self,test):self.began=time.monotonic();super().startTest(test)
        def stopTest(self,test):
            times.append({'test':test.id(),'seconds':round(time.monotonic()-self.began,4)})
            value=getattr(type(test),'seconds',None)
            if isinstance(value,(int,float)):recognition[type(test).__name__]=value
            super().stopTest(test)
    stream=io.StringIO();began=time.monotonic()
    suite=unittest.defaultTestLoader.loadTestsFromNames(['tests.'+s for s in selectors])
    result=unittest.TextTestRunner(stream=stream,resultclass=Timed,verbosity=2).run(suite)
    row={'passed':result.wasSuccessful(),'tests':result.testsRun,'wall_seconds':round(time.monotonic()-began,3),
         'recognition_seconds':recognition,'test_times':times,'selectors':selectors,
         'failures':[(str(t),e) for t,e in result.failures],'errors':[(str(t),e) for t,e in result.errors]}
    target.write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf-8')
    target.with_suffix('.log').write_text(stream.getvalue(),encoding='utf-8')
    return 0 if result.wasSuccessful() else 1

def run_fixed_tests(modules,folder):
    output=folder/'mode_one_matrix';output.mkdir(exist_ok=True);rows=[];logs=[]
    assigned={s.split('.')[0] for _,_,_,ss in GROUPS for s in ss}
    remaining=[m for m in modules if m not in assigned]
    groups=GROUPS+[('shared','共用及其他模式保护回归',False,remaining)]
    for key,title,added,selectors in groups:
        if not selectors:continue
        target=output/(key+'_'+uuid.uuid4().hex[:10]+'.json')
        with target.with_suffix('.stdout.log').open('w',encoding='utf-8') as stdout:
            process=subprocess.Popen([sys.executable,str(Path(__file__)),'--child',str(target),*selectors],cwd=ROOT,
                stdout=stdout,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            try:process.wait()
            except BaseException:
                from model_process import stop_owned_tree
                stop_owned_tree(process);raise
        row=json.loads(target.read_text(encoding='utf-8')) if target.exists() else {'passed':False,'tests':0,'wall_seconds':None,'error':'No worker report'}
        row.update(id=key,title=title,added=added,report_file=str(target));rows.append(row)
        logs.append(target.with_suffix('.log').read_text(encoding='utf-8') if target.with_suffix('.log').exists() else str(row))
        report={'families':[r for r in rows if r['id']!='shared'],'all_groups':rows,
            'all_checks_passed':all(r['passed'] for r in rows),'complete':key=='shared',
            'scope':'Offline production/component tests; elapsed test time is not live question time.',
            'online_verified':False,'all_family_end_to_end_verified':False,
            'unique_test_ids':len({t['test'] for r in rows for t in r.get('test_times',[])}),
            'limitations':['Component checks do not establish full-audio inference for every family.',
                          'Unmeasured cold/warm inference, physical typing and online total timings remain blank.']}
        (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        historical=ROOT/'artifacts/dec02_five_level_validation/report.json'
        recorded=json.loads(historical.read_text(encoding='utf-8')) if historical.exists() else {}
        for r in rows:
            name={'reference_match':'reference','scene_fit':'scene'}.get(r['id'])
            matched=next((c for c in recorded.get('cases',[]) if c.get('name')==name),None) if name else None
            r['historical_audio_timing']=({'model_seconds':matched.get('model_seconds'),
                'wall_including_worker_wait_seconds':matched.get('analysis_wall_seconds_including_worker_wait'),
                'source':str(historical),'fresh_this_run':False} if matched else None)
        (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        with (output/'speed_by_family.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['题型','本次新增','检查通过','条数','离线检查总秒','保存画面识别秒','冷加载秒','模型秒','真实慢输入秒','线上整题秒'])
            for r in rows:
                if r['id']!='shared':writer.writerow([r['title'],r['added'],r['passed'],r['tests'],r['wall_seconds'],json.dumps(r.get('recognition_seconds',{})),None,None,None,None])
        print(json.dumps({'group':key,'passed':row['passed'],'tests':row['tests'],'seconds':row['wall_seconds']},ensure_ascii=True),flush=True)
    return SimpleNamespace(returncode=0 if all(r['passed'] for r in rows) else 1,stdout='\n'.join(logs))

if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[1]=='--child':sys.exit(child(Path(sys.argv[2]),sys.argv[3:]))
    raise SystemExit('Use scripts/check_original_audio_regressions.py')
