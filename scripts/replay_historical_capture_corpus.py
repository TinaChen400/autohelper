"""Stratified saved-capture replay on copies; no models or desktop access."""
import hashlib,json,shutil,sys,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audio_lab.segment_session import segment

FILES=('whole.wav','timeline.jsonl','session.json','capture_status.json',
       'end_frame_confirmation.json','capture_end_frame.png','origin_page.png')

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    out=ROOT/'artifacts/nov16_validation/historical_capture_corpus'
    out.mkdir(parents=True,exist_ok=True)
    strata={};excluded=0
    for path in sorted((ROOT/'audio_lab/sessions').glob('integrated_session_*/clip_manifest.json')):
        try:
            m=json.loads(path.read_text(encoding='utf-8'))
            s=json.loads((path.parent/'session.json').read_text(encoding='utf-8'))
        except (OSError,ValueError):continue
        if (path.parent.name[19:27]>='20261116' or m.get('segmentation_version')!='observed-player-events-v1' or
            m.get('player_order')!=s.get('player_order') or not (path.parent/'whole.wav').exists()):
            excluded+=1;continue
        # Latest saved full capture of each date and each player-order variant.
        strata[(path.parent.name[19:27],tuple(m['player_order']))]=(path.parent,m)
    rows=[];began=time.monotonic()
    for source,expected in strata.values():
        names=[n for n in FILES if (source/n).exists()]
        repaired=bool(expected.get('separate_clock_domains'))
        if repaired:
            receipt=json.loads((source/'player_repair.json').read_text(encoding='utf-8'))
            replay=(source/receipt['replay']).resolve()
            if not replay.is_relative_to(source.resolve()):raise ValueError('Repair escaped source folder')
            names+=['player_repair.json']+[str(Path(receipt['replay'])/n) for n in FILES if (replay/n).exists()]
        hashes={n:digest(source/n) for n in names}
        row={'source':source.name,'player_order':expected['player_order']}
        with tempfile.TemporaryDirectory(prefix='capture_copy_',dir=out) as tmp:
            folder=Path(tmp)
            for name in hashes:
                (folder/name).parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source/name,folder/name)
            try:
                if repaired:
                    from audio_lab.single_player_repair import validate_repair
                    result=validate_repair(folder)
                else:result=segment(folder)
                changes={n:float(max(abs(a-b) for a,b in zip(result['bounds_seconds'][n],bounds)))
                         for n,bounds in expected['bounds_seconds'].items()}
                row.update(accepted=True,max_boundary_change_seconds=max(changes.values()),
                           matches_saved_boundaries=max(changes.values())<=.05,
                           separate_capture_repair_revalidated=repaired)
            except Exception as exc:row.update(accepted=False,error=type(exc).__name__+': '+str(exc))
        row['source_unchanged']=all(digest(source/n)==value for n,value in hashes.items())
        rows.append(row)
        report={'scope':'latest saved full capture per date and player-order variant; stratified sample, not all archived attempts',
                'desktop_input_sent':False,'fresh_model_inference':False,'excluded_partial_or_other_formats':excluded,
                'cases':rows,'selected':len(strata),'seconds':round(time.monotonic()-began,2),
                'all_passed':len(rows)==len(strata) and all(r['accepted'] and r.get('matches_saved_boundaries') and r['source_unchanged'] for r in rows)}
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(row,ensure_ascii=False),flush=True)
    print(json.dumps({'selected':len(strata),'accepted':sum(r['accepted'] for r in rows),'all_passed':report['all_passed']}),flush=True)
    return 0 if report['all_passed'] else 1

if __name__=='__main__':raise SystemExit(main())
