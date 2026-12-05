"""Recheck the failed audio receipt without repeating unchanged passed tests."""
import hashlib,json,sys
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main():
 from scripts.check_original_audio_regressions import five_level_audio_validation,specific_audio_validation
 source=ROOT/'artifacts/original_audio_regression_check/report.json'
 old=json.loads(source.read_text(encoding='utf-8'))
 changed=[n for n,h in old['source_sha256'].items() if hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h]
 changed_evidence=[n for n,h in old['incident_evidence_sha256'].items() if not (ROOT/n).is_file() or hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h]
 mechanical=(old.get('mechanical_regression_passed') is True and old.get('rationale_style_passed') is True
             and old.get('source_unchanged_during_check') is True and len(old.get('form_replays',[]))==3
             and all(r.get('passed') is True for r in old['form_replays']))
 audio=specific_audio_validation();five=five_level_audio_validation()
 report={'at':datetime.now(timezone.utc).isoformat(),'scope':'unchanged passed fixed tests and three real-GPU saved-pixel replays retained; failed five-level binding rechecked after fresh GPU inference, no desktop input',
         'previous_report':str(source.relative_to(ROOT)),'previous_report_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
         'previous_report_was_passed':old['passed'],'previous_mechanical_and_replays_passed':mechanical,
         'previous_elapsed_seconds':old['elapsed_seconds'],'changed_sources':changed,'changed_incident_evidence':changed_evidence,
         'specific_audio_validation':audio,'five_level_audio_validation':five,'desktop_input_sent':False,
         'full_group_was_not_rerun_in_this_continuation':True,'source_sha256':old['source_sha256']}
 report['passed']=mechanical and not changed and not changed_evidence and audio['passed'] and five['passed']
 out=ROOT/'artifacts/v2_regression_receipt_completion.json';out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','specific_audio_validation','five_level_audio_validation')},ensure_ascii=False))
 return 0 if report['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
