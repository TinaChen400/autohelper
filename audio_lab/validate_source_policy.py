"""One frozen development calibration followed by untouched held-out scoring."""
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audio_lab.durable_io import write_json
from audio_lab.source_detector_compare import score
from audio_lab.source_policy import build_profile

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'artifacts/source_calibration'


def main():
    manifest=json.loads((FOLDER/'manifest.json').read_text(encoding='utf-8'))
    reports={}
    for split in ('development','heldout'):
        print('Scoring '+split,flush=True)
        reports[split]=score(FOLDER/split,model_names=('pella',))
    profile=build_profile(manifest,reports['development'],reports['heldout'])
    profile['manifest_sha256']=hashlib.sha256((FOLDER/'manifest.json').read_bytes()).hexdigest()
    write_json(FOLDER/'profile.json',profile)
    write_json(ROOT/'audio_lab/models/source-detectors/pella/source_policy.json',profile)
    print(json.dumps({'development':profile['development_metrics'],
                      'heldout':profile['heldout_metrics'],'parameters':profile['parameters'],
                      'screening_passed':profile['heldout_screening_passed'],
                      'production_validated':False},ensure_ascii=True,indent=2),flush=True)


if __name__=='__main__':main()
