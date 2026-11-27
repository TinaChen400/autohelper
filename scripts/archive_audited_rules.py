"""Archive the audited sources and reproducible offline evidence, never live UI."""
import hashlib,json,os,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    dest=ROOT/'backups/rules_20261127'
    report=json.loads((ROOT/'artifacts/original_audio_regression_check/report.json').read_text(encoding='utf-8'))
    files=set()
    for p in ROOT.iterdir():
        if p.is_file() and p.suffix.lower() in ('.py','.md','.bat','.cmd','.json','.png'):files.add(p)
    excluded={'__pycache__','models','sessions','calibration_runtime','inference_runtime','omni_legacy_runtime','voxtral_runtime','runtimes'}
    for name in ('audio_lab','scripts','tests','assets','docs'):
        for base,dirs,names in os.walk(ROOT/name):
            dirs[:]=[d for d in dirs if d not in excluded and not d.startswith('.')]
            files.update(Path(base)/n for n in names if not n.endswith('.pyc'))
    for n in report['incident_evidence_sha256']:files.add(ROOT/n)
    for name in ('original_audio_regression_check','nov24_b_timer_validation','nov24_1223_direct_fill_validation','nov24_1234_direct_fill_validation','resume_online_validation'):
        files.update(p for p in (ROOT/'artifacts'/name).rglob('*') if p.is_file())
    for p in (ROOT/'audio_lab/models').rglob('source.json'):files.add(p)
    manifest={'scope':'offline audited source and regression evidence; weights and environments external','python':sys.version,'files':{p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)}}
    if '--dry-run' in sys.argv:
        print(json.dumps({'files':len(files),'bytes':sum(p.stat().st_size for p in files)}));return
    if not report['passed']:raise RuntimeError('Full regression did not pass')
    for n,h in report['source_sha256'].items():
        if digest(ROOT/n)!=h:raise RuntimeError('Source changed after validation: '+n)
    dest.mkdir(parents=True,exist_ok=True)
    archive=dest/'audited_source_and_evidence.zip';outside=dest/'audited_manifest.json'
    if archive.exists() or outside.exists():raise FileExistsError('Immutable archive already exists')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for n in manifest['files']:z.write(ROOT/n,n)
        z.writestr('ARCHIVE_MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(archive) as z:
        for n,h in manifest['files'].items():
            if hashlib.sha256(z.read(n)).hexdigest()!=h:raise RuntimeError('Archive mismatch: '+n)
    outside.write_text(json.dumps({**manifest,'zip_sha256':digest(archive),'verified_all_archived_files':True},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'archive':str(archive),'files':len(files),'verified':True}))
if __name__=='__main__':main()
