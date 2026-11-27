"""Export the fixed audited source into a NEW directory; never roll back in place."""
import argparse,io,json,subprocess,zipfile
from datetime import datetime
from pathlib import Path,PurePosixPath
ROOT=Path(__file__).resolve().parents[1]
TAG='audit-2026-11-27'
COMMIT='50110bfcbe39bc2591fb7a2a26dd8b848ba4b784'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',type=Path,help='Must not exist; default is a new folder under backups/restored')
    args=parser.parse_args()
    target=(args.destination or ROOT/'backups/restored'/datetime.now().strftime('audit-2026-11-27_%Y%m%d_%H%M%S_%f')).resolve()
    if target.exists():raise SystemExit('Refusing existing destination; no files changed.')
    resolved=subprocess.check_output(['git','rev-parse',TAG+'^{commit}'],cwd=ROOT,text=True).strip()
    if resolved!=COMMIT:raise SystemExit('Tag does not match the pinned audited commit; no files changed.')
    data=subprocess.check_output(['git','archive','--format=zip',COMMIT],cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for item in archive.infolist():
            path=PurePosixPath(item.filename)
            if path.is_absolute() or '..' in path.parts or ':' in item.filename or '\\' in item.filename:
                raise SystemExit('Unsafe archive path; no files changed.')
            if ((item.external_attr>>16)&0o170000)==0o120000:
                raise SystemExit('Symlink in archive; no files changed.')
        target.mkdir(parents=True,exist_ok=False)
        archive.extractall(target)
    print(json.dumps({'source_commit':COMMIT,'tag':TAG,'exported_to':str(target),
        'original_directory_unchanged':True,'runtime_data_copied':False,'dependencies_installed':False,
        'assistant_started':False},ensure_ascii=True,indent=2))
if __name__=='__main__':main()
