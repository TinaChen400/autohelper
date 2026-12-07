"""Audit every new reachable blob, not just the tip, before publishing V2."""
import subprocess,re,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE='00b3db42abb82d7a614d552d377dac80b97f61d9'

def git(*args,input=None):
    return subprocess.run(['git','-c','core.quotePath=false',*args],cwd=ROOT,input=input,
                          stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True).stdout

def main():
    rows=git('rev-list','--objects','HEAD','^'+BASE).decode('utf-8').splitlines()
    paths={r.split(' ',1)[0]:r.split(' ',1)[1] for r in rows if ' ' in r}
    ids=[r.split(' ',1)[0] for r in rows]
    metadata=git('cat-file','--batch-check=%(objectname) %(objecttype) %(objectsize)',input=('\n'.join(ids)+'\n').encode()).decode().splitlines()
    findings=[];blobs=[]
    forbidden=re.compile(r'(^|/)(?:artifacts|backups|notes|sessions|\.venv|\.venv_gpu|vendor)(?:/|$)|(^|/)(?:\.env(?:\..*)?|notification_settings\.json|calibration\.json)$|\.(?:wav|mp3|flac|m4a|mp4|webm|safetensors|gguf|pt|pth|ckpt|pem|key|p12|pfx|log)$',re.I)
    secrets={
        'private_key':re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
        'github_token':re.compile(r'\bgh[pousr]_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{50,}\b'),
        'openai_token':re.compile(r'\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}\b'),
        'huggingface_token':re.compile(r'\bhf_[A-Za-z0-9]{25,}\b'),
        'aws_access_key':re.compile(r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b'),
        'telegram_token':re.compile(r'\b\d{7,12}:[A-Za-z0-9_-]{30,}\b')}
    literal=re.compile(r'''["']?(?:api_key|bot_token|access_token|secret_key|password)["']?\s*[:=]\s*["']([^"'\r\n]{16,})["']''',re.I)
    for line in metadata:
        oid,kind,size=line.split();size=int(size)
        if kind!='blob':continue
        path=paths.get(oid,'<unnamed blob>');blobs.append({'path':path,'bytes':size,'oid':oid})
        if forbidden.search(path):findings.append({'path':path,'kind':'private_runtime_or_binary_path','oid':oid})
        if size>=100_000_000:findings.append({'path':path,'kind':'oversized_blob','oid':oid})
        if size<=8_000_000 and Path(path).suffix.lower() not in ('.png','.jpg','.jpeg','.pdf','.ico','.gif'):
            data=git('cat-file','blob',oid).decode('utf-8',errors='replace')
            for name,pattern in secrets.items():
                if pattern.search(data):findings.append({'path':path,'kind':name,'oid':oid})
            for match in literal.finditer(data):
                value=match[1]
                if value.startswith(('YOUR_','REPLACE_','<')) or len(set(value))<=2:continue
                findings.append({'path':path,'kind':'credential_literal_requires_review','oid':oid})
    report={'passed':not findings,'base':BASE,'head':git('rev-parse','HEAD').decode().strip(),
            'new_commits':int(git('rev-list','--count','HEAD','^'+BASE)),
            'new_objects':len(ids),'new_blobs':len(blobs),'findings':findings,
            'largest_blobs':sorted(blobs,key=lambda b:b['bytes'],reverse=True)[:8],
            'scope':'All blobs reachable from V2 and not reachable from verified remote main; no secret values printed.'}
    output=ROOT/'artifacts/v2_publish_audit_2026-12-07.json';output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))
    return 0 if report['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
