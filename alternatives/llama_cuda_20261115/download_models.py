"""Fetch pinned public model data into this alternative only; no remote code."""
import concurrent.futures,hashlib,json,time,urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parent
REVISION='2a8538c2e2d4687953a86c422c7c623cfd022880'
FILES=[('gemma-4-E2B-it-Q8_0.gguf',4967491520,'c36d5e6be0d91124d8b995f5ad4e1ab0d307f6d95cdd08308820350dbd96ad15'),
       ('mmproj-gemma-4-E2B-it-BF16.gguf',986833696,'81a9cc75a12f1cd9fa91d69896794e1791489c423a59fbf0d50cf5ad633493c0')]


def download(row):
    name,size,expected=row;folder=ROOT/'models';folder.mkdir(exist_ok=True)
    final=folder/name;part=folder/(name+'.part')
    if not final.exists():
        offset=part.stat().st_size if part.exists() else 0
        if offset>size:raise ValueError('Partial file exceeds expected size')
        url=f'https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/{REVISION}/{name}'
        headers={'Range':f'bytes={offset}-'} if offset else {}
        with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=60) as response:
            if offset and (response.status!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {offset}-')):
                raise ValueError('Server did not honor exact resume range')
            last=time.monotonic()
            with part.open('ab' if offset else 'wb') as output:
                while block:=response.read(4*1024*1024):
                    output.write(block);offset+=len(block)
                    if offset>size:raise ValueError('Download exceeds pinned size')
                    if time.monotonic()-last>20:
                        print(f'{name}: {offset/size:.0%}',flush=True);last=time.monotonic()
        if offset!=size:raise ValueError('Incomplete download')
    path=final if final.exists() else part
    digest=hashlib.sha256()
    with path.open('rb') as source:
        while block:=source.read(8*1024*1024):digest.update(block)
    if path.stat().st_size!=size or digest.hexdigest()!=expected:raise ValueError('Pinned model SHA256 mismatch: '+name)
    if path==part:part.rename(final)
    print(name+': SHA256 verified',flush=True)
    return {'filename':name,'bytes':size,'sha256':expected}


if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        files=list(pool.map(download,FILES))
    (ROOT/'models/source.json').write_text(json.dumps({'repository':'ggml-org/gemma-4-E2B-it-GGUF',
        'revision':REVISION,'files':files,'remote_code_executed':False,'qualified_for_live_submit':False},indent=2),encoding='utf-8')
