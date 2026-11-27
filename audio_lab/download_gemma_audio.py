"""Resume bounded HTTP ranges and verify the pinned official weight hash."""
import argparse,concurrent.futures,hashlib,json,time,urllib.request,shutil
from pathlib import Path
REVISION='4adf15748de9e1a0097b6274cee9c15836c41c37'
SIZE=10246621918
SHA='2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550'
DEST=Path(__file__).resolve().parent/'models'/'gemma4-e2b-audio'
URL='https://huggingface.co/google/gemma-4-E2B-it/resolve/'+REVISION+'/model.safetensors'
def download_weight(destination,url,size,sha,filename='model.safetensors'):
    DEST=Path(destination);URL=url;SIZE=size;SHA=sha
    if Path(filename).name!=filename:raise ValueError('Expected a plain weight filename')
    DEST.mkdir(parents=True,exist_ok=True)
    final=DEST/filename
    def file_hash(path):
        digest=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
        return digest.hexdigest()
    if final.exists():
        if file_hash(final)!=SHA:raise ValueError('Existing checkpoint hash mismatch')
        return final
    partial=DEST/(filename+'.ranged'); ledger=DEST/(filename+'.ranges.json')
    done=set(json.loads(ledger.read_text()) if ledger.exists() else [])
    chunk=8*1024*1024
    def fetch(index):
        start=index*chunk;end=min(start+chunk,SIZE)-1
        for attempt in range(4):
            try:
                req=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}'})
                with urllib.request.urlopen(req,timeout=40) as response:
                    if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{SIZE}':
                        raise ValueError('Range response mismatch')
                    data=response.read()
                if len(data)!=end-start+1:raise ValueError('Incomplete range')
                with partial.open('r+b') as stream:stream.seek(start);stream.write(data)
                return index
            except Exception:
                if attempt==3:raise
                time.sleep(attempt+1)
    if not partial.exists():
        if shutil.disk_usage(DEST).free<SIZE+2*1024**3:raise RuntimeError('Insufficient free space for candidate checkpoint')
        done=set()
        with partial.open('wb') as stream:stream.truncate(SIZE)
    count=(SIZE+chunk-1)//chunk
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for index in pool.map(fetch,(i for i in range(count) if i not in done)):
            done.add(index);ledger.write_text(json.dumps(sorted(done)))
            if len(done)%32==0:print(f'{min(len(done)*chunk,SIZE)/SIZE:.1%} verified ranges downloaded',flush=True)
    if file_hash(partial)!=SHA:raise ValueError('Checkpoint hash mismatch')
    partial.replace(final)
    print('Complete; SHA256 verified. Offline candidate only.',flush=True)
    return final
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--variant',choices=['e2b','e4b'],default='e2b')
    args=parser.parse_args()
    model_name='google/gemma-4-E2B-it'
    if args.variant=='e4b':
        REVISION='4ecc2ba63bcac23ba4a767fc87025b1450f84c9c'
        SIZE=15992595884
        SHA='cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503'
        DEST=DEST.with_name('gemma4-e4b-audio');model_name='google/gemma-4-E4B-it'
        URL='https://huggingface.co/'+model_name+'/resolve/'+REVISION+'/model.safetensors'
    from huggingface_hub import snapshot_download
    snapshot_download(model_name,revision=REVISION,local_dir=DEST,
        allow_patterns=['*.json','*.model','*.jinja','*.txt','LICENSE*'],max_workers=3)
    download_weight(DEST,URL,SIZE,SHA)
    (DEST/'source.json').write_text(json.dumps({'model':model_name,'revision':REVISION,'sha256':SHA,'qualified':False},indent=2))
