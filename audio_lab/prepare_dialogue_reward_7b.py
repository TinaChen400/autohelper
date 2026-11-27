"""Fetch a pinned dialogue-specific candidate; never execute repository code."""
import json,shutil,urllib.request
from pathlib import Path
from huggingface_hub import snapshot_download
from audio_lab.download_gemma_audio import download_weight

MODEL='MYJOKERML/SDiaReward-7B'
REVISION='5119425ba2f77b2860998290d0d469b5c411b3ff'
DEST=Path(__file__).resolve().parent/'models/sdia-reward-7b'

def main():
    metadata=json.load(urllib.request.urlopen(
        'https://huggingface.co/api/models/'+MODEL+'/revision/'+REVISION+'?blobs=true',timeout=30))
    if metadata['sha']!=REVISION or metadata.get('cardData',{}).get('license')!='apache-2.0':
        raise RuntimeError('Unexpected revision or license')
    weights=[r for r in metadata['siblings'] if r['rfilename'].endswith('.safetensors')]
    DEST.mkdir(parents=True,exist_ok=True)
    missing=sum(r['lfs']['size'] for r in weights if not (DEST/r['rfilename']).exists())
    if shutil.disk_usage(DEST).free<missing+2*1024**3:raise RuntimeError('Insufficient free space')
    snapshot_download(MODEL,revision=REVISION,local_dir=DEST,
        allow_patterns=['*.json','*.txt','*.jinja','LICENSE*'],max_workers=3)
    records=[]
    for row in weights:
        name=row['rfilename'];size=row['lfs']['size'];digest=row['lfs']['sha256']
        print('Fetching '+name,flush=True)
        download_weight(DEST,'https://huggingface.co/'+MODEL+'/resolve/'+REVISION+'/'+name,size,digest,name)
        records.append({'filename':name,'bytes':size,'sha256':digest})
    (DEST/'source.json').write_text(json.dumps({'model':MODEL,'revision':REVISION,'license':'apache-2.0',
        'weights':records,'qualified':False,'remote_code_executed':False},indent=2),encoding='utf-8')
    print('Pinned candidate verified; independent tests still required.',flush=True)

if __name__=='__main__':main()
