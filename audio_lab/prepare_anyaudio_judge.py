"""Fetch the pinned Apache-2.0 rubric judge; no downloaded Python executes."""
import json,urllib.request
from pathlib import Path
from huggingface_hub import snapshot_download
from audio_lab.download_gemma_audio import download_weight

MODEL='cucl2/AnyAudio-Judge-7B'
REVISION='f939a6512a00cdd112162a045daf6eac697e338f'
DEST=Path(__file__).resolve().parent/'models'/'anyaudio-judge-7b'
def main():
    url='https://huggingface.co/api/models/'+MODEL+'/revision/'+REVISION+'?blobs=true'
    metadata=json.load(urllib.request.urlopen(url,timeout=30))
    if metadata['sha']!=REVISION:raise RuntimeError('Model revision mismatch')
    snapshot_download(MODEL,revision=REVISION,local_dir=DEST,
        allow_patterns=['*.json','*.txt','*.jinja','LICENSE*'],max_workers=3)
    weights=[]
    for row in metadata['siblings']:
        name=row['rfilename']
        if not name.endswith('.safetensors'):continue
        print('Downloading '+name,flush=True)
        digest=row['lfs']['sha256'];size=row['lfs']['size']
        download_weight(DEST,'https://huggingface.co/'+MODEL+'/resolve/'+REVISION+'/'+name,size,digest,name)
        weights.append({'filename':name,'sha256':digest,'bytes':size})
    (DEST/'source.json').write_text(json.dumps({'model':MODEL,'revision':REVISION,'license':'apache-2.0','weights':weights,'qualified':False},indent=2))
    print('Audio rubric candidate ready; validation required.',flush=True)
if __name__=='__main__':main()
