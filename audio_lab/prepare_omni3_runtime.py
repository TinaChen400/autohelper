"""Pinned local audio candidate; downloading does not qualify it for submission."""
import hashlib,json,urllib.request,zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download

ROOT=Path(__file__).resolve().parent
MODEL='ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF'
REVISION='6e35a28f4a19b18730f8949b0c579c6429649ab8'
FILES=['Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf','mmproj-Qwen3-Omni-30B-A3B-Instruct-Q8_0.gguf']
ASSETS={
 'llama-b12360-bin-win-cuda-12.4-x64.zip':'70c0a244acf39f2f3fd8975a8447884e03fd35f499bf7dc284113845e894c382',
 'cudart-llama-bin-win-cuda-12.4-x64.zip':'8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6'}

def prepare():
    destination=ROOT/'models'/'conversation-omni3-gguf'
    runtime=ROOT/'runtimes'/'llama-b12360-cuda124'
    runtime.mkdir(parents=True,exist_ok=True)
    for name,digest in ASSETS.items():
        archive=runtime/name
        if not archive.exists():
            print('Downloading runtime',name,flush=True)
            urllib.request.urlretrieve('https://github.com/ggml-org/llama.cpp/releases/download/b12360/'+name,archive)
        actual=hashlib.sha256()
        with archive.open('rb') as stream:
            for chunk in iter(lambda:stream.read(8*1024*1024),b''):actual.update(chunk)
        if actual.hexdigest()!=digest:
            raise ValueError('Runtime digest mismatch: '+name)
        with zipfile.ZipFile(archive) as package:
            for entry in package.infolist():
                if not (runtime/entry.filename).resolve().is_relative_to(runtime.resolve()):
                    raise ValueError('Unsafe archive entry')
            package.extractall(runtime)
        print('Verified and extracted',name,flush=True)
    for name in FILES:
        print('Downloading audio model',name,flush=True)
        hf_hub_download(MODEL,name,revision=REVISION,local_dir=destination)
    (destination/'source.json').write_text(json.dumps({'model':MODEL,'revision':REVISION,'files':FILES,'qualified':False},indent=2),encoding='utf-8')
    print('Candidate ready; offline validation required.',flush=True)

if __name__=='__main__':prepare()
