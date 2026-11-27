"""Public human controls + existing local Piper, with held-out speakers/voices."""
import hashlib
import io
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts'/'source_calibration'
URL='https://openslr.trmal.net/resources/12/test-clean.tar.gz'
DATASET='openslr/librispeech_asr'
REVISION='71cacbfb7e2354c4226d01e70d77d5fca3d04ba1'
PARQUET='clean/test/0000.parquet'


def main():
    OUT.mkdir(exist_ok=True)
    from huggingface_hub import hf_hub_download
    source_file=Path(hf_hub_download(DATASET,PARQUET,repo_type='dataset',revision=REVISION,local_dir=OUT/'public_data'))
    sys.path.insert(0,str(ROOT/'audio_lab/calibration_runtime'))
    import pyarrow.parquet as pq
    table=pq.read_table(source_file)
    required={'speaker_id','audio','id','text'}
    if not required<=set(table.column_names):raise RuntimeError('Unexpected public dataset schema')
    grouped={}
    for row in table.select(sorted(required)).to_pylist():grouped.setdefault(str(row['speaker_id']),[]).append(row)
    speakers=sorted(grouped);random.Random(20261029).shuffle(speakers)
    selected=[]
    for speaker in speakers:
        for row in sorted(grouped[speaker],key=lambda r:r['id']):
            data,rate=sf.read(io.BytesIO(row['audio']['bytes']),dtype='float32')
            if 8<=len(data)/rate<=20:
                selected.append((speaker,str(row['id'])+'.flac',data,rate,row['text']));break
        if len(selected)==20:break
    if len(selected)!=20:raise RuntimeError('Insufficient speaker-distinct human controls')
    print('Loaded public LibriSpeech controls',flush=True)
    exe=ROOT.parent/'stroybook/models/piper/piper/piper.exe'
    voices=ROOT.parent/'stroybook/models/piper/voices'
    rows=[]
    for index,(speaker,member,data,rate,text) in enumerate(selected):
        split='development' if index<10 else 'heldout'
        folder=OUT/split;folder.mkdir(exist_ok=True)
        base=Path(member).stem
        human=folder/('human_'+base+'.wav')
        sf.write(human,data,rate,subtype='PCM_16')
        voice=(('en_GB-alan-low','en_GB-cori-medium') if split=='development' else
               ('en_GB-alba-medium','en_GB-southern_english_female-low'))[index%2]
        synthetic=folder/('synthetic_'+base+'.wav')
        process=subprocess.run([str(exe),'--model',str(voices/(voice+'.onnx')),'--output_file',str(synthetic)],
            input=text,encoding='utf-8',capture_output=True,timeout=60,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if process.returncode:raise RuntimeError(process.stderr)
        generated,sr=sf.read(synthetic,dtype='float32')
        if sr!=16000:
            divisor=math.gcd(sr,16000);generated=resample_poly(generated,16000//divisor,sr//divisor)
            sf.write(synthetic,generated,16000,subtype='PCM_16')
        for path,label in ((human,'human'),(synthetic,'AI')):
            rows.append({'path':str(path),'split':split,'label':label,'speaker_group':speaker,
                'source_member':member if label=='human' else None,'piper_voice':voice if label=='AI' else None,
                'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'text':text})
        print(split+' '+base+' paired controls ready',flush=True)
    manifest={'public_source':URL,'dataset':DATASET,'dataset_revision':REVISION,'parquet':PARQUET,
        'parquet_sha256':hashlib.sha256(source_file.read_bytes()).hexdigest(),'license':'CC BY 4.0, https://www.openslr.org/12/',
        'sampling':'One utterance per speaker, deterministic seed 20261029; no original A/B labels used.',
        'split_note':'Human speakers and Piper voices are disjoint across splits; only one synthesis engine is covered.',
        'clips':rows,'uploaded_user_audio':False,'real_ui_operated':False}
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
