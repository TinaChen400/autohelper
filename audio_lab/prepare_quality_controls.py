"""Independent, reproducible two-speaker intervention benchmark from local Piper.

Known degradations provide control labels, not subjective human preferences.
Neither original A/B audio nor recorded selections enter this benchmark.
"""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from audio_lab.durable_io import write_json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/quality_controls_v1';OUT.mkdir(exist_ok=True)
PARTS=OUT/'parts';PARTS.mkdir(exist_ok=True)
PIPER=ROOT.parent/'stroybook/models/piper/piper/piper.exe'
VOICES=ROOT.parent/'stroybook/models/piper/voices'
SCRIPTS=[
    ['My bicycle brakes are making a strange noise. Do you know what I should check?',
     'Look at the brake pads first. They might be rubbing against the wheel.',
     'That sounds possible. Could you help me check them after lunch?',
     'Of course. Bring your bicycle over and we can have a look together.'],
    ['What time does our train leave tomorrow morning? I want to make sure we arrive early.',
     'It leaves at nine. Shall we meet near the main entrance at eight thirty?',
     'Yes, that gives us enough time to get coffee and find the platform.',
     'Perfect. I will send you a message when I get to the station.'],
    ['Could you taste this soup? I think it needs something, but I am not sure what.',
     'It is quite good already. Try adding just a little salt and some fresh pepper.',
     'You are right. I do not want to put too much in at once.',
     'Exactly. Add a small amount, stir it well, and taste it again.'],
    ['I left my notebook at home, and our lesson is about to start. Have you got any spare paper?',
     'Yes, there are a few blank pages in the back of my folder. Take as many as you need.',
     'Thank you. I will copy these notes into my notebook when I get home.',
     'No problem. We can also compare our notes after the lesson if you want.'],
    ['The plant beside my window has started drooping. I watered it yesterday, so I am a bit confused.',
     'The soil might still be too wet. Check it before you give the plant any more water.',
     'It does feel quite damp. Perhaps I should move it somewhere with more light.',
     'That could help. Give it a few days and see whether the leaves start to recover.'],
    ['This piece of music feels a little too fast when we play it together. What do you think?',
     'I agree. Let us slow it down and practise the difficult part a few times first.',
     'That is a good idea. I keep missing the change just before the final section.',
     'We can start two bars before that change, then gradually bring the speed back up.'],
    ['The weather forecast says there will be heavy rain this afternoon. Should we change our plans?',
     'We could meet inside the museum instead of walking through the park.',
     'That works for me. There is a cafe near the entrance where we can wait for everyone.',
     'Good idea. I will let the others know and bring an umbrella just in case.'],
    ['I have read this problem twice, but I still cannot see how to start. Could you explain the first step?',
     'Sure. Write down the information you already know, then look at what the question is asking for.',
     'I see. I was trying to do all the calculations before organising the information.',
     'That is easy to do. Once the details are clear, the next step usually becomes much simpler.']]
VOICES_PAIRS=[('en_GB-alan-low','en_GB-cori-medium'),('en_GB-alba-medium','en_GB-southern_english_female-low')]
manifest={'scope':'controlled_interventions_not_human_preference_accuracy','cases':[],
    'original_reference_audio_used':False,'recorded_operator_choices_used':False,'seed':20261029}
for index,script in enumerate(SCRIPTS):
    pieces=[];pair=VOICES_PAIRS[index%2]
    for turn,text in enumerate(script):
        path=PARTS/('%02d_%d.wav'%(index,turn))
        if not path.exists():
            result=subprocess.run([str(PIPER),'--model',str(VOICES/(pair[turn%2]+'.onnx')),'--output_file',str(path)],
                input=text,encoding='utf-8',capture_output=True,timeout=60,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if result.returncode:raise RuntimeError(result.stderr)
        audio,rate=sf.read(path,dtype='float32');divisor=math.gcd(rate,16000)
        pieces.append(resample_poly(audio,16000//divisor,rate//divisor).astype(np.float32))
    clean=np.concatenate([part for i,x in enumerate(pieces) for part in ((x,np.zeros(3520,np.float32)) if i<3 else (x,))])
    delayed=np.concatenate([part for i,x in enumerate(pieces) for part in ((x,np.zeros(48000,np.float32)) if i<3 else (x,))])
    gapped=np.concatenate([part for start in range(0,len(clean),12800) for part in (clean[start:start+12800],np.zeros(12800,np.float32))])
    rng=np.random.default_rng(20261029+index)
    noise=rng.normal(0,float(np.sqrt(np.mean(clean**2))),len(clean)).astype(np.float32)
    noisy=np.clip(clean+noise,-.99,.99)
    name='dialogue_%02d'%index;paths={}
    for kind,audio in [('clean',clean),('delayed',delayed),('gapped',gapped),('noisy',noisy)]:
        key=name+'_'+kind;path=OUT/(key+'.wav');sf.write(path,audio,16000,subtype='PCM_16')
        paths[kind]={'key':key,'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest['cases'].append({'id':name,'voices':pair,'script':script,'clips':paths,
        'targets':{'responsiveness':'delayed','naturalness':'gapped','overall':'noisy'}})
    write_json(OUT/'manifest.json',manifest);print(name+' prepared',flush=True)
