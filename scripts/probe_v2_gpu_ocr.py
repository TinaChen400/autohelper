import os,sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['AUTOHELPER_WORKFLOW_V2']='1'
os.environ['AUTOHELPER_OCR_PROFILE']='1'
(ROOT/'artifacts').mkdir(exist_ok=True)
from v2_gpu_ocr import configure,evidence
options=configure()
from rapidocr_onnxruntime import RapidOCR
from PIL import Image
import numpy as np
from v2_handbook import record,exception
try:
    began=time.monotonic()
    options['rec_model_path']=str(ROOT/'audio_lab/models/english-ocr/en_PP-OCRv4_rec_mobile.onnx')
    engine=RapidOCR(**options)
    runtime=evidence(engine)
    path=ROOT/'assets/task_type_snapshots/overall_preference_rationale/page.png'
    rows,elapsed=engine(np.array(Image.open(path).convert('RGB'))[:,:,::-1])
    assignments={}
    for name in ('text_det','text_cls','text_rec'):
        obj=getattr(engine,name);wrapper=getattr(obj,'infer',None) or obj.session
        events=json.loads(Path(wrapper.session.end_profiling()).read_text())
        kernels=[e['args'] for e in events if e.get('cat')=='Node' and e.get('args',{}).get('provider')]
        assignments[name]={p:sorted(set(k.get('op_name') for k in kernels if k['provider']==p)) for p in set(k['provider'] for k in kernels)}
        cpu=assignments[name].get('CPUExecutionProvider',[])
        if set(cpu)-{'Shape','Gather','Slice','Unsqueeze','Squeeze','Concat','Cast','Reshape','ConstantOfShape','Mul','Add','Div','Sub'}:
            raise RuntimeError('Unexpected OCR computation on CPU: '+str(cpu))
        if 'CUDAExecutionProvider' not in assignments[name]:raise RuntimeError('No real CUDA kernels observed: '+name)
    result={**runtime,'node_assignments':assignments,'seconds':time.monotonic()-began,'lines':len(rows or []),
            'text':[r[1] for r in rows or []]}
    record('gpu_ocr_probe_succeeded',**result)
    (ROOT/'artifacts').mkdir(exist_ok=True)
    (ROOT/'artifacts/v2_gpu_ocr_probe.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))
except Exception as exc:
    exception('gpu_ocr_probe_failed',exc,stage='gpu_ocr_probe');raise
