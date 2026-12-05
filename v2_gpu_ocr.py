"""Isolated CUDA OCR dependencies; fail rather than fall back to CPU."""
import os,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DLLS=[]
def configure():
    vendor=ROOT/'vendor/ocr_gpu'
    if not vendor.exists():raise RuntimeError('GPU OCR runtime is not installed in the v2 directory')
    sys.path.insert(0,str(vendor))
    if os.name=='nt':
        for base in (ROOT/'vendor/ocr_cuda',ROOT/'vendor/ocr_cufft',ROOT/'vendor/ocr_cudnn'):
            dirs={p.parent for p in base.rglob('*.dll')} if base.exists() else set()
            for d in dirs:
                DLLS.append(os.add_dll_directory(str(d)))
                os.environ['PATH']=str(d)+os.pathsep+os.environ.get('PATH','')
        # ORT loads providers with its own LoadLibrary search flags. Explicit
        # absolute preloads avoid relying on add_dll_directory propagation.
        import ctypes
        for p in (ROOT/'vendor/ocr_cuda/nvidia/cuda_runtime/bin/cudart64_12.dll',
                  ROOT/'vendor/ocr_cufft/nvidia/cufft/bin/cufft64_11.dll',
                  ROOT/'vendor/ocr_cuda/nvidia/cublas/bin/cublasLt64_12.dll',
                  ROOT/'vendor/ocr_cuda/nvidia/cublas/bin/cublas64_12.dll',
                  ROOT/'vendor/ocr_cudnn/nvidia/cudnn/bin/cudnn64_9.dll'):
            DLLS.append(ctypes.WinDLL(str(p)))
    import onnxruntime as ort
    if 'CUDAExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError('GPU OCR CUDAExecutionProvider unavailable; CPU fallback prohibited')
    from rapidocr_onnxruntime.utils.infer_engine import OrtInferSession
    original=OrtInferSession._init_sess_opts
    def options(config):
        result=original(config)
        # ORT assigns dynamic tensor-shape bookkeeping to CPU by design.
        # Do not claim it is GPU math. Require CUDA for model inference and
        # audit node placement in the real probe; reject whole-model fallback.
        if os.environ.get('AUTOHELPER_OCR_PROFILE')=='1':
            result.enable_profiling=True
            result.profile_file_prefix=str(ROOT/'artifacts/v2_ocr_nodes')
        return result
    OrtInferSession._init_sess_opts=staticmethod(options)
    OrtInferSession._get_ep_list=lambda self:[('CUDAExecutionProvider',{
        'device_id':0,'cudnn_conv_algo_search':'HEURISTIC','arena_extend_strategy':'kSameAsRequested',
        'cudnn_conv_use_max_workspace':'0','gpu_mem_limit':1536*1024*1024})]
    # RapidOCR's verifier also uses these flags.
    check=OrtInferSession._verify_providers
    def verify(self):
        self.use_cuda=True;self.use_directml=False
        if self.session.get_providers()[0]!='CUDAExecutionProvider':
            raise RuntimeError('GPU OCR session fell back to CPU')
        check(self)
    OrtInferSession._verify_providers=verify
    return {'det_use_cuda':True,'cls_use_cuda':True,'rec_use_cuda':True,
            'det_limit_type':'max','det_limit_side_len':2000,
            'intra_op_num_threads':1,'inter_op_num_threads':1}

def evidence(engine):
    sessions={}
    for name in ('text_det','text_cls','text_rec'):
        obj=getattr(engine,name)
        sess=getattr(obj,'infer',None)
        if sess is None:sess=getattr(obj,'session',None)
        providers=sess.session.get_providers()
        if providers[0]!='CUDAExecutionProvider':raise RuntimeError(name+' is not on GPU')
        sessions[name]=providers
    return {'device':'cuda','whole_model_cpu_fallback_prohibited':True,
            'cpu_shape_bookkeeping_allowed':True,'sessions':sessions}
