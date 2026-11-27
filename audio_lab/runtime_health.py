"""Probe installed CUDA runtime separately from CPU speaker evidence workers."""
import json
import hashlib
import os
import sys
from pathlib import Path
import subprocess
import time


class RuntimeUnavailable(RuntimeError):
    pass


def require_cpu_audio(root):
    """Check only the explicitly selected, already installed CPU runtime."""
    from model_process import configure_headless_model_errors
    configure_headless_model_errors()
    root=Path(root).resolve();exe=root/'audio_lab/.venv/Scripts/python.exe'
    if not exe.is_file():raise RuntimeUnavailable('CPU 音频运行时不存在。')
    cache=root/'artifacts/runtime_health/cpu_probe.json'
    dll=exe.parent.parent/'Lib/site-packages/torch/lib/torch_python.dll'
    fingerprint=[str(exe),exe.stat().st_mtime_ns,dll.stat().st_mtime_ns if dll.exists() else None]
    try:
        prior=json.loads(cache.read_text(encoding='utf-8'))
        if prior['fingerprint']==fingerprint and 0<=time.time()-prior['at']<120 and prior['result']['ready']:
            return prior['result']
    except (OSError,ValueError,KeyError,TypeError):pass
    try:
        completed=subprocess.run([str(exe),'-c',
            'import json,torch; from transformers import AutoProcessor,Gemma4ForConditionalGeneration; '
            'print(json.dumps({"torch":torch.__version__,"device":"cpu"}))'],
            capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=60,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if completed.returncode:raise RuntimeUnavailable((completed.stderr or completed.stdout)[-1800:])
        details=json.loads(completed.stdout.strip().splitlines()[-1])
    except (OSError,ValueError,subprocess.TimeoutExpired) as exc:
        raise RuntimeUnavailable('CPU 音频环境检查失败：'+str(exc)) from exc
    result={'ready':True,'runtime':str(exe),'device':'cpu','details':details}
    from audio_lab.durable_io import write_json
    write_json(cache,{'fingerprint':fingerprint,'at':time.time(),'result':result})
    return result


def probe_cuda(root,*,timeout=45,force=False):
    from model_process import configure_headless_model_errors
    configure_headless_model_errors()
    root=Path(root).resolve();exe=root/'audio_lab/.venv_gpu/Scripts/python.exe'
    if not exe.exists():return {'ready':False,'reason':'GPU Python runtime missing','runtime':str(exe)}
    from audio_lab.durable_io import write_json
    dll=root/'audio_lab/.venv_gpu/Lib/site-packages/torch/lib/torch_python.dll'
    fingerprint=[str(exe),exe.stat().st_mtime_ns,dll.stat().st_mtime_ns if dll.exists() else None,
        sys.executable,hashlib.sha256(os.environ.get('PATH','').encode()).hexdigest(),
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest()]
    cache=root/'artifacts/runtime_health/cuda_probe.json'
    cache.parent.mkdir(parents=True,exist_ok=True)
    try:
        prior=json.loads(cache.read_text(encoding='utf-8'))
        ttl=120 if prior['result']['ready'] else 10
        if not force and prior['fingerprint']==fingerprint and 0<=time.time()-prior['at']<ttl:
            return {**prior['result'],'cached':True}
    except (OSError,ValueError,KeyError,TypeError):pass
    def save(result):
        write_json(cache,{'fingerprint':fingerprint,'at':time.time(),'result':result})
        return result
    try:
        run=subprocess.run([str(exe),'-c',
            'import torch,json; available=torch.cuda.is_available(); '
            'value=torch.arange(1024,device="cuda",dtype=torch.float32).sum().item() if available else None; '
            'print(json.dumps({"cuda":available,"torch":torch.__version__,"kernel_sum":value}))'],
            capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=timeout,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if run.returncode:return save({'ready':False,'reason':(run.stderr or run.stdout)[-2400:],'runtime':str(exe)})
        data=json.loads(run.stdout.strip().splitlines()[-1])
        ready=data.get('cuda') is True and data.get('kernel_sum')==523776.0
        return save({'ready':ready,'reason':'ready' if ready else 'CUDA audio kernel unavailable',
            'runtime':str(exe),'details':data})
    except (OSError,subprocess.TimeoutExpired,ValueError) as exc:
        return save({'ready':False,'runtime':str(exe),'reason':str(exc)})


def require_cuda(root):
    result=probe_cuda(root)
    if not result['ready']:
        reason=result['reason']
        if 'WinError 4551' in reason:
            # Keep the complete traceback in cuda_probe.json, not the tiny UI.
            reason=('Windows 应用程序控制策略阻止加载音频模型 DLL（WinError 4551）。'
                    '请由系统管理员检查 Smart App Control / 代码完整性策略及软件签名；'
                    '助手不会关闭或绕过安全策略。详细记录：artifacts/runtime_health/cuda_probe.json')
        raise RuntimeUnavailable('模型运行环境不可用，停止重复尝试：'+reason)
    return result


def require_reference_runtime(root,backend=None):
    """Run the same installed identity model on CPU if CUDA cannot load."""
    try:return {**require_cuda(root),'device':'cuda',**({'identity_backend':backend} if backend else {})}
    except RuntimeUnavailable as gpu_error:
        try:
            status=require_cpu_reference(root,backend) if backend else require_cpu_reference(root)
            return {**status,'fallback':True,'gpu_error':str(gpu_error)}
        except RuntimeUnavailable as cpu_error:
            raise RuntimeUnavailable('参考声音身份复核启动失败；GPU：'+str(gpu_error)+'；CPU：'+str(cpu_error)) from cpu_error


def require_cpu_reference(root,backend=None):
    from model_process import configure_headless_model_errors
    configure_headless_model_errors()
    root=Path(root).resolve();exe=root/'audio_lab/.venv/Scripts/python.exe'
    if not exe.is_file():raise RuntimeUnavailable('CPU 音频运行时不存在。')
    specialist=backend=='wavlm_speaker_verification_v1'
    model=root/('audio_lab/models/wavlm-base-plus-sv' if specialist else 'audio_lab/models/conversation-omni')
    if not (model/('pytorch_model.bin' if specialist else 'model.safetensors.index.json')).is_file():raise RuntimeUnavailable('本机参考声音身份模型权重缺失。')
    script=('import sys,json; sys.path.insert(0,sys.argv[1]); import torch; '
            'from transformers import Qwen2_5OmniProcessor,Qwen2_5OmniThinkerForConditionalGeneration; '
            'x=torch.ones((4,4),dtype=torch.float32); y=x@x; '
            'print(json.dumps({"device":"cpu","torch":torch.__version__,"kernel_sum":float(y.sum())}))')
    if specialist:script=script.replace('from transformers import Qwen2_5OmniProcessor,Qwen2_5OmniThinkerForConditionalGeneration;',
        'from transformers import Wav2Vec2FeatureExtractor,WavLMForXVector;')
    try:
        run=subprocess.run([str(exe),'-c',script,str(root if specialist else root/'audio_lab/omni_legacy_runtime')],
            capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=60,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if run.returncode:raise RuntimeUnavailable((run.stderr or run.stdout)[-1800:])
        details=json.loads(run.stdout.strip().splitlines()[-1])
        if details.get('kernel_sum')!=64.:raise RuntimeUnavailable('CPU 身份复核计算检查未通过。')
    except (OSError,ValueError,subprocess.TimeoutExpired) as exc:
        raise RuntimeUnavailable('CPU 身份复核环境检查失败：'+str(exc)) from exc
    return {'ready':True,'runtime':str(exe),'device':'cpu','details':details,**({'identity_backend':backend} if backend else {})}


def review_reference(folder,root,backend=None):
    """Never import CUDA-only AudioReviewer into the CPU evidence process."""
    from audio_lab.durable_io import write_json
    folder=Path(folder)
    try:gpu_required=json.loads((folder/'task_variant.json').read_text(encoding='utf-8')).get('gpu_required') is True
    except (OSError,ValueError):gpu_required=False
    try:
        status=({**require_cuda(root),'device':'cuda',**({'identity_backend':backend} if backend else {})}
                if gpu_required else require_reference_runtime(root,backend) if backend else require_reference_runtime(root))
    except RuntimeUnavailable as exc:status={'ready':False,'reason':str(exc)}
    result=_review_reference_with_runtime(folder,root,status)
    if not gpu_required and status.get('device')=='cuda' and result.get('runtime_unavailable'):
        # A successful CUDA kernel probe does not prove model/DLL loading will
        # succeed. Retry once on the installed CPU identity backend, not on a
        # weaker text-only model, and retain the real GPU failure.
        write_json(folder/'reference_gpu_failure.json',result)
        try:
            cpu=require_cpu_reference(root,backend) if backend else require_cpu_reference(root)
            cpu.update(fallback=True,gpu_error=result.get('runtime_error') or (result.get('runtime') or {}).get('reason'))
        except RuntimeUnavailable as exc:
            result['cpu_error']=str(exc)
            return result
        return _review_reference_with_runtime(folder,root,cpu)
    return result


def _review_reference_with_runtime(folder,root,status):
    from audio_lab.durable_io import write_json
    write_json(folder/'reference_runtime.json',status)
    if not status['ready']:
        return {'judgment':'Unknown','checks':[],'runtime_unavailable':True,'runtime':status}
    device=status.get('device','cuda')
    log_path=folder/('reference_role_cpu.log' if device=='cpu' else 'reference_role_gpu.log')
    with log_path.open('w',encoding='utf-8') as log:
        try:
            specialist=status.get('identity_backend')=='wavlm_speaker_verification_v1'
            command=[status['runtime'],str(Path(root)/('audio_lab/speaker_identity_review.py' if specialist else 'audio_lab/reference_role_review.py')),str(folder)]
            if device=='cpu' or specialist:command.extend(['--device',device])
            from resource_limits import limited_command,worker_environment
            run=subprocess.run(limited_command(command),env=worker_environment(),
                stdout=log,stderr=subprocess.STDOUT,timeout=3000 if device=='cpu' else 300,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        except (OSError,subprocess.TimeoutExpired) as exc:
            return {'judgment':'Unknown','checks':[],'runtime_unavailable':True,'runtime_error':str(exc),'runtime':status}
    if run.returncode:
        code=run.returncode
        return {'judgment':'Unknown','checks':[],'runtime_unavailable':True,
            'runtime_error':device.upper()+' 模型进程异常退出：'+str(code)+' (0x'+format(code & 0xffffffff,'08X')+')；'+
                log_path.read_text(encoding='utf-8',errors='replace')[-1800:],
            'exit_code':code,'runtime':status}
    try:result=json.loads((folder/'reference_role_review.json').read_text(encoding='utf-8'))
    except (OSError,ValueError) as exc:
        return {'judgment':'Unknown','checks':[],'runtime_unavailable':True,'runtime_error':'模型结果文件未完整生成：'+str(exc),'runtime':status}
    result['runtime']=status
    return result
