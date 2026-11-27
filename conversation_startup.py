"""Local runtime selection; each form still enforces its evidence checks."""
from audio_lab.runtime_health import RuntimeUnavailable


def prepare_runtime(root,*,cpu_requested=False,agent_assisted=False,automatic_votes=False,gpu_required=False):
    from audio_lab.runtime_health import require_cpu_audio,require_cuda
    if cpu_requested:
        if gpu_required:raise RuntimeUnavailable('GPU-only 模式不能同时指定 CPU。')
        if not agent_assisted:
            raise RuntimeUnavailable('CPU 听评需要开启完整证据复核模式。')
        result=require_cpu_audio(root)
        return {'device':'cpu','fallback':False,'runtime':result.get('runtime') if isinstance(result,dict) else None,
                'notice':'使用本机 CPU 完整音频听评；五项题经完整证据与换序核验后回填，速度较慢。'}
    try:
        result=require_cuda(root)
        return {'device':'cuda','fallback':False,'runtime':result.get('runtime') if isinstance(result,dict) else None,
                'notice':'GPU 音频运行环境已就绪。'}
    except RuntimeUnavailable as gpu_error:
        # CPU can run the full five-field evidence workflow. Availability is
        # separate from its per-question agreement and submission checks.
        if gpu_required or not agent_assisted:raise
        try:result=require_cpu_audio(root)
        except RuntimeUnavailable as cpu_error:
            raise RuntimeUnavailable('GPU 启动失败：'+str(gpu_error)+'；CPU 启动也失败：'+str(cpu_error)) from cpu_error
        cause='Windows 阻止 GPU 模型 DLL（WinError 4551）' if '4551' in str(gpu_error) else 'GPU 音频环境不可用'
        return {'device':'cpu','fallback':True,'gpu_error':str(gpu_error),
                'runtime':result.get('runtime') if isinstance(result,dict) else None,
                'notice':cause+'，已改用本机 CPU 完整音频听评；五项题需通过完整证据与换序核验，速度较慢。'}
