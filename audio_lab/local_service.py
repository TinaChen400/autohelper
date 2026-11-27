"""Start the user's installed Ollama locally, hidden, without any model pull."""
import os
from pathlib import Path
import shutil
import subprocess
import time
import urllib.error
from audio_lab.local_reasoner import request,MODEL


def ensure_service(root,cancel=None,*,on_status=None,startup_timeout=60):
    root=Path(root)
    def check_cancel():
        if cancel is not None and cancel.is_set():
            raise RuntimeError('已取消等待本机模型服务。')
    check_cancel()
    def ready():
        rows=request('/api/tags',timeout=2).get('models',[])
        if not any(row.get('name')==MODEL and row.get('size',0)>1_000_000_000 for row in rows):
            raise RuntimeError('本机缺少已验收的Qwen3 8B模型；不会自动下载或改用云端。')
        return True
    try:
        ready();return {'state':'ready','started':False}
    except (urllib.error.URLError,TimeoutError,ConnectionError):pass
    exe=shutil.which('ollama.exe') or str(Path.home()/'AppData/Local/Programs/Ollama/ollama.exe')
    if not Path(exe).is_file():raise RuntimeError('找不到本机Ollama程序。')
    candidates=[Path(os.environ['OLLAMA_MODELS'])] if os.environ.get('OLLAMA_MODELS') else []
    candidates.extend([Path('D:/.ollama/models'),Path.home()/'.ollama/models'])
    model_root=next((p for p in candidates if (p/'manifests/registry.ollama.ai/library/qwen3/8b').exists()),None)
    if model_root is None:raise RuntimeError('找不到本机Qwen3模型文件；不会调用云端。')
    environment=os.environ.copy();environment.update(OLLAMA_MODELS=str(model_root),OLLAMA_HOST='127.0.0.1:11434',OLLAMA_NO_CLOUD='1')
    from resource_limits import worker_environment
    environment=worker_environment(environment)
    folder=root/'artifacts/local_service';folder.mkdir(parents=True,exist_ok=True)
    with (folder/'stdout.log').open('a',encoding='utf-8') as stdout,(folder/'stderr.log').open('a',encoding='utf-8') as stderr:
        process=subprocess.Popen([exe,'serve'],env=environment,stdout=stdout,stderr=stderr,cwd=root,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if on_status:on_status('正在启动本机模型服务，首次启动最多等待 '+str(startup_timeout)+' 秒；可以暂停取消。')
    deadline=time.monotonic()+startup_timeout
    while time.monotonic()<deadline:
        check_cancel()
        try:
            ready();return {'state':'ready','started':True,'pid':process.pid}
        except (urllib.error.URLError,TimeoutError,ConnectionError):
            if process.poll() is not None:raise RuntimeError('本机模型服务启动失败，已保留日志。')
            if cancel is not None:
                cancel.wait(.25)
            else:
                time.sleep(.25)
    raise RuntimeError('等待本机模型服务超时。')
