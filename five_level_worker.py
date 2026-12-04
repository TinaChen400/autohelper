"""One owned local GPU worker; retain weights, never previous question state."""
import atexit
import json
import queue
import subprocess
import threading
import time
import uuid
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PREFIX='FIVE_LEVEL_REPLY:'
_worker=None
_lock=threading.Lock()


class FiveLevelWorker:
    def __init__(self):
        from reference_delivery import source_hashes
        from resource_limits import limited_command,worker_environment
        self.build=source_hashes();self.responses=queue.Queue();self.ready=False
        self.lock=threading.Lock()
        folder=ROOT/'artifacts/five_level_worker';folder.mkdir(parents=True,exist_ok=True)
        self.log_path=folder/'stderr.log'
        self.log=self.log_path.open('a',encoding='utf-8')
        command=[str(ROOT/'audio_lab/.venv_gpu/Scripts/python.exe'),'-m','audio_lab.reference_delivery_review','--serve']
        self.process=subprocess.Popen(limited_command(command),cwd=ROOT,env=worker_environment(),
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,encoding='utf-8',bufsize=1,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self.reader=threading.Thread(target=self._read,daemon=True);self.reader.start()
        atexit.register(self.close)

    def _read(self):
        try:
            for line in self.process.stdout:
                if line.startswith(PREFIX):
                    self.responses.put(json.loads(line[len(PREFIX):]))
        except (OSError,ValueError) as exc:self.responses.put({'event':'failed','error':str(exc)})

    def _next(self,event,deadline):
        from worker_watch import pulse
        while True:
            if event.is_set():
                self.close();raise RuntimeError('已停止五档音频分析；录音保留。')
            if time.monotonic()>deadline:
                self.close();raise RuntimeError('五档音频模型等待超时；录音保留。')
            pulse('five_level_audio_worker')
            try:return self.responses.get(timeout=.1)
            except queue.Empty:
                if self.process.poll() is not None:
                    tail=self.log_path.read_text(encoding='utf-8',errors='replace').strip().splitlines()
                    raise RuntimeError('五档音频进程已退出：'+(tail[-1] if tail else str(self.process.returncode)))

    def compare(self,folder,event):
        with self.lock:
            deadline=time.monotonic()+300
            if not self.ready:
                response=self._next(event,deadline)
                if response.get('event')!='ready':raise RuntimeError(response.get('error','GPU 模型未就绪。'))
                if response.get('build')!=self.build:raise RuntimeError('音频模型进程加载的代码版本不一致。')
                self.ready=True
            identifier=uuid.uuid4().hex
            self.process.stdin.write(json.dumps({'id':identifier,'folder':str(Path(folder).resolve()),'build':self.build})+'\n')
            self.process.stdin.flush()
            response=self._next(event,deadline)
            if response.get('id')!=identifier:raise RuntimeError('音频响应不属于本题请求。')
            if response.get('event')!='complete':raise RuntimeError(response.get('error','本题音频比较失败。'))
            return response

    def close(self):
        if self.process.poll() is None:
            try:self.process.stdin.close();self.process.wait(timeout=2)
            except (OSError,subprocess.TimeoutExpired):
                from model_process import stop_owned_tree
                stop_owned_tree(self.process)
        if not self.log.closed:self.log.close()


def get_worker():
    global _worker
    from reference_delivery import source_hashes
    with _lock:
        if _worker is not None and (_worker.process.poll() is not None or _worker.build!=source_hashes()):
            _worker.close();_worker=None
        if _worker is None:_worker=FiveLevelWorker()
        return _worker
