"""Explicit GUI/worker GPU ownership; never silently offload inference to CPU."""
import json,time,uuid
from pathlib import Path
from contextlib import contextmanager
from audio_lab.durable_io import write_json

def read(path):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}

@contextmanager
def text_window(folder,identity):
    folder=Path(folder);live=read(folder/'v2_live_gpu_handoff.json')
    if live.get('identity')!=dict(identity):
        yield;return  # Standalone offline inference owns no GUI OCR process.
    token=uuid.uuid4().hex
    request={'token':token,'identity':dict(identity),'requested_at':time.time()}
    write_json(folder/'v2_text_gpu_request.json',request)
    deadline=time.monotonic()+35
    try:
        while True:
            ack=read(folder/'v2_text_gpu_ack.json')
            if ack.get('token')==token and ack.get('identity')==dict(identity):break
            if time.monotonic()>=deadline:raise RuntimeError('V2 等待GPU OCR释放超时，未把文字模型退到CPU')
            time.sleep(.1)
        yield
    finally:write_json(folder/'v2_text_gpu_done.json',{'token':token,'identity':dict(identity)})

def foreground_tick(flow):
    request=read(flow.folder/'v2_text_gpu_request.json')
    if request.get('identity')!=dict(flow.identity) or not request.get('token'):return False
    token=request['token'];done=read(flow.folder/'v2_text_gpu_done.json')
    if done.get('token')==token:return False
    if getattr(flow,'v2_text_gpu_token',None)!=token:
        close=getattr(flow.detector.ocr,'close',None)
        if not callable(close):raise RuntimeError('V2 GPU OCR无法释放，未启动文字模型CPU回退')
        close()  # Stops only this detector's owned GPU OCR child.
        driver=getattr(flow,'replay_driver',None)
        if driver is not None:
            driver.queue.clear();driver.active=None;driver.progress()
        flow.v2_text_gpu_token=token
        flow.log('ocr_gpu_released_for_text',web_playback_unmodified=True,token=token)
        flow.status('文字比较独占GPU：暂时释放GPU OCR，完成后自动重建识别；不使用CPU推理。')
        write_json(flow.folder/'v2_text_gpu_ack.json',{'token':token,'identity':dict(flow.identity),'ocr_child_closed':True})
    flow.mouse.check()
    return True
