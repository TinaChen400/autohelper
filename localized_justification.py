"""Obtain a bounded, cancellable local WAV review for the active question."""
import json
from pathlib import Path
import subprocess

from audio_lab.localized_delivery import VERSION,digest

ROOT=Path(__file__).resolve().parent


def load_localized_evidence(flow,*,allow_inference=True):
    folder=getattr(flow,'audio_folder',None)
    if not folder:raise ValueError('缺少本题 A/B 录音位置，不能编写具体片段理由。')
    folder=Path(folder)
    try:
        hashes={n:digest(folder/f'{n}.wav') for n in ('A','B')}
        context=json.loads((folder/'task_context.json').read_text(encoding='utf-8'))
    except (OSError,ValueError) as exc:raise ValueError('本题原始录音或正文不可读，不能引用具体片段。') from exc
    script=ROOT/'audio_lab/localized_delivery.py'
    code=digest(script)
    path=folder/'localized_delivery.json'
    def saved():
        try:
            data=json.loads(path.read_text(encoding='utf-8'))
            if (data.get('version')==VERSION and data.get('audio_sha256')==hashes
                    and data.get('target_text')==context.get('target_text')
                    and data.get('implementation_sha256')==code):return data
        except (OSError,ValueError):pass
        return None
    result=saved()
    if result is None:
        if not allow_inference:
            raise ValueError('暂无本题已核验的局部结果，采用整体比较理由。')
        key=(tuple(hashes.items()),code,context.get('target_text'))
        if getattr(flow,'localized_review_attempt',None)==key:
            raise ValueError('本题片段分析未取得有效依据，保留录音等待复核，不重复启动模型。')
        flow.localized_review_attempt=key
        flow.status('正在分析本题实际 A/B 录音：独立词语对齐，并核对相同片段的停顿与语流。')
        from model_process import wait_for_model
        from worker_watch import bounded_wait,pulse
        with (folder/'localized_delivery.log').open('w',encoding='utf-8') as log:
            from resource_limits import limited_command,worker_environment
            process=subprocess.Popen(limited_command([str(ROOT/'audio_lab/.venv/Scripts/python.exe'),str(script),str(folder)]),env=worker_environment(),
                stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            with bounded_wait('localized_word_and_audio_review',150):
                wait_for_model(process,flow.event,timeout=150,on_tick=lambda:pulse('localized_word_and_audio_review'))
        result=saved()
    if result is None:raise ValueError('本题片段结果未通过录音、正文和版本核验，未填写。')
    flow.comparison_record.update(localized_delivery_review={
        'state':result['state'],'reason':result['reason'],'audio_sha256':hashes,
        'observations':result.get('observations',[]),'report':str(path)})
    return result
