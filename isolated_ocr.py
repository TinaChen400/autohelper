"""Serialize OCR in a disposable process: native faults cannot kill Tk or the guard."""
import atexit
import multiprocessing as mp
from pathlib import Path
import threading
import time
from recovery_policy import OCRUnavailable

_shared = None
_shared_lock = threading.Lock()


def shared_ocr():
    global _shared
    with _shared_lock:
        if _shared is None:
            # Measured on the current native page: four ONNX threads reduce
            # cold-page + badge recognition from 13.7s to 7.6s. Keep batch=1
            # so padding/batching does not change recognition behavior.
            import os
            _shared = IsolatedOCR(recognition_threads=min(4,os.cpu_count() or 1))
        return _shared


def worker(connection, recognition_batch=1, recognition_threads=1):
    import faulthandler
    import json,time
    folder = Path(__file__).resolve().parent / 'artifacts'
    folder.mkdir(exist_ok=True)
    with (folder / ('ocr_native_' + str(__import__('os').getpid()) + '.log')).open('a') as log:
        faulthandler.enable(file=log, all_threads=True)
        try:
            from v2_policy import enabled
            gpu_options={}
            gpu_required=enabled() or __import__('os').environ.get('AUTOHELPER_GPU_OCR')=='1'
            if gpu_required:
                from v2_gpu_ocr import configure
                gpu_options=configure()
            from rapidocr_onnxruntime import RapidOCR
            model = Path(__file__).resolve().parent / 'audio_lab/models/english-ocr/en_PP-OCRv4_rec_mobile.onnx'
            options = {'rec_model_path': str(model)} if model.exists() else {}
            options.update(gpu_options)
            options.setdefault('intra_op_num_threads',recognition_threads)
            options.setdefault('inter_op_num_threads',1)
            engine = RapidOCR(rec_batch_num=recognition_batch, **options)
            if gpu_required:
                from v2_gpu_ocr import evidence
                from v2_handbook import record
                record('gpu_ocr_ready',**evidence(engine))
            def diagnostic(event,**fields):
                log.write(json.dumps({'at':time.monotonic(),'event':event,**fields})+'\n');log.flush()
                if event=='ui_recognize_start':
                    connection.send((None,{'phase':'ui_recognize','items':fields['crops'],
                                           'work_units':fields.get('work_units')}))
            engine.ocr_diagnostic_callback=diagnostic
            connection.send(('ready',True))
            while True:
                method, args, kwargs = connection.recv()
                diagnostic('request_start',method=method)
                try:
                    if method == 'timer_lines':
                        from screen_ocr import timer_text_lines
                        value=timer_text_lines(engine,*args,**kwargs)
                    elif method == 'ui_lines':
                        from screen_ocr import ui_text_lines
                        value = ui_text_lines(engine, *args, **kwargs)
                    else:
                        value = (engine if method == '__call__' else getattr(engine, method))(*args, **kwargs)
                    connection.send((True, value))
                    diagnostic('request_complete',method=method)
                except Exception as exc:
                    import traceback
                    diagnostic('request_failed',method=method,error=str(exc),traceback=traceback.format_exc())
                    from v2_handbook import exception
                    exception('ocr_request_failed',exc,stage=method)
                    connection.send((False, type(exc).__name__ + ': ' + str(exc)[:5000]))
        except EOFError:
            pass
        except Exception as exc:
            from v2_handbook import exception
            exception('ocr_worker_failed',exc,stage='ocr_initialization_or_ipc')
            try:connection.send(('error',str(exc)))
            except (BrokenPipeError,EOFError,OSError):pass
            raise
        finally:
            connection.close()


class IsolatedOCR:
    def __init__(self, timeout=15,startup_timeout=None,recognition_batch=1,recognition_threads=None):
        self.timeout = timeout
        self.startup_timeout=startup_timeout
        self.recognition_batch=recognition_batch
        # Recovery and timer workers use the same bounded CPU configuration
        # as the shared reader; explicit single-thread callers remain supported.
        import os
        self.recognition_threads=(min(4,os.cpu_count() or 1) if recognition_threads is None else recognition_threads)
        self.lock = threading.RLock()
        self.process = self.connection = None
        atexit.register(self.close)

    def close(self):
        with self.lock:
            if self.connection is not None:
                self.connection.close()
                self.connection = None
            if self.process is not None:
                if self.process.is_alive():
                    self.process.terminate()
                self.process.join(timeout=1)
                self.process.close()
                self.process = None

    def request(self, method, *args, **kwargs):
        from worker_watch import pulse
        pulse('ocr_request')
        with self.lock:
            phase='request'
            starting=False
            if self.process is None or not self.process.is_alive():
                self.close()
                context = mp.get_context('spawn')
                self.connection, child = context.Pipe()
                self.process = context.Process(target=worker,
                    args=(child,self.recognition_batch,self.recognition_threads),daemon=True)
                self.process.start()
                child.close()
                starting=True
            try:
                if starting:
                    from worker_watch import bounded_wait
                    phase='startup'
                    budget=self.startup_timeout
                    if budget is None:budget=max(45,self.timeout) if self.timeout>=1 else self.timeout
                    with bounded_wait('ocr_startup',budget+1):
                        if not self.connection.poll(budget):raise TimeoutError('OCR 初始化超时')
                        if self.connection.recv()!=('ready',True):raise OSError('OCR 初始化握手无效')
                phase='request'
                self.connection.send((method, args, kwargs))
                from worker_watch import bounded_wait
                started=time.monotonic();deadline=started+self.timeout
                ui_method=method in ('ui_lines','timer_lines')
                cap=max(self.timeout,30) if ui_method and self.timeout>=1 else self.timeout
                with bounded_wait('ocr_request',cap+1):
                    while True:
                        if not self.connection.poll(max(0,deadline-time.monotonic())):
                            raise TimeoutError('OCR 子进程超时')
                        ok,value=self.connection.recv()
                        if ok is None:
                            if (ui_method and self.timeout>=1 and isinstance(value,dict) and value.get('phase')=='ui_recognize'
                                    and type(value.get('items')) is int and 0<=value['items']<=4096):
                                # Only measured short-label work can extend the
                                # receive budget; repeated progress cannot renew it.
                                import math
                                units=value.get('work_units')
                                cost=(max(value['items'],units) if type(units) in (int,float)
                                      and math.isfinite(units) and 0<=units<=65536 else value['items'])
                                budget=min(30,5+.5*cost)
                                deadline=min(started+cap,max(deadline,time.monotonic()+budget))
                                pulse('ocr_recognizing_ui_labels')
                            continue
                        break
            except (OSError, EOFError, TimeoutError) as exc:
                exitcode=self.process.exitcode
                from audio_lab.durable_io import write_json
                folder=Path(__file__).resolve().parent/'artifacts'
                try:
                    write_json(folder/'ocr_last_failure.json',{'pid':self.process.pid,'exitcode':exitcode,
                        'method':method,'phase':phase,'error':type(exc).__name__,'native_log':str(folder/f'ocr_native_{self.process.pid}.log')})
                finally:self.close()
                raise OCRUnavailable('OCR 子进程退出或超时；已隔离，下一次识别将重建') from exc
            if not ok:
                self.close()
                raise OCRUnavailable(value)
            pulse('ocr_completed')
            return value

    def __call__(self, *args, **kwargs):
        return self.request('__call__', *args, **kwargs)

    def text_rec(self, *args, **kwargs):
        return self.request('text_rec', *args, **kwargs)

    def get_crop_img_list(self, *args, **kwargs):
        return self.request('get_crop_img_list', *args, **kwargs)

    def ui_lines(self, *args, **kwargs):
        return self.request('ui_lines', *args, **kwargs)
