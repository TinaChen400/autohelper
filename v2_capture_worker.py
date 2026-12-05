"""Dedicated DPI-clean GPU capture process. Raw local pipe, no image encoding."""
import sys,time,threading,struct
from pathlib import Path
ROOT=Path(__file__).resolve().parent
import cv2,numpy
sys.path.append(str(ROOT/'vendor/capture'))
from windows_capture import WindowsCapture
if __name__=='__main__':
    ready=threading.Event();lock=threading.Lock();latest=[]
    capture=WindowsCapture(window_hwnd=int(sys.argv[1]),cursor_capture=False,draw_border=False,minimum_update_interval=100)
    @capture.event
    def on_frame_arrived(frame,control):
        with lock:latest[:]=[frame.frame_buffer[:,:,:3].copy()]
        ready.set()
    @capture.event
    def on_closed():ready.set()
    control=capture.start_free_threaded()
    try:
        for command in sys.stdin:
            if command.strip()!='GRAB':break
            if not ready.wait(5) or not latest:raise RuntimeError('No captured GPU frame')
            with lock:image=latest[-1].copy()
            h,w=image.shape[:2];payload=image.tobytes()
            sys.stdout.buffer.write(struct.pack('<III',w,h,len(payload)));sys.stdout.buffer.write(payload);sys.stdout.buffer.flush()
    except BaseException as exc:
        error=str(exc).encode('utf-8');sys.stdout.buffer.write(struct.pack('<III',0,0,len(error))+error);sys.stdout.buffer.flush()
    finally:control.stop()
