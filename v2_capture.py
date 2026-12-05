"""Capture AweSun's actual GPU surface, bound to the input window geometry."""
import sys,time,threading
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def usable(image,geometry):
    return image.shape[:2]==(geometry[3],geometry[2]) and float((image[image.shape[0]//5:,-1::-1,:].max(axis=2)>35).mean())>.1

class Capture:
    def __init__(self,hwnd):
        import subprocess
        from assistant import client,windows,u,W,C
        self.hwnd=hwnd;self.geometry=client(hwnd);self.process=None
        u.GetWindowThreadProcessId.argtypes=[W.HWND,C.POINTER(W.DWORD)]
        pid=W.DWORD();u.GetWindowThreadProcessId(hwnd,C.byref(pid))
        title=next(t for h,t in windows() if h==hwnd);candidates=[hwnd]
        for h,t in windows():
            other=W.DWORD();u.GetWindowThreadProcessId(h,C.byref(other))
            if h!=hwnd and t==title and other.value==pid.value and client(h)==self.geometry:candidates.append(h)
        for candidate in candidates:
            self.process=subprocess.Popen([sys.executable,str(ROOT/'v2_capture_worker.py'),str(candidate)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            try:
                image=self._frame()
                if usable(image,self.geometry):self.capture_hwnd=candidate;return
            except Exception:pass
            self.close()
        raise RuntimeError('v2 没有取得与输入窗口同进程、同题窗口及同几何的有效GPU绘制画面；不回退模糊截图。')
    def _read(self,count):
        import ctypes,msvcrt
        from ctypes import wintypes
        handle=msvcrt.get_osfhandle(self.process.stdout.fileno())
        peek=ctypes.windll.kernel32.PeekNamedPipe
        peek.argtypes=[wintypes.HANDLE,ctypes.c_void_p,wintypes.DWORD,ctypes.c_void_p,ctypes.POINTER(wintypes.DWORD),ctypes.c_void_p]
        data=bytearray();deadline=time.monotonic()+8
        while len(data)<count:
            if self.process.poll() is not None:raise RuntimeError('GPU截图子进程已退出')
            available=wintypes.DWORD()
            if not peek(handle,None,0,None,ctypes.byref(available),None):raise RuntimeError('GPU截图管道不可用')
            if available.value:data.extend(self.process.stdout.read(min(available.value,count-len(data))))
            else:
                if time.monotonic()>deadline:raise RuntimeError('GPU截图管道超时')
                time.sleep(.005)
        return data
    def _frame(self):
        import struct
        self.process.stdin.write(b'GRAB\n');self.process.stdin.flush()
        w,h,size=struct.unpack('<III',self._read(12));raw=self._read(size)
        if not w or not h:raise RuntimeError(raw.decode('utf-8',errors='replace'))
        if size!=w*h*3:raise RuntimeError('GPU截图帧长度不一致')
        return np.frombuffer(raw,dtype=np.uint8).reshape(h,w,3).copy()
    def __call__(self,hwnd):
        from assistant import client,W
        from dynamic_app import visible_at
        if hwnd!=self.hwnd or client(hwnd)!=self.geometry or self.process is None:
            raise RuntimeError('v2 GPU截图窗口或几何已变化，保留现场。')
        x,y,w,h=self.geometry
        for a,b in ((.1,.1),(.5,.5),(.9,.9)):
            if not visible_at(hwnd,W.POINT(round(x+w*a),round(y+h*b))):raise RuntimeError('v2 远程窗口遮挡，未使用后台画面继续输入。')
        image=self._frame()
        if not usable(image,self.geometry):raise RuntimeError('GPU截图内容或几何无效')
        return image,self.geometry
    def close(self):
        if self.process is not None:
            try:self.process.stdin.write(b'STOP\n');self.process.stdin.flush();self.process.wait(timeout=3)
            except Exception:
                from model_process import stop_owned_tree
                stop_owned_tree(self.process)
            finally:self.process=None
