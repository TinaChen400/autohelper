"""Latch brief Escape presses while a task runs, even during slow OCR."""
import ctypes as C
from ctypes import wintypes as W
import threading


class EscapeHotkey:
    identifier=0x4A31

    def __init__(self):
        self.pressed=threading.Event()
        self.closed=threading.Event()
        self.event=None
        self.registered=False
        self.lock=threading.Lock()
        self.thread=threading.Thread(target=self.run,daemon=True)
        self.thread.start()

    def arm(self,event):
        with self.lock:
            self.pressed.clear()
            self.event=event

    def disarm(self):
        with self.lock:self.event=None

    def received(self):
        with self.lock:
            if self.event is not None and not self.event.is_set():
                self.event.set()
                self.pressed.set()

    def run(self):
        api=C.WinDLL('user32',use_last_error=True)
        api.RegisterHotKey.argtypes=[W.HWND,C.c_int,W.UINT,W.UINT]
        api.UnregisterHotKey.argtypes=[W.HWND,C.c_int]
        api.PeekMessageW.argtypes=[C.POINTER(W.MSG),W.HWND,W.UINT,W.UINT,W.UINT]
        message=W.MSG()
        try:
            while not self.closed.wait(.01):
                with self.lock:armed=self.event is not None and not self.event.is_set()
                if armed and not self.registered:
                    self.registered=bool(api.RegisterHotKey(None,self.identifier,0x4000,0x1B))
                elif not armed and self.registered:
                    api.UnregisterHotKey(None,self.identifier);self.registered=False
                while api.PeekMessageW(C.byref(message),None,0x0312,0x0312,1):
                    if message.wParam==self.identifier:self.received()
        finally:
            if self.registered:api.UnregisterHotKey(None,self.identifier)
            self.registered=False

    def close(self):
        self.disarm();self.closed.set();self.thread.join(timeout=1)
