"""Verified window activation without synthetic keystrokes or pointer clicks."""
import ctypes as C
from ctypes import wintypes as W


def activate_remote_window(hwnd,api=None,kernel=None):
    if api is None:
        from assistant import u
        api=u
        api.GetWindowThreadProcessId.argtypes=[W.HWND,C.POINTER(W.DWORD)]
        api.GetWindowThreadProcessId.restype=W.DWORD
        api.AttachThreadInput.argtypes=[W.DWORD,W.DWORD,W.BOOL]
        api.AttachThreadInput.restype=W.BOOL
    if kernel is None:
        kernel=C.WinDLL('kernel32',use_last_error=True)
        kernel.GetCurrentThreadId.restype=W.DWORD
    def focused():return api.GetAncestor(api.GetForegroundWindow(),2)==api.GetAncestor(hwnd,2)
    api.ShowWindow(hwnd,9)
    if focused():return True
    api.SetForegroundWindow(hwnd)
    if focused():return True
    foreground=api.GetForegroundWindow()
    other=api.GetWindowThreadProcessId(foreground,None) if foreground else 0
    own=kernel.GetCurrentThreadId();attached=False
    try:
        if other and other!=own:attached=bool(api.AttachThreadInput(own,other,True))
        if attached:api.SetForegroundWindow(hwnd)
    finally:
        if attached:api.AttachThreadInput(own,other,False)
    return focused()
