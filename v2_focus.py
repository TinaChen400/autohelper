"""v2 activation diagnostics and explicit worker-thread message queue."""
import ctypes as C,time
from ctypes import wintypes as W
from v2_handbook import record

def activate(hwnd):
    from assistant import u
    from dynamic_app import foreground
    if foreground(hwnd):return True
    u.PeekMessageW.argtypes=[C.POINTER(W.MSG),W.HWND,W.UINT,W.UINT,W.UINT]
    u.PeekMessageW.restype=W.BOOL
    message=W.MSG()
    # AttachThreadInput requires both threads to have a message queue. A
    # console/worker thread need not have one until it calls PeekMessage.
    u.PeekMessageW(C.byref(message),None,0,0,0)
    kernel=C.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentThreadId.restype=W.DWORD
    u.GetWindowThreadProcessId.argtypes=[W.HWND,C.POINTER(W.DWORD)]
    u.GetWindowThreadProcessId.restype=W.DWORD
    u.AttachThreadInput.argtypes=[W.DWORD,W.DWORD,W.BOOL];u.AttachThreadInput.restype=W.BOOL
    owner=kernel.GetCurrentThreadId()
    before=u.GetForegroundWindow();other=u.GetWindowThreadProcessId(before,None) if before else 0
    attached=False
    try:
        C.set_last_error(0)
        if other and other!=owner:attached=bool(u.AttachThreadInput(owner,other,True))
        attach_error=C.get_last_error()
        u.ShowWindow(hwnd,9);C.set_last_error(0)
        requested=bool(u.SetForegroundWindow(hwnd));activation_error=C.get_last_error()
        deadline=time.monotonic()+.3
        while not foreground(hwnd) and time.monotonic()<deadline:time.sleep(.025)
        ok=foreground(hwnd)
        record('activation_with_worker_queue',stage='bootstrap',hwnd=hwnd,foreground_before=before,
               attached=attached,attach_error=attach_error,request_returned=requested,
               activation_error=activation_error,success=ok)
        return ok
    finally:
        if attached:u.AttachThreadInput(owner,other,False)
