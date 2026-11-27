"""Keep one integrated assistant per workspace until its process exits."""
import ctypes
from ctypes import wintypes
from hashlib import sha256
import os


class SingleInstance:
    def __init__(self,workspace):
        self.workspace=os.path.abspath(workspace)
        key=os.path.normcase(self.workspace)
        self.name='Local\\AutohelperIntegrated_'+sha256(key.encode('utf-8')).hexdigest()[:24]
        self.handle=None
        self.api=None

    def acquire(self):
        if self.handle is not None:return True
        if os.name!='nt':return True
        self.api=ctypes.WinDLL('kernel32',use_last_error=True)
        self.api.CreateMutexW.argtypes=[wintypes.LPVOID,wintypes.BOOL,wintypes.LPCWSTR]
        self.api.CreateMutexW.restype=wintypes.HANDLE
        self.api.CloseHandle.argtypes=[wintypes.HANDLE]
        self.api.CloseHandle.restype=wintypes.BOOL
        ctypes.set_last_error(0)
        handle=self.api.CreateMutexW(None,False,self.name)
        error=ctypes.get_last_error()
        if not handle:raise ctypes.WinError(error)
        if error==183:
            self.api.CloseHandle(handle)
            return False
        self.handle=handle
        return True

    def show_existing(self, process_ref=None, windows=None, restore=None):
        """Restore only the window of the identity recorded by this workspace."""
        import json
        from pathlib import Path
        try:
            record=json.loads((Path(self.workspace)/'artifacts/assistant_runtime_status.json').read_text(encoding='utf-8'))
            pid=record['pid'];created=record['process_created']
            if not isinstance(pid,int) or not created:return False
        except (OSError,ValueError,KeyError,TypeError):return False
        if process_ref is None:
            from fault_guard import ProcessRef
            process_ref=ProcessRef
        process=process_ref(pid)
        try:
            if process.state(created)!='alive':return False
        finally:process.close()
        if windows is None:
            windows=_assistant_windows
        matches=[handle for handle,owner,title in windows() if owner==pid and title=='向日葵助手 · 自动答题']
        if len(matches)!=1:return False
        return (restore or _restore_window)(matches[0])

    def close(self):
        if self.handle is not None:
            self.api.CloseHandle(self.handle)
            self.handle=None


def _assistant_windows():
    api=ctypes.WinDLL('user32',use_last_error=True)
    callback_type=ctypes.WINFUNCTYPE(wintypes.BOOL,wintypes.HWND,wintypes.LPARAM)
    result=[]
    api.GetWindowThreadProcessId.argtypes=[wintypes.HWND,ctypes.POINTER(wintypes.DWORD)]
    api.GetWindowTextW.argtypes=[wintypes.HWND,wintypes.LPWSTR,ctypes.c_int]
    api.EnumWindows.argtypes=[callback_type,wintypes.LPARAM]
    def collect(handle,unused):
        owner=wintypes.DWORD();api.GetWindowThreadProcessId(handle,ctypes.byref(owner))
        title=ctypes.create_unicode_buffer(256);api.GetWindowTextW(handle,title,256)
        result.append((handle,owner.value,title.value));return True
    api.EnumWindows(callback_type(collect),0)
    return result


def _restore_window(handle):
    api=ctypes.WinDLL('user32',use_last_error=True)
    for name in ('ShowWindow','BringWindowToTop','SetForegroundWindow'):
        getattr(api,name).argtypes=[wintypes.HWND,ctypes.c_int] if name=='ShowWindow' else [wintypes.HWND]
    api.ShowWindow(handle,9)
    api.BringWindowToTop(handle)
    api.SetForegroundWindow(handle)
    return True
