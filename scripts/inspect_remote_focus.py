"""Read-only Win32 focus evidence; never sends input or changes focus."""
import ctypes as C
from ctypes import wintypes as W
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    from assistant import u,client,capture
    from vision import frame_bgr
    import cv2
    u.GetWindowThreadProcessId.argtypes=[W.HWND,C.POINTER(W.DWORD)]
    u.GetClassNameW.argtypes=[W.HWND,W.LPWSTR,C.c_int]
    u.GetWindowTextW.argtypes=[W.HWND,W.LPWSTR,C.c_int]
    u.GetWindow.argtypes=[W.HWND,W.UINT];u.GetWindow.restype=W.HWND
    def info(hwnd):
        if not hwnd:return None
        pid=W.DWORD();u.GetWindowThreadProcessId(hwnd,C.byref(pid))
        title=C.create_unicode_buffer(256);klass=C.create_unicode_buffer(256)
        u.GetWindowTextW(hwnd,title,256);u.GetClassNameW(hwnd,klass,256)
        return {'hwnd':hwnd,'pid':pid.value,'title':title.value,'class':klass.value,
                'root':u.GetAncestor(hwnd,2),'root_owner':u.GetAncestor(hwnd,3),
                'owner':u.GetWindow(hwnd,4),'geometry':client(hwnd)}
    report={'foreground':info(u.GetForegroundWindow()),'targets':[info(int(n)) for n in sys.argv[1:]]}
    folder=Path('tests/fixtures/dec02_remote_focus_wait');folder.mkdir(parents=True,exist_ok=True)
    for n in sys.argv[1:]:
        try:cv2.imwrite(str(folder/(n+'.png')),frame_bgr(capture(int(n))))
        except Exception as exc:report.setdefault('capture_errors',[]).append(str(exc))
    (folder/'focus.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
