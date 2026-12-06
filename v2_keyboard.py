"""Send each physical key down/up as one native input transaction."""
import ctypes as C
import time
from ctypes import wintypes as W

class KEYBDINPUT(C.Structure):
    _fields_=[('wVk',W.WORD),('wScan',W.WORD),('dwFlags',W.DWORD),
              ('time',W.DWORD),('dwExtraInfo',C.c_size_t)]
class PAYLOAD(C.Union):
    _fields_=[('ki',KEYBDINPUT),('padding',C.c_byte*32)]
class INPUT(C.Structure):
    _fields_=[('type',W.DWORD),('payload',PAYLOAD)]

def press(vk,shift=False,*,release_repeats=3,release_interval=.12):
    if release_repeats not in (1,2,3) or not .005<=release_interval<=.12:
        raise ValueError('补发松键参数超出核验范围。')
    u=C.windll.user32
    keys=[(0x10,False)] if shift else []
    keys.extend([(vk,False),(vk,True)])
    if shift:keys.append((0x10,True))
    events=(INPUT*len(keys))()
    for item,(key,up) in zip(events,keys):
        item.type=1
        item.payload.ki=KEYBDINPUT(0,u.MapVirtualKeyW(key,0),8|(2 if up else 0),0,0)
    if u.SendInput(len(events),events,C.sizeof(INPUT))!=len(events):
        raise RuntimeError('物理按键事务未完整发送，停止输入并保留现场。')
    # Some remote transports lose a release in a coalesced burst. Repeat only
    # releases, never a character press; this cannot append another character.
    for _ in range(release_repeats):
        time.sleep(release_interval)
        u.keybd_event(vk,0,2,0)
        if shift:u.keybd_event(0x10,0,2,0)
