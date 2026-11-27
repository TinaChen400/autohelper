"""Telegram text notifications; credentials stay encrypted on this Windows user."""
import base64
import ctypes as C
from ctypes import wintypes as W
import json
from pathlib import Path
import re
import time
import threading
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from uuid import uuid4

from audio_lab.durable_io import write_json

ROOT=Path(__file__).resolve().parent
CONFIG=ROOT/'notification_settings.json'
OUTBOX_WAKE=threading.Event()
DELIVERY_LOCK=threading.Lock()


def crypt_token(value,decrypt=False):
    class Blob(C.Structure):
        _fields_=[('size',W.DWORD),('data',C.POINTER(C.c_ubyte))]
    raw=base64.b64decode(value) if decrypt else value.encode('utf-8')
    buffer=(C.c_ubyte*len(raw)).from_buffer_copy(raw)
    source=Blob(len(raw),buffer);result=Blob()
    api=C.WinDLL('crypt32',use_last_error=True)
    method=api.CryptUnprotectData if decrypt else api.CryptProtectData
    method.argtypes=[C.POINTER(Blob),W.LPCWSTR,C.POINTER(Blob),C.c_void_p,C.c_void_p,W.DWORD,C.POINTER(Blob)]
    method.restype=W.BOOL
    if not method(C.byref(source),None,None,None,None,1,C.byref(result)):
        raise RuntimeError('无法使用当前 Windows 用户保护机器人令牌')
    try:output=C.string_at(result.data,result.size)
    finally:
        kernel=C.WinDLL('kernel32');kernel.LocalFree.argtypes=[C.c_void_p]
        kernel.LocalFree(C.cast(result.data,C.c_void_p))
    return output.decode('utf-8') if decrypt else base64.b64encode(output).decode('ascii')


def settings(path=CONFIG):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError):return {'enabled':False}


def save_settings(token,chat_id,path=CONFIG):
    if not re.fullmatch(r'\d{5,}:[A-Za-z0-9_-]{20,}',token.strip()):
        raise ValueError('机器人令牌格式不正确')
    if not re.fullmatch(r'[1-9]\d{3,}',str(chat_id).strip()):
        raise ValueError('请先配对你的 Telegram 私聊，不向未确认的收件人发送')
    write_json(path,{'enabled':True,'token_dpapi':crypt_token(token.strip()),'chat_id':str(chat_id).strip()})
    OUTBOX_WAKE.set()


def telegram_api(token,method,payload,transport=urlopen):
    if method not in ('sendMessage','getUpdates'):raise ValueError('不支持的机器人方法')
    request=Request('https://api.telegram.org/bot'+token+'/'+method,
        data=json.dumps(payload).encode('utf-8'),headers={'Content-Type':'application/json'},method='POST')
    try:
        with transport(request,timeout=10) as response:result=json.load(response)
    except HTTPError as exc:
        raise RuntimeError('Telegram HTTP '+str(exc.code)) from None
    except Exception:
        # urllib exception strings can include the credential-bearing URL.
        raise RuntimeError('Telegram 网络请求失败或超时') from None
    if not result.get('ok'):raise RuntimeError('Telegram 拒绝请求，请检查机器人、配对或网络')
    return result.get('result')


def paired_chat(updates,code):
    found={str(item['message']['chat']['id']) for item in updates
           if item.get('message',{}).get('chat',{}).get('type')=='private' and
           item['message'].get('text','').strip()=='/start '+code}
    if len(found)!=1:raise ValueError('尚未找到唯一配对消息。请先向你的机器人发送指定 /start 配对码。')
    return found.pop()


def enqueue(text,key=None,root=ROOT,cancel_on_manual_run=None):
    folder=Path(root)/'artifacts'/'notification_outbox';folder.mkdir(parents=True,exist_ok=True)
    key=key or uuid4().hex
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,100}',key):raise ValueError('无效通知编号')
    path=folder/(key+'.json')
    if not path.exists():write_json(path,{'id':key,'text':text[:3900],'state':'pending','attempts':0,'next_attempt':0,
        'cancel_on_manual_run':cancel_on_manual_run})
    OUTBOX_WAKE.set()
    return key


class NotificationQueue:
    """Cache terminal receipts; discover other processes' new files within 1 s.

    Atomic enqueue changes directory metadata. A 30 s reconciliation also
    catches externally edited files; only changed receipts are reread.
    """
    def __init__(self,root,clock=time.monotonic):
        self.folder=Path(root)/'artifacts'/'notification_outbox'
        self.clock=clock;self.stamp=None;self.reconcile_at=0.
        self.fingerprints={};self.pending={}

    def remember(self,path,item):
        stat=path.stat()
        self.fingerprints[path]=(stat.st_mtime_ns,stat.st_size)
        self.pending.pop(path,None)
        if (isinstance(item,dict) and item.get('state')=='pending'
                and isinstance(item.get('next_attempt'),(int,float))
                and isinstance(item.get('attempts'),int) and isinstance(item.get('text'),str)):
            self.pending[path]=item['next_attempt']

    def candidates(self,now):
        try:stamp=self.folder.stat().st_mtime_ns
        except FileNotFoundError:stamp=None
        mono=self.clock()
        if stamp!=self.stamp or mono>=self.reconcile_at:
            retry_unreadable=False
            paths=set(self.folder.glob('*.json'))
            for removed in self.fingerprints.keys()-paths:
                self.fingerprints.pop(removed,None);self.pending.pop(removed,None)
            for path in sorted(paths):
                try:
                    stat=path.stat();fingerprint=(stat.st_mtime_ns,stat.st_size)
                    if fingerprint==self.fingerprints.get(path):continue
                    try:item=json.loads(path.read_text(encoding='utf-8'))
                    except ValueError:item=None
                    # Keep the fingerprint from before the read. If another
                    # process replaces the receipt during reading, rediscover it.
                    self.fingerprints[path]=fingerprint
                    self.pending.pop(path,None)
                    if (isinstance(item,dict) and item.get('state')=='pending'
                            and isinstance(item.get('next_attempt'),(int,float))
                            and isinstance(item.get('attempts'),int) and isinstance(item.get('text'),str)):
                        self.pending[path]=item['next_attempt']
                except OSError:
                    # One locked old receipt must not hide a later new alert.
                    retry_unreadable=True
            self.stamp=stamp;self.reconcile_at=mono+(1. if retry_unreadable else 30.)
        return sorted(path for path,deadline in self.pending.items() if deadline<=now)

    def delay(self,now):
        remaining=min(self.pending.values())-now if self.pending else 1.
        # Due items may remain when notifications are disabled or credentials
        # cannot be decrypted. Do not busy-loop in that case.
        return min(1.,remaining) if remaining>0 else 1.


def deliver_pending(root=ROOT,send=telegram_api,now=None,*,queue=None):
    # Network delivery never holds the guardian's detection / mouse loop.
    with DELIVERY_LOCK:return _deliver_pending(root,send,now,queue=queue)


def _deliver_pending(root=ROOT,send=telegram_api,now=None,*,queue=None):
    root=Path(root);now=time.time() if now is None else now
    paths=queue.candidates(now) if queue is not None else sorted((root/'artifacts'/'notification_outbox').glob('*.json'))
    if not paths:return
    config=settings(root/'notification_settings.json')
    if not config.get('enabled'):return
    try:token=crypt_token(config['token_dpapi'],decrypt=True)
    except Exception:return
    for path in paths:
        try:item=json.loads(path.read_text(encoding='utf-8'))
        except (OSError,ValueError):continue
        if (not isinstance(item,dict) or item.get('state') not in ('pending','sent','cancelled')
                or not isinstance(item.get('next_attempt'),(int,float))
                or not isinstance(item.get('attempts'),int) or not isinstance(item.get('text'),str)):
            continue
        if queue is not None:queue.remember(path,item)
        if item['state'] in ('sent','cancelled') or item['next_attempt']>now:continue
        run=item.get('cancel_on_manual_run')
        if run:
            from timer_handover import state as handover_state
            if handover_state(root,run)['state']=='manual':
                item.update(state='cancelled',last_error='人工接管已取消旧停止通知')
                write_json(path,item)
                if queue is not None:queue.remember(path,item)
                continue
        try:
            result=send(token,'sendMessage',{'chat_id':config['chat_id'],'text':item['text']})
            item.update(state='sent',message_id=result['message_id'],sent_at=now,last_error='')
        except Exception:
            # Keep an outbox receipt and retry slowly; never expose raw exceptions.
            count=item['attempts']+1
            item.update(attempts=count,next_attempt=now+min(300,10*2**min(count,5)),
                        last_error='发送失败，等待网络恢复后重试')
        write_json(path,item)
        if queue is not None:queue.remember(path,item)


def delivery_worker(root=ROOT,closed=None):
    closed=closed or threading.Event()
    queue=NotificationQueue(root)
    while not closed.is_set():
        OUTBOX_WAKE.clear()
        try:deliver_pending(root,queue=queue)
        except (OSError,ValueError):pass
        if closed.is_set():break
        OUTBOX_WAKE.wait(queue.delay(time.time()))

