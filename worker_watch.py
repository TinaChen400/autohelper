"""Answer-owner checkpoints, independent of Tk and observer-thread activity."""
from contextlib import contextmanager
import threading
import time

from fault_policy import WORKER_STALL_SECONDS

_local=threading.local()


class WorkerWatch:
    def __init__(self,run_id,clock=time.time):
        self.run_id=run_id;self.clock=clock;self.lock=threading.RLock()
        self.owner=None;self.last=clock();self.phase='worker_queued';self.deadline=None;self.finished=False

    @contextmanager
    def bind(self):
        previous=getattr(_local,'watch',None);_local.watch=self
        with self.lock:self.owner=threading.get_ident();self.last=self.clock();self.phase='worker_started'
        try:yield
        finally:
            with self.lock:self.finished=True;self.phase='worker_finished';self.last=self.clock()
            _local.watch=previous

    def pulse(self,phase):
        if threading.get_ident()!=self.owner:return
        with self.lock:self.last=self.clock();self.phase=phase

    def snapshot(self):
        with self.lock:return {'run_id':self.run_id,'checkpoint_epoch':self.last,'phase':self.phase,
            'deadline_epoch':self.deadline,'finished':self.finished}


def pulse(phase='answer_checkpoint'):
    watch=getattr(_local,'watch',None)
    if watch is not None:watch.pulse(phase)


@contextmanager
def bounded_wait(phase,seconds):
    watch=getattr(_local,'watch',None)
    if watch is None:yield;return
    with watch.lock:
        previous=watch.deadline
        deadline=watch.clock()+seconds
        watch.deadline=min(previous,deadline) if previous is not None else deadline
        watch.pulse(phase)
    try:yield
    finally:
        with watch.lock:watch.deadline=previous;watch.pulse('bounded_wait_completed')


def stalled(snapshot,run_id,now):
    if not snapshot or snapshot.get('run_id')!=run_id:return False
    if snapshot.get('finished'):return now-snapshot['checkpoint_epoch']>=WORKER_STALL_SECONDS
    deadline=snapshot.get('deadline_epoch')
    return now>=deadline if deadline is not None else now-snapshot['checkpoint_epoch']>=WORKER_STALL_SECONDS
