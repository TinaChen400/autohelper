"""Typed component faults; no text matching or unbounded reset-on-retry."""
from collections import Counter
from fault_policy import MAX_RECOVERY_ATTEMPTS


class OCRUnavailable(RuntimeError):pass
class ModelRecoveryNeeded(RuntimeError):pass


def category(error):
    if isinstance(error,OCRUnavailable):return 'ocr'
    if isinstance(error,ModelRecoveryNeeded):return 'model'
    return 'page'


class RecoveryBudget:
    def __init__(self,limit=MAX_RECOVERY_ATTEMPTS):
        self.limit=limit;self.counts=Counter();self.total=0

    def consume(self,component):
        self.counts[component]+=1;self.total+=1
        # Changing error categories cannot evade the overall per-question cap.
        return self.counts[component]<=self.limit and self.total<=self.limit
