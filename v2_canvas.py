"""Locate the actual rendered remote desktop inside a letterboxed viewer."""
import numpy as np

def _longest(mask):
    edges=np.diff(np.r_[False,mask,False].astype(int))
    starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1)
    if not len(starts):raise RuntimeError('远程桌面画面为空，未猜测滚动位置。')
    i=int(np.argmax(ends-starts));return int(starts[i]),int(ends[i])

def bounds(image):
    h,w=image.shape[:2]
    bright=np.max(image[:,:,:3],axis=2)>35
    top,bottom=_longest(bright.sum(axis=1)>w*.35)
    left,right=_longest(bright[top:bottom].mean(axis=0)>.5)
    if bottom-top<h*.3 or right-left<w*.35:
        raise RuntimeError('远程桌面有效区域不足，未猜测控件位置。')
    return left,top,right-left,bottom-top
