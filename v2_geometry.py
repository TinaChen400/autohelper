"""Integer contour bounds without OpenCV's point-array conversion boundary."""
import numpy as np


def contour_bounds(contour):
    points = np.asarray(contour)
    if (points.ndim not in (2, 3) or points.shape[-1] != 2
            or (points.ndim == 3 and points.shape[1] != 1)
            or points.dtype.kind not in 'iu' or points.size == 0):
        raise RuntimeError('V2 表单轮廓数据无效；已保留结果，不猜测按钮位置。')
    points = points.reshape(-1, 2)
    left, top = map(int, points.min(axis=0))
    right, bottom = map(int, points.max(axis=0))
    return left, top, right-left+1, bottom-top+1
