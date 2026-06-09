from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline

class TemporalWindowBuffer:
    """
    固定时间窗缓冲器：
    - 输入: (timestamp, feature)
    - 内部只保留最近 window_seconds 秒的数据
    - 输出: 最近时间窗内的特征序列
    - 支持重采样到固定长度

    feature 约定为 shape=(C,) 的 np.ndarray
    """

    NEAREST = "nearest"     # 复制插值
    LINEAR = "linear"       # 线性插值
    SPLINE = "spline"       # 三次样条插值

    def __init__(
        self,
        window_seconds: float = 2.0,
        target_len: int = 32,
        min_real_frames: int = 8,
        interp_method="linear",
    ) -> None:
        self.window_seconds = float(window_seconds)
        self.target_len = int(target_len)
        self.min_real_frames = int(min_real_frames)
        self.interp_method = interp_method

        self.buffer: Deque[Tuple[float, np.ndarray]] = deque()

    def reset(self) -> None:
        self.buffer.clear()

    def __len__(self) -> int:
        return len(self.buffer)

    def push(self, timestamp: float, feature: np.ndarray) -> None:
        """
        推入一个带时间戳的特征
        """
        self.buffer.append((float(timestamp), np.asarray(feature, dtype=np.float32)))
        self._trim(timestamp)

    def _trim(self, current_ts: float) -> None:
        """
        只保留最近 window_seconds 秒的数据
        """
        while self.buffer and (current_ts - self.buffer[0][0] > self.window_seconds):
            self.buffer.popleft()

    def trim_to_now(self, current_ts: float) -> None:
        """
        如果当前帧没有检测到手，也可以手动按当前时间裁剪旧帧
        """
        self._trim(current_ts)

    def get_raw_features(self) -> List[np.ndarray]:
        """
        获取当前时间窗内的所有原始特征
        """
        return [feat for _, feat in self.buffer]

    def has_enough_frames(self) -> bool:
        return len(self.buffer) >= self.min_real_frames

    def build_fixed_length_sequence(self) -> Optional[np.ndarray]:
        """
        从当前时间窗构建固定长度序列
        return:
            None 或 shape=(target_len, C) 的 np.ndarray
        """
        if not self.has_enough_frames():
            return None

        feats = self.get_raw_features()
        if self.interp_method == "nearest":
            return self.resample_nearest(feats, self.target_len)
        elif self.interp_method == "linear":
            return self.resample_linear(feats, self.target_len)
        elif self.interp_method == "spline":
            return self.resample_spline(feats, self.target_len)

    @staticmethod
    def resample_sequence(sequence_list: List[np.ndarray], target_len: int) -> np.ndarray:
        """
        原地复制版的
        """
        if len(sequence_list) == 0:
            raise ValueError("空序列不能重采样")

        arr = np.stack(sequence_list, axis=0)  # (T, C)
        src_len = arr.shape[0]

        if src_len == target_len:
            return arr.astype(np.float32)

        if src_len == 1:
            return np.repeat(arr, target_len, axis=0).astype(np.float32)

        indices = np.linspace(0, src_len - 1, num=target_len)
        indices = np.round(indices).astype(int)
        indices = np.clip(indices, 0, src_len - 1)

        return arr[indices].astype(np.float32)
    
    
    @staticmethod
    def resample_nearest(seq, target_len):
        arr = np.stack(seq, axis=0)
        src_len = arr.shape[0]

        indices = np.linspace(0, src_len - 1, target_len)
        indices = np.round(indices).astype(int)
        indices = np.clip(indices, 0, src_len - 1)

        return arr[indices].astype(np.float32)



    @staticmethod
    def resample_linear(seq, target_len):
        arr = np.stack(seq, axis=0)
        src_len, C = arr.shape

        x_old = np.linspace(0, 1, src_len)
        x_new = np.linspace(0, 1, target_len)

        out = np.zeros((target_len, C), dtype=np.float32)

        for i in range(C):
            out[:, i] = np.interp(x_new, x_old, arr[:, i])

        return out


    

    @staticmethod
    def resample_spline(seq, target_len):
        arr = np.stack(seq, axis=0)
        src_len, C = arr.shape

        x_old = np.linspace(0, 1, src_len)
        x_new = np.linspace(0, 1, target_len)

        out = np.zeros((target_len, C), dtype=np.float32)

        for i in range(C):
            cs = CubicSpline(x_old, arr[:, i])
            out[:, i] = cs(x_new)

        return out
