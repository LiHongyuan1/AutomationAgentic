"""
StabilityDetector — 画面稳定性检测 (SSIM-based)

用于判断:
- 页面加载完成 (动画停止、内容不再变化)
- 视频是否卡住
- UI 过渡动画是否结束

延迟导入 scikit-image (可选)，无安装时降级为帧差分法。
"""

from collections import deque
from typing import Optional

import cv2
import numpy as np


class StabilityDetector:
    """
    基于 SSIM (结构相似性) 的稳定性检测器

    维护最近 N 帧的历史缓冲区，比较相邻帧的 SSIM。
    当连续多帧 SSIM > threshold 时，判定为"稳定"。

    用法:
        det = StabilityDetector(history_size=20)
        # 每帧调用
        det.add_frame(frame)
        if det.is_stable(threshold=0.995):
            print("Screen stable!")
    """

    def __init__(self, history_size: int = 20):
        """
        Args:
            history_size: 帧历史缓冲区大小
                越大越准确，但需要更多帧才能判定稳定。
                推荐 10~30。
        """
        self.history_size = history_size
        self.frames: deque[np.ndarray] = deque(maxlen=history_size)
        self._ssim_available = self._check_ssim()
        self._last_avg_score: float = 0.0

    @staticmethod
    def _check_ssim() -> bool:
        try:
            from skimage.metrics import structural_similarity
            return True
        except ImportError:
            return False

    def add_frame(self, frame: np.ndarray) -> None:
        """添加一帧到历史缓冲区"""
        self.frames.append(frame.copy())

    def compare_ssim(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """
        计算两帧的 SSIM

        Returns:
            float: 0.0 (完全不同) ~ 1.0 (完全相同)
        """
        if frame1.shape != frame2.shape:
            frame2 = cv2.resize(frame2, (frame1.shape[1], frame1.shape[0]))

        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        if self._ssim_available:
            from skimage.metrics import structural_similarity as ssim
            score, _ = ssim(gray1, gray2, full=True)
            return float(score)
        else:
            # 降级: 用帧差分近似 (快但不够精确)
            diff = cv2.absdiff(gray1, gray2)
            changed = np.count_nonzero(diff > 10)
            total = diff.size
            return 1.0 - (changed / total)

    def is_stable(self, threshold: float = 0.995) -> bool:
        """
        判断画面是否稳定

        计算缓冲区中所有相邻帧对的平均 SSIM。
        如果平均 SSIM > threshold，判定为稳定。

        Args:
            threshold: SSIM 阈值。
                0.995: 极稳定 (纯静态页面)
                0.990: 稳定 (微小动画结束)
                0.980: 基本稳定 (允许极小变化)

        Returns:
            True 如果画面稳定
        """
        if len(self.frames) < 10:
            # 缓冲不足，无法判断
            return False

        scores = []
        frames_list = list(self.frames)

        for i in range(len(frames_list) - 1):
            score = self.compare_ssim(frames_list[i], frames_list[i + 1])
            scores.append(score)

        if not scores:
            return False

        self._last_avg_score = sum(scores) / len(scores)
        return self._last_avg_score >= threshold

    def get_stability_score(self) -> float:
        """
        获取当前稳定性分数 (0~1)

        Returns:
            float: 最近帧的平均 SSIM。
                1.0 = 完全静止
                < 0.9 = 剧烈变化
        """
        if len(self.frames) < 2:
            return 0.0

        scores = []
        frames_list = list(self.frames)
        for i in range(len(frames_list) - 1):
            score = self.compare_ssim(frames_list[i], frames_list[i + 1])
            scores.append(score)

        self._last_avg_score = sum(scores) / len(scores)
        return self._last_avg_score

    def is_moving(self, threshold: float = 0.98) -> bool:
        """
        判断画面是否在运动中 (变化中/动画中)

        与 is_stable 互补。用于检测过渡动画。
        """
        if len(self.frames) < 3:
            return False
        return not self.is_stable(threshold)

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    @property
    def last_score(self) -> float:
        return self._last_avg_score

    @property
    def using_ssim(self) -> bool:
        """是否使用真正的 SSIM (vs 降级帧差分)"""
        return self._ssim_available
