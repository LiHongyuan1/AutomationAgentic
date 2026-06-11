"""
MotionDetector — 画面运动检测 (Frame Differencing)

速度快 (~1ms/frame)，适合实时检测。
用于判断:
- 页面是否发生变化 (点击后是否有响应)
- 视频是否在播放 (连续运动)
- 动画是否结束 (运动停止)
"""

import cv2
import numpy as np
from typing import Optional


class MotionDetector:
    """
    基于帧差分的运动检测器

    原理:
        gray1 = cv2.cvtColor(frame1, GRAY)
        gray2 = cv2.cvtColor(frame2, GRAY)
        diff = absdiff(gray1, gray2)
        changed_ratio = changed_pixels / total_pixels

    阈值参考:
        - 0.01 ~ 0.03: 微小变化 (光标、时间刷新)
        - 0.03 ~ 0.10: 页面切换/弹出框
        - 0.10 ~ 0.50: 视频播放
        - > 0.50: 全屏切换

    用法:
        det = MotionDetector(diff_threshold=25)
        ratio = det.calculate_change_ratio(frame1, frame2)
        if det.has_changed(frame1, frame2, threshold=0.03):
            print("Screen changed!")
    """

    def __init__(self, diff_threshold: int = 25):
        """
        Args:
            diff_threshold: 像素级差异阈值 (0-255)
                值越大越不敏感。推荐 20~30。
        """
        self.diff_threshold = diff_threshold
        self._last_ratio: float = 0.0
        self._last_diff_frame: Optional[np.ndarray] = None

    def calculate_change_ratio(
        self, frame1: np.ndarray, frame2: np.ndarray
    ) -> float:
        """
        计算两帧之间的变化比例

        Returns:
            float: 0.0 (完全相同) ~ 1.0 (完全不同)
        """
        if frame1.shape != frame2.shape:
            frame2 = cv2.resize(frame2, (frame1.shape[1], frame1.shape[0]))

        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        diff = cv2.absdiff(gray1, gray2)
        _, binary = cv2.threshold(
            diff, self.diff_threshold, 255, cv2.THRESH_BINARY
        )

        changed_pixels = np.count_nonzero(binary)
        total_pixels = binary.size

        self._last_ratio = changed_pixels / total_pixels
        self._last_diff_frame = binary
        return self._last_ratio

    def has_changed(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray,
        threshold: float = 0.03,
    ) -> bool:
        """
        判断画面是否发生变化

        Args:
            frame1: 基准帧
            frame2: 当前帧
            threshold: 变化阈值 (推荐 0.02~0.05)

        Returns:
            True 如果变化超过阈值
        """
        ratio = self.calculate_change_ratio(frame1, frame2)
        return ratio > threshold

    def get_motion_regions(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray,
        min_area: int = 500,
    ) -> list[tuple[int, int, int, int]]:
        """
        获取运动区域 (边界框列表)

        用于定位"屏幕哪里在变化"。

        Returns:
            [(x, y, w, h), ...] 运动区域的边界框
        """
        if frame1.shape != frame2.shape:
            frame2 = cv2.resize(frame2, (frame1.shape[1], frame1.shape[0]))

        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        diff = cv2.absdiff(gray1, gray2)
        _, binary = cv2.threshold(
            diff, self.diff_threshold, 255, cv2.THRESH_BINARY
        )

        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        regions = []
        for c in contours:
            if cv2.contourArea(c) > min_area:
                x, y, w, h = cv2.boundingRect(c)
                regions.append((x, y, w, h))

        return regions

    @property
    def last_ratio(self) -> float:
        """最近一次计算的变化比例"""
        return self._last_ratio

    @property
    def last_diff_frame(self) -> Optional[np.ndarray]:
        """最近一次差分二值图 (调试用)"""
        return self._last_diff_frame
