"""Camera Service 数据模型"""

from dataclasses import dataclass
from datetime import datetime
import numpy as np


@dataclass
class FrameData:
    """带时间戳的帧数据"""
    frame: np.ndarray
    timestamp: datetime
