"""Camera Service 配置"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CameraConfig:
    """摄像头配置"""

    camera_id: int = 0
    width: int = 1920
    height: int = 1080
    fps: int = 30
    buffer_size: int = 3
    output_dir: str = "output"
    video_dir: str = "output/videos"
    image_dir: str = "output/images"

    def __post_init__(self):
        # 确保目录存在
        Path(self.video_dir).mkdir(parents=True, exist_ok=True)
        Path(self.image_dir).mkdir(parents=True, exist_ok=True)
