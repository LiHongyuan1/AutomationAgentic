"""
Camera Tool — 摄像头采集 (向后兼容包装)

底层已升级为 CameraService (工业级线程安全服务)。
此文件保留原有 CameraTool API 以确保向后兼容。

新代码建议直接使用:
    from framework.tools.camera import CameraService, CameraConfig

    camera = CameraService(CameraConfig(camera_id=0))
    camera.start()
    frame = camera.get_latest_frame()  # → numpy.ndarray
"""

from pathlib import Path
from dataclasses import dataclass
from typing import Optional

from loguru import logger

# 导入新的 CameraService
from src.devices.camera.camera_service import CameraService
from src.devices.camera.config import CameraConfig


@dataclass
class CameraFrame:
    """向后兼容的帧数据"""
    path: str
    resolution: tuple
    timestamp: float


class CameraTool:
    """
    摄像头采集工具 — 向后兼容包装

    底层使用 CameraService (线程安全、帧缓冲、录制支持)。

    旧 API (保留):
        tool = CameraTool({"enabled": True, "camera_id": 0})
        tool.start()
        path = tool.capture("output/frame.png")
        tool.stop()

    新 API (推荐):
        from framework.tools.camera import CameraService, CameraConfig
        camera = CameraService(CameraConfig(camera_id=0))
        camera.start()
        frame = camera.get_latest_frame()  # numpy.ndarray
        camera.save_snapshot("output/frame.png", (1920, 1080))
        camera.stop()
    """

    def __init__(self, config: dict):
        self.enabled = config.get("enabled", False)
        self.camera_id = config.get("camera_id", 0)
        self.resolution = tuple(config.get("capture_resolution", [1920, 1080]))

        # 底层新服务
        self._service: Optional[CameraService] = None
        self._cv2_available = self._check_cv2()

    @staticmethod
    def _check_cv2() -> bool:
        try:
            import cv2
            return True
        except ImportError:
            logger.warning("opencv-python not installed. Camera functions disabled.")
            logger.warning("  Install: pip install opencv-python")
            return False

    # ── 向后兼容 API ─────────────────────────────────────────────

    def start(self) -> bool:
        """初始化摄像头 (向后兼容)"""
        if not self.enabled:
            logger.info("Camera disabled in config")
            return False
        if not self._cv2_available:
            logger.error("Cannot start camera: opencv-python not installed")
            return False
        try:
            cfg = CameraConfig(
                camera_id=self.camera_id,
                width=self.resolution[0],
                height=self.resolution[1],
            )
            self._service = CameraService(cfg)
            self._service.start()
            return self._service.is_running()
        except Exception as e:
            logger.error(f"Failed to start camera: {e}")
            return False

    def capture(self, output_path: str) -> Optional[str]:
        """捕获一帧并保存 (向后兼容)"""
        if self._service is None:
            logger.warning("Camera not started. Call start() first.")
            return None

        try:
            path = self._service.save_snapshot(
                file_name=Path(output_path).name,
                resolution=None,  # 原始分辨率
            )
            # 如果 output_path 和默认路径不同，做一次 copy
            if Path(path) != Path(output_path):
                import shutil
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(path, output_path)
            return output_path
        except Exception as e:
            logger.error(f"Failed to capture frame: {e}")
            return None

    def capture_sequence(
        self, output_dir: str, count: int = 4, interval: float = 0.5,
    ) -> list[str]:
        """连续捕获多帧 (向后兼容)"""
        import time
        paths = []
        for i in range(count):
            path = str(Path(output_dir) / f"frame_{i:03d}.jpg")
            result = self.capture(path)
            if result:
                paths.append(result)
            time.sleep(interval)
        return paths

    def compare_frames(self, frame1: str, frame2: str, threshold: float = 0.95) -> dict:
        """
        比较两帧的相似度 (SSIM)

        Returns:
            {"similar": bool, "similarity": float, "threshold": float}
        """
        try:
            import cv2
            from skimage.metrics import structural_similarity as ssim
        except ImportError as e:
            logger.error(f"Cannot compare frames: {e}")
            return {
                "similar": False, "similarity": 0.0,
                "threshold": threshold, "error": str(e),
            }

        img1 = cv2.imread(frame1)
        img2 = cv2.imread(frame2)

        if img1 is None or img2 is None:
            return {
                "similar": False, "similarity": 0.0,
                "threshold": threshold, "error": "Failed to read image",
            }

        if img1.shape != img2.shape:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        similarity = ssim(gray1, gray2)

        return {
            "similar": similarity >= threshold,
            "similarity": float(similarity),
            "threshold": threshold,
        }

    def stop(self):
        """释放摄像头 (向后兼容)"""
        if self._service:
            self._service.stop()
            self._service = None

    @property
    def is_available(self) -> bool:
        return (
            self._cv2_available
            and self._service is not None
            and self._service.is_running()
        )

    # ── 新 API 直通 ───────────────────────────────────────────────

    @property
    def service(self) -> Optional[CameraService]:
        """获取底层 CameraService (新 API)"""
        return self._service

    def get_latest_frame(self) -> Optional["numpy.ndarray"]:
        """获取最新帧 (numpy.ndarray) — 新 API"""
        if self._service is None:
            return None
        return self._service.get_latest_frame()
