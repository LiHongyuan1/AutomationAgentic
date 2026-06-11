"""
Camera Tool — 摄像头采集

用于测试车载摄像头功能 (如全景影像、倒车影像等)
所有重型依赖 (cv2, numpy, skimage) 均为延迟导入。
"""

from pathlib import Path
from dataclasses import dataclass

from loguru import logger


@dataclass
class CameraFrame:
    path: str
    resolution: tuple
    timestamp: float


class CameraTool:
    """摄像头采集工具 —— 所有依赖均为可选"""

    def __init__(self, config: dict):
        self.enabled = config.get("enabled", False)
        self.camera_id = config.get("camera_id", 0)
        self.resolution = tuple(config.get("capture_resolution", [1920, 1080]))
        self._cap = None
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

    def start(self) -> bool:
        """初始化摄像头"""
        if not self.enabled:
            logger.info("Camera disabled in config")
            return False
        if not self._cv2_available:
            logger.error("Cannot start camera: opencv-python not installed")
            return False
        try:
            import cv2
            self._cap = cv2.VideoCapture(self.camera_id)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
            return self._cap.isOpened()
        except Exception as e:
            logger.error(f"Failed to start camera: {e}")
            return False

    def capture(self, output_path: str) -> str | None:
        """捕获一帧"""
        if not self._cap or not self._cap.isOpened():
            logger.warning("Camera not available")
            return None

        import cv2
        ret, frame = self._cap.read()
        if not ret:
            logger.error("Failed to capture frame")
            return None

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output), frame)
        logger.debug(f"Frame captured: {output_path}")
        return str(output)

    def capture_sequence(
        self, output_dir: str, count: int = 4, interval: float = 0.5,
    ) -> list[str]:
        """连续捕获多帧"""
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
        """比较两帧的相似度 (需要 opencv + scikit-image)"""
        try:
            import cv2
            from skimage.metrics import structural_similarity as ssim
        except ImportError as e:
            logger.error(f"Cannot compare frames: {e}")
            return {"similar": False, "similarity": 0.0, "threshold": threshold, "error": str(e)}

        img1 = cv2.imread(frame1)
        img2 = cv2.imread(frame2)

        if img1 is None or img2 is None:
            return {"similar": False, "similarity": 0.0, "threshold": threshold, "error": "Failed to read image"}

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
        """释放摄像头"""
        if self._cap:
            self._cap.release()
            self._cap = None

    @property
    def is_available(self) -> bool:
        return self._cv2_available and self._cap is not None and self._cap.isOpened()
