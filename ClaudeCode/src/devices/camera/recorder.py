"""VideoRecorder — 负责 case 视频录制"""

from pathlib import Path

from loguru import logger


class VideoRecorder:
    """
    视频录制器 — 独立于 CameraService，职责单一。

    用法:
        recorder = VideoRecorder()
        recorder.start("output/case_001.mp4", fps=30, width=1920, height=1080)
        recorder.write(frame)   # 每帧写入
        recorder.stop()
    """

    def __init__(self):
        self.writer = None
        self.recording = False
        self.video_path = None
        self._fps = 0
        self._width = 0
        self._height = 0

    def start(self, save_path: str, fps: int, width: int, height: int) -> str:
        """
        开始录制

        Args:
            save_path: 视频保存路径 (.mp4)
            fps: 帧率
            width: 视频宽度
            height: 视频高度

        Returns:
            视频路径
        """
        import cv2

        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(
            str(save_path),
            fourcc,
            fps,
            (width, height),
        )

        if not self.writer.isOpened():
            raise RuntimeError(f"VideoWriter failed to open: {save_path}")

        self.recording = True
        self.video_path = str(save_path)
        self._fps = fps
        self._width = width
        self._height = height

        logger.info(f"Recording started: {self.video_path} ({width}x{height} @ {fps}fps)")
        return self.video_path

    def write(self, frame) -> None:
        """写入一帧"""
        if not self.recording:
            return
        if self.writer:
            self.writer.write(frame)

    def stop(self) -> str | None:
        """
        停止录制

        Returns:
            视频文件路径，如果未在录制则返回 None
        """
        self.recording = False
        path = self.video_path

        if self.writer:
            self.writer.release()
            self.writer = None
            logger.info(f"Recording stopped: {path}")
        else:
            logger.warning("stop_record() called but no active recording")

        self.video_path = None
        return path

    def is_recording(self) -> bool:
        return self.recording

    @property
    def elapsed_frames(self) -> int:
        """已录制帧数估算"""
        return 0  # OpenCV VideoWriter 不暴露帧计数
