"""
Camera Service — 工业级摄像头服务模块

架构:
    CameraService (后台采集线程 + 帧缓冲)
        │
        ├── VideoRecorder        (case视频录制)
        ├── Snapshot             (多分辨率截图)
        ├── MotionDetector       (帧差分: 快速变化检测)
        ├── StabilityDetector    (SSIM: 稳定性判断)
        ├── ScreenStateMachine   (状态机: IDLE→MOVING→STABLE→VIDEO_PLAYING→...)
        ├── EventBus             (事件总线: Push通知)
        ├── FrameConsumer        (AI分析回调: OCR/YOLO/VLM)
        └── Wait APIs            (同步等待)

双层接口:
    上层 (Pull — 测试用例):
        camera.wait_until_changed(timeout=5)
        camera.wait_until_stable(timeout=10)

    底层 (Push — Agent/LLM调度器):
        camera.subscribe(VideoStartedEvent, callback)
        camera.event_bus.wait(ScreenChangedEvent, timeout=5)
"""

from src.devices.camera.models import FrameData
from src.devices.camera.config import CameraConfig
from src.devices.camera.recorder import VideoRecorder
from src.devices.camera.motion_detector import MotionDetector
from src.devices.camera.stability_detector import StabilityDetector
from src.devices.camera.screen_state import (
    ScreenState,
    ScreenStateMachine,
    EventBus,
    ScreenEvent,
    ScreenChangedEvent,
    ScreenStableEvent,
    VideoStartedEvent,
    VideoStoppedEvent,
    StateTransitionEvent,
)
from src.devices.camera.camera_service import CameraService
from src.devices.camera.compat import CameraTool, CameraFrame

__all__ = [
    # 核心服务
    "CameraService",
    "CameraConfig",
    # 检测器
    "MotionDetector",
    "StabilityDetector",
    # 状态机 + 事件
    "ScreenState",
    "ScreenStateMachine",
    "EventBus",
    "ScreenEvent",
    "ScreenChangedEvent",
    "ScreenStableEvent",
    "VideoStartedEvent",
    "VideoStoppedEvent",
    "StateTransitionEvent",
    # 录制
    "VideoRecorder",
    "FrameData",
    # 向后兼容
    "CameraTool",
    "CameraFrame",
]
