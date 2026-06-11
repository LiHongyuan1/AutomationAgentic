"""
CameraService — 工业级摄像头服务 (增强版)

架构:
    CameraService (后台采集线程 + 帧缓冲)
        │
        ├── VideoRecorder        (case视频录制)
        ├── Snapshot             (多分辨率截图)
        ├── MotionDetector       (帧差分: 快速变化检测)
        ├── StabilityDetector    (SSIM: 稳定性判断)
        ├── ScreenStateMachine   (状态机: IDLE/MOVING/STABLE/VIDEO_PLAYING/...)
        ├── EventBus             (事件总线: Push通知)
        ├── FrameConsumer        (AI分析回调: OCR/YOLO/VLM)
        └── Wait APIs            (同步等待: wait_until_changed/stable/video_start/...)

双层接口:
    上层 (Pull): camera.wait_until_changed() / camera.wait_until_stable()
    底层 (Push): camera.subscribe(ScreenChangedEvent, callback)
"""

import cv2
import threading
import time
from pathlib import Path
from datetime import datetime
from typing import Callable, Optional

from loguru import logger

from src.devices.camera.models import FrameData
from src.devices.camera.recorder import VideoRecorder
from src.devices.camera.config import CameraConfig
from src.devices.camera.motion_detector import MotionDetector
from src.devices.camera.stability_detector import StabilityDetector
from src.devices.camera.screen_state import (
    ScreenState,
    ScreenStateMachine,
    EventBus,
    ScreenChangedEvent,
    ScreenStableEvent,
    VideoStartedEvent,
    VideoStoppedEvent,
    StateTransitionEvent,
)


class CameraService:
    """
    工业级摄像头服务

    生命周期:
        camera = CameraService(CameraConfig(camera_id=0, width=1920, height=1080))
        camera.start()           # 启动后台采集线程
        camera.start_record("case_001")  # 开始录制测试视频
        frame = camera.get_latest_frame()  # 获取实时帧 (numpy.ndarray)
        camera.save_snapshot("screen.png", (1280,720))  # 多分辨率截图
        camera.stop_record()     # 停止录制
        camera.stop()            # 停止服务

    AI 集成:
        def my_detector(frame: np.ndarray):
            result = model.predict(frame)
            return result

        camera.register_frame_consumer(my_detector)
    """

    def __init__(self, config: CameraConfig | None = None):
        self.config = config or CameraConfig()

        # OpenCV VideoCapture (延迟初始化)
        self.cap: cv2.VideoCapture | None = None

        # 后台采集线程
        self.running = False
        self.capture_thread: threading.Thread | None = None

        # 帧缓冲 (线程安全)
        self._frame_lock = threading.Lock()
        self._latest_frame: FrameData | None = None
        self._prev_frame: FrameData | None = None  # 用于运动检测

        # 录制服务
        self.recorder = VideoRecorder()

        # 帧消费者 (AI 回调)
        self._consumers: list[Callable] = []
        self._consumer_lock = threading.Lock()

        # ── 新增: 运动/稳定检测 + 状态机 + 事件总线 ──
        self.motion_detector = MotionDetector(diff_threshold=25)
        self.stability_detector = StabilityDetector(history_size=20)
        self.event_bus = EventBus()
        self.state_machine = ScreenStateMachine(self.event_bus)

        # 分析频率控制 (不必每帧都做 SSIM，节省 CPU)
        self._analysis_interval = 0.15  # ~6.7Hz 分析频率
        self._last_analysis_time: float = 0.0

        # 统计
        self._frame_count: int = 0
        self._start_time: float | None = None

    # ═══════════════════════════════════════════════════════════════
    # Lifecycle
    # ═══════════════════════════════════════════════════════════════

    def start(self) -> "CameraService":
        """
        启动摄像头服务

        - 打开摄像头
        - 设置分辨率 + FPS
        - 启动后台采集线程
        """
        if self.running:
            logger.warning("CameraService already running")
            return self

        self.cap = cv2.VideoCapture(self.config.camera_id)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera (id={self.config.camera_id}). "
                f"Check: Is the camera connected? Is it in use by another app?"
            )

        # 设置参数
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.config.fps)

        # 读取实际分辨率 (驱动可能不支持请求的分辨率)
        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = int(self.cap.get(cv2.CAP_PROP_FPS))

        if actual_w != self.config.width or actual_h != self.config.height:
            logger.info(
                f"Camera resolution adjusted: "
                f"requested={self.config.width}x{self.config.height} → "
                f"actual={actual_w}x{actual_h} @ {actual_fps}fps"
            )
            self.config.width = actual_w
            self.config.height = actual_h
            self.config.fps = actual_fps

        self.running = True
        self._start_time = time.time()

        self.capture_thread = threading.Thread(
            target=self._capture_loop,
            name="CameraCapture",
            daemon=True,
        )
        self.capture_thread.start()

        logger.info(
            f"CameraService started: camera_id={self.config.camera_id}, "
            f"{self.config.width}x{self.config.height} @ {self.config.fps}fps"
        )
        return self

    def stop(self) -> None:
        """停止摄像头服务，释放所有资源"""
        logger.info("CameraService stopping...")
        self.running = False

        # 等待采集线程退出
        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=3.0)
            if self.capture_thread.is_alive():
                logger.warning("Capture thread did not exit cleanly")

        # 停止录制
        self.stop_record()

        # 清除消费者
        with self._consumer_lock:
            self._consumers.clear()

        # 释放摄像头
        if self.cap:
            self.cap.release()
            self.cap = None

        elapsed = time.time() - (self._start_time or time.time())
        logger.info(
            f"CameraService stopped: {self._frame_count} frames "
            f"in {elapsed:.1f}s ({self._frame_count / max(elapsed, 0.1):.0f} fps avg)"
        )

    # ═══════════════════════════════════════════════════════════════
    # Capture Loop (background thread)
    # ═══════════════════════════════════════════════════════════════

    def _capture_loop(self) -> None:
        """
        后台采集线程主循环

        职责:
        1. 从摄像头读取帧
        2. 更新 latest_frame (线程安全)
        3. 写入录制器
        4. 分发给帧消费者
        """
        logger.debug("Capture loop started")

        while self.running:
            if self.cap is None:
                time.sleep(0.01)
                continue

            ret, frame = self.cap.read()

            if not ret:
                logger.warning("Failed to read frame from camera")
                time.sleep(0.01)
                continue

            self._frame_count += 1

            # 创建 FrameData
            frame_data = FrameData(
                frame=frame.copy(),
                timestamp=datetime.now(),
            )
            prev_frame_data = None
            with self._frame_lock:
                prev_frame_data = self._latest_frame

            # 1. 更新 latest_frame (线程安全)
            with self._frame_lock:
                self._latest_frame = frame_data

            # 2. 写入录制器
            if self.recorder.is_recording():
                self.recorder.write(frame)

            # 3. 分发给 AI 消费者
            with self._consumer_lock:
                consumers = list(self._consumers)

            for consumer in consumers:
                try:
                    consumer(frame_data.frame.copy())
                except Exception as e:
                    logger.error(f"Frame consumer error: {e}")

            # 4. ★ 画面分析 (周期性, 不必每帧都做) ★
            now = time.time()
            if now - self._last_analysis_time >= self._analysis_interval:
                self._last_analysis_time = now
                self._analyze_frame(frame, prev_frame_data.frame if prev_frame_data else None)

        logger.debug("Capture loop exited")

    # ═══════════════════════════════════════════════════════════════
    # Frame API — 实时帧获取 (返回 numpy.ndarray)
    # ═══════════════════════════════════════════════════════════════

    def get_latest_frame(self) -> "numpy.ndarray | None":
        """
        获取最新帧 (numpy.ndarray)

        直接返回 numpy 数组，AI 模型可以立即消费:

            frame = camera.get_latest_frame()
            result = ocr_engine.recognize(frame)
            detections = yolo_model.predict(frame)
            vl_result = qwen_vl.analyze(frame, "What's on screen?")
        """
        with self._frame_lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.frame.copy()

    def get_frame_data(self) -> FrameData | None:
        """获取最新帧数据 (含时间戳)"""
        with self._frame_lock:
            return self._latest_frame

    def wait_for_frame(self, timeout: float = 5.0) -> "numpy.ndarray":
        """
        阻塞等待直到有可用帧

        Args:
            timeout: 超时秒数

        Returns:
            numpy.ndarray 或 raise TimeoutError
        """
        start = time.time()
        while time.time() - start < timeout:
            frame = self.get_latest_frame()
            if frame is not None:
                return frame
            time.sleep(0.05)

        raise TimeoutError(f"No frame available after {timeout}s")

    # ═══════════════════════════════════════════════════════════════
    # Snapshot API — 多分辨率截图
    # ═══════════════════════════════════════════════════════════════

    def save_snapshot(
        self,
        file_name: str,
        resolution: tuple[int, int] | None = None,
    ) -> str:
        """
        保存截图 (支持多分辨率)

        Args:
            file_name: 文件名 (如 "screen.png")
            resolution: 可选分辨率 (width, height)，None=原始分辨率

        Returns:
            保存路径

        示例:
            camera.save_snapshot("screen_4k.png", (3840, 2160))
            camera.save_snapshot("screen_1080.png", (1920, 1080))
            camera.save_snapshot("screen_720.png", (1280, 720))
            camera.save_snapshot("screen_raw.png")  # 原始分辨率
        """
        frame = self.wait_for_frame()

        if resolution:
            frame = cv2.resize(frame, resolution)

        image_dir = Path(self.config.image_dir)
        image_dir.mkdir(parents=True, exist_ok=True)

        save_path = image_dir / file_name
        cv2.imwrite(str(save_path), frame)
        logger.debug(f"Snapshot saved: {save_path} ({frame.shape[1]}x{frame.shape[0]})")
        return str(save_path)

    def get_snapshot(self, resolution: tuple[int, int] | None = None) -> "numpy.ndarray":
        """
        获取截图帧但不保存到磁盘 (AI 直接消费)

        Args:
            resolution: 可选分辨率

        Returns:
            numpy.ndarray
        """
        frame = self.get_latest_frame()
        if frame is None:
            raise RuntimeError("No frame available")
        if resolution:
            frame = cv2.resize(frame, resolution)
        return frame

    # ═══════════════════════════════════════════════════════════════
    # Record API — Case 视频录制
    # ═══════════════════════════════════════════════════════════════

    def start_record(self, case_id: str) -> str:
        """
        开始录制测试视频

        Args:
            case_id: 测试用例 ID (如 "case_001")

        Returns:
            视频文件路径

        示例:
            camera.start_record("TC_VOICE_NAVI_001")
            # ... 执行测试步骤 ...
            camera.stop_record()
            # → output/videos/TC_VOICE_NAVI_001.mp4
        """
        if self.recorder.is_recording():
            raise RuntimeError(
                "Already recording. Call stop_record() before starting a new recording."
            )

        if not self.running:
            raise RuntimeError("CameraService not started. Call start() first.")

        # 等待第一帧 (确保视频有内容)
        self.wait_for_frame(timeout=3.0)

        Path(self.config.video_dir).mkdir(parents=True, exist_ok=True)

        video_path = Path(self.config.video_dir) / f"{case_id}.mp4"

        return self.recorder.start(
            save_path=str(video_path),
            fps=self.config.fps,
            width=self.config.width,
            height=self.config.height,
        )

    def stop_record(self) -> str | None:
        """停止录制"""
        return self.recorder.stop()

    # ═══════════════════════════════════════════════════════════════
    # Frame Consumer API — AI 模型回调
    # ═══════════════════════════════════════════════════════════════

    def register_frame_consumer(self, callback: Callable) -> None:
        """
        注册帧消费者 (AI 分析回调)

        每采集一帧，自动调用 callback(frame)。

        示例:
            def my_ocr(frame):
                text = paddleocr.ocr(frame)
                if "报警" in text:
                    logger.warning("Alert detected!")

            camera.register_frame_consumer(my_ocr)

        Args:
            callback: callable(frame: np.ndarray)
        """
        with self._consumer_lock:
            if callback not in self._consumers:
                self._consumers.append(callback)
                logger.debug(f"Frame consumer registered: {callback.__name__}")

    def unregister_frame_consumer(self, callback: Callable) -> None:
        """移除帧消费者"""
        with self._consumer_lock:
            if callback in self._consumers:
                self._consumers.remove(callback)
                logger.debug(f"Frame consumer removed: {callback.__name__}")

    # ═══════════════════════════════════════════════════════════════
    # Frame Analysis (internal)
    # ═══════════════════════════════════════════════════════════════

    def _analyze_frame(
        self, current_frame: "np.ndarray", prev_frame: "np.ndarray | None"
    ) -> None:
        """
        周期性帧分析 (由 _capture_loop 调用, ~6.7Hz)

        计算:
        1. Motion score (帧差分)
        2. Stability (SSIM 累积)
        3. 更新状态机
        """
        # 稳定性: 每帧累积
        self.stability_detector.add_frame(current_frame)

        # 运动检测: 需要前一帧
        if prev_frame is not None:
            change_ratio = self.motion_detector.calculate_change_ratio(
                prev_frame, current_frame
            )
            is_moving = self.motion_detector.has_changed(
                prev_frame, current_frame, threshold=0.02
            )
        else:
            change_ratio = 0.0
            is_moving = False

        is_stable = self.stability_detector.is_stable(threshold=0.995)

        # 更新状态机
        self.state_machine.update(
            motion_ratio=change_ratio,
            stability_score=self.stability_detector.last_score,
            is_moving=is_moving,
            is_stable=is_stable,
        )

    # ═══════════════════════════════════════════════════════════════
    # Wait APIs — 同步等待 (Pull 模式, 给测试用例使用)
    # ═══════════════════════════════════════════════════════════════

    def get_motion_score(self, interval: float = 0.5) -> float:
        """
        获取当前运动分数

        取两帧 (间隔 interval 秒)，计算变化比例。

        Returns:
            float: 0.0 (静止) ~ 1.0 (全屏变化)
        """
        frame1 = self.get_latest_frame()
        if frame1 is None:
            return 0.0

        time.sleep(interval)

        frame2 = self.get_latest_frame()
        if frame2 is None:
            return 0.0

        return self.motion_detector.calculate_change_ratio(frame1, frame2)

    def is_video_playing(self, interval: float = 0.5, threshold: float = 0.02) -> bool:
        """
        判断视频是否在播放 (当前时刻)

        原理: 取间隔 interval 的两帧，变化率 > threshold 视为播放中。
        """
        score = self.get_motion_score(interval)
        return score > threshold

    def wait_until_changed(
        self,
        timeout: float = 10.0,
        threshold: float = 0.05,
    ) -> bool:
        """
        等待画面发生变化

        点击按钮后，等待 UI 响应。

        Args:
            timeout: 超时秒数
            threshold: 变化阈值 (0.05 = 5% 像素变化)

        Returns:
            True 如果检测到变化, False 如果超时

        用法:
            actor.click("播放按钮")
            assert camera.wait_until_changed(timeout=5)
        """
        start = time.time()
        base_frame = self.get_latest_frame()

        if base_frame is None:
            logger.warning("wait_until_changed: no frame available")
            return False

        while time.time() - start < timeout:
            current = self.get_latest_frame()
            if current is None:
                time.sleep(0.1)
                continue

            if self.motion_detector.has_changed(base_frame, current, threshold):
                logger.debug(f"Screen changed after {time.time() - start:.2f}s")
                return True

            time.sleep(0.1)

        logger.warning(f"wait_until_changed: timeout after {timeout}s")
        return False

    def wait_until_stable(self, timeout: float = 10.0) -> bool:
        """
        等待画面稳定 (动画/加载完成)

        Args:
            timeout: 超时秒数

        Returns:
            True 如果画面稳定, False 如果超时

        用法:
            actor.click("导航按钮")
            assert camera.wait_until_changed()
            assert camera.wait_until_stable()     # 导航页加载完成
        """
        start = time.time()

        # 重置稳定性检测器 (从当前帧开始累积)
        self.stability_detector.frames.clear()

        while time.time() - start < timeout:
            # 持续累积帧
            frame = self.get_latest_frame()
            if frame is not None:
                self.stability_detector.add_frame(frame)

            if self.stability_detector.is_stable(threshold=0.995):
                logger.debug(f"Screen stable after {time.time() - start:.2f}s")
                return True

            time.sleep(0.1)

        logger.warning(f"wait_until_stable: timeout after {timeout}s")
        return False

    def verify_video_playing(self, duration: float = 3.0) -> bool:
        """
        验证视频是否在持续播放 (非瞬时检查)

        持续采样 duration 秒，计算平均运动分数。
        避免"播放按钮亮了但视频没动"的假阳性。

        Args:
            duration: 采样时长

        Returns:
            True 如果视频在播放

        用法:
            actor.click("播放")
            assert camera.verify_video_playing(duration=3)
        """
        start = time.time()
        scores = []

        while time.time() - start < duration:
            score = self.get_motion_score(interval=0.3)
            scores.append(score)

        if not scores:
            return False

        avg_score = sum(scores) / len(scores)
        logger.debug(f"verify_video_playing: avg_motion={avg_score:.4f} over {len(scores)} samples")
        return avg_score > 0.03

    def wait_state(
        self,
        target_state: ScreenState,
        timeout: float = 10.0,
    ) -> bool:
        """
        等待画面进入指定状态

        Args:
            target_state: 目标状态 (如 ScreenState.STABLE)
            timeout: 超时秒数

        Returns:
            True 如果进入目标状态

        用法:
            camera.wait_state(ScreenState.VIDEO_PLAYING)
            camera.wait_state(ScreenState.STABLE)
        """
        event = self.event_bus.wait(StateTransitionEvent, timeout=timeout)
        if event is None:
            return self.state_machine.state == target_state

        # 等待直到状态匹配
        start = time.time()
        while time.time() - start < timeout:
            if self.state_machine.state == target_state:
                return True
            time.sleep(0.05)

        return self.state_machine.state == target_state

    # ── 专用等待方法 (Semantic Sugar) ──────────────────────────

    def wait_page_changed(self, timeout: float = 10.0) -> bool:
        """等待页面变化 → 语义糖, 同 wait_until_changed()"""
        return self.wait_until_changed(timeout=timeout)

    def wait_page_stable(self, timeout: float = 10.0) -> bool:
        """等待页面稳定 → 语义糖, 同 wait_until_stable()"""
        return self.wait_until_stable(timeout=timeout)

    def wait_video_start(self, timeout: float = 10.0) -> bool:
        """等待视频开始播放 → 事件驱动"""
        event = self.event_bus.wait(VideoStartedEvent, timeout=timeout)
        return event is not None

    def wait_video_stop(self, timeout: float = 10.0) -> bool:
        """等待视频停止播放 → 事件驱动"""
        event = self.event_bus.wait(VideoStoppedEvent, timeout=timeout)
        return event is not None

    def wait_animation_finish(self, timeout: float = 15.0) -> bool:
        """等待动画完成 → 先检测变化，再等稳定"""
        if not self.wait_until_changed(timeout=timeout):
            return False
        return self.wait_until_stable(timeout=timeout)

    # ═══════════════════════════════════════════════════════════════
    # Subscribe API — 事件订阅 (Push 模式, 给 Agent/LLM 调度器使用)
    # ═══════════════════════════════════════════════════════════════

    def subscribe(self, event_type: type, callback: Callable) -> None:
        """
        订阅画面事件

        Args:
            event_type: 事件类型 (ScreenChangedEvent, ScreenStableEvent, ...)
            callback: callback(event) 回调函数

        用法:
            def on_video_start(event):
                logger.info("Video started! Starting OCR analysis...")

            camera.subscribe(VideoStartedEvent, on_video_start)
        """
        self.event_bus.subscribe(event_type, callback)

    def unsubscribe(self, event_type: type, callback: Callable) -> None:
        """取消订阅"""
        self.event_bus.unsubscribe(event_type, callback)

    # ═══════════════════════════════════════════════════════════════
    # State Properties
    # ═══════════════════════════════════════════════════════════════

    @property
    def screen_state(self) -> ScreenState:
        """当前画面状态"""
        return self.state_machine.state

    @property
    def motion_score(self) -> float:
        """最近一次运动检测分数"""
        return self.motion_detector.last_ratio

    @property
    def stability_score(self) -> float:
        """最近一次稳定性分数"""
        return self.stability_detector.last_score

    # ═══════════════════════════════════════════════════════════════
    # Utility
    # ═══════════════════════════════════════════════════════════════

    def is_running(self) -> bool:
        return self.running

    def is_recording(self) -> bool:
        return self.recorder.is_recording()

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def resolution(self) -> tuple[int, int]:
        return (self.config.width, self.config.height)

    @property
    def uptime(self) -> float:
        if self._start_time is None:
            return 0.0
        return time.time() - self._start_time
