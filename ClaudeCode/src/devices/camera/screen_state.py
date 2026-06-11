"""
ScreenState — 画面状态机 + EventBus

将 CameraService 的帧分析结果抽象为状态:
    IDLE → MOVING → STABLE → VIDEO_PLAYING → VIDEO_STOPPED → STABLE

提供两层接口:
    上层 (测试用例 Pull):  camera.wait_state(STABLE) / camera.wait_until_changed()
    底层 (Agent Push):    camera.subscribe(ScreenStableEvent, callback)

EventBus 设计:
    - 轻量级, 零依赖
    - 同步分发 (线程安全)
    - 支持 subscribe / unsubscribe / wait
"""

import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional

from loguru import logger


# ═══════════════════════════════════════════════════════════════
# Screen State Enum
# ═══════════════════════════════════════════════════════════════

class ScreenState(Enum):
    """画面状态枚举"""
    UNKNOWN = auto()          # 初始状态
    IDLE = auto()             # 静止 (无变化)
    MOVING = auto()           # 变化中 (页面切换/动画)
    STABLE = auto()           # 稳定 (加载完成)
    VIDEO_PLAYING = auto()    # 视频播放中 (连续运动)
    VIDEO_STOPPED = auto()    # 视频停止
    FROZEN = auto()           # 疑似卡死 (长时间无变化但预期有变化)


# ═══════════════════════════════════════════════════════════════
# Events
# ═══════════════════════════════════════════════════════════════

@dataclass
class ScreenEvent:
    """画面事件基类"""
    timestamp: float = field(default_factory=time.time)
    state: ScreenState = ScreenState.UNKNOWN
    metadata: dict = field(default_factory=dict)


@dataclass
class ScreenChangedEvent(ScreenEvent):
    """画面发生变化"""
    change_ratio: float = 0.0
    motion_regions: list = field(default_factory=list)


@dataclass
class ScreenStableEvent(ScreenEvent):
    """画面稳定"""
    stability_score: float = 0.0


@dataclass
class VideoStartedEvent(ScreenEvent):
    """视频开始播放"""
    motion_score: float = 0.0


@dataclass
class VideoStoppedEvent(ScreenEvent):
    """视频停止播放"""
    pass


@dataclass
class StateTransitionEvent(ScreenEvent):
    """状态转换"""
    from_state: ScreenState = ScreenState.UNKNOWN
    to_state: ScreenState = ScreenState.UNKNOWN


# ═══════════════════════════════════════════════════════════════
# EventBus
# ═══════════════════════════════════════════════════════════════

class EventBus:
    """
    轻量级事件总线 (线程安全)

    用法:
        bus = EventBus()

        def on_changed(event: ScreenChangedEvent):
            print(f"Screen changed! ratio={event.change_ratio:.2%}")

        bus.subscribe(ScreenChangedEvent, on_changed)
        bus.publish(ScreenChangedEvent(change_ratio=0.15))

        # 阻塞等待事件
        event = bus.wait(ScreenStableEvent, timeout=5.0)
    """

    def __init__(self):
        self._subscribers: dict[type, list[Callable]] = defaultdict(list)
        self._events: dict[type, list[ScreenEvent]] = defaultdict(list)
        self._conditions: dict[type, threading.Condition] = defaultdict(threading.Condition)
        self._lock = threading.Lock()

    def subscribe(self, event_type: type, callback: Callable) -> None:
        """
        订阅事件

        Args:
            event_type: 事件类型 (如 ScreenChangedEvent)
            callback: 回调函数 callback(event)
        """
        with self._lock:
            if callback not in self._subscribers[event_type]:
                self._subscribers[event_type].append(callback)
                logger.debug(f"EventBus: subscribed to {event_type.__name__}")

    def unsubscribe(self, event_type: type, callback: Callable) -> None:
        """取消订阅"""
        with self._lock:
            if callback in self._subscribers[event_type]:
                self._subscribers[event_type].remove(callback)

    def publish(self, event: ScreenEvent) -> None:
        """
        发布事件

        同步通知所有订阅者 + 唤醒 wait() 调用者。
        """
        event_type = type(event)

        with self._lock:
            # 存储事件 (供 wait 使用)
            self._events[event_type].append(event)
            # 获取当前订阅者 (快照)
            subs = list(self._subscribers.get(event_type, []))

        # 唤醒等待者
        with self._conditions[event_type]:
            self._conditions[event_type].notify_all()

        # 通知订阅者 (在锁外调用，避免死锁)
        for callback in subs:
            try:
                callback(event)
            except Exception as e:
                logger.error(f"EventBus callback error ({event_type.__name__}): {e}")

    def wait(
        self,
        event_type: type,
        timeout: float = 10.0,
    ) -> Optional[ScreenEvent]:
        """
        阻塞等待指定类型的事件

        Args:
            event_type: 事件类型
            timeout: 超时秒数

        Returns:
            事件对象，超时返回 None

        用法:
            event = camera.event_bus.wait(VideoStartedEvent, timeout=5.0)
            if event:
                print("Video started!")
        """
        deadline = time.time() + timeout
        start_idx = len(self._events.get(event_type, []))

        while time.time() < deadline:
            with self._lock:
                current_events = self._events.get(event_type, [])
                if len(current_events) > start_idx:
                    return current_events[-1]

            remaining = deadline - time.time()
            if remaining <= 0:
                break

            with self._conditions[event_type]:
                self._conditions[event_type].wait(timeout=min(remaining, 1.0))

        return None

    def clear(self, event_type: type = None) -> None:
        """清除事件历史"""
        with self._lock:
            if event_type:
                self._events[event_type].clear()
            else:
                self._events.clear()


# ═══════════════════════════════════════════════════════════════
# ScreenStateMachine
# ═══════════════════════════════════════════════════════════════

class ScreenStateMachine:
    """
    画面状态机

    状态转换:
        UNKNOWN → IDLE
        IDLE → MOVING (检测到变化)
        MOVING → STABLE (画面稳定)
        STABLE → MOVING (再次变化)
        MOVING → VIDEO_PLAYING (检测到连续运动)
        VIDEO_PLAYING → VIDEO_STOPPED (运动停止)
        VIDEO_STOPPED → STABLE (画面稳定)

    用法:
        sm = ScreenStateMachine(event_bus)
        sm.update(motion_ratio=0.05, stability_score=0.92)
        print(sm.state)  # ScreenState.MOVING
    """

    # 状态转换参数
    STABLE_SSIM_THRESHOLD = 0.995       # 稳定判定 SSIM 阈值
    VIDEO_MOTION_THRESHOLD = 0.02       # 视频播放运动阈值
    VIDEO_CONSECUTIVE_FRAMES = 5        # 连续 N 帧运动 → 视频播放
    STABLE_CONSECUTIVE_FRAMES = 10      # 连续 N 帧 SSIM 高 → 稳定
    FROZEN_TIMEOUT = 30.0               # 预期变化但长时间不变 → 卡死

    def __init__(self, event_bus: EventBus):
        self.event_bus = event_bus
        self._state: ScreenState = ScreenState.UNKNOWN
        self._consecutive_motion: int = 0
        self._consecutive_stable: int = 0
        self._last_change_time: float = time.time()
        self._state_lock = threading.Lock()

    @property
    def state(self) -> ScreenState:
        return self._state

    def update(
        self,
        motion_ratio: float = 0.0,
        stability_score: float = 0.0,
        is_moving: bool = False,
        is_stable: bool = False,
    ) -> Optional[StateTransitionEvent]:
        """
        根据检测数据更新状态

        由 CameraService._capture_loop 周期性调用。

        Returns:
            StateTransitionEvent 如果状态发生变化，否则 None
        """
        old_state = self._state
        new_state = old_state

        # ── 状态判断逻辑 ───────────────────────────

        if is_moving and motion_ratio > self.VIDEO_MOTION_THRESHOLD:
            self._consecutive_motion += 1
            self._consecutive_stable = 0
            self._last_change_time = time.time()
        else:
            self._consecutive_motion = max(0, self._consecutive_motion - 1)

        if is_stable:
            self._consecutive_stable += 1
        else:
            self._consecutive_stable = max(0, self._consecutive_stable - 1)

        # 状态转换
        if old_state == ScreenState.UNKNOWN:
            new_state = ScreenState.IDLE

        elif old_state in (ScreenState.IDLE, ScreenState.STABLE, ScreenState.VIDEO_STOPPED):
            if self._consecutive_motion >= self.VIDEO_CONSECUTIVE_FRAMES:
                new_state = ScreenState.VIDEO_PLAYING
            elif is_moving and not is_stable:
                new_state = ScreenState.MOVING

        elif old_state == ScreenState.MOVING:
            if self._consecutive_motion >= self.VIDEO_CONSECUTIVE_FRAMES:
                new_state = ScreenState.VIDEO_PLAYING
            elif self._consecutive_stable >= self.STABLE_CONSECUTIVE_FRAMES:
                new_state = ScreenState.STABLE

        elif old_state == ScreenState.VIDEO_PLAYING:
            if self._consecutive_stable >= self.STABLE_CONSECUTIVE_FRAMES * 2:
                new_state = ScreenState.VIDEO_STOPPED

        # ── 发布事件 ──────────────────────────────
        transition = None
        if new_state != old_state:
            with self._state_lock:
                self._state = new_state

            transition = StateTransitionEvent(
                from_state=old_state,
                to_state=new_state,
                metadata={
                    "motion_ratio": motion_ratio,
                    "stability_score": stability_score,
                },
            )
            self.event_bus.publish(transition)
            logger.debug(f"ScreenState: {old_state.name} → {new_state.name}")

            # 同时发布具体事件
            if new_state == ScreenState.MOVING:
                self.event_bus.publish(ScreenChangedEvent(
                    change_ratio=motion_ratio,
                ))
            elif new_state == ScreenState.STABLE:
                self.event_bus.publish(ScreenStableEvent(
                    stability_score=stability_score,
                ))
            elif new_state == ScreenState.VIDEO_PLAYING:
                self.event_bus.publish(VideoStartedEvent(
                    motion_score=motion_ratio,
                ))
            elif new_state == ScreenState.VIDEO_STOPPED:
                self.event_bus.publish(VideoStoppedEvent())

        return transition
