# Camera Service — 工业级视觉采集服务

> 车载智能座舱自动化测试平台核心模块，提供线程安全的帧采集、运动检测、稳定性分析、视频录制和事件驱动的屏幕状态机。

---

## 架构总览

```
┌──────────────────────────────────────────────────────────────────┐
│                        CameraService                             │
│                                                                   │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │                     Capture Thread (daemon)                  │ │
│  │                                                              │ │
│  │   cv2.VideoCapture / ADB screencap / Mock                    │ │
│  │            │                                                 │ │
│  │            ▼                                                 │ │
│  │   ┌──────────────┐                                          │ │
│  │   │  Frame Buffer │ ◄── Lock (thread-safe)                  │ │
│  │   └──────┬───────┘                                          │ │
│  │          │                                                   │ │
│  │     ┌────┼────────────────────────────┐                     │ │
│  │     ▼    ▼                            ▼                     │ │
│  │  Motion   Stability              FrameConsumer               │ │
│  │  Detector Detector               Callbacks                  │ │
│  │  (1ms)    (5ms)                  (OCR/YOLO/...)             │ │
│  │     │        │                                               │ │
│  │     └────┬───┘                                               │ │
│  │          ▼                                                   │ │
│  │   ScreenState Machine                                        │ │
│  │   IDLE → MOVING → STABLE → VIDEO_PLAYING → VIDEO_STOPPED    │ │
│  │          │                                                   │ │
│  │          ▼                                                   │ │
│  │      EventBus                                                │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                                                                   │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────────────────┐  │
│  │ Recorder │  │ Snapshot │  │ Public API (3 Layers)         │  │
│  │ .mp4     │  │ .png     │  │ L1: wait_state()   - Agent    │  │
│  └──────────┘  └──────────┘  │ L2: wait_until_xxx() - Tester │  │
│                               │ L3: subscribe()     - AI Pipe │  │
│                               └──────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

### 模块组成

```
src/devices/camera/
├── __init__.py              # 统一导出
├── service.py               # CameraService 主服务 (~650行)
├── config.py                # CameraConfig, CameraMode 配置
├── models.py                # FrameData, SnapshotResult 数据模型
├── recorder.py              # VideoRecorder 视频录制器
├── motion_detector.py       # MotionDetector 帧差法运动检测
├── stability_detector.py    # StabilityDetector SSIM稳定性检测
├── events.py                # EventBus + ScreenState + 事件模型
└── cli.py                   # 命令行工具
```

### 三种采集模式

| 模式 | 枚举值 | 用途 | 帧率 |
|------|--------|------|------|
| **PHYSICAL** | `CameraMode.PHYSICAL` | USB/内置摄像头拍摄车机屏幕 | 30fps |
| **ADB_SCREENCAP** | `CameraMode.ADB_SCREENCAP` | ADB 直接截取车机帧缓冲 | ~2fps |
| **MOCK** | `CameraMode.MOCK` | 无硬件离线调试，生成纯色帧 | 可配置 |

---

## 快速开始

### 基础用法

```python
from src.devices.camera import CameraService, CameraConfig, CameraMode

# 创建服务
camera = CameraService(CameraConfig(
    mode=CameraMode.PHYSICAL,
    camera_id=0,
    width=1920,
    height=1080,
    fps=30,
))

# 启动 (后台采集线程开始工作)
camera.start()

# 获取实时帧 → numpy.ndarray (直接给 AI 模块)
frame = camera.get_latest_frame()
print(frame.shape)  # (1080, 1920, 3)

# 多分辨率截图
camera.save_snapshot("screen_4k.png", (3840, 2160))
camera.save_snapshot("screen_1080p.png", (1920, 1080))
camera.save_snapshot("screen_720p.png", (1280, 720))

# 停止
camera.stop()
```

### 上下文管理器

```python
with CameraService(CameraConfig(mode=CameraMode.MOCK)) as camera:
    frame = camera.get_latest_frame()
    camera.save_snapshot("test.png")
```

### CLI 方式

```bash
python -m src.devices.camera.cli start                          # 启动
python -m src.devices.camera.cli record case_001                # 录制
python -m src.devices.camera.cli snapshot 720p                  # 截图 (4k/1080p/720p/480p)
python -m src.devices.camera.cli info                           # 查看状态
```

---

## Layer 1: 状态机接口

> 给 **Agent / LLM 调度器** 使用。CameraService 在后台线程中自动分析每一帧并维护 ScreenState。

### ScreenState 枚举

```
IDLE ──→ MOVING ──→ STABLE ──→ VIDEO_PLAYING ──→ VIDEO_STOPPED ──→ STABLE
  ↑        │          │              │                  │
  └────────┴──────────┴──────────────┴──────────────────┘
```

| 状态 | 触发条件 | 含义 |
|------|---------|------|
| `IDLE` | 初始 / reset 后 | 尚无足够数据判断 |
| `MOVING` | 帧差 > 5% | 画面正在变化 (动画/页面跳转/加载中) |
| `STABLE` | SSIM均值 ≥ 0.995 | 画面已稳定 (页面加载完成) |
| `VIDEO_PLAYING` | 持续运动 > 1秒 | 视频/动画播放中 |
| `VIDEO_STOPPED` | 视频播放后恢复稳定 | 视频/动画结束 |
| `FROZEN` | 长时间无变化 + 操作无响应 | 可能卡死 |

### 使用示例

```python
# Agent 模式: 执行操作后等待状态
actor.tap("导航图标")
camera.wait_state(ScreenState.MOVING, timeout=3)   # 等页面开始跳转
camera.wait_state(ScreenState.STABLE, timeout=10)  # 等页面加载完成

# 读取当前状态
if camera.screen_state == ScreenState.VIDEO_PLAYING:
    print("视频正在播放")
```

---

## Layer 2: 同步等待 API

> 给 **测试工程师编写用例** 使用。直观、声明式、带超时。

### API 列表

| 方法 | 用途 | 超时默认 |
|------|------|---------|
| `wait_until_changed(timeout, threshold)` | 等待画面变化（按钮生效） | 10s |
| `wait_until_stable(timeout)` | 等待画面稳定（加载完成） | 10s |
| `wait_video_start(timeout)` | 等待视频开始播放 | 10s |
| `wait_video_stop(timeout)` | 等待视频停止 | 15s |
| `wait_page_changed(timeout)` | `wait_until_changed` 别名 | 10s |
| `wait_page_stable(timeout)` | `wait_until_stable` 别名 | 10s |
| `wait_animation_finish(timeout)` | 等变化 + 等稳定（组合） | 10s |
| `wait_state(state, timeout)` | 等待进入指定 ScreenState | 10s |

### 使用示例

```python
# 场景1: 验证按钮点击生效
actor.tap("播放")
assert camera.wait_until_changed(timeout=5), "点击播放后画面无变化"

# 场景2: 验证页面加载完成
actor.tap("导航")
assert camera.wait_page_changed(timeout=5), "页面未跳转"
assert camera.wait_page_stable(timeout=10), "页面加载超时"

# 场景3: 验证视频播放
actor.tap("播放按钮")
assert camera.wait_video_start(timeout=5), "视频未开始播放"
assert camera.is_video_playing(), "视频未在播放"

# 场景4: 验证视频暂停
actor.tap("暂停")
assert camera.wait_video_stop(timeout=15), "视频未停止"

# 场景5: 验证动画完成
actor.tap("切换页面")
assert camera.wait_animation_finish(timeout=10), "动画未完成"

# 场景6: 判断页面是否卡死
frame_before = camera.get_latest_frame()
time.sleep(5)
frame_after = camera.get_latest_frame()
# 如果5秒后画面完全没变，且不在稳定状态 → 可能卡死
if camera.motion_detector.has_changed(frame_before, frame_after, threshold=0.01):
    print("画面正常变化中")
else:
    print("警告: 画面可能卡死")
```

### 运动检测

```python
# 获取运动分数 (0.0 ~ 1.0)
score = camera.get_motion_score(interval=0.5)
print(f"运动分数: {score:.4f}")

# 判断视频是否在播放
if camera.is_video_playing(interval=0.5, threshold=0.02):
    print("视频播放中")

# 验证视频持续播放 (采样3秒)
if camera.verify_video_playing(duration=3.0, threshold=0.03):
    print("视频持续播放中 (非单次动画)")
```

---

## Layer 3: 事件总线

> 给 **框架内部 / AI 管线 / 自定义扩展** 使用。Push 模式，事件发生时自动回调。

### 事件类型

| 事件 | 字段 | 触发时机 |
|------|------|---------|
| `ScreenChangedEvent` | `change_ratio`, `previous_state` | 画面开始变化 |
| `ScreenStableEvent` | `stability_score`, `duration_to_stable` | 画面稳定下来 |
| `VideoStartedEvent` | `motion_score` | 检测到视频开始播放 |
| `VideoStoppedEvent` | — | 视频播放停止 |
| `ScreenFrozenEvent` | `frozen_duration` | 检测到画面冻结 |

### 使用示例

```python
# 订阅单个事件
def on_video_start(event: VideoStartedEvent):
    logger.info(f"视频开始播放! motion={event.motion_score:.3f}")

camera.subscribe(VideoStartedEvent, on_video_start)

# 订阅多个事件
camera.subscribe(ScreenChangedEvent, lambda e: print(f"画面变化: {e.change_ratio:.2%}"))
camera.subscribe(ScreenStableEvent, lambda e: print(f"画面稳定: SSIM={e.stability_score:.4f}"))

# 同步等待事件
actor.tap("播放")
if camera.event_bus.wait(VideoStartedEvent, timeout=5):
    print("视频已开始!")
else:
    print("超时: 视频未开始")

# 取消订阅
camera.unsubscribe(VideoStartedEvent, on_video_start)
```

---

## 视频录制

```python
camera = CameraService(CameraConfig(mode=CameraMode.PHYSICAL, fps=30))
camera.start()

# 开始录制测试用例
video_path = camera.start_record("case_navigation_001")
print(f"录制中: {video_path}")  # → output/videos/case_navigation_001.mp4

# ... 执行测试步骤 ...

# 停止录制
saved_path = camera.stop_record()
print(f"已保存: {saved_path}")
```

录制文件会自动保存到 `config.video_dir`（默认 `output/videos/`）。

---

## AI 管线集成

### FrameConsumer 回调

CameraService 的采集线程会在**每一帧**调用注册的消费者回调，传入 `np.ndarray`。

```python
# 方式1: 构造时注册
camera = CameraService(CameraConfig(
    mode=CameraMode.PHYSICAL,
    frame_consumers=[my_ocr_consumer, my_yolo_consumer],
))

# 方式2: 动态注册
def ocr_pipeline(frame: np.ndarray):
    result = ocr_engine.recognize_array(frame)
    if result.has_text("导航"):
        logger.info("检测到导航界面!")

camera.register_consumer(ocr_pipeline)
camera.unregister_consumer(ocr_pipeline)
```

### 典型 AI 管线架构

```
CameraService (采集线程, 30fps)
    │
    ├──→ FrameConsumer #1: OCR Engine (PaddleOCR / EasyOCR)
    │        文字检测 → "导航"、"音乐"、"设置"...
    │
    ├──→ FrameConsumer #2: YOLO (UI元素检测)
    │        图标检测 → button, icon, text_field...
    │
    ├──→ FrameConsumer #3: Qwen-VL / GPT-4V (语义理解)
    │        低帧率调用 (1fps)，深度理解界面语义
    │
    └──→ FrameConsumer #4: MotionDetector (运动分析)
             实时判断画面状态变化
```

---

## 检测器详解

### MotionDetector — 帧差法

```
原理:
  Frame1 (gray) ── absdiff ──→ binary threshold ──→ changed_pixels / total_pixels
  Frame2 (gray) ──┘

性能: ~1ms/次，适合每帧调用
局限: 只能判断"有无变化"，不能判断"什么变化"
```

```python
detector = MotionDetector(diff_threshold=20)   # 20=推荐, 越小越敏感

# 计算变化比例
ratio = detector.calculate_change_ratio(frame1, frame2)  # 0.0~1.0

# 判断是否变化 (>3%像素变化)
changed = detector.has_changed(frame1, frame2, threshold=0.03)

# 判断是否连续运动 (视频 vs 动画)
is_video = detector.is_motion_continuous(frame_pairs, threshold=0.02)
```

### StabilityDetector — SSIM 结构相似性

```
原理:
  维护 20 帧滑动窗口 → 逐帧计算 SSIM → 平均相似度 ≥ 0.995 → 稳定

性能: ~5ms/次
依赖: scikit-image (可选, 无安装时自动降级为 MSE)
```

```python
detector = StabilityDetector(history_size=20)

# 添加帧
detector.add_frame(frame)

# 判断是否稳定
if detector.is_stable(threshold=0.995, min_frames=10):
    print("画面已稳定")

# 获取稳定性分数
score = detector.get_stability_score()  # 0.0~1.0

# 重置 (页面切换后调用)
detector.clear()
```

### 检测器对比

| | MotionDetector | StabilityDetector |
|---|---|---|
| **算法** | Frame Difference | SSIM (结构相似性) |
| **速度** | ~1ms | ~5ms |
| **返回** | 变化比例 0.0~1.0 | 相似度 0.0~1.0 |
| **阈值** | >0.03 = 有变化 | >0.995 = 稳定 |
| **场景** | 按钮生效、视频播放 | 页面加载、动画结束 |
| **依赖** | cv2 + numpy | cv2 + numpy (+ skimage可选) |

---

## 配置参考

```python
from src.devices.camera import CameraConfig, CameraMode

config = CameraConfig(
    # ── 采集模式 ──
    mode=CameraMode.PHYSICAL,       # PHYSICAL | ADB_SCREENCAP | MOCK
    camera_id=0,                    # 物理摄像头 ID

    # ── 分辨率 & 帧率 ──
    width=1920,
    height=1080,
    fps=30,

    # ── 帧缓存 ──
    buffer_size=3,                  # RingBuffer 大小

    # ── 输出路径 ──
    output_dir="output",
    video_dir="output/videos",
    image_dir="output/images",

    # ── ADB 模式专用 ──
    adb_serial="",                  # 设备序列号 (空=自动)
    adb_screen_width=1920,
    adb_screen_height=720,
    adb_capture_interval=0.5,      # ADB 截图间隔(秒)

    # ── 初始化回调 ──
    frame_consumers=[],             # AI 消费者的回调列表
)
```

### 分辨率预设

```python
camera.RESOLUTION_PRESETS = {
    "4k":    (3840, 2160),
    "1080p": (1920, 1080),
    "720p":  (1280, 720),
    "480p":  (640, 480),
}

# 使用
camera.save_snapshot("screen.png", "720p")           # 字符串预设
camera.save_snapshot("screen.png", (1280, 720))      # 自定义元组
camera.save_snapshot("screen.png")                    # None = 原始分辨率
```

---

## 完整测试用例示例

```python
from src.devices.camera import CameraService, CameraConfig, CameraMode
from src.agent.actor import Actor

# 初始化
camera = CameraService(CameraConfig(
    mode=CameraMode.ADB_SCREENCAP,
    adb_serial="auto",
    fps=5,
))
camera.start()
actor = Actor(adb_client, ocr_engine, llm_client, camera)

# 测试: 验证导航搜索功能
def test_navigation_search():
    # 1. 点击导航图标 → 等变化 → 等稳定
    actor.tap("导航图标")
    assert camera.wait_page_changed(timeout=5), "未检测到页面跳转"
    assert camera.wait_page_stable(timeout=10), "导航页面加载超时"

    # 2. 搜索目的地
    actor.tap("搜索框")
    actor.input_text("北京天安门")
    actor.tap("搜索按钮")
    assert camera.wait_page_changed(timeout=5), "搜索未触发"

    # 3. 验证搜索结果
    assert camera.wait_page_stable(timeout=5), "搜索结果加载超时"
    frame = camera.get_latest_frame()
    ocr_result = ocr_engine.recognize_array(frame)
    assert ocr_result.has_text("天安门"), "搜索结果中未找到天安门"

    # 4. 录制全程
    camera.start_record("test_navigation_search")
    # ... 执行更多步骤 ...
    camera.stop_record()

camera.stop()
```

---

## 与传统 wait 的对比

| 传统方式 | CameraService |
|----------|--------------|
| `time.sleep(3)` 盲目等待 | `wait_until_stable()` 智能等待 |
| 固定超时，可能等不够或等太久 | 画面真正稳定后立即返回 |
| 每次都要写 sleep | 一行 API 调用 |
| 无法判断视频播放 | `is_video_playing()` 毫秒级检测 |
| 无法区分动画和卡死 | 帧差 + SSIM 组合判断 |

**成本对比:**

| | time.sleep | VLM (GPT-4V) | CameraService |
|---|---|---|---|
| 每次耗时 | 3s (固定) | 2~5s | <50ms |
| API 费用 | 0 | ~$0.01 | 0 |
| 准确度 | 低 (盲目等) | 高 | 中 (二值判断) |

> **最佳实践**: CameraService 处理 80% 的等待场景（毫秒级、零成本），VLM 处理剩余 20% 的语义理解场景。

---

## 线程安全保证

- `get_latest_frame()` — `threading.Lock` 保护帧缓存
- `EventBus.publish() / subscribe() / wait()` — `threading.Lock` 保护订阅列表
- `ScreenState` — `threading.Lock` 保护状态转换
- `_capture_loop` — 唯一的写入者，所有读取者通过 Lock 访问

多线程读写 `np.ndarray` 时使用 `.copy()` 确保数据独立，避免 GIL 相关的竞态条件。
