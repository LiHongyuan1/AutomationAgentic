"""
Camera Service CLI — 命令行控制摄像头

用法:
    python -m framework.tools.camera.cli start
    python -m framework.tools.camera.cli record TC_VOICE_NAVI_001
    python -m framework.tools.camera.cli snapshot 1080p
    python -m framework.tools.camera.cli snapshot 720p
    python -m framework.tools.camera.cli stop
"""

import argparse
import time
import signal
import sys

from src.devices.camera.camera_service import CameraService
from src.devices.camera.config import CameraConfig


# 预设分辨率
RESOLUTION_PRESETS = {
    "4k": (3840, 2160),
    "1080p": (1920, 1080),
    "720p": (1280, 720),
    "480p": (640, 480),
    "vga": (640, 480),
}


def _create_camera() -> CameraService:
    return CameraService(CameraConfig())


def cmd_start():
    """启动摄像头，持续采集"""
    camera = _create_camera()
    camera.start()
    print(f"[OK] Camera started: {camera.resolution[0]}x{camera.resolution[1]}")

    def _on_exit(sig, frame):
        print("\n[STOP] Shutting down...")
        camera.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _on_exit)
    signal.signal(signal.SIGTERM, _on_exit)

    try:
        while True:
            frame = camera.get_latest_frame()
            if frame is not None:
                print(f"\r[LIVE] Frame #{camera.frame_count} | {camera.resolution[0]}x{camera.resolution[1]} | Uptime: {camera.uptime:.0f}s", end="", flush=True)
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()


def cmd_record(case_id: str):
    """录制测试视频"""
    camera = _create_camera()
    camera.start()

    path = camera.start_record(case_id)
    print(f"[REC] Recording started: {path}")
    print("[REC] Press Ctrl+C to stop recording")

    try:
        while True:
            time.sleep(1)
            frame = camera.get_latest_frame()
            if frame is not None:
                print(f"\r[REC] Frame #{camera.frame_count} | Uptime: {camera.uptime:.0f}s", end="", flush=True)
    except KeyboardInterrupt:
        print()
    finally:
        saved_path = camera.stop_record()
        if saved_path:
            print(f"[OK] Video saved: {saved_path}")
        camera.stop()


def cmd_snapshot(resolution: str):
    """截取单帧并保存"""
    camera = _create_camera()
    camera.start()

    # 等待摄像头稳定
    print("[WAIT] Warming up camera...")
    time.sleep(1)

    res = RESOLUTION_PRESETS.get(resolution.lower(), None)
    label = resolution if res else "raw"

    try:
        path = camera.save_snapshot(f"snapshot_{label}.png", resolution=res)
        frame = camera.get_latest_frame()
        actual_w = frame.shape[1] if frame is not None else "?"
        actual_h = frame.shape[0] if frame is not None else "?"
        print(f"[OK] Snapshot saved: {path}")
        print(f"[OK] Resolution: {actual_w}x{actual_h}")
    except Exception as e:
        print(f"[ERROR] Snapshot failed: {e}")
    finally:
        camera.stop()


def main():
    parser = argparse.ArgumentParser(
        description="Camera Service CLI",
        prog="camera",
    )
    sub = parser.add_subparsers(dest="cmd", help="Commands")

    # start
    sub.add_parser("start", help="Start camera capture")

    # record
    p_record = sub.add_parser("record", help="Record test video")
    p_record.add_argument("case_id", help="Test case ID")

    # snapshot
    p_snap = sub.add_parser("snapshot", help="Take a snapshot")
    p_snap.add_argument(
        "resolution",
        nargs="?",
        default="1080p",
        help=f"Resolution preset: {', '.join(RESOLUTION_PRESETS.keys())}",
    )

    # stop
    sub.add_parser("stop", help="Stop camera service")

    args = parser.parse_args()

    if args.cmd == "start":
        cmd_start()
    elif args.cmd == "record":
        cmd_record(args.case_id)
    elif args.cmd == "snapshot":
        cmd_snapshot(args.resolution)
    elif args.cmd == "stop":
        print("Use Ctrl+C to stop a running command.")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
