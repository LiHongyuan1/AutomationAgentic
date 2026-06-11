"""
Action Agent — 动作代理

负责在车机屏幕上执行操作:
- tap (点击)
- swipe (滑动)
- input (文字输入)
- long_press (长按)
- key (按键)

与传统自动化的区别:
传统: driver.find_element(By.XPATH, "...").click()  → 选择器脆弱
Agent: "点击音乐图标" → Perception 找到位置 → ADB tap → 自然语言驱动
"""

import time
import json
from pathlib import Path

from loguru import logger

from framework.agents.base import ActionResult
from framework.agents.perception import PerceptionAgent
from framework.tools.llm import LLMClient
from framework.tools.adb import ADBTool


# 支持的操作类型
SUPPORTED_ACTIONS = """
- tap: 点击屏幕元素
  示例: {"action": "tap", "target": "音乐图标"}

- swipe: 滑动屏幕
  示例: {"action": "swipe", "direction": "up", "distance": "half"}
  示例: {"action": "swipe", "from": "顶部", "to": "底部"}

- input: 输入文字
  示例: {"action": "input", "value": "北京天安门"}

- long_press: 长按
  示例: {"action": "long_press", "target": "歌曲列表项"}

- key: 按系统键
  示例: {"action": "key", "keycode": "BACK"}
  示例: {"action": "key", "keycode": "HOME"}

- wait: 等待条件满足
  示例: {"action": "wait", "condition": "页面加载完成", "timeout": 10}

- sleep: 等待固定时间
  示例: {"action": "sleep", "seconds": 2}
"""


class ActionAgent:
    """
    动作 Agent —— 车机操作的"手"

    接收高层意图 (自然语言)，转化为底层 ADB 操作。

    支持探索模式 (explore: true):
        当目标在深层菜单中时，自动导航找到目标。
    """

    def __init__(
        self,
        llm: LLMClient,
        adb: ADBTool,
        perception: PerceptionAgent,
        artifact_dir: str = "artifacts",
        explorer=None,  # ExplorerAgent (可选, 用于 _do_tap explore 模式)
    ):
        self.llm = llm
        self.adb = adb
        self.perception = perception
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self._explorer = explorer

    def execute(self, step: dict) -> ActionResult:
        """
        执行测试步骤

        Args:
            step: {"action": "tap", "target": "音乐图标", "description": "..."}

        Returns:
            ActionResult
        """
        action = step.get("action", "").lower().strip()
        target = step.get("target", "")
        description = step.get("description", f"{action} {target}")

        logger.info(f"Action: {action} | target='{target}'")

        if action == "tap":
            return self._do_tap(target, step)

        elif action == "swipe":
            direction = step.get("direction", "up")
            return self._do_swipe(direction, step)

        elif action == "input":
            value = step.get("value", "")
            return self._do_input(value)

        elif action == "long_press":
            return self._do_long_press(target, step.get("duration_ms", 1000))

        elif action == "key":
            return self._do_key(step.get("keycode", "HOME"))

        elif action == "wait":
            condition = step.get("condition", target)
            timeout = step.get("timeout", 10)
            return self._do_wait(condition, timeout)

        elif action == "sleep":
            seconds = step.get("seconds", 1)
            time.sleep(seconds)
            return ActionResult(success=True, action="sleep", params={"seconds": seconds})

        elif action == "screenshot":
            return self._do_screenshot(description)

        elif action == "adb":
            cmd = step.get("command", "")
            result = self.adb._run(self.adb._adb_prefix + cmd.split())
            return ActionResult(success=True, action="adb", extra={"output": result})

        else:
            logger.error(f"Unknown action: {action}")
            return ActionResult(
                success=False,
                action=action,
                error=f"Unknown action type: {action}. Supported: {SUPPORTED_ACTIONS}",
            )

    def _do_tap(self, target: str, step: dict | None = None) -> ActionResult:
        """
        智能点击 —— 用 LLM 找到目标元素位置

        支持探索模式 (step['explore']=True):
            当目标在当前屏幕不可见时，自动导航到目标所在页面。
        """
        step = step or {}

        # ── 探索模式: 先在多层菜单中找到目标 ────────────────
        if step.get("explore") and self._explorer:
            max_steps = step.get("max_explore_steps", 6)
            logger.info(f"TAP (explore mode): navigating to '{target}' (max {max_steps} steps)")

            explore_result = self._explorer.find(
                target=target,
                max_steps=max_steps,
            )

            if explore_result.success and explore_result.coordinates:
                x, y = explore_result.coordinates
                logger.info(
                    f"Explore FOUND: '{explore_result.element_text}' @ ({x}, {y}) "
                    f"after {explore_result.total_steps} steps"
                )

                # 执行点击
                self.adb.tap(int(x), int(y))
                time.sleep(0.3)

                after_path = str(
                    self.artifact_dir / f"after_explore_{self._safe_name(target)}.png"
                )
                self.adb.screenshot(after_path)

                return ActionResult(
                    success=True,
                    action="tap",
                    params={
                        "target": target,
                        "x": int(x), "y": int(y),
                        "confidence": explore_result.confidence,
                        "explore_steps": explore_result.total_steps,
                        "explore_trail": [
                            {"step": e.step_num, "action": e.action, "target": e.target, "reasoning": e.reasoning}
                            for e in explore_result.trail
                        ],
                    },
                    screenshot_after=after_path,
                )
            else:
                return ActionResult(
                    success=False,
                    action="tap",
                    params={"target": target, "explore_steps": explore_result.total_steps},
                    error=f"Explore failed: target '{target}' not found after "
                          f"{explore_result.total_steps} steps. "
                          f"Reasoning: {explore_result.reasoning[:200]}",
                )

        # ── 普通模式: 在当前屏幕上找 ─────────────────────
        obs = self.perception.observe(tag="before_tap")

        action_plan = self.llm.reason(
            goal=f"点击: {target}",
            observation=obs.summary,
            available_actions="点击屏幕具体坐标",
        )

        coords = action_plan.get("coordinates", {})
        x, y = coords.get("x", 0), coords.get("y", 0)
        confidence = action_plan.get("confidence", 0)

        if confidence < 0.3 or (x == 0 and y == 0):
            # 降级: 用 OCR 文字匹配找坐标
            element = self.perception.find_element(target)
            if element:
                x, y = element.center
                logger.info(f"Fallback OCR match: '{element.text}' @ ({x}, {y})")
            else:
                return ActionResult(
                    success=False,
                    action="tap",
                    params={"target": target},
                    error=f"Cannot locate element: '{target}' on screen. "
                           f"Hint: add 'explore: true' to the step if the target may be in a sub-menu.",
                )

        # 执行点击
        logger.info(f"TAP: '{target}' -> ({x}, {y}) confidence={confidence:.2f}")
        self.adb.tap(int(x), int(y))
        time.sleep(0.3)

        after_path = str(self.artifact_dir / f"after_tap_{self._safe_name(target)}.png")
        self.adb.screenshot(after_path)

        return ActionResult(
            success=True,
            action="tap",
            params={"target": target, "x": int(x), "y": int(y), "confidence": confidence},
            screenshot_after=after_path,
        )

    def _do_swipe(self, direction: str, step: dict) -> ActionResult:
        """滑动操作"""
        size = self.adb.screen_size
        w, h = size.width, size.height
        mid_x, mid_y = w // 2, h // 2

        directions = {
            "up":    (mid_x, int(h * 0.8), mid_x, int(h * 0.2)),
            "down":  (mid_x, int(h * 0.2), mid_x, int(h * 0.8)),
            "left":  (int(w * 0.8), mid_y, int(w * 0.2), mid_y),
            "right": (int(w * 0.2), mid_y, int(w * 0.8), mid_y),
        }

        if direction in directions:
            x1, y1, x2, y2 = directions[direction]
            self.adb.swipe(x1, y1, x2, y2)
            return ActionResult(
                success=True, action="swipe",
                params={"direction": direction, "from": (x1, y1), "to": (x2, y2)},
            )

        return ActionResult(success=False, action="swipe", error=f"Unknown direction: {direction}")

    def _do_input(self, text: str) -> ActionResult:
        """输入文字"""
        if not text:
            return ActionResult(success=False, action="input", error="No text to input")

        # 先点击输入框（应该在前一步完成）
        # 尝试 unicode 输入，失败则用普通 input
        try:
            self.adb.input_text_unicode(text)
        except Exception:
            self.adb.input_text(text)

        return ActionResult(success=True, action="input", params={"text": text})

    def _do_long_press(self, target: str, duration_ms: int) -> ActionResult:
        """长按"""
        # 先找到目标
        obs = self.perception.observe(tag="before_longpress")
        action_plan = self.llm.reason(
            goal=f"长按: {target}",
            observation=obs.summary,
            available_actions="长按屏幕",
        )
        coords = action_plan.get("coordinates", {})
        x, y = coords.get("x", 0), coords.get("y", 0)

        if x == 0 and y == 0:
            element = self.perception.find_element(target)
            if element:
                x, y = element.center

        self.adb.long_press(int(x), int(y), duration_ms)
        return ActionResult(success=True, action="long_press", params={"x": x, "y": y})

    def _do_key(self, keycode: str) -> ActionResult:
        """按系统键"""
        self.adb.press_key(keycode)
        return ActionResult(success=True, action="key", params={"keycode": keycode})

    def _do_wait(self, condition: str, timeout: int) -> ActionResult:
        """
        智能等待 —— 循环检查直到条件满足

        与 sleep 不同，这里会持续检查屏幕状态。
        """
        logger.info(f"WAIT: '{condition}' (timeout={timeout}s)")
        start = time.time()
        interval = 1.0  # 每秒检查一次

        while time.time() - start < timeout:
            obs = self.perception.observe(tag="wait_check")

            # 用 LLM 判断条件是否满足
            judge_result = self.llm.judge(
                condition=condition,
                context=obs.summary,
            )

            if judge_result.get("passed"):
                logger.info(f"WAIT condition met after {time.time() - start:.1f}s")
                return ActionResult(
                    success=True, action="wait",
                    params={"condition": condition, "elapsed": time.time() - start},
                )

            time.sleep(interval)

        logger.warning(f"WAIT timeout after {timeout}s: '{condition}'")
        return ActionResult(
            success=False, action="wait",
            params={"condition": condition, "timeout": timeout},
            error=f"Timeout waiting for: '{condition}'",
        )

    def _do_screenshot(self, description: str) -> ActionResult:
        """保存带描述的截图"""
        path = str(self.artifact_dir / f"manual_{self._safe_name(description)}.png")
        self.adb.screenshot(path)
        return ActionResult(success=True, action="screenshot", screenshot_after=path)

    @staticmethod
    def _safe_name(text: str, max_len: int = 40) -> str:
        """生成安全的文件名"""
        import re
        safe = re.sub(r'[^\w一-鿿]', '_', text)
        return safe[:max_len]
