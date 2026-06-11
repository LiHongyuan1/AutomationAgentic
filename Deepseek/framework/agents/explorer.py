"""
ExplorerAgent — ReAct 自主探索引擎 ★新增★

解决当前框架最大的局限：测试目标在二级/三级页面时，Agent 不知道如何导航过去。

核心能力:
- 在当前屏幕上搜索目标
- 未找到时，LLM 推理"下一步该点哪里/往哪滑"
- 自动进入子菜单、翻页、返回重试
- Breadcrumb 记忆：去过的地方不再去，避免死循环
- Budget 控制：最多探索 N 步，超时返回 INCONCLUSIVE

使用方式 (YAML):
    steps:
      - do: "找到无线充电开关并点击"
        explore: true           # ← 启用自动探索
        max_explore_steps: 6    # ← 最多探索 6 步

内部 ReAct 循环:
    while budget > 0 and not found:
        screenshot → OCR → LLM 推理 → 执行动作 → 检查是否循环
"""

import json
import time
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from loguru import logger

from framework.tools.llm import LLMClient
from framework.tools.adb import ADBTool
from framework.agents.perception import PerceptionAgent


@dataclass
class ExploreStep:
    """探索过程中的单步记录"""
    step_num: int
    action: str           # tap / swipe / back / found
    target: str           # 点了什么 / 滑了哪个方向
    coordinates: tuple | None = None
    reasoning: str = ""
    ocr_snapshot: str = ""       # 当前屏幕 OCR 文字 (用于去重)
    screen_hash: str = ""        # 屏幕指纹
    found: bool = False


@dataclass
class ExploreResult:
    """探索结果"""
    success: bool                  # 是否找到目标
    target: str                    # 搜索目标
    coordinates: tuple | None = None   # 找到的坐标
    element_text: str = ""         # 匹配的 OCR 文字
    confidence: float = 0.0
    total_steps: int = 0           # 实际探索步数
    trail: list[ExploreStep] = field(default_factory=list)
    reasoning: str = ""


class ExplorerAgent:
    """
    ReAct 自主探索 Agent —— 在复杂 UI 中自动导航到目标

    解决了"无线充电在三级菜单里，Agent 怎么找到它"的问题。

    工作原理:
        1. 截图 + OCR + Vision 理解当前屏幕
        2. LLM 判断: 目标是否在当前屏幕上?
           - 是 → 返回坐标
           - 否 → 推理下一步动作: "点设置" / "往下滑" / "点返回"
        3. 执行动作，记录面包屑
        4. 检查死循环 (相同屏幕 hash → 跳过)
        5. 重复直到找到或预算耗尽
    """

    # LLM 探索推理 prompt
    EXPLORE_PROMPT = """You are an autonomous UI exploration agent testing a smart cockpit (automotive) large screen display.

Your goal: Navigate to find "{target}" on the screen.

Current screen information:
- OCR text detected: {ocr_text}
- Screen description: {description}
- Screen dimensions: {screen_size}

Exploration history (pages already visited):
{history}

Budget remaining: {budget} steps.

Analyze the screen and decide your next action. You MUST respond with EXACTLY this JSON:

If the target IS visible on the current screen:
{{
    "found": true,
    "element": "the exact text of the target element",
    "coordinates": {{"x": <integer>, "y": <integer>}},
    "confidence": 0.0-1.0,
    "reasoning": "How you identified the target"
}}

If the target is NOT visible — decide where to navigate:
{{
    "found": false,
    "action": "tap" or "swipe_up" or "swipe_down" or "swipe_left" or "swipe_right" or "back",
    "target": "what to tap (e.g. '设置', '充电管理')",
    "reasoning": "Why you chose this navigation step (e.g. '无线充电 is typically under Settings > Charging')",
    "confidence": 0.0-1.0
}}

RULES:
- Smart cockpit UIs have large icons, simplified menus. Think like a driver.
- Chinese and English text are common. Match semantically (无线充电 = wireless charging).
- If you see a likely parent category (设置/系统设置/车辆设置), navigate there first.
- If the screen looks completely unrelated, press "back".
- Do NOT repeat previously visited pages (check the history).
- If budget is 1, take your best guess even if uncertain.
- Don't guess coordinates if you can't see the target — just navigate."""

    def __init__(
        self,
        llm: LLMClient,
        adb: ADBTool,
        perception: PerceptionAgent,
        artifact_dir: str = "artifacts/explore",
    ):
        self.llm = llm
        self.adb = adb
        self.perception = perception
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

        # 已访问的屏幕指纹集合
        self._visited_hashes: set[str] = set()

    def find(
        self,
        target: str,
        max_steps: int = 6,
        start_from_current: bool = True,
    ) -> ExploreResult:
        """
        在当前 UI 中自主探索，找到 target 元素。

        Args:
            target: 目标元素描述 (自然语言)，如 "无线充电开关"
            max_steps: 最大探索步数 (防止无限循环)
            start_from_current: True=从当前屏幕开始, False=先回主页

        Returns:
            ExploreResult with success/coordinates/trail
        """
        logger.info(f"EXPLORE: '{target}' (max_steps={max_steps})")
        self._visited_hashes.clear()
        trail: list[ExploreStep] = []

        budget = max_steps

        # Optionally start from home screen
        if not start_from_current:
            self.adb.press_home()
            time.sleep(0.5)

        for step_num in range(1, max_steps + 1):
            budget = max_steps - step_num + 1
            logger.info(f"  Explore [{step_num}/{max_steps}]: searching for '{target}'...")

            # ── 1. Observe ──────────────────────────────
            obs = self.perception.observe(tag=f"explore_{step_num}")
            ocr_text = obs.summary[:1500]
            screen_hash = self._hash_screen(ocr_text)

            # Screenshot for evidence
            screenshot_path = str(
                self.artifact_dir / f"explore_{self._safe_name(target)}_{step_num}.png"
            )
            self.adb.screenshot(screenshot_path)

            # ── 2. Think ────────────────────────────────
            action_plan = self._think(
                target=target,
                ocr_text=ocr_text,
                description=obs.screen_description[:500] if obs.screen_description else "Not available",
                history=self._format_history(trail),
                budget=budget,
            )

            found = action_plan.get("found", False)
            reasoning = action_plan.get("reasoning", "")

            # ── 3. Act or Return ────────────────────────
            if found:
                coords = action_plan.get("coordinates", {})
                x, y = coords.get("x", 0), coords.get("y", 0)
                element_text = action_plan.get("element", target)
                confidence = action_plan.get("confidence", 0.7)

                # Check that coordinates are reasonable
                if x > 0 and y > 0:
                    explore_step = ExploreStep(
                        step_num=step_num,
                        action="found",
                        target=element_text,
                        coordinates=(int(x), int(y)),
                        reasoning=reasoning,
                        ocr_snapshot=ocr_text[:200],
                        screen_hash=screen_hash,
                        found=True,
                    )
                    trail.append(explore_step)

                    logger.info(f"  FOUND: '{element_text}' at ({int(x)}, {int(y)}) after {step_num} steps")
                    return ExploreResult(
                        success=True,
                        target=target,
                        coordinates=(int(x), int(y)),
                        element_text=element_text,
                        confidence=confidence,
                        total_steps=step_num,
                        trail=trail,
                        reasoning=reasoning,
                    )

            # ── 4. Navigate ──────────────────────────────
            action = action_plan.get("action", "back")
            nav_target = action_plan.get("target", "")

            # Check for cycles
            if screen_hash in self._visited_hashes:
                logger.warning(f"  Cycle detected! Already visited this screen. Trying 'back'.")
                action = "back"
                nav_target = "cycle avoidance"
            else:
                self._visited_hashes.add(screen_hash)

            # Execute navigation
            self._execute_navigation(action, nav_target)

            explore_step = ExploreStep(
                step_num=step_num,
                action=action,
                target=nav_target,
                reasoning=reasoning,
                ocr_snapshot=ocr_text[:200],
                screen_hash=screen_hash,
                found=False,
            )
            trail.append(explore_step)

            time.sleep(0.4)  # Wait for UI transition

        # ── Budget exhausted ─────────────────────────────────
        logger.warning(f"  Explore budget exhausted ({max_steps} steps) — target '{target}' not found")
        return ExploreResult(
            success=False,
            target=target,
            total_steps=max_steps,
            trail=trail,
            reasoning=f"Target not found within {max_steps} exploration steps. "
                       f"Visited {len(self._visited_hashes)} unique screens.",
        )

    def _think(
        self,
        target: str,
        ocr_text: str,
        description: str,
        history: str,
        budget: int,
    ) -> dict:
        """LLM 推理：目标在哪？下一步该往哪走？"""
        size = self.adb.screen_size
        screen_size = f"{size.width}x{size.height}"

        prompt = self.EXPLORE_PROMPT.format(
            target=target,
            ocr_text=ocr_text if ocr_text else "(No text detected)",
            description=description,
            screen_size=screen_size,
            history=history if history else "(No history — first step)",
            budget=budget,
        )

        try:
            response = self.llm.chat(
                messages=[
                    {"role": "system", "content": "You are a smart cockpit UI explorer. Always respond with valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                model=self.llm._get_model_for_task("reasoning"),
                temperature=0.2,
            )

            content = response.content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]

            return json.loads(content)

        except Exception as e:
            logger.error(f"Explorer LLM reasoning failed: {e}")
            # 降级: 返回 back (最安全的操作)
            return {
                "found": False,
                "action": "back",
                "target": "fallback",
                "reasoning": f"LLM error: {e}. Falling back to 'back'.",
                "confidence": 0.1,
            }

    def _execute_navigation(self, action: str, target: str) -> None:
        """执行导航动作"""
        size = self.adb.screen_size
        w, h = size.width, size.height
        mid_x, mid_y = w // 2, h // 2

        if action == "tap" and target:
            # 用 OCR 快速找目标的坐标，找到则点
            element = self.perception.find_element(target)
            if element:
                self.adb.tap(element.center[0], element.center[1])
                logger.info(f"    Nav TAP: '{element.text}' @ ({element.center[0]}, {element.center[1]})")
            else:
                # OCR 没找到，可能是图标。尝试 LLM vision 推理坐标
                obs = self.perception.observe(tag=f"nav_tap_{target}")
                plan = self.llm.reason(
                    goal=f"点击: {target}",
                    observation=obs.summary,
                    available_actions="点击屏幕",
                )
                coords = plan.get("coordinates", {})
                x, y = coords.get("x", mid_x), coords.get("y", mid_y)
                self.adb.tap(int(x), int(y))
                logger.info(f"    Nav LLM-TAP: '{target}' → ({int(x)}, {int(y)})")

        elif action == "swipe_up":
            self.adb.swipe(mid_x, int(h * 0.75), mid_x, int(h * 0.25))
            logger.info("    Nav SWIPE_UP")

        elif action == "swipe_down":
            self.adb.swipe(mid_x, int(h * 0.25), mid_x, int(h * 0.75))
            logger.info("    Nav SWIPE_DOWN")

        elif action == "swipe_left":
            self.adb.swipe(int(w * 0.8), mid_y, int(w * 0.2), mid_y)
            logger.info("    Nav SWIPE_LEFT")

        elif action == "swipe_right":
            self.adb.swipe(int(w * 0.2), mid_y, int(w * 0.8), mid_y)
            logger.info("    Nav SWIPE_RIGHT")

        elif action == "back":
            self.adb.press_back()
            logger.info("    Nav BACK")

        else:
            logger.warning(f"    Unknown nav action: {action}")

    @staticmethod
    def _format_history(trail: list[ExploreStep]) -> str:
        """格式化探索历史为 LLM 可读的文本"""
        if not trail:
            return "(No history — first step)"

        lines = []
        for s in trail:
            if s.found:
                lines.append(f"  Step {s.step_num}: FOUND '{s.target}' at {s.coordinates}")
            else:
                lines.append(f"  Step {s.step_num}: {s.action} '{s.target}' — {s.reasoning[:80]}")

        return "\n".join(lines)

    @staticmethod
    def _hash_screen(ocr_text: str) -> str:
        """生成屏幕指纹 (用于去重/死循环检测)"""
        # 取 OCR 文本的前 500 字符做 hash
        sample = ocr_text[:500].encode("utf-8", errors="replace")
        return hashlib.md5(sample).hexdigest()[:12]

    @staticmethod
    def _safe_name(text: str, max_len: int = 30) -> str:
        import re
        safe = re.sub(r'[^\w一-鿿]', '_', text)
        return safe[:max_len]
