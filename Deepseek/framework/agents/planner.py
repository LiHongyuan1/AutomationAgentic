"""
Planner Agent — ReAct 自主探索引擎

这是真正的"AI Agent"核心：不是按预设步骤执行，而是
根据 Goal 自主观察、规划、执行、反思、调整。

ReAct 循环:
  OBSERVE → THINK → ACT → OBSERVE → EVALUATE →
    → (目标达成?) → 下一个子目标
    → (卡住了?) → 换条路径
    → (全达成?) → 报告结果

与 Script Mode 的本质差异:
  Script: 人告诉 Agent "做什么" (How)
  Agent:  人告诉 Agent "达成什么" (What)，Agent 自己决定 How
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum

from loguru import logger


class PlanStatus(Enum):
    IN_PROGRESS = "in_progress"
    SUCCESS = "success"
    FAILED = "failed"
    STUCK = "stuck"          # 卡住了，需要换策略
    SKIPPED = "skipped"      # 跳过 (前置条件不满足)


@dataclass
class Thought:
    """Agent 的一次思考"""
    step: int
    reasoning: str           # "我需要找到音乐的入口，底部导航栏有4个图标..."
    plan: str                # "先尝试点击'音乐'，如果不行就试试'媒体'"
    action: str              # tap / swipe / input / wait / back
    target: str              # 操作目标
    confidence: float
    fallback: str = ""       # 备选方案


@dataclass
class ExplorationStep:
    """一次探索步骤的完整记录"""
    step: int
    thought: Thought
    action_taken: str        # 实际执行的操作
    observation: str         # 操作后的屏幕状态
    goal_progress: float     # 0.0 ~ 1.0 目标达成度
    acceptance_status: dict  # 每个 acceptance criterion 的当前状态
    screenshot: str = ""
    error: str = ""


@dataclass
class AgentReport:
    """Agent 模式的最终报告"""
    goal: str
    passed: bool
    acceptance_results: list[dict]  # 每个标准的判定
    total_steps: int
    exploration_trace: list[ExplorationStep]
    discovered_issues: list[str]    # 发现的问题
    path_taken: str                 # 走的路径描述
    dead_ends: list[str]            # 尝试过但失败的路径
    elapsed_s: float


class Planner:
    """
    ReAct Planner — 自主探索型 AI Agent

    核心循环:
        while not done:
            observation = perceive()
            thought = think(goal, observation, history)
            result = act(thought)
            progress = evaluate(observation, acceptance_criteria)
            if progress.stuck:
                backtrack()
    """

    MAX_DEAD_ENDS = 3       # 最多容忍3条死路，再多久判定失败

    def __init__(self, perceiver, actor, llm_client):
        self.perceiver = perceiver
        self.actor = actor
        self.llm = llm_client

    def explore(self, goal: str, acceptance_criteria: list[str],
                context: str = "", max_steps: int = 20,
                llm_budget: str = "medium") -> AgentReport:
        """
        主入口：自主探索达成 goal

        Args:
            goal: 测试目标，如 "验证音乐播放功能是否正常"
            acceptance_criteria: 验收标准列表
            context: 上下文，如 "用户在主屏幕"
            max_steps: 最大探索步数
            llm_budget: low|medium|high 控制 LLM 调用频率
        """
        t_start = time.time()
        trace: list[ExplorationStep] = []
        dead_ends: list[str] = []
        consecutive_failures = 0

        # 初始化: 每个验收标准的状态
        criteria_status = {c: PlanStatus.IN_PROGRESS for c in acceptance_criteria}

        logger.info(f"[AGENT MODE] Goal: {goal}")
        logger.info(f"[AGENT MODE] Criteria: {acceptance_criteria}")
        logger.info(f"[AGENT MODE] Max steps: {max_steps}")

        step = 0
        while step < max_steps:
            step += 1
            logger.info(f"--- Step {step}/{max_steps} ---")

            # 1. OBSERVE: 感知当前屏幕
            obs = self.perceiver.observe(tag=f"agent_step_{step}")

            # 2. THINK: LLM 推理下一步做什么
            thought = self._think(
                goal=goal,
                acceptance=acceptance_criteria,
                criteria_status=criteria_status,
                observation=obs.summary,
                history=trace[-5:] if trace else [],   # 最近5步
                dead_ends=dead_ends,
                context=context,
                step=step,
                max_steps=max_steps,
            )

            if thought is None:
                logger.error("Planner: LLM thinking failed")
                break

            # 3. ACT: 执行
            action_result = self.actor.execute({
                "action": thought.action,
                "target": thought.target,
                "description": thought.plan,
            })

            # 4. OBSERVE again: 操作后的新状态
            post_obs = self.perceiver.observe(tag=f"agent_step_{step}_after")

            # 5. EVALUATE: 判断目标进展
            evaluation = self._evaluate(
                acceptance_criteria=acceptance_criteria,
                criteria_status=criteria_status,
                observation=post_obs.summary,
                thought=thought,
                action_result=action_result,
            )

            # 更新验收标准状态
            for crit, status in evaluation.get("criteria_updates", {}).items():
                if crit in criteria_status:
                    criteria_status[crit] = PlanStatus(status)

            goal_progress = evaluation.get("goal_progress", 0.0)

            # 6. 记录本步
            trace.append(ExplorationStep(
                step=step,
                thought=thought,
                action_taken=f"{thought.action} {thought.target}",
                observation=post_obs.summary[:300],
                goal_progress=goal_progress,
                acceptance_status=dict(criteria_status),
                screenshot=post_obs.screenshot_path,
                error="" if action_result.success else action_result.detail,
            ))

            # 7. 判断是否应该回溯
            if evaluation.get("is_dead_end"):
                dead_ends.append(evaluation.get("dead_end_reason", "Unknown"))
                consecutive_failures += 1
                logger.warning(f"  Dead end #{len(dead_ends)}: {dead_ends[-1]}")
                if len(dead_ends) >= self.MAX_DEAD_ENDS:
                    logger.error("  Too many dead ends, stopping")
                    break
                # 尝试回溯：按返回键回到已知状态
                self.actor.adb.press_back()
                time.sleep(0.5)
                continue
            else:
                consecutive_failures = 0

            # 8. 检查是否全部达成
            all_done = all(
                s in (PlanStatus.SUCCESS, PlanStatus.SKIPPED)
                for s in criteria_status.values()
            )
            if all_done:
                logger.info(f"[AGENT MODE] All criteria met in {step} steps!")
                break

            # 如果连续失败，减速
            if consecutive_failures > 0:
                time.sleep(1.0)

        # ---- 汇总报告 ----
        acceptance_results = []
        for crit, status in criteria_status.items():
            acceptance_results.append({
                "criterion": crit,
                "status": status.value,
                "details": self._get_criterion_detail(crit, trace),
            })

        passed = all(
            r["status"] in ("success", "skipped")
            for r in acceptance_results
        )

        # 生成路径描述
        path_taken = self._summarize_path(trace)

        report = AgentReport(
            goal=goal,
            passed=passed,
            acceptance_results=acceptance_results,
            total_steps=step,
            exploration_trace=trace,
            discovered_issues=evaluation.get("issues", []),
            path_taken=path_taken,
            dead_ends=dead_ends,
            elapsed_s=time.time() - t_start,
        )

        logger.info(f"[AGENT MODE] {'PASS' if passed else 'FAIL'} in {step} steps, "
                     f"{report.elapsed_s:.1f}s")
        return report

    # ═══════════════════════════════════════════════════
    # 思考: LLM 决定下一步
    # ═══════════════════════════════════════════════════

    def _think(self, goal: str, acceptance: list[str],
               criteria_status: dict, observation: str,
               history: list[ExplorationStep], dead_ends: list[str],
               context: str, step: int, max_steps: int) -> Thought | None:
        """LLM 推理——决定下一步做什么"""

        # 构建提示词
        pending = [c for c, s in criteria_status.items()
                   if s == PlanStatus.IN_PROGRESS]
        achieved = [c for c, s in criteria_status.items()
                    if s == PlanStatus.SUCCESS]

        history_text = ""
        for h in history[-5:]:
            history_text += (
                f"  Step {h.step}: {h.action_taken}\n"
                f"    Result: {h.observation[:150]}\n"
            )

        dead_ends_text = "\n".join([f"  - {d}" for d in dead_ends]) if dead_ends else "无"

        prompt = f"""你是一个智能座舱自动化测试 Agent。你需要自主探索来达成测试目标。

**测试目标:** {goal}
**上下文:** {context}
**剩余步数:** {step}/{max_steps}

**验收标准 (需全部达成):**
{chr(10).join([f'  [{criteria_status.get(c, PlanStatus.IN_PROGRESS).value}] {c}' for c in acceptance])}

**最近操作历史:**
{history_text if history_text else '  (刚开始，无历史)'}

**已尝试但失败的路径 (避开这些):**
{dead_ends_text}

**当前屏幕状态:**
{observation}

请决定下一步操作。返回严格 JSON:
{{
    "reasoning": "我观察到...所以决定...",
    "plan": "用一句话描述本步计划",
    "action": "tap|swipe|input|wait|back|home|long_press|done",
    "target": "操作目标描述",
    "confidence": 0.0~1.0,
    "fallback": "如果失败，备选方案是什么",
    "expected_outcome": "期望操作后屏幕发生什么变化"
}}

**重要:**
- 如果所有验收标准都已达成，action 设为 "done"
- 避免重复已失败的路径
- 如果卡住了，尝试点不同的按钮、滑动屏幕、或按返回键
- 优先完成尚未达成的验收标准 (marked as in_progress)"""

        try:
            resp = self.llm.chat([
                {"role": "system", "content": "你是一个自主探索的车载座舱测试Agent。每次返回严格的JSON操作指令。"},
                {"role": "user", "content": prompt},
            ], temperature=0.2)

            data = self._parse_json(resp.content)
            if not data:
                return None

            return Thought(
                step=step,
                reasoning=data.get("reasoning", ""),
                plan=data.get("plan", ""),
                action=data.get("action", "tap"),
                target=data.get("target", ""),
                confidence=data.get("confidence", 0.5),
                fallback=data.get("fallback", ""),
            )
        except Exception as e:
            logger.error(f"Think error: {e}")
            return None

    # ═══════════════════════════════════════════════════
    # 评估: 判断目标达成度
    # ═══════════════════════════════════════════════════

    def _evaluate(self, acceptance_criteria: list[str],
                  criteria_status: dict, observation: str,
                  thought: Thought, action_result) -> dict:
        """评估当前步骤对目标的贡献"""

        if not action_result.success:
            return {
                "goal_progress": 0.0,
                "is_dead_end": True,
                "dead_end_reason": action_result.detail,
                "criteria_updates": {},
                "issues": [],
            }

        # 用 LLM 评估每个验收标准的达成情况
        pending = [c for c, s in criteria_status.items()
                   if s == PlanStatus.IN_PROGRESS]

        if not pending:
            return {"goal_progress": 1.0, "is_dead_end": False,
                    "criteria_updates": {}, "issues": []}

        prompt = f"""评估当前操作对验收标准的贡献。

**刚执行的操作:** {thought.action} {thought.target}
**期望结果:** {thought.expected_outcome}
**当前屏幕状态:** {observation[:500]}

**待达成的验收标准:**
{chr(10).join([f'  - {c}' for c in pending])}

对每个标准判断当前状态。返回严格 JSON:
{{
    "goal_progress": 0.0~1.0,
    "is_dead_end": true/false,
    "dead_end_reason": "如果是死路，说明原因",
    "criteria_updates": {{
        "验收标准原文": "success|failed|in_progress|skipped"
    }},
    "issues": ["发现的问题"]
}}

规则:
- 如果操作让车机进入了错误页面 → is_dead_end=true
- 如果屏幕明显无变化 → 不更新任何标准，保持 in_progress
- 只有明确看到符合标准的证据才标记 success"""

        try:
            resp = self.llm.chat([
                {"role": "system", "content": "你是一个测试评估引擎。返回严格JSON。"},
                {"role": "user", "content": prompt},
            ], temperature=0.0)

            return self._parse_json(resp.content) or {
                "goal_progress": 0.5, "is_dead_end": False,
                "criteria_updates": {}, "issues": [],
            }
        except Exception as e:
            logger.error(f"Evaluate error: {e}")
            return {"goal_progress": 0.0, "is_dead_end": False,
                    "criteria_updates": {}, "issues": []}

    # ═══════════════════════════════════════════════════
    # 辅助
    # ═══════════════════════════════════════════════════

    def _summarize_path(self, trace: list[ExplorationStep]) -> str:
        """生成路径摘要"""
        if not trace:
            return "No exploration steps"
        actions = [f"{t.step}.{t.action_taken}" for t in trace]
        return " → ".join(actions)

    def _get_criterion_detail(self, crit: str,
                              trace: list[ExplorationStep]) -> str:
        """找到某个标准的详细判定过程"""
        for t in reversed(trace):
            if crit in str(t.acceptance_status):
                status = t.acceptance_status.get(crit, "?")
                return f"After step {t.step}: {status} — {t.observation[:100]}"
        return "Not evaluated"

    @staticmethod
    def _parse_json(content: str) -> dict:
        text = content.strip()
        for fence in ("```json", "```"):
            if fence in text:
                text = text.split(fence)[1].split("```")[0]
                break
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {}
