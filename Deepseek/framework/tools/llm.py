"""
LLM Client — 多模型支持 (OpenAI / Anthropic / Ollama)

所有 Agent 的"大脑"，支持：
- 文本推理 (选择操作、判断断言)
- 视觉理解 (分析截图内容)
- 结构化输出 (JSON Schema)
"""

import os
import json
import base64
from pathlib import Path
from typing import Optional, Any
from dataclasses import dataclass

from loguru import logger


@dataclass
class LLMResponse:
    content: str
    model: str
    usage: dict
    finish_reason: str


class LLMClient:
    """统一的 LLM 客户端，屏蔽不同提供商的差异"""

    def __init__(self, config: dict):
        self.config = config
        self.provider = config.get("provider", "openai")
        self.model = config.get("model", "gpt-4o")
        self.fallback_model = config.get("fallback_model", "")
        self.temperature = config.get("temperature", 0.1)
        self.max_tokens = config.get("max_tokens", 4096)
        self.base_url = config.get("base_url", "")
        self.task_models = config.get("task_models", {})

        # 解析 API Key (支持环境变量引用)
        self.api_key = self._resolve_api_key(config.get("api_key", ""))

        self._client = None
        self._init_client()

    def _resolve_api_key(self, key: str) -> str:
        """解析 ${ENV_VAR} 格式的 API Key"""
        if key.startswith("${") and key.endswith("}"):
            env_var = key[2:-1]
            return os.environ.get(env_var, "")
        return key

    def _init_client(self):
        """初始化对应提供商的客户端"""
        if self.provider == "openai":
            from openai import OpenAI
            kwargs = {"api_key": self.api_key}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = OpenAI(**kwargs)

        elif self.provider == "anthropic":
            from anthropic import Anthropic
            self._client = Anthropic(api_key=self.api_key)

        elif self.provider == "ollama":
            from openai import OpenAI
            self._client = OpenAI(
                base_url=self.base_url or "http://localhost:11434/v1",
                api_key="ollama",  # Ollama doesn't need a real key
            )

        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

    def _get_model_for_task(self, task: str = "reasoning") -> str:
        """根据任务类型选择合适的模型"""
        return self.task_models.get(task, self.model)

    # ---- 核心 API ----

    def chat(
        self,
        messages: list[dict],
        model: str = None,
        temperature: float = None,
        max_tokens: int = None,
    ) -> LLMResponse:
        """发送对话请求"""
        model = model or self.model

        if self.provider in ("openai", "ollama"):
            response = self._client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature or self.temperature,
                max_tokens=max_tokens or self.max_tokens,
            )
            choice = response.choices[0]
            return LLMResponse(
                content=choice.message.content or "",
                model=response.model,
                usage=response.usage.model_dump() if response.usage else {},
                finish_reason=choice.finish_reason or "stop",
            )

        elif self.provider == "anthropic":
            # 分离 system 消息
            system_msg = ""
            user_messages = []
            for msg in messages:
                if msg["role"] == "system":
                    system_msg = msg["content"]
                else:
                    user_messages.append(msg)

            response = self._client.messages.create(
                model=model,
                system=system_msg,
                messages=user_messages,
                max_tokens=max_tokens or self.max_tokens,
                temperature=temperature or self.temperature,
            )
            return LLMResponse(
                content=response.content[0].text,
                model=response.model,
                usage=response.usage.model_dump(),
                finish_reason=response.stop_reason or "end_turn",
            )

    def see(self, image_path: str, prompt: str, task: str = "vision") -> LLMResponse:
        """
        视觉理解 —— 让 AI "看"截图

        Args:
            image_path: 截图路径
            prompt: 对图片的提问
            task: 任务类型 (决定用哪个模型)

        Returns:
            LLMResponse with the model's analysis
        """
        model = self._get_model_for_task(task)
        image_b64 = self._encode_image(image_path)
        ext = Path(image_path).suffix.lower().replace(".", "")
        mime = f"image/{'jpeg' if ext in ('jpg', 'jpeg') else 'png'}"

        if self.provider in ("openai", "ollama"):
            messages = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {
                        "url": f"data:{mime};base64,{image_b64}"
                    }},
                ],
            }]
            return self.chat(messages, model=model)

        elif self.provider == "anthropic":
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {
                        "type": "base64",
                        "media_type": mime,
                        "data": image_b64,
                    }},
                    {"type": "text", "text": prompt},
                ],
            }]
            return self.chat(messages, model=model)

    def judge(
        self,
        condition: str,
        context: str,
        task: str = "assertion",
    ) -> dict:
        """
        语义判断 —— AI 做断言

        Args:
            condition: 断言条件 (自然语言)
            context: 当前上下文 (OCR 文字 + 屏幕描述)
            task: 任务类型

        Returns:
            {"passed": bool, "confidence": float, "reasoning": str, "evidence": str}
        """
        model = self._get_model_for_task(task)

        system_prompt = """你是一个严谨的软件测试断言引擎。
根据提供的屏幕上下文，判断断言条件是否成立。

你必须返回严格的 JSON 格式:
{
    "passed": true/false,
    "confidence": 0.0~1.0,
    "reasoning": "判断理由",
    "evidence": "屏幕上的具体证据"
}

注意:
- confidence < 0.7 时 passed 应为 false
- 只依赖提供的上下文，不要编造
- 对 UI 文本做模糊匹配 (忽略大小写、空格差异)
- 语义等价视为通过 (如"音乐" ≈ "媒体/音频")"""

        user_prompt = f"""断言条件: {condition}

当前屏幕上下文:
{context}

请判断断言是否通过。"""

        response = self.chat([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ], model=model, temperature=0.0)

        try:
            # 尝试解析 JSON
            content = response.content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            return json.loads(content)
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse judge response as JSON: {response.content[:200]}")
            # 降级: 如果模型没返回 JSON，做简单的关键词匹配
            lowered = response.content.lower()
            return {
                "passed": "true" in lowered or "pass" in lowered or "通过" in response.content,
                "confidence": 0.5,
                "reasoning": response.content[:200],
                "evidence": "模型未返回结构化 JSON，使用模糊匹配",
            }

    def reason(
        self,
        goal: str,
        observation: str,
        available_actions: str,
        task: str = "reasoning",
    ) -> dict:
        """
        AI 推理 —— 决定下一步操作

        Args:
            goal: 当前目标
            observation: 屏幕状态描述
            available_actions: 可用操作列表

        Returns:
            {"action": str, "target": str, "params": dict, "confidence": float, "reasoning": str}
        """
        model = self._get_model_for_task(task)

        system_prompt = f"""你是一个智能座舱自动化测试 Agent。
根据当前屏幕状态，决定如何完成测试目标。

可用操作: {available_actions}

返回严格的 JSON:
{{
    "action": "操作名",
    "target": "操作目标描述",
    "params": {{}},
    "confidence": 0.0~1.0,
    "reasoning": "为什么选择这个操作",
    "coordinates": {{"x": 0, "y": 0}}  // 如果是 tap/swipe，估算坐标
}}"""

        user_prompt = f"""测试目标: {goal}

当前屏幕状态:
{observation}

请决定下一步操作。"""

        response = self.chat([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ], model=model, temperature=0.1)

        try:
            content = response.content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            return json.loads(content)
        except json.JSONDecodeError:
            logger.error(f"Failed to parse reason response: {response.content[:300]}")
            return {
                "action": "unknown",
                "target": "",
                "params": {},
                "confidence": 0.0,
                "reasoning": response.content[:300],
            }

    # ---- 辅助方法 ----

    @staticmethod
    def _encode_image(image_path: str) -> str:
        """将图片编码为 base64"""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    @property
    def available(self) -> bool:
        """检查 LLM 是否可用"""
        return self._client is not None and bool(self.api_key)
