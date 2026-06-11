"""
Natural Language Test Case Parser

最自由的测试用例格式 —— 用自然语言描述测试步骤，
通过 LLM 自动解析为结构化的 TestCase。

适用场景:
- 快速编写探索性测试
- 非技术人员编写测试
- 从测试计划/文档直接导入
"""

from pathlib import Path
from typing import Optional

from loguru import logger


class NLParser:
    """
    自然语言测试用例解析器

    格式示例:
    ```
    测试名称: 音乐播放测试

    前置条件:
    - 车机已开机
    - 蓝牙已连接

    测试步骤:
    1. 点击音乐图标
    2. 等待音乐界面加载完成
    3. 点击本地音乐标签
    4. 验证显示本地音乐列表
    ```

    解析策略:
    1. 有 LLM: 用 LLM 提取结构化信息
    2. 无 LLM: 用规则+正则提取
    """

    @classmethod
    def parse(cls, file_path: str, llm_client=None) -> list[dict]:
        """
        解析自然语言测试文件

        Args:
            file_path: .nl.txt 文件路径
            llm_client: LLM 客户端 (可选，提供更好的解析质量)

        Returns:
            TestCase 列表
        """
        path = Path(file_path)
        if not path.exists():
            logger.error(f"NL file not found: {file_path}")
            return []

        with open(path, "r", encoding="utf-8") as f:
            content = f.read().strip()

        if not content:
            return []

        # 尝试 LLM 解析
        if llm_client:
            try:
                return cls._parse_with_llm(content, file_path, llm_client)
            except Exception as e:
                logger.warning(f"LLM parsing failed, falling back to regex: {e}")

        # 降级: 规则解析
        return cls._parse_with_rules(content, file_path)

    @classmethod
    def _parse_with_llm(cls, content: str, file_path: str, llm_client) -> list[dict]:
        """使用 LLM 解析自然语言测试用例"""
        system_prompt = """你是一个测试用例解析器。请将自然语言描述的测试用例转为结构化 JSON。

每个测试用例应包含:
{
    "name": "测试名称",
    "module": "功能模块",
    "steps": [
        {
            "action": "tap|swipe|input|wait|assert|speak|verify_tts|sleep|key",
            "target": "操作目标 (自然语言)",
            "description": "描述",
            "type": "visual|text|audio (仅assert)",
            "value": "输入值 (仅input)",
            "condition": "断言条件 (仅assert/wait)",
            "timeout": 数字 (仅wait)
        }
    ]
}

规则:
- "点击/按/选择 X" → action: "tap", target: "X"
- "滑动/上滑/下滑" → action: "swipe"
- "输入 X" → action: "input", value: "X"
- "等待 X" → action: "wait", condition: "X"
- "验证/检查/确认/应该 X" → action: "assert", condition: "X", type: "visual"
- "说/语音 X" → action: "speak", text: "X"

返回 JSON 数组，即使只有一个测试用例也要用数组包裹。"""

        response = llm_client.chat([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"请解析以下测试用例:\n\n{content}"},
        ])

        import json
        text = response.content.strip()
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]

        test_cases = json.loads(text)
        if isinstance(test_cases, dict):
            test_cases = [test_cases]

        for tc in test_cases:
            tc["source_file"] = file_path
            tc.setdefault("module", "general")
            tc.setdefault("severity", "P2")
            tc.setdefault("tags", [])

        return test_cases

    @classmethod
    def _parse_with_rules(cls, content: str, file_path: str) -> list[dict]:
        """使用正则规则解析自然语言 (无 LLM)"""
        import re

        # 提取测试名称
        name_match = re.search(r'(?:测试名称|用例名称|名称)[:：]\s*(.+)', content)
        name = name_match.group(1).strip() if name_match else Path(file_path).stem

        # 提取前置条件
        preconditions = []
        precond_match = re.search(r'前置条件[:：]\s*\n(.*?)(?=\n(?:测试步骤|步骤|$))', content, re.DOTALL)
        if precond_match:
            preconditions = [
                p.strip().lstrip("- ").lstrip("0123456789. ")
                for p in precond_match.group(1).strip().split("\n")
                if p.strip()
            ]

        # 提取测试步骤
        steps_text = ""
        steps_match = re.search(r'(?:测试步骤|步骤)[:：]\s*\n(.*?)$', content, re.DOTALL)
        if steps_match:
            steps_text = steps_match.group(1)
        else:
            steps_text = content  # 整个文件就是步骤

        # 解析每一步
        steps = []
        step_lines = re.split(r'\n(?=\d+[.、．)]|\s*[-*•])', steps_text)

        # 使用 YAML 解析器的动作推断
        from framework.parsers.yaml_parser import YAMLParser

        for i, line in enumerate(step_lines):
            line = re.sub(r'^\d+[.、．)]\s*', '', line).strip()
            line = re.sub(r'^[-*•]\s*', '', line).strip()
            if not line:
                continue

            step = YAMLParser._infer_step(line, i + 1)
            steps.append(step)

        if not steps:
            logger.warning(f"No steps extracted from {file_path}")
            return []

        return [{
            "name": name,
            "module": "general",
            "severity": "P2",
            "tags": [],
            "preconditions": preconditions,
            "steps": steps,
            "source_file": file_path,
        }]
