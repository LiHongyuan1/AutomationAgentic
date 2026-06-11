"""
YAML Test Case Parser

将 YAML 格式的测试用例解析为标准 TestCase dict。
这是推荐的测试用例编写格式 —— 结构化、可读性好、无需代码。
"""

import yaml
from pathlib import Path
from typing import Optional

from loguru import logger


class YAMLParser:
    """YAML 测试用例解析器"""

    # 默认值
    DEFAULTS = {
        "severity": "P2",
        "timeout": 60,
        "retry": 0,
        "tags": [],
        "preconditions": [],
    }

    @classmethod
    def parse(cls, file_path: str) -> list[dict]:
        """
        解析一个 YAML 文件，返回 TestCase 列表

        一个 YAML 文件可以包含一个测试用例 (单文档)
        或多个测试用例 (多文档，用 --- 分隔)
        """
        path = Path(file_path)
        if not path.exists():
            logger.error(f"YAML file not found: {file_path}")
            return []

        with open(path, "r", encoding="utf-8") as f:
            try:
                documents = list(yaml.safe_load_all(f))
            except yaml.YAMLError as e:
                logger.error(f"Failed to parse YAML: {file_path} — {e}")
                return []

        test_cases = []
        for doc in documents:
            if doc is None:
                continue
            try:
                tc = cls._parse_document(doc, file_path)
                if tc:
                    test_cases.append(tc)
            except Exception as e:
                logger.error(f"Error parsing document in {file_path}: {e}")

        logger.debug(f"YAML parsed: {file_path} → {len(test_cases)} test case(s)")
        return test_cases

    @classmethod
    def _parse_document(cls, doc: dict, file_path: str) -> Optional[dict]:
        """解析单个 YAML 文档为 TestCase"""
        if not doc:
            return None

        # 支持两种顶层结构:
        # 1. 完整结构: metadata + test_steps
        # 2. 简化结构: name + steps (metadata 可选)

        meta = doc.get("metadata", doc.get("meta", {}))
        if not meta and "name" in doc:
            meta = doc  # 简化结构，整个 doc 就是 metadata + steps

        name = meta.get("name", Path(file_path).stem)
        if not name:
            logger.warning(f"Test case without name in {file_path}")
            name = Path(file_path).stem

        # 解析步骤
        steps_raw = doc.get("test_steps", doc.get("steps", []))
        steps = cls._parse_steps(steps_raw)

        if not steps:
            logger.warning(f"No steps found in {file_path}")
            return None

        return {
            "name": name,
            "description": meta.get("description", ""),
            "module": meta.get("module", doc.get("module", "general")),
            "severity": meta.get("severity", cls.DEFAULTS["severity"]),
            "tags": meta.get("tags", cls.DEFAULTS["tags"]),
            "timeout": meta.get("timeout", cls.DEFAULTS["timeout"]),
            "retry": meta.get("retry", cls.DEFAULTS["retry"]),
            "preconditions": meta.get("preconditions", cls.DEFAULTS["preconditions"]),
            "expected_result": meta.get("expected_result", doc.get("expected_result", "")),
            "steps": steps,
            "source_file": file_path,
        }

    @classmethod
    def _parse_steps(cls, steps_raw: list) -> list[dict]:
        """解析步骤列表，支持多种简写形式"""
        parsed = []

        for i, step in enumerate(steps_raw):
            if isinstance(step, str):
                # 字符串简写: "点击音乐图标" → 自动推断 action=tap
                parsed.append(cls._infer_step(step, i + 1))

            elif isinstance(step, dict):
                s = dict(step)  # 拷贝
                if "id" not in s:
                    s["id"] = i + 1
                parsed.append(s)

            else:
                logger.warning(f"Invalid step format at index {i}: {type(step)}")

        return parsed

    @classmethod
    def _infer_step(cls, text: str, step_id: int) -> dict:
        """
        从自然语言描述推断 action 类型

        规则:
        - "点击" / "按" / "触摸" → tap
        - "滑动" / "上滑" / "下滑" → swipe
        - "输入" / "键入" → input
        - "等待" / "直到" → wait
        - "验证" / "检查" / "确认" / "断言" → assert
        - "长按" → long_press
        """
        action = "tap"  # 默认
        target = text

        if any(kw in text for kw in ["点击", "按", "触摸", "选择"]):
            action = "tap"
            # 提取目标: "点击音乐图标" → target="音乐图标"
            for kw in ["点击", "按", "触摸", "选择"]:
                if kw in text:
                    target = text.split(kw, 1)[-1]
                    break

        elif any(kw in text for kw in ["滑动", "上滑", "下滑", "左滑", "右滑"]):
            action = "swipe"
            direction = "up"
            if "下滑" in text:
                direction = "down"
            elif "左滑" in text:
                direction = "left"
            elif "右滑" in text:
                direction = "right"
            return {"id": step_id, "action": "swipe", "direction": direction, "description": text}

        elif any(kw in text for kw in ["输入", "键入", "填写"]):
            action = "input"
            for kw in ["输入", "键入", "填写"]:
                if kw in text:
                    target = text.split(kw, 1)[-1]
                    break
            return {"id": step_id, "action": "input", "value": target.strip().strip("'\""), "description": text}

        elif any(kw in text for kw in ["等待", "直到"]):
            action = "wait"
            return {"id": step_id, "action": "wait", "condition": text, "timeout": 30, "description": text}

        elif any(kw in text for kw in ["验证", "检查", "确认", "断言", "应该"]):
            action = "assert"
            return {"id": step_id, "action": "assert", "condition": text, "type": "visual", "description": text}

        elif "长按" in text:
            action = "long_press"
            target = text.split("长按", 1)[-1]

        return {"id": step_id, "action": action, "target": target.strip(), "description": text}
