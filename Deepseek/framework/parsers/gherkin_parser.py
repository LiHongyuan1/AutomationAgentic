"""
Gherkin Test Case Parser

解析 .feature 文件 (BDD 风格) 为 TestCase dict。
Gherkin 格式的优点: 业务人员也能读懂和编写。
"""

from pathlib import Path
from typing import Optional

from loguru import logger


class GherkinParser:
    """
    Gherkin Feature 文件解析器

    支持的 Gherkin 关键字:
    - Feature, Background, Scenario, Scenario Outline
    - Given, When, Then, And, But
    - Examples
    """

    # Gherkin 关键字 → 内部 action
    KEYWORD_MAP = {
        "given": "precondition",
        "when": "action",
        "then": "assert",
        "and": "chain",       # 继承上一个关键字类型
        "but": "chain",
    }

    @classmethod
    def parse(cls, file_path: str) -> list[dict]:
        """
        解析一个 .feature 文件

        Returns:
            TestCase 列表 (Scenario Outline 会展开为多个)
        """
        path = Path(file_path)
        if not path.exists():
            logger.error(f"Feature file not found: {file_path}")
            return []

        try:
            from gherkin.parser import Parser
            from gherkin.token_scanner import TokenScanner

            parser = Parser()
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()

            gherkin_doc = parser.parse(TokenScanner(content))
            return cls._parse_document(gherkin_doc, file_path)

        except ImportError:
            logger.warning("gherkin-official not installed, trying regex parser")
            return cls._parse_with_regex(file_path)

    @classmethod
    def _parse_document(cls, gherkin_doc: dict, file_path: str) -> list[dict]:
        """解析 Gherkin AST"""
        test_cases = []

        feature = gherkin_doc.get("feature", {})
        feature_name = feature.get("name", Path(file_path).stem)
        feature_desc = feature.get("description", "")

        # 解析 Background
        background_steps = []
        for child in feature.get("children", []):
            if "background" in child:
                for step in child["background"].get("steps", []):
                    background_steps.append(step)

            elif "scenario" in child:
                scenario = child["scenario"]
                tc = cls._parse_scenario(
                    scenario, feature_name, feature_desc,
                    background_steps, file_path,
                )
                if tc:
                    test_cases.append(tc)

        return test_cases

    @classmethod
    def _parse_scenario(
        cls, scenario: dict, feature_name: str, feature_desc: str,
        background_steps: list, file_path: str,
    ) -> Optional[dict]:
        """解析单个 Scenario 或 Scenario Outline"""
        name = scenario.get("name", "Unnamed Scenario")
        examples = scenario.get("examples", [])

        # 合并 background steps + scenario steps
        steps_raw = []
        for step in background_steps + scenario.get("steps", []):
            steps_raw.append(step)

        # 解析步骤
        steps = cls._convert_steps(steps_raw)

        # Scenario Outline: 展开 Examples 表
        if examples:
            return cls._expand_outline(name, steps, examples, feature_name, file_path)

        return {
            "name": f"{feature_name} — {name}",
            "description": f"{feature_desc}\n{scenario.get('description', '')}",
            "module": feature_name,
            "severity": "P1",
            "tags": cls._extract_tags(scenario),
            "steps": steps,
            "source_file": file_path,
        }

    @classmethod
    def _convert_steps(cls, steps_raw: list) -> list[dict]:
        """
        将 Gherkin 步骤转为内部格式

        Given / When / Then 映射:
        - Given → 不产生操作，作为上下文
        - When → tap/input/swipe 等
        - Then → assert
        - And/But → 同上一个关键字
        """
        converted = []
        last_keyword = "when"

        for i, step in enumerate(steps_raw):
            keyword = step.get("keyword", "When").strip().lower()
            text = step.get("text", "")

            if keyword in ("and", "but", "*"):
                keyword = last_keyword
            else:
                last_keyword = keyword

            if keyword == "given":
                # Given 作为前置条件，不产生操作步骤
                continue

            elif keyword == "when":
                converted.append(cls._infer_action(text, i + 1))

            elif keyword == "then":
                converted.append({
                    "id": i + 1,
                    "action": "assert",
                    "type": "visual",
                    "condition": text,
                    "description": f"验证: {text}",
                })

        return converted

    @classmethod
    def _infer_action(cls, text: str, step_id: int) -> dict:
        """从自然语言文本推断动作类型"""
        base = {"id": step_id, "description": text}

        if any(kw in text for kw in ["点击", "按", "选择", "打开"]):
            base["action"] = "tap"
            base["target"] = text
        elif any(kw in text for kw in ["滑动", "上滑", "下滑"]):
            base["action"] = "swipe"
            base["direction"] = "up"
        elif any(kw in text for kw in ["输入", "键入"]):
            base["action"] = "input"
            base["value"] = text
        elif any(kw in text for kw in ["说", "语音", "speak"]):
            base["action"] = "speak"
            base["text"] = text
        else:
            base["action"] = "tap"
            base["target"] = text

        return base

    @classmethod
    def _expand_outline(
        cls, name: str, steps: list, examples: list,
        feature_name: str, file_path: str,
    ) -> list[dict]:
        """展开 Scenario Outline 的 Examples 表"""
        # 简化: 返回基础模板 + examples 数据
        # 实际展开由调用方处理
        expanded = []
        for example_table in examples:
            header = example_table.get("tableHeader", {}).get("cells", [])
            rows = example_table.get("tableBody", [])

            for row_idx, row in enumerate(rows):
                cells = row.get("cells", [])
                values = {h.get("value", ""): c.get("value", "") for h, c in zip(header, cells)}

                # 替换步骤中的占位符 <key>
                resolved_steps = []
                for step in steps:
                    s = dict(step)
                    for k, v in s.items():
                        if isinstance(v, str):
                            for key, val in values.items():
                                s[k] = s[k].replace(f"<{key}>", val)
                    resolved_steps.append(s)

                expanded.append({
                    "name": f"{feature_name} — {name} [{values}]",
                    "module": feature_name,
                    "severity": "P1",
                    "steps": resolved_steps,
                    "source_file": file_path,
                    "outline_values": values,
                })

        return expanded

    @classmethod
    def _extract_tags(cls, scenario: dict) -> list:
        """提取 @tag"""
        tags = []
        for t in scenario.get("tags", []):
            tag_name = t.get("name", "").lstrip("@")
            if tag_name:
                tags.append(tag_name)
        return tags

    @classmethod
    def _parse_with_regex(cls, file_path: str) -> list[dict]:
        """
        降级方案: 用正则解析 .feature 文件
        (不需要 gherkin-official 包)
        """
        import re

        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        test_cases = []
        feature_match = re.search(r'Feature:\s*(.+)', content)
        feature_name = feature_match.group(1).strip() if feature_match else Path(file_path).stem

        # 匹配 Scenario: ... (到下一个 Scenario 或文件结尾)
        scenario_pattern = re.compile(
            r'Scenario(?:\s+Outline)?:\s*(.+?)\n(.*?)(?=\n\s*Scenario|\n\s*@|\Z)',
            re.DOTALL | re.IGNORECASE,
        )

        for match in scenario_pattern.finditer(content):
            scenario_name = match.group(1).strip()
            body = match.group(2)

            steps = []
            for step_match in re.finditer(
                r'(Given|When|Then|And|But)\s+(.+?)(?=\n\s*(?:Given|When|Then|And|But|Examples|\Z))',
                body, re.DOTALL | re.IGNORECASE,
            ):
                keyword = step_match.group(1).strip().capitalize()
                text = step_match.group(2).strip().replace("\n", " ")

                if keyword == "Then":
                    steps.append({
                        "action": "assert", "type": "visual",
                        "condition": text, "description": f"验证: {text}",
                    })
                elif keyword == "When":
                    steps.append({
                        "action": "tap", "target": text,
                        "description": f"操作: {text}",
                    })

            if steps:
                test_cases.append({
                    "name": f"{feature_name} — {scenario_name}",
                    "module": feature_name,
                    "severity": "P1",
                    "steps": steps,
                    "source_file": file_path,
                })

        return test_cases
