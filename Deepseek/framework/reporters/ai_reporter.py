"""
AI Reporter — AI 增强测试报告

在传统测试报告的基础上，用 LLM 生成:
- 测试结果自然语言摘要
- 失败原因分析
- 改进建议
"""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from loguru import logger
from jinja2 import Template


# HTML 报告模板
REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>AI Agent 测试报告 — {{ report_title }}</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: -apple-system, 'Microsoft YaHei', sans-serif; background: #f5f5f5; padding: 20px; }
        .header { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; border-radius: 12px; margin-bottom: 20px; }
        .header h1 { font-size: 28px; margin-bottom: 10px; }
        .summary { display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin-bottom: 20px; }
        .summary-card { background: white; padding: 20px; border-radius: 10px; text-align: center; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }
        .summary-card .number { font-size: 36px; font-weight: bold; }
        .summary-card .label { color: #666; margin-top: 5px; }
        .pass { color: #22c55e; }
        .fail { color: #ef4444; }
        .skip { color: #f59e0b; }
        .rate { color: #3b82f6; }
        .test-list { background: white; border-radius: 10px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }
        .test-item { border-bottom: 1px solid #eee; padding: 15px 0; }
        .test-item:last-child { border-bottom: none; }
        .test-name { font-weight: bold; font-size: 16px; }
        .test-meta { color: #888; font-size: 12px; margin-top: 5px; }
        .badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: bold; }
        .badge-pass { background: #dcfce7; color: #16a34a; }
        .badge-fail { background: #fee2e2; color: #dc2626; }
        .badge-p0 { background: #fecaca; color: #991b1b; }
        .badge-p1 { background: #fed7aa; color: #9a3412; }
        .ai-section { background: white; border-radius: 10px; padding: 20px; margin-top: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }
        .ai-section h3 { color: #667eea; margin-bottom: 10px; }
        .ai-section p { line-height: 1.8; color: #333; }
        .step-detail { margin: 10px 0 0 20px; font-size: 13px; color: #555; }
        .step-detail .step-pass { color: #22c55e; }
        .step-detail .step-fail { color: #ef4444; }
        .failure-reason { background: #fef2f2; border-left: 4px solid #ef4444; padding: 10px; margin: 10px 0; border-radius: 4px; }
    </style>
</head>
<body>
    <div class="header">
        <h1>🤖 {{ report_title }}</h1>
        <p>{{ report_time }} | 执行耗时: {{ total_elapsed }}s | AI 驱动测试</p>
    </div>

    <div class="summary">
        <div class="summary-card">
            <div class="number">{{ total }}</div>
            <div class="label">总用例数</div>
        </div>
        <div class="summary-card">
            <div class="number pass">{{ passed }}</div>
            <div class="label">通过</div>
        </div>
        <div class="summary-card">
            <div class="number fail">{{ failed }}</div>
            <div class="label">失败</div>
        </div>
        <div class="summary-card">
            <div class="number rate">{{ pass_rate }}%</div>
            <div class="label">通过率</div>
        </div>
    </div>

    <div class="test-list">
        <h2>📋 测试用例详情</h2>
        {% for test in tests %}
        <div class="test-item">
            <div class="test-name">
                <span class="badge badge-{{ 'pass' if test.passed else 'fail' }}">{{ 'PASS' if test.passed else 'FAIL' }}</span>
                <span class="badge badge-{{ test.severity.lower() }}">{{ test.severity }}</span>
                {{ test.name }}
            </div>
            <div class="test-meta">
                Module: {{ test.module }} | Steps: {{ test.total_steps }} | Elapsed: {{ test.elapsed }}s
            </div>
            {% if not test.passed %}
            <div class="failure-reason">
                <strong>失败原因:</strong> {{ test.failure_reason }}
            </div>
            {% endif %}
            <div class="step-detail">
                {% for step in test.steps %}
                <div class="{{ 'step-pass' if step.success else 'step-fail' }}">
                    {{ '✅' if step.success else '❌' }} Step {{ step.id }}: {{ step.description }} ({{ step.elapsed }}s)
                    {% if not step.success and step.error %}
                    <br><span style="margin-left: 25px;">↳ {{ step.error }}</span>
                    {% endif %}
                    {% if step.screenshot %}
                    <br><span style="margin-left: 25px;">📸 {{ step.screenshot }}</span>
                    {% endif %}
                </div>
                {% endfor %}
            </div>
        </div>
        {% endfor %}
    </div>

    {% if ai_summary %}
    <div class="ai-section">
        <h3>🧠 AI 分析摘要</h3>
        <p>{{ ai_summary }}</p>
    </div>
    {% endif %}

    <div class="ai-section" style="margin-top: 20px;">
        <p style="color: #888; font-size: 12px; text-align: center;">
            Generated by AI Agent Testing Framework v0.1.0 | 🚀 Powered by LLM + pytest
        </p>
    </div>
</body>
</html>"""


class AIReporter:
    """AI 增强报告生成器"""

    def __init__(self, llm_client=None):
        self.llm = llm_client
        self.results: list[dict] = []

    def add_result(self, test_result) -> None:
        """添加一个测试结果"""
        self.results.append({
            "name": test_result.name,
            "module": test_result.module,
            "passed": test_result.passed,
            "total_steps": test_result.total_steps,
            "passed_steps": test_result.passed_steps,
            "failed_steps": test_result.failed_steps,
            "failure_reason": test_result.failure_reason,
            "elapsed": round(test_result.elapsed, 1),
            "severity": getattr(test_result, "severity", "P2"),
            "steps": [
                {
                    "id": s.step_id,
                    "action": s.action,
                    "description": s.description,
                    "success": s.success,
                    "error": s.error,
                    "screenshot": s.screenshot,
                    "elapsed": round(s.elapsed, 1),
                }
                for s in test_result.step_results
            ],
            "artifacts_dir": test_result.artifacts_dir,
        })

    def generate_html(self, output_path: str = "reports/ai_report.html") -> str:
        """生成 HTML 报告"""
        total = len(self.results)
        passed = sum(1 for r in self.results if r["passed"])
        failed = total - passed
        pass_rate = round(passed / total * 100, 1) if total > 0 else 0
        total_elapsed = round(sum(r["elapsed"] for r in self.results), 1)

        # 生成 AI 摘要
        ai_summary = ""
        if self.llm and self.results:
            ai_summary = self._generate_ai_summary()

        template = Template(REPORT_TEMPLATE)
        html = template.render(
            report_title="智能座舱测试报告",
            report_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            total=total,
            passed=passed,
            failed=failed,
            pass_rate=pass_rate,
            total_elapsed=total_elapsed,
            tests=self.results,
            ai_summary=ai_summary,
        )

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(html, encoding="utf-8")
        logger.info(f"📊 HTML Report: {output}")
        return str(output)

    def _generate_ai_summary(self) -> str:
        """让 AI 生成测试摘要"""
        summary_data = json.dumps(self.results, ensure_ascii=False, indent=2)

        prompt = f"""请根据以下测试结果生成一份简洁的中文测试摘要 (150字以内):

{summary_data}

摘要应包括:
1. 整体测试结论 (通过/失败)
2. 关键发现 (通过的亮点或失败的严重问题)
3. 建议 (如果有失败的用例)"""

        try:
            response = self.llm.chat([
                {"role": "user", "content": prompt},
            ])
            return response.content.strip()
        except Exception as e:
            logger.warning(f"AI summary generation failed: {e}")
            return "AI 摘要生成失败，请查看详细报告。"

    def generate_json(self, output_path: str = "reports/ai_report.json") -> str:
        """生成 JSON 报告"""
        report = {
            "title": "AI Agent 测试报告",
            "time": datetime.now().isoformat(),
            "summary": {
                "total": len(self.results),
                "passed": sum(1 for r in self.results if r["passed"]),
                "failed": sum(1 for r in self.results if not r["passed"]),
            },
            "results": self.results,
        }
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(output)
