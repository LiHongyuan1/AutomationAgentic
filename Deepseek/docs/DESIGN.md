# 🤖 AI Agent 智能座舱测试框架 — 设计文档

## 一、核心思想

传统自动化测试的痛点：
- **脆弱的选择器**: XPath/CSS/ID 一改就断
- **无语义理解**: 不知道屏幕上"显示的是什么"
- **维护成本高**: UI 每改一版，脚本改一片
- **语音测试困难**: ASR/TTS 难以用传统脚本验证

**AI Agent 测试的核心差异：**

```
传统自动化:  find_element(By.XPATH, "//*[@text='音乐']").click()  → 选择器变了就挂
AI Agent:    agent.act("点击音乐图标")                              → 语义理解，UI 变化不受影响
              agent.assert_that("页面显示了音乐播放界面")            → LLM 做视觉判断
```

## 二、整体架构

```
┌──────────────────────────────────────────────────────────────┐
│                       pytest Runner                           │
│  conftest.py: 收集 YAML/Gherkin/NL → 参数化 → 执行 → 报告      │
├──────────────────────────────────────────────────────────────┤
│                    Orchestrator Agent                         │
│  接收 test_case，调度各子 Agent，处理异常/重试/超时              │
├──────────────────────────────────────────────────────────────┤
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌────────┐ ┌──────┐ │
│  │Perception│ │ Action   │ │Assertion │ │  ASR   │ │ TTS  │ │
│  │  Agent   │ │ Agent    │ │  Agent   │ │ Agent  │ │Agent │ │
│  │          │ │          │ │          │ │        │ │      │ │
│  │ 截图+OCR │ │ ADB操作  │ │ 视觉判断 │ │语音→文字│ │文字→ │ │
│  │ 视觉理解 │ │ 触控执行 │ │ 语义验证 │ │语义匹配│ │语音  │ │
│  └──────────┘ └──────────┘ └──────────┘ └────────┘ └──────┘ │
├──────────────────────────────────────────────────────────────┤
│                      Tool Layer (插件式)                       │
│  ADB │ Camera │ PaddleOCR │ TTS Engine │ ASR Engine │ LLM    │
└──────────────────────────────────────────────────────────────┘
```

### 各层职责

| 层 | 职责 | 关键特性 |
|---|---|---|
| **pytest Runner** | 测试收集、执行、报告 | 动态生成测试，Allure 集成 |
| **Orchestrator** | 流程编排、异常处理 | ReAct 循环，自动重试，上下文管理 |
| **Agent 层** | 智能决策 | 每个 Agent 独立 LLM 推理 + 工具调用 |
| **Tool 层** | 底层能力 | 插件化，可替换（本地/云端） |

## 三、Agent 设计 (ReAct 模式)

每个 Agent 遵循 **Observe → Think → Act → Observe** 循环：

```
┌──────────┐     ┌──────────┐     ┌──────────┐
│ Observe  │ ──→ │  Think   │ ──→ │   Act    │
│ (截图/OCR)│     │ (LLM推理) │     │ (执行操作) │
└──────────┘     └──────────┘     └──────────┘
       ↑                                  │
       └──────────── 反馈 ────────────────┘
```

### 各 Agent 详解

#### 1. Perception Agent (感知)
```
输入: 无 (主动截图)
工具: ADB截图 → PaddleOCR → Vision LLM
输出: {
    "screen_description": "车机主屏幕，底部有4个图标...",
    "text_elements": [{"text": "音乐", "bbox": [...], "confidence": 0.98}],
    "ui_elements": ["图标:音乐", "图标:导航", "图标:电话", "图标:设置"],
    "interactive_elements": ["可点击:音乐按钮@(120,350)", ...]
}
```

#### 2. Action Agent (执行)
```
输入: {action: "tap", target: "音乐图标"}
处理:
  1. 获取当前屏幕状态 (Perception Agent)
  2. LLM 推理: "音乐图标在坐标 (120, 350)"
  3. 执行 ADB tap 120 350
  4. 等待后截图确认
输出: {success: true, action_taken: "tap@(120,350)", screenshot_after: "..."}
```

#### 3. Assertion Agent (断言)
```
输入: {condition: "页面显示了音乐播放界面，包含歌曲列表"}
处理:
  1. 获取当前屏幕截图
  2. OCR 提取文字
  3. Vision LLM 判断: "页面包含'我的音乐''本地音乐'等元素，确实为音乐界面"
输出: {passed: true, confidence: 0.95, reasoning: "检测到音乐界面特征..."}
```

#### 4. ASR Agent (语音识别测试)
```
输入: {action: "speak", text: "打开导航"}
处理:
  1. TTS 引擎生成音频 "打开导航"
  2. 通过 ADB 将音频输入到车机麦克风
  3. 等待车机响应 (截图 or 录音)
  4. OCR 或 ASR 转写车机响应
  5. LLM 语义匹配: "车机打开了导航 → 响应正确"
输出: {passed: true, car_response: "导航已打开", semantic_match: true}
```

#### 5. TTS Agent (语音播报测试)
```
输入: {action: "verify_tts", trigger: "模拟导航'前方500米左转'"}
处理:
  1. 触发车机 TTS (如模拟导航指令)
  2. 录音车机播报
  3. ASR 转写录音
  4. LLM 语义匹配: 转写内容 ≈ "前方500米左转"
输出: {passed: true, transcribed: "前方五百米左转", similarity: 0.96}
```

## 四、测试用例格式 (No-Code)

### 格式 A: YAML (推荐，结构清晰)

```yaml
# tests/navigation/search_destination.yaml
metadata:
  name: "搜索导航目的地"
  module: "导航"
  severity: P0
  tags: [smoke, navigation, search]
  timeout: 30

preconditions:
  - "车机已开机并处于主屏幕"
  - "GPS信号正常"

test_steps:
  - action: tap
    target: "导航图标"
    description: "点击进入导航"
    
  - action: wait
    condition: "出现地图界面和搜索框"
    timeout: 10
    
  - action: tap
    target: "搜索框或搜索图标"
    description: "点击搜索框"
    
  - action: input
    value: "北京天安门"
    description: "输入目的地"
    
  - action: tap
    target: "搜索按钮或确认键"
    description: "触发搜索"
    
  - action: assert
    condition: "搜索结果包含'天安门'相关地点，显示距离或导航按钮"
    description: "验证搜索结果正确"

expected_result: "成功搜索到天安门相关目的地"
```

### 格式 B: Gherkin (BDD 风格)

```gherkin
Feature: 语音助手测试
  作为驾驶员
  我想通过语音控制导航
  以便安全驾驶

  Scenario: 语音打开导航
    Given 车机在主屏幕
    When 用户说"打开导航"
    Then 车机应该在3秒内打开导航应用
    And 屏幕应显示地图界面

  Scenario Outline: 语音搜索不同目的地
    When 用户说"导航到<目的地>"
    Then 应该显示到<目的地>的路线

    Examples:
      | 目的地     |
      | 天安门     |
      | 首都机场   |
```

### 格式 C: 自然语言 (急速编写)

```text
测试名称: 音乐播放完整流程

步骤:
1. 打开音乐应用
2. 等待加载完成
3. 点击"本地音乐"
4. 点击第一首歌
5. 验证歌曲开始播放，出现播放控制界面
6. 验证专辑封面或歌曲信息显示正确
```

## 五、pytest 集成机制

### 核心流程

```
pytest 启动
    │
    ▼
conftest.py::pytest_generate_tests()
    │  扫描 tests/**/*.yaml, tests/**/*.feature, tests/**/*.nl.txt
    │  每个文件 → 一个 TestCase 对象
    │
    ▼
conftest.py::test_ai_agent(test_case, orchestrator)
    │  对每个 TestCase:
    │    orchestrator.execute(test_case)
    │      对每个 step:
    │        agent.observe() → agent.think() → agent.act()
    │        收集截图、日志、中间结果
    │
    ▼
结果: PASS / FAIL + AI 生成的失败原因 + 截图链路
```

### 关键优势

1. **一个 test 函数跑所有用例**: `test_ai_agent` 是唯一的测试函数
2. **动态参数化**: 新增 YAML 文件 = 新增测试用例，零代码改动
3. **并行执行**: pytest-xdist 支持
4. **报告集成**: Allure/HTML 报告 + AI 分析
5. **失败诊断**: AI 自动分析截图 + Agent 决策链路

## 六、自愈能力 (Self-Healing)

```
传统: 图标位置变了 → 选择器失效 → 测试失败 ❌
AI:   图标位置变了 → LLM 重新识别 → 找到新位置 → 继续执行 ✓

传统: 按钮文字从"音乐"改为"媒体" → 完全找不到 ❌
AI:   语义理解为"音乐相关入口" → 找到"媒体"按钮 → 继续执行 ✓
```

## 七、目录结构

```
AutomationAgentic/
├── pyproject.toml              # 项目依赖
├── config.yaml                 # 全局配置 (设备、LLM、工具)
├── conftest.py                 # pytest 插件 ★核心文件★
│
├── tests/                      # 📝 测试用例仓库 (NO CODE!)
│   ├── music_player/
│   │   ├── play_local.yaml
│   │   └── browse_online.feature
│   ├── navigation/
│   │   ├── search_dest.yaml
│   │   └── route_plan.nl.txt
│   ├── voice/
│   │   ├── asr_command.yaml
│   │   └── tts_broadcast.yaml
│   └── camera/
│       └── surround_view.yaml
│
├── framework/                  # 🧠 AI Agent 框架
│   ├── agents/
│   │   ├── base.py             # BaseAgent (ReAct 模式)
│   │   ├── orchestrator.py     # 主编排器
│   │   ├── perception.py       # 感知 Agent (视觉+OCR)
│   │   ├── action.py           # 动作 Agent (ADB触控)
│   │   ├── assertion.py        # 断言 Agent (语义验证)
│   │   ├── asr_agent.py        # 语音识别测试 Agent
│   │   └── tts_agent.py        # 语音播报测试 Agent
│   │
│   ├── tools/                  # 🔧 工具封装 (插件化)
│   │   ├── adb.py              # ADB 操作 (截图/触控/输入)
│   │   ├── camera.py           # 摄像头采集
│   │   ├── ocr.py              # PaddleOCR 文字识别
│   │   ├── tts.py              # TTS 语音合成
│   │   ├── asr.py              # ASR 语音识别
│   │   └── llm.py              # LLM 客户端 (多模型支持)
│   │
│   ├── parsers/                # 📄 测试用例解析器
│   │   ├── yaml_parser.py      # YAML → TestCase
│   │   ├── gherkin_parser.py   # Gherkin → TestCase
│   │   └── nl_parser.py        # 自然语言 → TestCase (LLM)
│   │
│   └── reporters/              # 📊 报告生成
│       └── ai_reporter.py      # AI 增强测试报告
│
├── fixtures/                   # 测试资源
│   ├── screenshots/            # 参考截图
│   ├── audio_samples/          # 测试音频
│   └── reference_images/       # 基准图片
│
└── artifacts/                  # 运行时产物 (自动生成)
    └── {timestamp}_{test_name}/
        ├── screenshots/
        ├── audio/
        └── agent_trace.jsonl   # Agent 决策链路日志
```
