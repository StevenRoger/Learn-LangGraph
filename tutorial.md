# 医疗影像报告智能体 — 项目维护教程

## 目录

- [1. 项目概览](#1-项目概览)
- [2. 快速上手](#2-快速上手)
- [3. 整体架构](#3-整体架构)
- [4. 核心流程：LangGraph 工作流（重点）](#4-核心流程langgraph-工作流重点)
- [5. 状态模型（重点）](#5-状态模型重点)
- [6. 图节点详解（重点）](#6-图节点详解重点)
- [7. 条件边与路由](#7-条件边与路由)
- [8. 服务层](#8-服务层)
- [9. API 层](#9-api-层)
- [10. 前端](#10-前端)
- [11. 配置系统](#11-配置系统)
- [12. 测试](#12-测试)
- [13. 数据模型速查](#13-数据模型速查)
- [14. 常见维护场景](#14-常见维护场景)
- [15. 生产化注意事项](#15-生产化注意事项)

---

## 1. 项目概览

本项目是一个基于 **LangGraph** 的医疗影像报告撰写智能体。核心工作流程：

```
输入检查ID → 任务分解 → 并行数据获取 → RAG检索临床指南 → LLM起草报告 → 质控检查 → 人机交互审阅 → 定稿输出
```

技术栈：
- **后端**：Python 3.11+ / FastAPI / LangGraph / LangChain / Pydantic
- **前端**：Next.js 16 / React 19 / Tailwind CSS 4 / TypeScript
- **通信**：SSE (Server-Sent Events) 实时推送节点状态
- **包管理**：后端 `uv`，前端 `npm`

---

## 2. 快速上手

### 2.1 环境准备

```bash
# 后端 — 安装所有依赖（含可选的 RAG、PDF、AI provider）
uv sync --all-extras --python 3.11

# 前端
cd frontend && npm install && cd ..
```

### 2.2 配置

```bash
# 1. 复制模型配置模板
cp config/models.yaml.example config/models.yaml
# 2. 编辑 config/models.yaml，填入你的 API Key 和模型偏好
# 3. 创建 .env 文件（可选，环境变量前缀 MRA_）
```

`.env` 示例：
```
MRA_DEBUG=true
MRA_LOG_LEVEL=DEBUG
MRA_CORS_ORIGINS=["http://localhost:3000"]
```

### 2.3 启动

```bash
# 后端 — 默认 http://localhost:8000
uv run python -m medical_report_agent

# 前端 — 默认 http://localhost:3000
cd frontend && npm run dev
```

### 2.4 常用命令

```bash
uv run pytest                           # 跑全部测试
uv run pytest tests/test_graph/ -v      # 只跑图测试
uv run ruff check src tests             # 代码检查
uv run ruff format src tests            # 代码格式化
uv run mypy src                         # 类型检查
```

---

## 3. 整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│  Frontend (Next.js 16 + React 19)                               │
│  ┌──────────┐  ┌──────────┐  ┌───────────────┐                 │
│  │ page.tsx  │──│ useSSE   │──│ Components    │                 │
│  │ (主页面)  │  │ (SSE Hook)│  │ (各UI组件)    │                 │
│  └────┬─────┘  └────┬─────┘  └───────────────┘                 │
│       │ REST API     │ EventSource (SSE)                        │
└───────┼──────────────┼──────────────────────────────────────────┘
        │              │
┌───────┼──────────────┼──────────────────────────────────────────┐
│  API Layer (FastAPI)  │                                          │
│  ┌──────────────────────────────────────────┐                   │
│  │ routes/reports.py  (报告生成/流式/恢复)    │                   │
│  │ routes/admin.py    (指南索引管理)          │                   │
│  └──────────────┬───────────────────────────┘                   │
│                 │                                                │
│  Orchestration  │  (LangGraph StateGraph)                       │
│  ┌──────────────┴───────────────────────────┐                   │
│  │ graph/builder.py   (图构建)               │                   │
│  │ graph/edges.py     (条件路由)             │                   │
│  │ graph/nodes/*.py   (11个节点实现)          │                   │
│  └──────────────┬───────────────────────────┘                   │
│                 │                                                │
│  Services       │                                                │
│  ┌──────────────┴───────────────────────────┐                   │
│  │ llm.py     (LLM抽象+实现, 832行, 核心)    │                   │
│  │ rag.py     (RAG检索)                      │                   │
│  │ datasource/*.py  (5种数据源适配器)         │                   │
│  │ pdf_export.py / pdf_loader.py  (PDF功能)  │                   │
│  │ audit.py / error_handler.py              │                   │
│  └──────────────────────────────────────────┘                   │
└─────────────────────────────────────────────────────────────────┘
```

**三层架构**：
1. **展示层**（API + SSE）— 接收请求、推送实时状态
2. **编排层**（LangGraph）— 工作流定义、节点调度、中断/恢复
3. **服务层**（LLM / RAG / 数据源）— 所有外部交互的抽象接口

> 关键设计原则：服务层全部使用 **抽象基类 (ABC)**，具体实现通过 `functools.partial` 在图构建时注入节点——方便测试和替换。

---

## 4. 核心流程：LangGraph 工作流（重点）

这是整个项目最核心的部分。理解了工作流，就理解了项目。

### 4.1 工作流全景图

```
                        START
                          │
                          ▼
               ┌─────────────────────┐
               │ conversation_router  │◄──────────────────────────┐
               │ (中断等待用户输入)    │                            │
               └──────────┬──────────┘                            │
                          │ (意图分类)                             │
          ┌───────────────┼───────────────┬────────────┐          │
          ▼               ▼               ▼            ▼          │
   generate_report   describe_image  modify_report  ask_question  │
          │               │               │            │          │
          ▼               └───────────────┴────────────┘          │
   task_decompose                    (全部回到 conversation_router) │
          │                                                        │
          ▼                                                        │
   route_to_fetch (Send API 扇出)                                  │
          │                                                        │
     ┌────┼────┬────┐                                              │
     ▼    ▼    ▼    ▼                                              │
   fetch_data (并行获取4种数据)                                      │
     └────┼────┴────┘                                              │
          │ (结果合并)                                              │
          ▼                                                        │
   retrieve_guidelines (RAG)                                       │
          │                                                        │
          ▼                                                        │
   draft_report (LLM生成/修订报告)◄─────┐                          │
          │                              │                         │
          ▼                              │                         │
   quality_check                         │                         │
          │                              │                         │
          ├── 通过 ──────────────────────┼────────────────────────►│
          │                              │                         │
          └── 未通过且重试次数<3 ────────►┘                         │
                                                                   │
   (approve_report 意图)                                           │
          │                                                        │
          ▼                                                        │
   finalize_report ──► END                                         │
```

### 4.2 图构建入口

**文件**：`src/medical_report_agent/graph/builder.py`

这是理解工作流的起点。`build_report_graph()` 函数做三件事：

1. **绑定服务到节点** — 通过 `functools.partial` 把 LLM/RAG/数据源适配器注入节点函数：
   ```python
   task_decompose_node = functools.partial(task_decompose, llm_service=llm_service)
   fetch_data_node = functools.partial(fetch_data, adapters=adapters)
   # ...
   ```

2. **注册节点** — 把所有节点加到 `StateGraph`：
   ```python
   graph.add_node("conversation_router", conversation_router_node)
   graph.add_node("task_decompose", task_decompose_node)
   graph.add_node("fetch_data", fetch_data_node)
   # ... 共11个节点
   ```

3. **连接边** — 定义节点间的执行顺序和条件分支：
   ```python
   graph.add_edge(START, "conversation_router")
   graph.add_conditional_edges("conversation_router", route_after_classify)
   graph.add_conditional_edges("task_decompose", route_to_fetch)
   graph.add_edge("fetch_data", "retrieve_guidelines")
   graph.add_edge("retrieve_guidelines", "draft_report")
   graph.add_edge("draft_report", "quality_check")
   graph.add_conditional_edges("quality_check", route_after_pipeline)
   # 能力节点全部回到 conversation_router
   graph.add_edge("describe_image", "conversation_router")
   graph.add_edge("modify_report", "conversation_router")
   graph.add_edge("answer_question", "conversation_router")
   graph.add_edge("finalize_report", END)
   ```

4. **编译图** — 使用 `MemorySaver` 作为检查点存储（支持中断/恢复）：
   ```python
   checkpointer = MemorySaver(serde=JsonPlusSerializer(...))
   return graph.compile(checkpointer=checkpointer)
   ```

### 4.3 两个核心机制

#### 机制一：并行数据获取（Send API 扇出/扇入）

`task_decompose` 节点输出 `fetch_tasks` 列表（如 `["imaging", "medical_record", "lab_results", "pathology"]`），然后 `route_to_fetch` 边使用 LangGraph 的 **Send API** 将每个任务分发到独立的 `fetch_data` 节点实例：

```python
def route_to_fetch(state):
    return [
        Send("fetch_data", {"task_type": task, "exam_id": state["exam_id"]})
        for task in state["fetch_tasks"]
    ]
```

多个 `fetch_data` 并行执行，结果通过 `operator.add` reducer 自动合并到 `fetched_data` 列表。

#### 机制二：中断与恢复（interrupt / Command）

`conversation_router` 节点调用 `interrupt()` 暂停图执行，等待用户输入：

```python
# conversation_router 节点内部
user_input = interrupt(payload)  # 暂停，等前端通过 /resume 接口传入数据
```

前端通过 `POST /api/v1/reports/{tid}/resume` 发送用户决策，API 层用 `Command(resume=...)` 恢复图执行。

---

## 5. 状态模型（重点）

**文件**：`src/medical_report_agent/models/state.py`

`ReportState` 是贯穿整个工作流的共享状态，理解它就理解了数据流。

```python
class ReportState(TypedDict, total=False):
    # ── 输入 ──
    exam_id: str                          # 检查ID

    # ── 任务分解 ──
    exam_info: ExamInfo                   # 解析后的检查信息
    fetch_tasks: list[str]                # 需要获取的数据源类型列表

    # ── 数据获取（并行合并）──
    fetched_data: Annotated[list[FetchedDataItem], operator.add]  # ★ reducer

    # ── RAG检索 ──
    clinical_guidelines: list[ClinicalGuideline]

    # ── 报告生成 ──
    report_draft: ReportDraft             # 当前报告草稿
    draft_revision_count: int             # 修订次数（质控循环计数）

    # ── 质控 ──
    quality_result: QualityResult         # 质控结果
    quality_feedback: str                 # 质控反馈（用于修订）

    # ── 对话 ──
    messages: Annotated[list, add]        # 对话历史（累加 reducer）
    current_intent: str                   # 当前意图分类
    user_message: str                     # 用户最新消息
    assistant_response: str               # 助手最新回复
    pipeline_completed: bool              # 报告生成流水线是否完成

    # ── 输出 ──
    report_id: str                        # 最终报告ID
    final_report: ReportDraft             # 定稿报告
    error: str                            # 错误信息
```

**关键理解**：
- `fetched_data` 使用 `Annotated[list, operator.add]` reducer — 并行节点各自返回列表，自动拼接
- `messages` 使用 `add` reducer — 对话历史只增不减
- `total=False` — 所有字段都是可选的，初始状态可以只有 `exam_id`

并行获取子状态：
```python
class FetchTaskState(TypedDict, total=False):
    task_type: str                        # 数据源类型
    exam_id: str
    fetched_data: Annotated[list[FetchedDataItem], operator.add]
```

---

## 6. 图节点详解（重点）

### 6.1 conversation_router — 对话枢纽

**文件**：`graph/nodes/conversation_router.py`（139行）

这是整个系统的交互中心，所有用户交互都通过它。

**工作流程**：
1. 根据当前状态，计算可用能力（capabilities）列表
2. 调用 `interrupt()` 暂停，等待用户输入
3. 拿到用户输入后，调用 `llm_service.classify_intent()` 分类意图
4. 返回更新后的状态（intent、message 等）

**可用能力（动态）**：
| 能力 | 条件 |
|------|------|
| `generate_report` | 始终可用 |
| `ask_question` | 始终可用 |
| `exit` | 始终可用 |
| `describe_image` | 已有报告时可用 |
| `modify_report` | 已有报告时可用 |
| `approve_report` | 流水线完成后可用 |

**安全守卫**：如果流水线未完成，用户发出 "approve" 意图会被拦截。

### 6.2 task_decompose — 任务分解

**文件**：`graph/nodes/task_decompose.py`（52行）

1. 校验 `exam_id` 是否存在
2. 创建 `ExamInfo`（**当前为 mock 数据**，硬编码中文患者信息）
3. 调用 `llm_service.decompose_tasks(exam_info)` 获取需要抓取的数据源列表
4. 返回 `exam_info` + `fetch_tasks`

> **Mock 标记**：此节点的 ExamInfo 是硬编码的，生产环境需要对接 HIS 系统。

### 6.3 fetch_data — 并行数据获取

**文件**：`graph/nodes/fetch_data.py`（131行）

每个实例处理一种数据源（imaging / medical_record / lab_results / pathology / pdf_report）：

1. 从适配器注册表查找对应的 `DataSourceAdapter`
2. 调用 `adapter.fetch(exam_id)` 获取数据
3. **失败时中断**：调用 `interrupt()` 问用户"跳过、重试还是中止"
4. 返回 `FetchedDataItem`（status: success/failed/skipped）

### 6.4 retrieve_guidelines — RAG 检索

**文件**：`graph/nodes/retrieve_guidelines.py`（46行）

从检查信息和影像数据构建搜索查询，调用 `rag_service.retrieve(queries, top_k=5)` 获取临床指南。

### 6.5 draft_report — 报告生成

**文件**：`graph/nodes/draft_report.py`（47行）

调用 `llm_service.generate_report()` 生成报告。支持两种模式：
- **首次生成**：使用检查信息 + 获取数据 + 临床指南
- **修订模式**：额外传入 `previous_draft` + `quality_feedback`

支持多模态：如果影像适配器提供了图片路径，LLM 会看到 base64 编码的图片。

### 6.6 quality_check — 质量控制

**文件**：`graph/nodes/quality_check.py`（57行）

调用 `llm_service.quality_check()` 检查报告质量，检查维度：
- 术语规范（terminology）
- 数据一致性（consistency）
- 完整性（completeness）
- 临床逻辑（clinical_logic）

**质控循环逻辑**：
- 通过 → 设置 `pipeline_completed=True`，回到 conversation_router
- 未通过 + 重试次数 < 3 → 回到 draft_report 修订
- 未通过 + 已达上限 → 强制 `pipeline_completed=True`，交给医生

### 6.7 finalize_report — 报告定稿

**文件**：`graph/nodes/finalize_report.py`（45行）

1. 如果有用户反馈，调用 `llm_service.apply_feedback()` 应用修改
2. 生成 UUID 作为 `report_id`
3. 返回最终报告

### 6.8 能力节点（3个）

| 节点 | 文件 | 功能 |
|------|------|------|
| `describe_image` | `nodes/describe_image.py` (60行) | 多模态图像分析，回答用户关于影像的问题 |
| `modify_report` | `nodes/modify_report.py` (74行) | 根据用户指令局部修改报告（非全量重生成） |
| `answer_question` | `nodes/answer_question.py` (53行) | 基于上下文的自由问答 |

三个节点执行完毕后都回到 `conversation_router`，形成对话循环。

---

## 7. 条件边与路由

**文件**：`src/medical_report_agent/graph/edges.py`

三个路由函数：

### route_to_fetch — 扇出路由
```python
def route_to_fetch(state):
    # 把 ["imaging", "medical_record", ...] 变成多个 Send()
    return [Send("fetch_data", {...}) for task in state["fetch_tasks"]]
```

### route_after_classify — 意图路由
```python
def route_after_classify(state):
    intent = state["current_intent"]
    mapping = {
        "generate_report": "task_decompose",
        "describe_image":  "describe_image",
        "modify_report":   "modify_report",
        "ask_question":    "answer_question",
        "approve_report":  "finalize_report",
        "exit":            END,
    }
    return mapping.get(intent, "answer_question")  # 默认走问答
```

### route_after_pipeline — 质控后路由
```python
def route_after_pipeline(state):
    if quality_passed or retries >= max_retries:
        return "conversation_router"  # 让医生审阅
    else:
        return "draft_report"         # 自动修订
```

---

## 8. 服务层

### 8.1 LLM 服务（最大的文件，832行）

**文件**：`src/medical_report_agent/services/llm.py`

**抽象基类** `LLMService` 定义了 9 个方法：

| 方法 | 调用场景 |
|------|---------|
| `generate_report()` | draft_report 节点 |
| `quality_check()` | quality_check 节点 |
| `apply_feedback()` | finalize_report 节点 |
| `extract_exam_id()` | conversation_router（从自然语言提取检查号） |
| `decompose_tasks()` | task_decompose 节点 |
| `classify_intent()` | conversation_router（意图分类） |
| `describe_image()` | describe_image 节点 |
| `modify_report_section()` | modify_report 节点 |
| `answer_question()` | answer_question 节点 |

**两个实现**：

1. **`ConfigurableLLMService`**（生产用）
   - 通过 `ModelsRegistry` 按节点名获取不同的模型配置
   - 支持 OpenAI / Anthropic / DeepSeek / Ollama
   - `_TimedModel` 包装器记录调用耗时和 token 消耗
   - 多模态支持：自动将图片编码为 base64 传给 LLM
   - 所有 prompt 都是中文

2. **`MockLLMService`**（测试用）
   - 不调用真实 LLM，返回固定 mock 数据

### 8.2 RAG 服务

**文件**：`src/medical_report_agent/services/rag.py`（203行）

| 实现 | 说明 |
|------|------|
| `ChromaRAGService` | ChromaDB 向量存储，余弦相似度搜索，去重+相关性过滤 |
| `MockRAGService` | 返回 2 条硬编码的中文放射学指南 |

### 8.3 数据源适配器

**目录**：`src/medical_report_agent/services/datasource/`

统一抽象接口 `DataSourceAdapter`：
```python
class DataSourceAdapter(ABC):
    async def fetch(self, exam_id: str) -> dict: ...
    async def health_check(self) -> bool: ...
    @property
    def data_type(self) -> str: ...
```

| 适配器 | data_type | 当前状态 |
|--------|-----------|---------|
| `ImagingDataAdapter` | imaging | **Mock** — 查找本地图片文件 |
| `MedicalRecordAdapter` | medical_record | **Mock** — 硬编码中文病历 |
| `LabResultsAdapter` | lab_results | **Mock** — 假的血常规 |
| `PathologyAdapter` | pathology | **Mock** — 返回"无病理标本" |
| `PDFReportAdapter` | pdf_report | 使用 PyMuPDF 读取 PDF |
| `MockPDFReportAdapter` | pdf_report | 不依赖 PyMuPDF 的 mock |

> **生产化关键**：所有标记 `# MOCK` 的适配器都需要替换为真实的 PACS/HIS/LIS/PIS 接口。

### 8.4 其他服务

| 服务 | 文件 | 说明 |
|------|------|------|
| PDF 导出 | `services/pdf_export.py` | 用 PyMuPDF 生成 A4 格式中文报告 PDF |
| PDF 加载 | `services/pdf_loader.py` | 解析 PDF 临床指南，分块后索引到 RAG |
| 审计日志 | `services/audit.py` | 内存审计日志（生产环境需持久化到数据库） |
| 错误处理 | `services/error_handler.py` | 指数退避重试 + 优雅降级策略 |

---

## 9. API 层

### 9.1 应用入口

**文件**：`src/medical_report_agent/api/app.py`

FastAPI 应用，启动时加载 `.env`，配置 CORS 和结构化日志。包含两组路由：
- `/api/v1/reports/*` — 报告相关
- `/api/v1/admin/*` — 管理功能

### 9.2 核心接口

**文件**：`src/medical_report_agent/api/routes/reports.py`（368行）

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/v1/reports/generate` | POST | 启动报告生成，支持 `auto`/`chat` 两种模式 |
| `/api/v1/reports/{tid}/stream` | GET | **SSE 流式推送**，实时状态更新 |
| `/api/v1/reports/{tid}/resume` | POST | 恢复中断的工作流（用户决策） |
| `/api/v1/reports/{tid}/state` | GET | 查询当前工作流状态 |
| `/api/v1/reports/{tid}/audit` | GET | 获取审计日志 |
| `/api/v1/reports/{tid}/download/pdf` | GET | 下载定稿报告的 PDF |
| `/api/v1/health` | GET | 健康检查 |

### 9.3 SSE 事件协议

SSE 流推送以下类型的事件：

```json
// 节点状态更新
{"type": "agent_status", "node": "draft_report", "agent_name": "报告起草", "status": "running", "message": "正在生成...", "progress": 50}

// 中断等待用户输入
{"type": "interrupt", "message": "...", "capabilities": ["approve_report", ...], "report": {...}}

// 节点数据更新
{"type": "node_update", "node": "draft_report", "data": {...}}

// 助手消息
{"type": "assistant_message", "content": "...", "node": "answer_question"}

// 完成/错误
{"type": "done"}
{"type": "error", "message": "..."}
```

### 9.4 恢复机制

`POST /resume` 将用户决策存入内存队列，下次 SSE 连接轮询到后通过 `Command(resume=...)` 恢复图执行。这个设计解耦了"用户提交决策"和"图实际恢复"两个动作。

### 9.5 管理接口

**文件**：`src/medical_report_agent/api/routes/admin.py`

| 接口 | 说明 |
|------|------|
| `POST /admin/guidelines/index-pdf` | 将单个 PDF 索引到 RAG |
| `POST /admin/guidelines/index-directory` | 批量索引目录下所有 PDF |

---

## 10. 前端

### 10.1 目录结构

```
frontend/src/
├── app/
│   ├── layout.tsx          # 根布局（Geist字体、中文lang）
│   ├── page.tsx            # 主页面（374行，核心交互逻辑）
│   └── globals.css         # Tailwind + 主题变量
├── components/
│   ├── AgentStatusPanel.tsx # 工作流状态面板（并行节点分组显示）
│   ├── AgentNode.tsx        # 单个节点状态卡片（含进度条/脉冲动画）
│   ├── ChatMessageBubble.tsx# 聊天气泡（支持5种消息类型）
│   ├── ReviewChatPanel.tsx  # 聊天面板（输入框+发送/批准按钮）
│   └── ReportViewer.tsx     # 报告展示（含质控问题高亮）
├── hooks/
│   └── useSSE.ts            # SSE 连接管理 Hook（159行）
└── lib/
    ├── api.ts               # 后端 API 客户端（4个函数）
    └── types.ts             # TypeScript 类型定义（109行）
```

### 10.2 核心交互流程

**`page.tsx`** 管理以下阶段（phase）：

| Phase | 含义 | 用户可操作 |
|-------|------|----------|
| `idle` | 空闲，等待用户输入检查号 | 输入文本，发送 |
| `streaming` | 正在执行工作流 | 只读观察状态 |
| `conversing` | 等待用户交互（中断状态） | 发消息、批准报告 |
| `resuming` | 正在恢复工作流 | 等待 |
| `done` | 完成 | 下载 PDF |

**交互序列**：
```
用户输入检查号 → POST /generate → 获取 thread_id
    → startStream(SSE连接) → 接收实时状态更新
    → 收到 interrupt → 切换到 conversing 阶段
    → 用户发消息/批准 → POST /resume → reconnectStream
    → 收到 done → 切换到 done 阶段 → 可下载 PDF
```

### 10.3 useSSE Hook

**文件**：`frontend/src/hooks/useSSE.ts`

管理 EventSource 连接，处理 6 种事件类型，暴露以下状态：

```typescript
{
  agentStatuses: Map<string, AgentStatusEvent>,  // 各节点状态
  interrupt: InterruptEvent | null,               // 当前中断事件
  assistantMessage: AssistantMessageEvent | null,  // 助手消息
  reportDraft: ReportDraft | null,                // 报告草稿
  streamQualityResult: QualityResult | null,      // 质控结果
  isConnected: boolean,
  isDone: boolean,
  error: string | null,
  startStream(threadId, examId): void,     // 新建连接
  reconnectStream(threadId, examId): void, // 保留状态重连
  clearInterrupt(): void,
}
```

`startStream` 清空所有状态建立新连接；`reconnectStream` 保留 agentStatuses 重连（恢复后继续显示之前的节点状态）。

### 10.4 组件说明

**ChatMessageBubble** 根据消息 metadata 渲染 5 种样式：
- 质控问题（琥珀色背景，列出每条 issue）
- 节点状态（状态图标 + 脉冲动画）
- 系统消息（居中灰色胶囊）
- 用户消息（右对齐蓝色气泡）
- 助手消息（左对齐白色气泡）

**AgentStatusPanel** 将节点按分组显示：
- `task_decompose` — 单独显示
- `parallel_fetch` 组 — 4 个数据获取节点缩进显示，有左侧边框
- 剩余节点 — 顺序显示

---

## 11. 配置系统

### 11.1 环境变量（pydantic-settings）

**文件**：`src/medical_report_agent/config.py`

所有环境变量使用 `MRA_` 前缀，可通过 `.env` 文件或系统环境变量设置：

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `MRA_HOST` | 0.0.0.0 | 服务监听地址 |
| `MRA_PORT` | 8000 | 服务端口 |
| `MRA_DEBUG` | true | 调试模式（启用热重载） |
| `MRA_CORS_ORIGINS` | ["http://localhost:3000"] | CORS 白名单 |
| `MRA_CHROMA_PERSIST_DIR` | ./chroma_db | ChromaDB 存储路径 |
| `MRA_EMBEDDING_MODEL` | text-embedding-3-small | 嵌入模型 |
| `MRA_QC_MAX_REVISIONS` | 3 | 质控最大修订次数 |
| `MRA_QC_SEVERITY_THRESHOLD` | error | 质控严重性阈值 |

### 11.2 模型配置（YAML）

**文件**：`config/models.yaml`（从 `.example` 复制）

```yaml
default:
  provider: openai
  model: gpt-4o-mini
  temperature: 0.2

models:
  draft_report:           # 报告生成用更强的模型
    provider: openai
    model: gpt-4o
    temperature: 0.3
    max_tokens: 4096

  conversation_router:    # 路由分类要确定性
    provider: openai
    model: gpt-4o-mini
    temperature: 0.0

  describe_image:         # 图像分析需要多模态
    provider: openai
    model: gpt-4o
    temperature: 0.2
```

`ModelsRegistry` 类在首次调用 `get(node_name)` 时懒加载对应模型，未配置的节点回退到 `default`。

---

## 12. 测试

### 12.1 测试结构

```
tests/
├── conftest.py                      # 共享 fixtures（125行）
├── test_models.py                   # Pydantic 模型验证
├── test_api/
│   └── test_pdf_download.py         # PDF 下载接口测试
├── test_graph/
│   ├── test_full_flow.py            # 端到端完整流程
│   ├── test_conversation.py         # 对话能力节点
│   ├── test_interrupt.py            # 中断/恢复测试
│   ├── test_quality_loop.py         # 质控循环测试
│   └── test_streaming.py            # SSE 流式事件测试
├── test_services/
│   ├── test_llm.py                  # LLM 服务测试
│   ├── test_rag.py                  # RAG 服务测试
│   ├── test_pdf_export.py           # PDF 导出测试
│   ├── test_pdf_loader.py           # PDF 加载测试
│   └── test_pdf_report_adapter.py   # PDF 报告适配器测试
└── test_db/                         # 数据库相关测试（如有）
```

### 12.2 关键测试模式

- **异步测试**：`asyncio_mode = "auto"`，async 函数自动识别
- **可选依赖跳过**：`@pytest.mark.skipif(not HAS_PYMUPDF, ...)`
- **图测试**：构建图 → 传入 mock 服务 → 用 `ainvoke()` 或 `astream()` 执行 → 断言状态
- **中断/恢复测试**：执行到中断 → 用 `Command(resume=...)` 恢复 → 验证后续流程

### 12.3 conftest.py 提供的 fixtures

| Fixture | 说明 |
|---------|------|
| `sample_exam_info` | 样例检查信息 |
| `sample_fetched_data` | 4 种数据源的样例数据 |
| `sample_guidelines` | 样例临床指南 |
| `sample_report_draft` | 完整报告草稿 |
| `mock_llm_service` | MockLLMService 实例 |
| `mock_rag_service` | MockRAGService 实例 |
| `imaging_adapter` 等 | 各数据源适配器 |

---

## 13. 数据模型速查

**目录**：`src/medical_report_agent/models/`

| 模型 | 文件 | 关键字段 |
|------|------|---------|
| `ExamInfo` | exam.py | exam_id, patient_name, exam_type, body_part, clinical_indication |
| `ReportDraft` | report.py | technique, findings, impression, recommendation |
| `FetchedDataItem` | data.py | task_type, status (success/failed/skipped), data, error_message |
| `ClinicalGuideline` | guideline.py | source, title, content, relevance_score |
| `QualityIssue` | quality.py | category, severity (error/warning/suggestion), description |
| `QualityResult` | quality.py | passed (bool), issues (list), feedback |
| `HumanReviewResult` | report.py | approved (bool), feedback |

**API 层 Schema**（`api/schemas.py`）：

| Schema | 用途 |
|--------|------|
| `GenerateReportRequest` | 生成请求（user_input, exam_id, mode） |
| `ResumeRequest` | 恢复请求（approved, feedback, action, message） |
| `AgentStatusEvent` | SSE 事件格式 |
| `IndexPDFRequest` | PDF 索引请求 |

---

## 14. 常见维护场景

### 场景 1：添加新的数据源

1. 在 `services/datasource/` 创建新适配器，继承 `DataSourceAdapter`
2. 实现 `fetch()`、`health_check()` 和 `data_type` 属性
3. 在 `graph/builder.py` 的 `build_report_graph()` 中把新适配器加入 `adapters` 字典
4. 在 `fetch_data` 节点的适配器注册表中添加映射
5. 确保 `llm_service.decompose_tasks()` 能返回新数据类型
6. 添加测试到 `tests/test_services/`

### 场景 2：更换 LLM 提供商

1. 编辑 `config/models.yaml`，修改 `provider` 和 `model` 字段
2. 确保安装了对应的 LangChain 包（如 `langchain-anthropic`）
3. 如果需要 API Key，在 `.env` 或 `models.yaml` 中配置
4. 无需修改代码 — `ConfigurableLLMService` 通过 `init_chat_model()` 自动适配

### 场景 3：添加新的对话能力

1. 在 `graph/nodes/` 创建新节点函数
2. 在 `builder.py` 中注册节点并添加边（回到 `conversation_router`）
3. 在 `edges.py` 的 `route_after_classify()` 中添加意图映射
4. 在 `llm.py` 的 `LLMService` 中添加对应的抽象方法和实现
5. 更新 `conversation_router` 的能力列表
6. 前端 `types.ts` 的 `AGENT_NODES` 中添加节点定义

### 场景 4：修改质控规则

1. 修改 `services/llm.py` 中 `quality_check()` 的 prompt
2. 调整 `config.py` 中的 `qc_max_revisions` 和 `qc_severity_threshold`
3. 如需新增检查维度，更新 `models/quality.py` 的 `QualityIssue` category 枚举

### 场景 5：调试工作流

1. 设置 `MRA_DEBUG=true` 和 `MRA_LOG_LEVEL=DEBUG`
2. 查看 structlog 输出的 JSON 日志
3. 使用 `GET /api/v1/reports/{tid}/state` 查看当前状态快照
4. 使用 `GET /api/v1/reports/{tid}/audit` 查看审计日志

---

## 15. 生产化注意事项

### 需要替换 Mock 的地方

| 模块 | 当前状态 | 需要集成 |
|------|---------|---------|
| `ImagingDataAdapter` | 查找本地文件 | PACS 系统 API |
| `MedicalRecordAdapter` | 硬编码数据 | HIS 系统 API |
| `LabResultsAdapter` | 假数据 | LIS 系统 API |
| `PathologyAdapter` | 返回空 | PIS 系统 API |
| `task_decompose` 的 ExamInfo | 硬编码 | HIS/RIS 查询 |
| `AuditLogger` | 内存列表 | 数据库持久化 |
| `MemorySaver` | 内存检查点 | PostgreSQL/Redis |

### 可选依赖说明

```bash
uv sync --extra rag    # ChromaDB（向量检索）
uv sync --extra pdf    # PyMuPDF（PDF读写）
uv sync --extra openai # OpenAI 模型
uv sync --extra anthropic # Claude 模型
uv sync --all-extras   # 全部安装
```

没有安装可选依赖时，系统会自动降级到 Mock 实现。

### 关键代码入口速查

| 你想了解... | 看这个文件 |
|------------|-----------|
| 工作流怎么编排的 | `graph/builder.py` |
| 节点之间怎么路由 | `graph/edges.py` |
| 状态里有什么数据 | `models/state.py` |
| LLM 怎么调用的 | `services/llm.py` |
| 接口怎么定义的 | `api/routes/reports.py` |
| SSE 事件怎么推送 | `api/routes/reports.py` 中的 `stream_report` |
| 前端怎么接收事件 | `frontend/src/hooks/useSSE.ts` |
| 前端主要交互逻辑 | `frontend/src/app/page.tsx` |
