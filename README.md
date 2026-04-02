# Building Agent

一个面向建筑规范问答的 Agent 项目，支持规范条文检索、多轮对话、联网搜索补充，以及在生成答案前做证据质量过滤。

项目当前主要覆盖这些场景：

- 建筑设计、消防、结构等规范问答
- 本地规范文档入库与检索
- 判断是否需要联网搜索最新规范版本或政策动态
- 多轮上下文连续追问
- 评测 RAG 命中、搜索触发和多轮记忆效果

## 核心能力

- `RAG 检索`
  - 使用智谱 Embedding 建向量索引
  - 结合 FAISS Dense 检索和 BM25
  - 用 RRF 做融合排序
- `多轮对话`
  - 通过 `SessionStore` 保存会话历史
  - Router 会结合最近几轮对话决定是否继续检索
- `联网搜索`
  - 使用 Tavily 搜索最新规范版本、政策动态等实时信息
  - 不拿联网结果直接替代规范条文
- `GATE 质量控制`
  - 过滤附录、条文说明、图表注释等非正文内容
  - 检测数值差异和潜在版本冲突
  - 证据不足时拒答，而不是硬答
- `双入口`
  - FastAPI HTTP 服务
  - CLI 交互模式

## 项目结构

```text
.
├── main.py              # FastAPI API 入口
├── agent.py             # CLI 入口
├── graph.py             # LangGraph 工作流与会话管理
├── gate.py              # 证据质量过滤
├── rag_server.py        # 本地 RAG MCP Server
├── search_server.py     # 联网搜索 MCP Server
├── mcp_manager.py       # MCP 长驻进程管理
├── ingest.py            # 规范文档入库脚本
├── parser/              # PDF 解析与条文切分
├── data/                # 原始数据目录
├── indexes/             # 向量索引目录
└── eval/                # 评测脚本与测试集
```

## 工作流

项目主流程在 [`graph.py`](/Users/wenjunjia/building-agent/graph.py) 中：

`router -> rag/search -> gate -> synthesize`

- `router`
  - 判断当前问题是否需要查本地规范库
  - 判断是否需要联网搜索实时信息
  - 选择专业域 `fire / structure / general / auto`
- `rag`
  - 从本地索引中召回规范条文
- `search`
  - 联网搜索规范更新、政策动态等信息
- `gate`
  - 对 RAG 结果做相关性、正文性、冲突性检查
- `synthesize`
  - 综合对话历史、RAG 结果和搜索结果生成最终回答

## 环境要求

- Python 3.10+
- 建议使用虚拟环境
- 如果要解析扫描版 PDF，需要额外的 OCR 相关依赖

部分依赖有额外系统要求：

- `faiss-cpu`
- `pdf2image`
  - 需要系统安装 Poppler
- `PaddleOCR / PaddlePaddle`
  - 安装较重，CPU 模式即可运行
- `magic-pdf[full]`
  - 用于表格较多的 PDF 解析

## 安装

```bash
cd /Users/wenjunjia/building-agent
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## 环境变量

在项目根目录创建 `.env`：

```env
DEEPSEEK_API_KEY=your_deepseek_key
ZHIPU_API_KEY=your_zhipu_key
TAVILY_API_KEY=your_tavily_key
```

说明：

- `DEEPSEEK_API_KEY`
  - 用于 Router 和最终答案生成
- `ZHIPU_API_KEY`
  - 用于文本向量化
- `TAVILY_API_KEY`
  - 用于联网搜索

默认模型配置见 [`config.py`](/Users/wenjunjia/building-agent/config.py)：

- LLM: `deepseek-chat`
- Embedding: `embedding-3`

## 数据入库

### 1. 准备文档

把规范 PDF 或 TXT 放到 `data/raw/` 下。

### 2. 执行入库

```bash
python ingest.py --domain fire --file data/raw/消防规范.pdf
python ingest.py --domain fire --file data/raw/扫描版规范.pdf --ocr
python ingest.py --domain structure --file data/raw/结构规范.pdf --mineru
python ingest.py --domain general --file data/raw/通用标准.txt
```

支持的 domain：

- `fire`
- `structure`
- `general`

入库结果会写到：

- `indexes/fire`
- `indexes/structure`
- `indexes/general`
- `indexes/global`

其中 `global` 会在入库时自动同步，用于兜底检索。

## 启动方式

### 启动 API 服务

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

接口启动后可访问：

- `GET /health`
- `POST /ask`
- `DELETE /session/{session_id}`
- `GET /session/{session_id}/history`

### 启动 CLI

```bash
python agent.py
```

CLI 中支持：

- 输入问题直接提问
- 输入 `clear` 清空当前会话
- 输入 `exit` 退出

### Docker

```bash
docker compose up --build
```

当前 `docker-compose.yml` 会挂载这些目录：

- `./indexes`
- `./data`
- `./eval`

## API 示例

### 健康检查

```bash
curl http://127.0.0.1:8000/health
```

### 提问

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "高层民用建筑内使用可燃气体燃料时应采用什么供气方式？",
    "session_id": "demo"
  }'
```

返回示例：

```json
{
  "answer": "......",
  "query": "高层民用建筑内使用可燃气体燃料时应采用什么供气方式？",
  "session_id": "demo",
  "turn": 1
}
```

### 查看会话历史

```bash
curl http://127.0.0.1:8000/session/demo/history
```

## 评测

项目自带评测脚本 [`eval/evaluate.py`](/Users/wenjunjia/building-agent/eval/evaluate.py)，覆盖三类测试：

- `rag_query`
  - 用 LLM-as-Judge 评估答案准确性
- `search_trigger`
  - 检查是否正确触发联网搜索
- `multi_turn`
  - 检查多轮历史是否保存，以及第 2 轮是否复用了第 1 轮上下文

示例：

```bash
python eval/evaluate.py --testset eval/testset.json --num 30
python eval/evaluate.py --testset eval/testset.json --type rag_query
python eval/evaluate.py --testset eval/testset.json --type search_trigger
```

## 解析策略说明

PDF 解析逻辑在 [`parser/pdf_parser.py`](/Users/wenjunjia/building-agent/parser/pdf_parser.py)：

- 普通可读 PDF
  - 默认用 `pypdf`
- 扫描版 PDF
  - 可用 `--ocr`
  - 当前实现优先尝试 `PaddleOCR`，失败时回退到 `Tesseract`
- 表格较多的 PDF
  - 可用 `--mineru`

注意：解析链路里存在一些平台相关配置，尤其是 OCR 和 Poppler/Tesseract 路径。如果你在新环境部署，通常需要先校正这些系统依赖。

## 当前已知限制

- 索引依赖本地预处理，未提供自动增量同步机制
- `SessionStore` 目前是内存实现，服务重启后历史会丢失
- 搜索与生成依赖外部 API Key
- OCR 相关依赖较重，不同平台可能需要单独处理系统路径
- 当前 Docker 文件只解决应用容器化，不等于已经覆盖完整 OCR 系统依赖

## 后续可扩展方向

- 增加 `.env.example`
- 增加索引构建脚本和数据目录约定说明
- 把会话历史持久化到 Redis 或数据库
- 为不同专业域增加更明确的 router 策略
- 增加引用条文的结构化返回，而不只是自然语言答案

