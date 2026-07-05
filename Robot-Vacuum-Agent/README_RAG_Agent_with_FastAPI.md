# RAG & Agent FastAPI 服务

基于 LangChain + LangGraph 的扫地机器人智能客服系统，封装为 RESTful API。

## 技术栈

- **FastAPI** — 高性能 Web 框架
- **LangChain** — LLM 应用开发框架
- **LangGraph** — Agent 智能体编排
- **ChromaDB** — 向量数据库
- **PyJWT** — JWT 鉴权
- **Uvicorn** — ASGI 服务器

## 项目结构

```
Agent项目/
├── main.py                  # FastAPI 主入口 (新增)
├── requirements.txt          # Python 依赖 (新增)
├── app.py                    # 原 Streamlit 前端入口 (保留)
├── agent/
│   ├── react_agent.py        # ReAct 智能体
│   └── tools/
│       ├── agent_tools.py    # 工具定义
│       └── middleware.py     # 中间件
├── rag/
│   ├── rag_service.py        # RAG 总结服务
│   └── vector_store.py       # 向量存储服务
├── model/
│   └── factory.py            # 模型工厂
├── utils/
│   ├── config_handler.py     # 配置加载
│   ├── prompt_loader.py      # 提示词加载
│   ├── file_handler.py       # 文件处理
│   ├── logger_handler.py     # 日志工具
│   └── path_tool.py          # 路径工具
├── config/
│   ├── rag.yml               # RAG 配置
│   ├── chroma.yml            # Chroma 配置
│   ├── prompts.yml           # 提示词路径配置
│   └── agent.yml             # Agent 配置
├── prompts/
│   ├── main_prompt.txt       # 系统提示词
│   ├── rag_summarize.txt     # RAG 总结提示词
│   └── report_prompt.txt     # 报告生成提示词
├── data/                     # 知识库数据目录
└── chroma_db/               # 向量数据库持久化目录
```

## 快速启动

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动服务

```bash
cd "Agent项目"
python main.py
```

服务默认运行在 `http://0.0.0.0:8000`

### 3. 访问 API 文档

浏览器打开：`http://localhost:8000/docs`

## API 接口说明

### 认证接口 (无需鉴权)

#### POST /token — 获取 JWT Token

```bash
curl -X POST "http://localhost:8000/token" \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "username=admin&password=admin123"
```

响应：

```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "token_type": "bearer"
}
```

### 需要鉴权的接口

所有需要鉴权的接口，请求时需在 Header 中携带 Token：

```
Authorization: Bearer <access_token>
```

#### GET /health — 健康检查

```bash
curl -H "Authorization: Bearer <token>" \
  "http://localhost:8000/health"
```

响应：

```json
{
  "status": "ok",
  "timestamp": "2025-05-10T15:30:00.123456",
  "version": "1.0.0"
}
```

#### POST /chat — 智能体对话 (流式输出)

发送问题，Agent 自动调用工具（天气查询、用户定位、RAG 检索、报告生成等）回答。

```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"query": "我所在城市天气如何？适合使用扫地机器人吗？", "session_id": "user_001"}'
```

响应：Server-Sent Events (SSE) 流式输出

#### POST /chat/rag — 纯 RAG 检索问答

仅通过向量库检索参考资料后总结回复，不调用 Agent 工具。

```bash
curl -X POST "http://localhost:8000/chat/rag" \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"query": "扫地机器人如何清理滤网？"}'
```

响应：

```json
{
  "query": "扫地机器人如何清理滤网？",
  "answer": "建议每周清理一次滤网...",
  "timestamp": "2025-05-10T15:30:00.123456"
}
```

#### POST /ingest — 上传文件到知识库

上传 `.txt` 或 `.pdf` 文件，自动分割、向量化并存入知识库。

```bash
curl -X POST "http://localhost:8000/ingest" \
  -H "Authorization: Bearer <token>" \
  -F "file=@故障排除.txt"
```

响应：

```json
{
  "filename": "故障排除.txt",
  "status": "success",
  "chunks": 45,
  "md5": "a1b2c3d4e5f6...",
  "timestamp": "2025-05-10T15:30:00.123456"
}
```

#### POST /ingest/batch — 批量导入知识库

扫描 `data` 目录，自动导入所有未索引的文件。

```bash
curl -X POST "http://localhost:8000/ingest/batch" \
  -H "Authorization: Bearer <token>"
```

## 配置说明

### JWT 密钥

通过环境变量设置 JWT 密钥（推荐生产环境使用）：

```bash
export JWT_SECRET_KEY="your-secret-key-here"
```

不设置时系统自动生成一个随机密钥（每次重启会变化）。

### 默认用户

| 用户名 | 密码 | 角色 |
|--------|------|------|
| admin | admin123 | 管理员 |

> **安全提醒**：生产环境请修改默认密码并使用密码哈希存储（如 bcrypt）。

### Agent 工具列表

| 工具名 | 描述 |
|--------|------|
| rag_summarize | 从向量库检索扫地机器人相关资料 |
| get_weather | 获取指定城市天气 |
| get_user_location | 获取用户所在城市 |
| get_user_id | 获取当前用户 ID |
| get_current_month | 获取当前月份 |
| fetch_external_data | 获取用户指定月份的使用记录 |
| file_context_for_report | 触发报告生成上下文注入 |

## Python 依赖

详见 `requirements.txt`，核心依赖版本：

- fastapi >= 0.115.0
- uvicorn[standard] >= 0.34.0
- langchain >= 0.3.0
- langgraph >= 0.2.0
- langchain-chroma >= 0.2.0
- pydantic >= 2.10.0
- PyYAML >= 6.0
