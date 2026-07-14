# Robot Vacuum Agent - 扫地机器人智能客服系统

> 基于 LangChain + LangGraph 的扫地机器人智能客服系统，封装为 RESTful API 与 Streamlit 前端双入口。

**GitHub 仓库**: https://github.com/zike678/Robot_Vacuum_Agent

---

## 1. 架构说明

### 1.1 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                        用户接入层                              │
│  ┌──────────────┐          ┌──────────────────────────┐    │
│  │ Streamlit UI │          │   FastAPI REST API       │    │
│  │  (app.py)    │          │    (main.py)             │    │
│  └──────┬───────┘          └───────────┬──────────────┘    │
└─────────┼──────────────────────────────┼───────────────────┘
          │                              │
          ▼                              ▼
┌─────────────────────────────────────────────────────┐
│                  Agent 编排层 (LangGraph)             │
│  ┌──────────────────────────────────────────────┐   │
│  │            ReAct Agent (react_agent.py)       │   │
│  │  - 推理规划 (Reasoning)                       │   │
│  │  - 工具调用 (Acting)                          │   │
│  │  - 多轮迭代循环                               │   │
│  └──────────────────┬───────────────────────────┘   │
└─────────────────────┼───────────────────────────────┘
                      │
          ┌───────────┼───────────┐
          ▼           ▼           ▼
     ┌─────────┐ ┌─────────┐ ┌─────────┐
     │ 工具集   │ │ RAG 服务 │ │ 模型层  │
     │ (tools) │ │ (rag)   │ │ (model) │
     └────┬────┘ └────┬────┘ └────┬────┘
          │           │           │
          ▼           ▼           ▼
     ┌─────────┐ ┌─────────┐ ┌─────────┐
     │ 天气API │ │ChromaDB │ │ LLM API │
     │ 定位API │ │向量数据库│ │ 工厂模式 │
     │ 报告生成│ │         │ │         │
     └─────────┘ └─────────┘ └─────────┘
```

### 1.2 核心模块说明

| 模块 | 文件路径 | 职责 |
|------|---------|------|
| **API 入口** | `main.py` | FastAPI 服务启动、路由定义、JWT 鉴权 |
| **前端入口** | `app.py` | Streamlit 交互式界面 |
| **智能体** | `agent/react_agent.py` | ReAct 模式 Agent 实现，基于 LangGraph |
| **工具集** | `agent/tools/` | 业务工具定义（天气、定位、RAG、报告等） |
| **RAG 服务** | `rag/rag_service.py` | 检索增强生成服务 |
| **向量存储** | `rag/vector_store.py` | ChromaDB 向量数据库封装 |
| **模型工厂** | `model/factory.py` | LLM 模型统一创建接口 |
| **配置管理** | `config/` | YAML 配置文件（rag.yml、chroma.yml、agent.yml） |
| **提示词管理** | `prompts/` | 系统提示词、RAG 提示词、报告提示词 |
| **工具函数** | `utils/` | 配置加载、提示词加载、文件处理、日志等 |

### 1.3 技术栈

- **Web 框架**: FastAPI + Uvicorn (高性能 ASGI)
- **Agent 框架**: LangChain + LangGraph (ReAct 模式)
- **向量数据库**: ChromaDB (轻量级本地向量库)
- **鉴权方案**: PyJWT (Bearer Token 认证)
- **前端界面**: Streamlit (快速原型)
- **配置管理**: PyYAML

---

## 2. 关键 Prompt 与 Vibe 思路

### 2.1 系统主提示词 (main_prompt.txt)

**核心设计思路**:
- **角色定位**: 专业的扫地机器人客服专家，具备产品知识库和用户服务意识
- **语气风格**: 友好、专业、耐心，使用"小智"作为自称
- **能力边界**: 明确告知用户可以做什么（故障排查、使用指导、天气建议等）
- **工具使用引导**: 鼓励 Agent 主动调用工具获取准确信息，而非凭空回答

**Vibe 关键词**: `专业客服` `耐心解答` `主动服务` `技术专家`

### 2.2 RAG 总结提示词 (rag_summarize.txt)

**核心设计思路**:
- **基于上下文回答**: 严格要求基于检索到的文档内容作答，不编造信息
- **引用标注**: 答案中需要标注信息来源，增强可信度
- **结构化输出**: 分点说明，便于用户快速理解
- **兜底机制**: 当知识库中没有相关信息时，诚实告知并给出建议

**Vibe 关键词**: `准确可靠` `有据可依` `清晰易懂` `诚实透明`

### 2.3 报告生成提示词 (report_prompt.txt)

**核心设计思路**:
- **数据驱动**: 基于用户使用数据生成个性化报告
- **多维度分析**: 清洁时长、覆盖率、故障统计、建议优化等维度
- **可视化思维**: 虽然是文本，但组织成类似可视化报告的结构
- **行动建议**: 不仅展示数据，更给出可操作的优化建议

**Vibe 关键词**: `数据洞察` `个性化` `可执行` `专业分析`

### 2.4 Prompt 设计原则

1. **角色一致性**: 所有提示词保持"专业客服"的人设统一
2. **工具优先**: 鼓励 Agent 调用工具获取真实数据，减少幻觉
3. **用户体验**: 回答结构清晰、重点突出、易于理解
4. **安全边界**: 明确哪些问题可以回答，哪些需要转人工

---

## 3. AI 调用逻辑

### 3.1 ReAct Agent 工作流

```
用户提问
    │
    ▼
┌─────────────────┐
│  思考 (Thought) │ ←──────────┐
│  - 分析问题      │            │
│  - 制定策略      │            │
└────────┬────────┘            │
         │                     │
         ▼                     │
┌─────────────────┐            │
│  行动 (Action)  │            │
│  - 选择工具      │            │
│  - 生成参数      │            │
└────────┬────────┘            │
         │                     │
         ▼                     │
┌─────────────────┐            │
│  观察 (Observation) │        │
│  - 执行工具      │            │
│  - 获取结果      │            │
└────────┬────────┘            │
         │                     │
         └─────────────────────┘
         │  足够回答？
         ▼
┌─────────────────┐
│  最终回答 (Answer) │
└─────────────────┘
```

### 3.2 流式输出 (Streaming)

**实现方式**:
- **FastAPI 端**: 使用 Server-Sent Events (SSE) 实现流式响应
- **Streamlit 端**: 使用 `write_stream()` 逐字符渲染
- **Agent 层**: 基于 LangChain 的 streaming 回调机制

**调用流程**:
```python
# 流式调用示例
res_stream = agent.execute_stream(query)
for chunk in res_stream:
    # 逐块输出
    yield chunk
```

### 3.3 工具调用 (Function Calling / Tool Use)

**已实现工具列表**:

| 工具名称 | 功能说明 | 调用方式 |
|---------|---------|---------|
| `rag_summarize` | 从向量库检索扫地机器人相关资料 | 向量相似度检索 + LLM 总结 |
| `get_weather` | 获取指定城市天气 | 第三方天气 API |
| `get_user_location` | 获取用户所在城市 | IP 定位 / 用户输入 |
| `get_user_id` | 获取当前用户 ID | 会话上下文 |
| `get_current_month` | 获取当前月份 | 系统时间 |
| `fetch_external_data` | 获取用户指定月份的使用记录 | 模拟数据接口 |
| `file_context_for_report` | 触发报告生成上下文注入 | 上下文管理 |

**工具选择逻辑**:
- Agent 通过 ReAct 推理自主决定调用哪个工具
- 支持多工具串行调用（如先定位再查天气）
- 工具结果作为观察值反馈给 Agent 继续推理

### 3.4 RAG 检索增强生成

**两阶段检索**:
1. **向量检索**: ChromaDB 余弦相似度检索 Top-K 文档块
2. **重排序**: LLM 根据相关性对检索结果进行排序和筛选

**生成策略**:
- 基于检索到的上下文生成答案
- 严格遵循"不知道就说不知道"原则
- 支持引用来源标注

---

## 4. 部署步骤说明

### 4.1 环境要求

- Python 3.10+
- 内存: 建议 4GB 以上
- 磁盘: 建议 10GB 以上（向量数据库存储空间）

### 4.2 本地部署

#### 步骤 1: 克隆仓库

```bash
git clone https://github.com/zike678/Robot_Vacuum_Agent.git
cd Robot_Vacuum_Agent/Robot-Vacuum-Agent
```

#### 步骤 2: 安装依赖

```bash
pip install -r requirements.txt
```

#### 步骤 3: 配置环境变量

```bash
# 创建 .env 文件
cat > .env << EOF
# LLM API 配置
OPENAI_API_KEY=your_openai_api_key
LLM_MODEL=gpt-3.5-turbo

# JWT 配置（生产环境务必修改）
JWT_SECRET_KEY=your-secret-key-here

# 向量数据库配置
CHROMA_PERSIST_DIR=./chroma_db
EOF
```

#### 步骤 4: 启动服务

**方式一: FastAPI 服务（推荐生产环境）**

```bash
python main.py
```

服务启动后访问: `http://localhost:8000/docs` 查看 API 文档

**方式二: Streamlit 前端（适合演示）**

```bash
streamlit run app.py
```

#### 步骤 5: 导入知识库

```bash
# 批量导入 data 目录下的文件
curl -X POST "http://localhost:8000/ingest/batch" \
  -H "Authorization: Bearer <your_token>"
```

### 4.3 生产环境部署（含 DNS/HTTPS）

#### 方案一: Docker + Nginx 反向代理

##### 4.3.1 准备 Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

##### 4.3.2 构建并运行容器

```bash
# 构建镜像
docker build -t robot-vacuum-agent .

# 运行容器
docker run -d \
  --name robot-vacuum-agent \
  -p 8000:8000 \
  -v $(pwd)/chroma_db:/app/chroma_db \
  -v $(pwd)/data:/app/data \
  -e OPENAI_API_KEY=your_key \
  -e JWT_SECRET_KEY=your_secret \
  robot-vacuum-agent
```

##### 4.3.3 DNS 配置

1. 在域名服务商处添加 A 记录，指向服务器 IP
   - 例如: `agent.yourdomain.com` → `123.45.67.89`

2. 等待 DNS 生效（通常几分钟到几小时）

##### 4.3.4 Nginx 反向代理配置

```nginx
server {
    listen 80;
    server_name agent.yourdomain.com;

    # 重定向到 HTTPS
    return 301 https://$server_name$request_uri;
}

server {
    listen 443 ssl http2;
    server_name agent.yourdomain.com;

    # SSL 证书路径（使用 Let's Encrypt）
    ssl_certificate /etc/letsencrypt/live/agent.yourdomain.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/agent.yourdomain.com/privkey.pem;

    # SSL 安全配置
    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_ciphers HIGH:!aNULL:!MD5;
    ssl_prefer_server_ciphers on;

    # 客户端请求体大小限制（文件上传）
    client_max_body_size 50M;

    # SSE 流式输出支持
    proxy_buffering off;
    proxy_cache off;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # SSE 相关配置
        proxy_set_header Connection '';
        proxy_http_version 1.1;
        chunked_transfer_encoding off;
    }
}
```

##### 4.3.5 HTTPS 证书配置（Let's Encrypt）

```bash
# 安装 certbot
sudo apt install certbot python3-certbot-nginx

# 获取证书
sudo certbot --nginx -d agent.yourdomain.com

# 自动续期（certbot 会自动配置 cron）
sudo certbot renew --dry-run
```

#### 方案二: 云服务部署（推荐）

**阿里云 / 腾讯云 / AWS 等**:

1. 创建 ECS / EC2 实例
2. 配置安全组，开放 80、443 端口
3. 按照上述 Docker + Nginx 方案部署
4. 配置负载均衡（可选，高可用场景）

### 4.4 系统服务配置（Systemd）

```ini
# /etc/systemd/system/robot-vacuum-agent.service
[Unit]
Description=Robot Vacuum Agent Service
After=network.target

[Service]
Type=simple
User=www-data
WorkingDirectory=/opt/robot-vacuum-agent
Environment="OPENAI_API_KEY=your_key"
Environment="JWT_SECRET_KEY=your_secret"
ExecStart=/usr/bin/uvicorn main:app --host 127.0.0.1 --port 8000
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```bash
# 启用并启动服务
sudo systemctl enable robot-vacuum-agent
sudo systemctl start robot-vacuum-agent

# 查看状态
sudo systemctl status robot-vacuum-agent
```

### 4.5 验证部署

```bash
# 健康检查
curl https://agent.yourdomain.com/health

# 获取 Token
curl -X POST "https://agent.yourdomain.com/token" \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "username=admin&password=admin123"

# 测试对话
curl -X POST "https://agent.yourdomain.com/chat/rag" \
  -H "Authorization: Bearer <your_token>" \
  -H "Content-Type: application/json" \
  -d '{"query": "扫地机器人如何清理滤网？"}'
```

---

## 5. API 接口速览

| 接口 | 方法 | 说明 | 鉴权 |
|------|------|------|------|
| `/token` | POST | 获取 JWT Token | 否 |
| `/health` | GET | 健康检查 | 是 |
| `/chat` | POST | 智能体对话（流式） | 是 |
| `/chat/rag` | POST | 纯 RAG 问答 | 是 |
| `/ingest` | POST | 上传文件到知识库 | 是 |
| `/ingest/batch` | POST | 批量导入知识库 | 是 |

---

## 6. 常见问题

**Q: 如何修改默认管理员密码？**
A: 在 `main.py` 中修改用户验证逻辑，建议生产环境使用数据库存储用户信息并采用 bcrypt 加密。

**Q: 向量数据库数据如何备份？**
A: 直接备份 `chroma_db` 目录即可，ChromaDB 采用文件系统持久化。

**Q: 支持哪些文件格式导入知识库？**
A: 当前支持 .txt 和 .pdf 格式，可通过扩展 `file_handler.py` 支持更多格式。

---

## License

MIT License
