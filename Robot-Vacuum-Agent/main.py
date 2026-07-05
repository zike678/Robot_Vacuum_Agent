"""
RAG & Agent FastAPI 服务
提供 /chat、/ingest、/health 三个端点, JWT 鉴权
"""

import os
import sys
import uuid
import secrets
from datetime import datetime, timedelta

from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Request, Depends
from fastapi.security import OAuth2PasswordBearer
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List

from langchain_core.documents import Document

import yaml

sys.path.insert(0, os.path.dirname(__file__))

from agent.react_agent import ReactAgent
from rag.rag_service import RagSummarizeService
from rag.vector_store import VectorStoreService
from utils.file_handler import get_file_md5_hex, pdf_loader, txt_loader
from utils.logger_handler import logger
from utils.path_tool import get_abs_path
from utils.config_handler import chroma_conf

# --------------------------------------------------------------------------- #
# JWT 相关配置                                                               #
# --------------------------------------------------------------------------- #

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", secrets.token_urlsafe(32))
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 480  # token 默认过期时间 8 小时

# 简化版用户存储 (实际项目建议用数据库)
# { username: {"username": str, "hashed_password": str, "full_name": Optional[str]} }
fake_users_db = {
    "admin": {
        "username": "admin",
        "hashed_password": "admin123",  # 生产环境必须哈希存储 (bcrypt)
        "full_name": "Administrator",
    }
}

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/token")

# --------------------------------------------------------------------------- #
# Pydantic 模型                                                              #
# --------------------------------------------------------------------------- #


class Token(BaseModel):
    access_token: str
    token_type: str


class TokenData(BaseModel):
    username: Optional[str] = None


class ChatRequest(BaseModel):
    query: str
    session_id: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    version: str = "1.0.0"


# --------------------------------------------------------------------------- #
# JWT 辅助函数                                                               #
# --------------------------------------------------------------------------- #


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    to_encode = data.copy()
    expire = datetime.utcnow() + (
        expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    to_encode.update({"exp": expire})
    return _encode_jwt(to_encode)


def _encode_jwt(data: dict) -> str:
    """使用 PyJWT 编码 token (纯实现, 不依赖外部库)"""
    import json
    import base64
    import hmac

    header = (
        base64.urlsafe_b64encode(
            json.dumps({"alg": JWT_ALGORITHM, "typ": "JWT"}).encode()
        )
        .decode()
        .rstrip("=")
    )
    payload = base64.urlsafe_b64encode(json.dumps(data).encode()).decode().rstrip("=")
    signing_input = f"{header}.{payload}"
    signature = (
        base64.urlsafe_b64encode(
            hmac.new(
                JWT_SECRET_KEY.encode(),
                signing_input.encode(),
                __import__("hashlib").sha256,
            ).digest()
        )
        .decode()
        .rstrip("=")
    )
    return f"{header}.{payload}.{signature}"


def _decode_jwt(token: str) -> dict:
    """使用 PyJWT 解码 token"""
    import json
    import base64
    import hmac

    try:
        header_b64, payload_b64, sig_b64 = token.split(".")
        # padding
        header_b64 += "=" * (4 - len(header_b64) % 4)
        payload_b64 += "=" * (4 - len(payload_b64) % 4)
        sig_b64 += "=" * (4 - len(sig_b64) % 4)

        signing_input = f"{header_b64}.{payload_b64}"
        expected_sig = (
            base64.urlsafe_b64encode(
                hmac.new(
                    JWT_SECRET_KEY.encode(),
                    signing_input.encode(),
                    __import__("hashlib").sha256,
                ).digest()
            )
            .decode()
            .rstrip("=")
        )

        if sig_b64 != expected_sig:
            raise HTTPException(status_code=401, detail="Invalid signature")

        payload_data = json.loads(base64.urlsafe_b64decode(payload_b64))
        return payload_data
    except Exception as e:
        raise HTTPException(
            status_code=401, detail=f"Could not validate credentials: {str(e)}"
        )


def get_current_user(token: str = Depends(oauth2_scheme)):
    payload = _decode_jwt(token)
    username: str = payload.get("sub")
    if username is None:
        raise HTTPException(status_code=401, detail="Invalid token")
    user = fake_users_db.get(username)
    if user is None:
        raise HTTPException(status_code=401, detail="User not found")
    return user


# --------------------------------------------------------------------------- #
# 全局实例                                                                   #
# --------------------------------------------------------------------------- #

app = FastAPI(
    title="RAG & Agent API",
    description="基于 LangChain + LangGraph 的扫地机器人智能客服系统",
    version="1.0.0",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

agent_instance: Optional[ReactAgent] = None
rag_instance: Optional[RagSummarizeService] = None


@app.on_event("startup")
def on_startup():
    global agent_instance, rag_instance
    agent_instance = ReactAgent()
    rag_instance = RagSummarizeService()
    logger.info("RAG & Agent 服务启动完成")


# --------------------------------------------------------------------------- #
# Token 接口 (无需鉴权)                                                      #
# --------------------------------------------------------------------------- #


@app.post("/token", response_model=Token)
async def login(username: str = Form(...), password: str = Form(...)):
    user = fake_users_db.get(username)
    if not user or user["hashed_password"] != password:
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user["username"]}, expires_delta=access_token_expires
    )
    logger.info(f"[Auth] 用户 {username} 登录成功")
    return {"access_token": access_token, "token_type": "bearer"}


# --------------------------------------------------------------------------- #
# /health — 健康检查                                                         #
# --------------------------------------------------------------------------- #


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        timestamp=datetime.now().isoformat(),
    )


# --------------------------------------------------------------------------- #
# /chat — 对话接口 (需要鉴权)                                                #
# --------------------------------------------------------------------------- #


@app.post("/chat")
async def chat(
    request: ChatRequest,
    user: dict = Depends(get_current_user),
):
    """
    发送问题并获取流式回答
    :param request: { "query": "...", "session_id": "可选" }
    :return: 流式文本
    """
    if not agent_instance:
        raise HTTPException(status_code=503, detail="Agent 尚未初始化")

    session_id = request.session_id or f"user_{user['username']}_{uuid.uuid4().hex[:8]}"

    async def event_stream():
        yield f'data: {{"session_id": "{session_id}", "status": "streaming"}}\n\n'
        try:
            full_response = ""
            for chunk in agent_instance.execute_stream(request.query):
                full_response += chunk
                yield f"data: {chunk}\n\n"
            yield f'data: {{"status": "done", "session_id": "{session_id}"}}\n\n'
            logger.info(
                f"[Chat] session={session_id} | user={user['username']} | query={request.query[:50]}..."
            )
        except Exception as e:
            error_msg = f"处理请求时出错: {str(e)}"
            yield f'data: {{"error": "{error_msg}"}}\n\n'
            logger.error(f"[Chat] 错误: {e}", exc_info=True)

    from fastapi.responses import StreamingResponse

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# --------------------------------------------------------------------------- #
# /chat/rag — 纯 RAG 问答（不需要 Agent）                                    #
# --------------------------------------------------------------------------- #


class RagRequest(BaseModel):
    query: str


@app.post("/chat/rag")
async def chat_rag(
    request: RagRequest,
    user: dict = Depends(get_current_user),
):
    """
    通过 RAG 检索向量库后总结回复
    :param request: { "query": "..." }
    :return: JSON 格式的回复
    """
    if not rag_instance:
        raise HTTPException(status_code=503, detail="RAG 服务尚未初始化")

    try:
        answer = rag_instance.rag_summarize(request.query)
        return {
            "query": request.query,
            "answer": answer,
            "timestamp": datetime.now().isoformat(),
        }
    except Exception as e:
        logger.error(f"[RAG] 错误: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# --------------------------------------------------------------------------- #
# /ingest — 知识库文档上传（需要鉴权）                                       #
# --------------------------------------------------------------------------- #


@app.post("/ingest")
async def ingest_file(
    file: UploadFile = File(...),
    user: dict = Depends(get_current_user),
):
    """
    上传文件到知识库 (支持 .txt / .pdf)
    :param file: 上传的文件
    :return: 处理结果
    """
    if not rag_instance:
        raise HTTPException(status_code=503, detail="RAG 服务尚未初始化")

    # 校验文件类型
    allowed_types = tuple(
        chroma_conf.get("allowed_knowledge_file_type", ["txt", "pdf"])
    )
    if not file.filename.endswith(allowed_types):
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型,仅支持: {', '.join(allowed_types)}",
        )

    # 保存临时文件
    temp_dir = get_abs_path("upload_tmp")
    os.makedirs(temp_dir, exist_ok=True)
    temp_path = os.path.join(temp_dir, f"{uuid.uuid4().hex}_{file.filename}")

    try:
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)

        # 加载文档
        documents: List[Document] = []
        if file.filename.endswith("txt"):
            documents = txt_loader(temp_path)
        elif file.filename.endswith("pdf"):
            documents = pdf_loader(temp_path)

        if not documents:
            raise HTTPException(status_code=400, detail="文件中没有有效内容")

        # 计算 md5 去重
        md5_hex = get_file_md5_hex(temp_path)
        md5_store_path = get_abs_path(chroma_conf.get("md5_hex_store", "md5.txt"))
        already_indexed = False

        if os.path.exists(md5_store_path):
            with open(md5_store_path, "r", encoding="utf-8") as f:
                for line in f.readlines():
                    if line.strip() == md5_hex:
                        already_indexed = True
                        break

        if already_indexed:
            logger.info(f"[Ingest] {file.filename} 已存在于知识库,跳过")
            return {
                "filename": file.filename,
                "status": "skipped",
                "message": "内容已存在于知识库中",
                "md5": md5_hex,
            }

        # 使用分割器分割文本
        vector_svc = VectorStoreService()
        split_docs = vector_svc.spliter.split_documents(documents)

        if not split_docs:
            raise HTTPException(status_code=400, detail="分片后没有有效内容")

        # 写入向量库
        metadata = {
            "source": file.filename,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operator": user["username"],
        }
        for doc in split_docs:
            doc.metadata.update(metadata)

        rag_instance.ingest_documents(split_docs, metadata)

        # 记录 md5
        with open(md5_store_path, "a", encoding="utf-8") as f:
            f.write(md5_hex + "\n")

        logger.info(f"[Ingest] {file.filename} 入库成功,共 {len(split_docs)} 个分片")
        return {
            "filename": file.filename,
            "status": "success",
            "chunks": len(split_docs),
            "md5": md5_hex,
            "timestamp": datetime.now().isoformat(),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[Ingest] 错误: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"入库失败: {str(e)}")
    finally:
        # 清理临时文件
        if os.path.exists(temp_path):
            os.remove(temp_path)


# --------------------------------------------------------------------------- #
# /ingest/batch — 批量导入数据文件夹                                         #
# --------------------------------------------------------------------------- #


@app.post("/ingest/batch")
async def ingest_batch(user: dict = Depends(get_current_user)):
    """
    扫描 data 目录,自动导入所有未索引的文件
    """
    if not rag_instance:
        raise HTTPException(status_code=503, detail="RAG 服务尚未初始化")

    try:
        vector_svc = VectorStoreService()
        vector_svc.load_document()
        logger.info(f"[Ingest Batch] 批量导入完成,操作人: {user['username']}")
        return {"status": "success", "message": "批量导入完成"}
    except Exception as e:
        logger.error(f"[Ingest Batch] 错误: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"批量导入失败: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
