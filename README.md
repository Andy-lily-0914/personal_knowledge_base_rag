# Personal Knowledge RAG

一个个人知识库 RAG MVP，包含文件上传、解析、分片、混合检索、LLM 问答和引用来源展示。

## 架构

```text
frontend/  Vite + React
backend/   FastAPI + LangChain + Chroma + SQLite
```

后端主链路：

```text
上传文件 -> 解析器注册表 -> 文本分片 -> SQLite FTS5 + Embedding -> Chroma
-> 混合检索 -> LLM -> 答案与引用
```

检索默认使用混合检索：SQLite FTS5 负责关键词/BM25，Chroma 负责向量检索，结果通过 RRF 融合。

可以通过 `retrieval_mode` 选择单独的检索方式：

```json
{
  "question": "这份文档主要讲了什么？",
  "top_k": 6,
  "retrieval_mode": "hybrid"
}
```

可选值为 `hybrid`、`vector`、`keyword`。默认值可通过 `RAG_RETRIEVAL_MODE` 配置。

## 支持格式

基础文本格式：

```text
txt, md, markdown, mdx, csv, json, yaml, yml, log
```

通过 Unstructured 解析：

```text
pdf, doc, docx, ppt, pptx, xls, xlsx, html, htm, eml
```

## 后端启动

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --port 8000
```

默认配置可以无密钥跑通：

```text
RAG_EMBEDDING_PROVIDER=hash
RAG_LLM_PROVIDER=mock
```

这两个默认值适合本地验证流程。真实效果建议配置 OpenAI-compatible embedding 和 chat，或切到 Ollama/HuggingFace。

### OpenAI-compatible 配置

```env
RAG_EMBEDDING_PROVIDER=openai
RAG_LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=
RAG_OPENAI_EMBEDDING_MODEL=text-embedding-3-small
RAG_OPENAI_CHAT_MODEL=gpt-4o-mini
```

### Ollama 配置

```env
RAG_LLM_PROVIDER=ollama
RAG_OLLAMA_BASE_URL=http://localhost:11434
RAG_OLLAMA_MODEL=qwen2.5:7b
```

## 前端启动

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

默认前端地址：

```text
http://localhost:5173
```

默认后端地址：

```text
http://localhost:8000
```

## API

```text
GET    /api/health
POST   /api/documents/upload
GET    /api/documents
GET    /api/documents/{document_id}
POST   /api/documents/{document_id}/reindex
DELETE /api/documents/{document_id}
POST   /api/query
GET    /api/query/history
```

查询请求：

```json
{
  "question": "这份文档主要讲了什么？",
  "document_ids": ["optional-document-id"],
  "top_k": 6
}
```

## 后续扩展点

```text
后台任务队列：把上传后的同步索引改成 Celery/RQ/Arq
向量库：把 VectorStoreService 替换为 Qdrant 或 Milvus
检索质量：加入 bge-reranker 和检索评测集
解析策略：针对 Markdown、Excel、代码文件做结构化分片
权限：增加用户、空间、文件夹、文档级过滤
```
