import {
  AlertTriangle,
  CheckCircle2,
  Database,
  FileText,
  Loader2,
  RefreshCw,
  RotateCcw,
  Send,
  Trash2,
  Upload
} from "lucide-react";
import { FormEvent, useEffect, useMemo, useRef, useState } from "react";

import {
  deleteDocument,
  listDocuments,
  queryKnowledgeBase,
  reindexDocument,
  uploadDocument
} from "./api";
import type { ChatMessage, DocumentRecord } from "./types";

const ACCEPTED_FILES = [
  ".pdf",
  ".doc",
  ".docx",
  ".ppt",
  ".pptx",
  ".xls",
  ".xlsx",
  ".md",
  ".markdown",
  ".txt",
  ".csv",
  ".html",
  ".htm",
  ".json",
  ".yaml",
  ".yml"
].join(",");

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function statusLabel(status: string): string {
  const labels: Record<string, string> = {
    uploaded: "已上传",
    parsing: "解析中",
    indexing: "入库中",
    indexed: "已索引",
    failed: "失败"
  };
  return labels[status] ?? status;
}

function StatusIcon({ status }: { status: string }) {
  if (status === "indexed") return <CheckCircle2 size={16} />;
  if (status === "failed") return <AlertTriangle size={16} />;
  return <Loader2 size={16} className="spin" />;
}

function App() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState(6);
  const [retrievalMode, setRetrievalMode] = useState<"hybrid" | "vector" | "keyword">(
    "hybrid"
  );
  const [isUploading, setIsUploading] = useState(false);
  const [isAsking, setIsAsking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const indexedCount = useMemo(
    () => documents.filter((document) => document.status === "indexed").length,
    [documents]
  );

  async function refreshDocuments() {
    const nextDocuments = await listDocuments();
    setDocuments(nextDocuments);
  }

  useEffect(() => {
    refreshDocuments().catch((err: Error) => setError(err.message));
  }, []);

  async function handleUpload(files: FileList | null) {
    if (!files?.length) return;
    setIsUploading(true);
    setError(null);
    try {
      for (const file of Array.from(files)) {
        await uploadDocument(file);
      }
      await refreshDocuments();
    } catch (err) {
      setError(err instanceof Error ? err.message : "上传失败");
    } finally {
      setIsUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  async function handleDelete(document: DocumentRecord) {
    setError(null);
    try {
      await deleteDocument(document.id);
      setSelectedIds((current) => current.filter((id) => id !== document.id));
      await refreshDocuments();
    } catch (err) {
      setError(err instanceof Error ? err.message : "删除失败");
    }
  }

  async function handleReindex(document: DocumentRecord) {
    setError(null);
    try {
      await reindexDocument(document.id);
      await refreshDocuments();
    } catch (err) {
      setError(err instanceof Error ? err.message : "重建索引失败");
    }
  }

  function toggleDocument(documentId: string) {
    setSelectedIds((current) =>
      current.includes(documentId)
        ? current.filter((id) => id !== documentId)
        : [...current, documentId]
    );
  }

  async function handleAsk(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || isAsking) return;

    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: trimmed
    };
    setMessages((current) => [...current, userMessage]);
    setQuestion("");
    setIsAsking(true);
    setError(null);

    try {
      const response = await queryKnowledgeBase({
        question: trimmed,
        document_ids: selectedIds.length ? selectedIds : undefined,
        top_k: topK,
        retrieval_mode: retrievalMode
      });
      setMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: response.answer,
          sources: response.sources
        }
      ]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "查询失败");
    } finally {
      setIsAsking(false);
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <Database size={22} />
          </div>
          <div className="brand-copy">
            <h1>Knowledge RAG</h1>
            <span>{documents.length} 个文档</span>
          </div>
        </div>

        <input
          ref={fileInputRef}
          className="sr-only"
          type="file"
          multiple
          accept={ACCEPTED_FILES}
          onChange={(event) => handleUpload(event.target.files)}
        />
        <button
          className="primary-button"
          type="button"
          onClick={() => fileInputRef.current?.click()}
          disabled={isUploading}
        >
          {isUploading ? <Loader2 size={18} className="spin" /> : <Upload size={18} />}
          <span>{isUploading ? "处理中" : "上传文档"}</span>
        </button>

        <div className="stat-strip">
          <div>
            <span className="stat-value">{indexedCount}</span>
            <span className="stat-label">已索引</span>
          </div>
          <div>
            <span className="stat-value">{documents.length - indexedCount}</span>
            <span className="stat-label">待处理</span>
          </div>
        </div>

        <div className="side-header">
          <span>文档</span>
          <button className="icon-button" type="button" title="刷新" onClick={refreshDocuments}>
            <RefreshCw size={16} />
          </button>
        </div>

        <div className="document-list">
          {documents.map((document) => (
            <article
              key={document.id}
              className={`document-item ${selectedIds.includes(document.id) ? "selected" : ""}`}
            >
              <button
                className="document-main"
                type="button"
                onClick={() => toggleDocument(document.id)}
              >
                <FileText size={18} />
                <span className="document-copy">
                  <strong>{document.filename}</strong>
                  <span>
                    {document.file_type.toUpperCase()} · {formatBytes(document.size_bytes)} ·{" "}
                    {document.chunk_count} 片
                  </span>
                </span>
              </button>
              <div className={`status-badge ${document.status}`}>
                <StatusIcon status={document.status} />
                <span>{statusLabel(document.status)}</span>
              </div>
              <div className="document-actions">
                <button
                  className="icon-button"
                  type="button"
                  title="重建索引"
                  onClick={() => handleReindex(document)}
                >
                  <RotateCcw size={15} />
                </button>
                <button
                  className="icon-button danger"
                  type="button"
                  title="删除"
                  onClick={() => handleDelete(document)}
                >
                  <Trash2 size={15} />
                </button>
              </div>
              {document.error_message ? (
                <p className="document-error">{document.error_message}</p>
              ) : null}
            </article>
          ))}
        </div>
      </aside>

      <main className="workspace">
        <header className="topbar">
          <div>
            <span className="eyebrow">Personal Knowledge Base</span>
            <h2>问答工作台</h2>
          </div>
          <div className="query-options">
            <label>
              Top K
              <input
                type="number"
                min={1}
                max={20}
                value={topK}
                onChange={(event) => setTopK(Number(event.target.value))}
              />
            </label>
            <label>
              检索
              <select
                value={retrievalMode}
                onChange={(event) =>
                  setRetrievalMode(event.target.value as "hybrid" | "vector" | "keyword")
                }
              >
                <option value="hybrid">混合</option>
                <option value="vector">向量</option>
                <option value="keyword">关键词</option>
              </select>
            </label>
            <span className="scope-pill">
              {selectedIds.length ? `限定 ${selectedIds.length} 个文档` : "全部文档"}
            </span>
          </div>
        </header>

        {error ? (
          <div className="error-banner">
            <AlertTriangle size={17} />
            <span>{error}</span>
          </div>
        ) : null}

        <section className="chat-panel">
          <div className="message-list">
            {messages.length === 0 ? (
              <div className="empty-state">
                <Database size={30} />
                <strong>暂无问答</strong>
              </div>
            ) : (
              messages.map((message) => (
                <article key={message.id} className={`message ${message.role}`}>
                  <div className="message-content">{message.content}</div>
                  {message.sources?.length ? (
                    <div className="source-list">
                      {message.sources.map((source) => (
                        <details key={source.chunk_id} className="source-item">
                          <summary>
                            <span>{source.filename}</span>
                            <span>#{source.chunk_index + 1}</span>
                          </summary>
                          <p>{source.content}</p>
                        </details>
                      ))}
                    </div>
                  ) : null}
                </article>
              ))
            )}
            {isAsking ? (
              <article className="message assistant pending">
                <Loader2 size={18} className="spin" />
                <span>生成中</span>
              </article>
            ) : null}
          </div>

          <form className="question-bar" onSubmit={handleAsk}>
            <input
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder="输入问题"
            />
            <button className="send-button" type="submit" disabled={!question.trim() || isAsking}>
              <Send size={18} />
              <span>发送</span>
            </button>
          </form>
        </section>
      </main>
    </div>
  );
}

export default App;
