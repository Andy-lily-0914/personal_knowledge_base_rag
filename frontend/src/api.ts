import type { DocumentRecord, QueryResponse } from "./types";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}/api${path}`, options);
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    const detail = error?.detail ?? response.statusText;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return response.json() as Promise<T>;
}

export function listDocuments(): Promise<DocumentRecord[]> {
  return request<DocumentRecord[]>("/documents");
}

export function uploadDocument(file: File): Promise<DocumentRecord> {
  const form = new FormData();
  form.append("file", file);
  return request<DocumentRecord>("/documents/upload", {
    method: "POST",
    body: form
  });
}

export function deleteDocument(documentId: string): Promise<{ ok: boolean }> {
  return request<{ ok: boolean }>(`/documents/${documentId}`, {
    method: "DELETE"
  });
}

export function reindexDocument(documentId: string): Promise<DocumentRecord> {
  return request<DocumentRecord>(`/documents/${documentId}/reindex`, {
    method: "POST"
  });
}

export function queryKnowledgeBase(payload: {
  question: string;
  document_ids?: string[];
  top_k: number;
  retrieval_mode?: "hybrid" | "vector" | "keyword";
}): Promise<QueryResponse> {
  return request<QueryResponse>("/query", {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify(payload)
  });
}
