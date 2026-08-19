export type DocumentRecord = {
  id: string;
  filename: string;
  stored_filename: string;
  file_type: string;
  file_path: string;
  size_bytes: number;
  status: "uploaded" | "parsing" | "indexing" | "indexed" | "failed" | string;
  chunk_count: number;
  error_message?: string | null;
  created_at: string;
  updated_at: string;
};

export type SourceChunk = {
  chunk_id: string;
  document_id: string;
  filename: string;
  chunk_index: number;
  content: string;
  score?: number | null;
  metadata: Record<string, unknown>;
};

export type QueryResponse = {
  answer: string;
  sources: SourceChunk[];
  used_llm_provider: string;
  used_embedding_provider: string;
  retrieval_mode: "hybrid" | "vector" | "keyword" | string;
};

export type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: SourceChunk[];
};
