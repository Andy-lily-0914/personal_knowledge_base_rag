from __future__ import annotations

import logging
from typing import Dict, List, Optional

import httpx

from app.core.config import Settings, get_settings
from app.core.logging import compact


SYSTEM_PROMPT = """你是个人知识库问答助手。
只能根据给定的知识库上下文回答。
如果上下文不足以确定答案，请直接说明无法从知识库中确定。
回答要简洁，并尽量指出依据来自哪些文件。"""
logger = logging.getLogger("app.services.llm")


class LLMService:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    @property
    def provider_name(self) -> str:
        return self.settings.llm_provider

    def answer(self, question: str, contexts: List[Dict[str, str]]) -> str:
        context_text = self._format_contexts(contexts)
        provider = self.settings.llm_provider
        logger.info(
            "[llm:start] provider=%s contexts=%s question=%s",
            provider,
            len(contexts),
            compact(question),
        )

        if provider == "openai":
            answer = self._answer_with_openai(question, context_text)
        elif provider == "ollama":
            answer = self._answer_with_ollama(question, context_text)
        else:
            answer = self._answer_with_mock(question, contexts)
        logger.info(
            "[llm:done] provider=%s contexts=%s answer_chars=%s",
            provider,
            len(contexts),
            len(answer),
        )
        return answer

    def _answer_with_openai(self, question: str, context_text: str) -> str:
        logger.info("[llm:openai_request] model=%s", self.settings.openai_chat_model)
        if not self.settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required when RAG_LLM_PROVIDER=openai")

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install openai to use OpenAI-compatible chat") from exc

        kwargs = {"api_key": self.settings.openai_api_key}
        if self.settings.openai_base_url:
            kwargs["base_url"] = self.settings.openai_base_url
        client = OpenAI(**kwargs)
        response = client.chat.completions.create(
            model=self.settings.openai_chat_model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"知识库上下文：\n{context_text}\n\n问题：{question}",
                },
            ],
        )
        return response.choices[0].message.content or ""

    def _answer_with_ollama(self, question: str, context_text: str) -> str:
        logger.info(
            "[llm:ollama_request] base_url=%s model=%s context_chars=%s",
            self.settings.ollama_base_url,
            self.settings.ollama_model,
            len(context_text),
        )
        payload = {
            "model": self.settings.ollama_model,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"知识库上下文：\n{context_text}\n\n问题：{question}",
                },
            ],
        }
        with httpx.Client(timeout=120.0) as client:
            response = client.post(
                f"{self.settings.ollama_base_url.rstrip('/')}/api/chat",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
        return data.get("message", {}).get("content", "")

    @staticmethod
    def _answer_with_mock(question: str, contexts: List[Dict[str, str]]) -> str:
        if not contexts:
            return "知识库中没有检索到足够相关的内容。"

        snippets = []
        for index, item in enumerate(contexts[:3], start=1):
            content = item["content"].replace("\n", " ")
            snippets.append(f"{index}. {item['filename']}: {content[:220]}")

        return (
            "当前未配置真实 LLM，以下是按检索结果生成的摘要草稿。\n\n"
            f"问题：{question}\n\n"
            + "\n".join(snippets)
        )

    @staticmethod
    def _format_contexts(contexts: List[Dict[str, str]]) -> str:
        blocks = []
        for index, item in enumerate(contexts, start=1):
            blocks.append(
                f"[{index}] 文件：{item['filename']} | 分片：{item['chunk_index']}\n"
                f"{item['content']}"
            )
        return "\n\n".join(blocks)
