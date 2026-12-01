# Adapted from Week 2 SupportSage RAG (supportsage-rag/src/supportsage/generation.py).
"""Answer generation: grounded prompt, structured output, Nebius chat model."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field

from supportsage_agent.config import Settings, get_settings
from supportsage_agent.retrieval.prompts import SELFCHECK_ADDENDUM, SYSTEM_PROMPT, USER_TEMPLATE
from supportsage_agent.retrieval.retriever import RetrievedChunk


class Answer(BaseModel):
    answer: str = Field(description="The answer for the customer, with [SOURCE-ID] citations inline")
    citations: list[str] = Field(default_factory=list, description="Source ids relied on, e.g. FAQ-004")
    can_answer: bool = Field(description="False if the passages do not contain the answer or the question is too vague")
    confidence: float = Field(ge=0.0, le=1.0, description="How well the passages support the answer")


class SelfCheckAnswer(Answer):
    """Iteration 3b: the model also reports whether its answer stays within the passages and
    whether the question was specific enough. Used only when the self-check is enabled."""

    fully_supported: bool = Field(description="True only if every statement in the answer is directly supported by the passages")
    question_specific: bool = Field(description="False if the question lacks details needed to answer it (for example which plan)")


class Generator(Protocol):
    def generate(self, question: str, chunks: list[RetrievedChunk]) -> Answer: ...


def format_context(chunks: list[RetrievedChunk]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        m = c.doc.metadata
        parts.append(f"[{i}] source_id={m['source_id']} | type={m.get('doc_type', '?')} | updated={m.get('updated_at', '?')}\n{c.text}")
    return "\n\n".join(parts)


class LLMGenerator:
    """Calls the chat model through the OpenAI-compatible endpoint and parses a structured Answer."""

    def __init__(self, settings: Settings | None = None, selfcheck: bool = False):
        from langchain_openai import ChatOpenAI

        self.selfcheck = selfcheck
        self.settings = settings or get_settings()
        if self.settings.missing():
            raise RuntimeError(f"Missing settings in .env: {self.settings.missing()}")
        llm = ChatOpenAI(
            model=self.settings.chat_model,
            api_key=self.settings.api_key,
            base_url=self.settings.base_url,
            temperature=0,
            timeout=60,
            max_retries=2,
        )
        schema = SelfCheckAnswer if selfcheck else Answer
        self._chain = llm.with_structured_output(schema, method=self.settings.structured_output_method)

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> Answer:
        messages = [
            ("system", SYSTEM_PROMPT + (SELFCHECK_ADDENDUM if self.selfcheck else "")),
            ("human", USER_TEMPLATE.format(context=format_context(chunks), question=question)),
        ]
        return self._chain.invoke(messages)
