"""Offline test doubles for the agent graph: a scripted chat model, a stub retriever and a tool environment."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from supportsage_agent.audit import AuditLog
from supportsage_agent.config import Settings
from supportsage_agent.control import ControlFlags, control_flags
from supportsage_agent.memory import CustomerMemory
from supportsage_agent.tool_loader import open_tools
from supportsage_agent.toolbox import ToolBox


class ScriptExhausted(BaseException):
    """The scripted model ran out of responses. A BaseException, so the graph's retry and safety nets (which catch
    Exception) can never turn a test's missing script line into a "chat model unavailable" escalation."""


class ScriptedChatModel(BaseChatModel):
    """Replays scripted AIMessages in order (an item that is an exception is raised instead). `bind_tools`
    returns itself and records the specs.

    `with_structured_output` returns a runnable yielding the next item of `structured`; an item that is
    an exception is raised instead. Every message list the model receives is recorded in `calls`.
    """

    script: list = []
    structured: list = []
    calls: list = []
    structured_calls: list = []
    bound_tools: list = []

    def __init__(self, script: list[AIMessage], structured: list | None = None, **kw: Any):
        super().__init__(script=list(script), structured=list(structured or []), **kw)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):  # type: ignore[override]
        self.bound_tools.append(list(tools))
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        if not self.script:
            raise ScriptExhausted("ScriptedChatModel: script exhausted")
        item = self.script.pop(0)
        if isinstance(item, BaseException):  # a scripted model failure (for example the provider is down)
            raise item
        msg = item.model_copy(deep=True)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def ainvoke(self, input, config=None, **kwargs):  # type: ignore[override]
        # Raised here, outside LangChain's generate machinery (which turns a BaseException from _agenerate into an
        # AttributeError), so an exhausted script fails the test instead of looking like a chat-model outage.
        if not self.script:
            raise ScriptExhausted("ScriptedChatModel: script exhausted")
        return await super().ainvoke(input, config, **kwargs)

    def with_structured_output(self, schema, **kwargs):  # type: ignore[override]
        def next_item(messages):
            self.structured_calls.append(messages)
            if not self.structured:
                raise AssertionError("ScriptedChatModel: structured script exhausted")
            item = self.structured.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

        return RunnableLambda(next_item)


def tool_call(name: str, call_id: str, **args: Any) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def ai(*calls: dict, text: str = "") -> AIMessage:
    return AIMessage(content=text, tool_calls=list(calls))


class StubRetriever:
    """Returns one batch of chunks per call, in order; each batch is a list of rerank scores.

    A batch that is an exception is raised instead (the ToolBox turns it into a retryable failure).
    """

    def __init__(self, batches: list[Any] | None = None):
        self.batches = list(batches or [])
        self.queries: list[str] = []

    def retrieve(self, query: str, mode: str = "hybrid_rerank"):
        self.queries.append(query)
        scores = self.batches.pop(0) if self.batches else []
        if isinstance(scores, BaseException):
            raise scores
        n = len(self.queries)
        chunks = [
            SimpleNamespace(source_id=f"kb-{n}-{i}", text=f"passage {n}.{i}", rerank_score=s)
            for i, s in enumerate(scores)
        ]
        return SimpleNamespace(chunks=chunks)


def make_settings(tmp_path: Path) -> Settings:
    return replace(
        Settings(),
        api_key="",
        audit_path=tmp_path / "audit.jsonl",
        memory_db=tmp_path / "memory.sqlite",
        state_db=tmp_path / "state.sqlite",
        control_db=tmp_path / "control.sqlite",
    )


@dataclass
class AgentEnv:
    settings: Settings
    audit: AuditLog
    memory: CustomerMemory
    control: ControlFlags
    retriever: StubRetriever
    tools: list
    checkpointer: InMemorySaver


@asynccontextmanager
async def agent_env(tmp_path: Path, batches: list[list[Any]] | None = None, toolbox_cls: type[ToolBox] = ToolBox):
    """Tmp Settings, a ToolBox on a stub retriever, in-process tools and an in-memory checkpointer.

    `toolbox_cls` lets a test substitute a ToolBox subclass (for example one whose write fails).
    """
    settings = make_settings(tmp_path)
    audit = AuditLog(settings.audit_path)
    retriever = StubRetriever(batches)
    box = toolbox_cls(settings, retriever, audit)
    memory = CustomerMemory(settings.memory_db, recall_limit=settings.memory_recall, ttl_days=settings.memory_ttl_days)
    control = control_flags(settings)
    async with open_tools(settings, in_process=True, toolbox=box) as tools:
        yield AgentEnv(settings, audit, memory, control, retriever, list(tools), InMemorySaver())


class PolicyModel(BaseChatModel):
    """Answers from the conversation, not from a script, so concurrent tickets cannot take each other's turns: the
    first call of a ticket searches, later calls propose a reply. Optional hooks on the first call of a ticket:
    `barrier.wait()` (both tickets in a model call at once), `entered.set()` then `gate.wait(20)` (hold the run)."""

    barrier: Any = None
    entered: Any = None
    gate: Any = None

    @property
    def _llm_type(self) -> str:
        return "policy"

    def bind_tools(self, tools, **kwargs):  # type: ignore[override]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        from langchain_core.messages import ToolMessage

        if not any(isinstance(m, ToolMessage) for m in messages):
            if self.barrier is not None:
                self.barrier.wait()
            if self.entered is not None:
                self.entered.set()
            if self.gate is not None:
                self.gate.wait(20)
            msg = AIMessage(content="", tool_calls=[tool_call("search_kb", "s1", query="duplicate charge")])
        else:
            msg = AIMessage(content="", tool_calls=[tool_call("send_reply", "w1", text="We will fix the charge.")])
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def with_structured_output(self, schema, **kwargs):  # type: ignore[override]
        return RunnableLambda(lambda _: {"facts": []})
