"""Conversation memory B (spec 9.2): LangChain 0.2 ``ConversationChain`` with
``ConversationBufferWindowMemory(k=8)``; one turn = one (question, answer) pair.

The chain's LLM is a thin LangChain ``LLM`` that routes every call through ``LLMClient.complete_rendered``,
so the provider choice (local by default), seed, temperature and the call log all stay in one place.
"""

from __future__ import annotations

import hashlib
import warnings
from typing import Any

from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferWindowMemory
from langchain_core.language_models.llms import LLM
from langchain_core.prompts import PromptTemplate

from ..llm.client import LLMClient, Validator
from ..llm.prompts import PromptRegistry
from ..schemas import Turn

SYSTEM_PROMPT_ID = "interview_system"
CONVERSATION_PROMPT_ID = "interview_conversation"


class ProviderLLM(LLM):
    """LangChain adapter over LLMClient (one logged, validated provider call per invocation)."""

    client: Any
    prompt_id: str
    prompt_sha256: str
    temperature: float
    validator: Any = None
    purpose: str = "followup"

    class Config:
        arbitrary_types_allowed = True

    @property
    def _llm_type(self) -> str:
        return "recruitbot-provider"

    def _call(self, prompt: str, stop: list[str] | None = None, run_manager: Any = None, **kwargs: Any) -> str:
        _, value = self.client.complete_rendered(self.prompt_id, self.prompt_sha256, prompt, self.temperature,
                                                 self.validator, purpose=self.purpose)
        return value


def build_memory(turns: list[Turn], window: int) -> ConversationBufferWindowMemory:
    """B with the last ``window`` (question, answer) pairs. Questions are AI messages, answers Human ones."""
    memory = ConversationBufferWindowMemory(k=window)
    for t in turns:
        memory.chat_memory.add_ai_message(t.question.text)
        memory.chat_memory.add_user_message(t.answer if t.answer.strip() else "(no answer given)")
    return memory


def composite_sha(registry: PromptRegistry, prompt_ids: list[str]) -> str:
    joined = "".join(registry.get(pid).sha256 for pid in prompt_ids)
    return hashlib.sha256(joined.encode()).hexdigest()


def run_conversation_turn(client: LLMClient, registry: PromptRegistry, system_prompt: str, turns: list[Turn],
                          window: int, instruction: str, instruction_prompt_id: str, temperature: float,
                          validator: Validator | None) -> str:
    """One ConversationChain.predict call. Raises ValueError (validation) or LLMUnavailableError."""
    template = registry.get(CONVERSATION_PROMPT_ID).template
    prompt = PromptTemplate.from_template(template).partial(system=system_prompt)
    llm = ProviderLLM(client=client, prompt_id=instruction_prompt_id,
                      prompt_sha256=composite_sha(registry, [SYSTEM_PROMPT_ID, CONVERSATION_PROMPT_ID,
                                                             instruction_prompt_id]),
                      temperature=temperature, validator=validator)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # ConversationChain is deprecated in later LangChain; pinned 0.2 here
        chain = ConversationChain(llm=llm, memory=build_memory(turns, window), prompt=prompt)
        return chain.predict(input=instruction)
