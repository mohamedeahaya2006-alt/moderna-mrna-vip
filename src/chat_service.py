"""Conversation state, context-aware RAG selection, and secure LLM chat."""

from __future__ import annotations

import re
import time
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, MutableMapping

from src.gemini_config import (
    GeminiConfig,
    GeminiServiceError,
    MissingGeminiAPIKeyError,
    create_gemini_chat_model as _create_gemini_chat_model,
    load_gemini_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

GUIDELINE_DOMAIN_TERMS = (
    "storage",
    "handling",
    "refrigerat",
    "temperature",
    "transport",
    "dose",
    "dosing",
    "contraindication",
    "warning",
    "adverse event",
    "escalat",
    "allerg",
    "vial",
    "stability",
    "shelf life",
    "administration",
    "precaution",
    "secondary clinical review",
)
REFERENCE_REQUEST_PATTERN = re.compile(
    r"\b(guidelines?|supplied reference|provided reference|course reference|"
    r"source document|provided document|according to the (?:document|reference|"
    r"guidelines?)|what does the (?:document|reference) say)\b",
    flags=re.IGNORECASE,
)
ANSWER_TRANSFORM_PATTERN = re.compile(
    r"\b(summar(?:y|ize|ise)|previous answer|above answer|"
    r"explain (?:that|it|this) (?:more )?simply|simplif(?:y|ied)|"
    r"rephrase|give me (?:three|3) points|in (?:three|3) points|"
    r"make (?:that|it) shorter)\b",
    flags=re.IGNORECASE,
)
FOLLOW_UP_PATTERN = re.compile(
    r"\b(it|that|those|they|there|same|what about|how long|and after|"
    r"previous answer|above answer)\b",
    flags=re.IGNORECASE,
)
MODEL_CITATION_PATTERN = re.compile(
    r"\[(?=[^\]\n]*(?:section|chunk))[^\]\n]*\]",
    flags=re.IGNORECASE,
)
WELCOME_MESSAGE = "Hello! How can I help you today?"
INSUFFICIENT_REFERENCE_RESPONSE = (
    "I couldn't find relevant information in the supplied guidelines; the supplied "
    "reference does not cover this question. Please consult the source document; "
    "for medical decisions, "
    "speak with a qualified healthcare professional."
)

HISTORY_WINDOW_MESSAGES = 12
_RAG_CLIENT_CACHE: dict[str, object] = {}
_RAG_COLLECTION_CACHE: dict[tuple[str, str], object] = {}
_RAG_LOCK = threading.Lock()
_LATEST_CHAT_PERFORMANCE: dict[str, float] = {}
_CHAT_MODEL_CACHE = {}
_CHAT_MODEL_FACTORY = None


class DuplicateMessageError(RuntimeError):
    """Raised when an already processed request ID is submitted again."""


def _new_conversation_id() -> str:
    return str(uuid.uuid4())


def start_new_chat(state: MutableMapping[str, Any]) -> str:
    """Start a new isolated conversation with one welcome message."""
    conversation_id = _new_conversation_id()
    conversations = state.setdefault("conversations", {})
    conversations[conversation_id] = [{"role": "assistant", "content": WELCOME_MESSAGE}]
    state["active_conversation_id"] = conversation_id
    state["last_chat_sources"] = []
    state.setdefault("completed_request_ids", set())
    state.setdefault("inflight_request_ids", set())
    return conversation_id


def initialize_chat_state(state: MutableMapping[str, Any]) -> str:
    """Initialize a browser session once; do not repeat greetings on reruns."""
    conversations = state.setdefault("conversations", {})
    active_id = state.get("active_conversation_id")
    if not active_id or active_id not in conversations:
        return start_new_chat(state)
    state.setdefault("completed_request_ids", set())
    state.setdefault("inflight_request_ids", set())
    return active_id


def get_active_messages(state: MutableMapping[str, Any]) -> list[dict[str, str]]:
    conversation_id = initialize_chat_state(state)
    return state["conversations"][conversation_id]


def clear_conversation(state: MutableMapping[str, Any]) -> None:
    """Clear only the active conversation when the user explicitly requests it."""
    conversation_id = initialize_chat_state(state)
    state["conversations"][conversation_id] = []
    state["last_chat_sources"] = []
    state["completed_request_ids"] = set()
    state["inflight_request_ids"] = set()


def is_guideline_question(
    question: str,
    history: list[dict[str, str]],
) -> bool:
    """Route reference/domain questions to RAG, not general mRNA conversation."""
    lowered = question.lower()
    if (
        ANSWER_TRANSFORM_PATTERN.search(question)
        and any(item.get("role") in {"user", "assistant"} for item in history)
    ):
        return False
    if REFERENCE_REQUEST_PATTERN.search(question):
        return True
    if any(term in lowered for term in GUIDELINE_DOMAIN_TERMS):
        return True
    has_prior_guideline_context = any(
        any(
            term in item.get("content", "").lower()
            for term in GUIDELINE_DOMAIN_TERMS
        )
        or bool(REFERENCE_REQUEST_PATTERN.search(item.get("content", "")))
        for item in history
        if item.get("role") in {"user", "assistant"}
    )
    return bool(has_prior_guideline_context and FOLLOW_UP_PATTERN.search(question))


def _contextual_query(question: str, history: list[dict[str, str]]) -> str:
    prior_turns = [
        f"{item['role']}: {item['content']}"
        for item in history[-6:]
        if item.get("role") in {"user", "assistant"}
    ]
    if not prior_turns or not FOLLOW_UP_PATTERN.search(question):
        return question
    return (
        "Previous conversation:\n"
        + "\n".join(prior_turns)
        + f"\nCurrent follow-up question: {question}"
    )


def _retrieve(question: str, history: list[dict[str, str]]):
    """Reuse the persistent Chroma client and collection across chat reruns."""
    started = time.perf_counter()
    import chromadb

    from src.rag_index import (
        FULL_CONTEXT_COLLECTION_NAME,
        DEFAULT_SOURCE_PATH,
        DEFAULT_STORE_PATH,
        build_full_context_index,
        load_full_context_index,
        retrieve_guidelines_with_metadata,
    )

    store_key = str(DEFAULT_STORE_PATH)
    collection_key = (store_key, FULL_CONTEXT_COLLECTION_NAME)
    try:
        with _RAG_LOCK:
            collection = _RAG_COLLECTION_CACHE.get(collection_key)
            if collection is None:
                client = _RAG_CLIENT_CACHE.get(store_key)
                if client is None:
                    client = chromadb.PersistentClient(path=store_key)
                    _RAG_CLIENT_CACHE[store_key] = client
                collection = load_full_context_index(DEFAULT_STORE_PATH)
                _RAG_COLLECTION_CACHE[collection_key] = collection
    except (chromadb.errors.NotFoundError, FileNotFoundError, RuntimeError):
        return [], 0.0
    collection_load_elapsed = time.perf_counter() - started
    _LATEST_CHAT_PERFORMANCE["rag_collection_loading_seconds"] = collection_load_elapsed
    if collection.count() == 0:
        return [], collection_load_elapsed
    query = _contextual_query(question, history)
    query_started = time.perf_counter()
    matches, elapsed = retrieve_guidelines_with_metadata(
        collection, query, k=min(3, collection.count())
    )
    _LATEST_CHAT_PERFORMANCE["rag_query_seconds"] = elapsed
    _LATEST_CHAT_PERFORMANCE["rag_total_seconds"] = (
        time.perf_counter() - started
    )
    return matches, time.perf_counter() - query_started


def _chat_system_prompt(retrieved: list[dict] | None) -> str:
    """Build separate system instructions for general and reference-grounded chat."""
    if retrieved is None:
        return (
            "You are the educational Moderna mRNA-VIP assistant. Answer general "
            "educational questions using your general knowledge and the conversation "
            "history; do not require the supplied course reference for general "
            "scientific explanations. For requests to summarize or rephrase, use the "
            "previous conversation and do not add new guideline claims. This is not "
            "medical advice: never diagnose, prescribe, or make personal eligibility "
            "or dose decisions. Direct personal medical questions to a qualified "
            "healthcare professional. Do not invent or attach guideline citations."
        )
    excerpt_text = "\n\n".join(
        f"[{item['metadata'].get('section_name', 'Reference excerpt')}; "
        f"chunk {item['metadata'].get('chunk_index', 'unknown')}]\n{item['text']}"
        for item in retrieved
    )
    return (
        "Answer guideline-specific questions only from the supplied course-reference "
        "excerpts and relevant conversation history. The supplied reference is "
        "educational, not official FDA or clinical guidance. Do not use general "
        "knowledge to fill gaps, invent guideline facts, or write citation labels; "
        "the application will attach citations from the actual retrieved excerpts. "
        "If the excerpts do not support an answer, clearly say the supplied reference "
        "does not cover it. Never diagnose, prescribe, or make personal eligibility "
        "or dose decisions; refer personal medical questions to a qualified "
        "healthcare professional.\n\n"
        f"Retrieved source excerpts:\n{excerpt_text}"
    )


def _normalize_gemini_content(content: Any) -> str:
    """Normalize Gemini text blocks while ignoring tool/signature metadata."""
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    text_parts = []
    for block in content:
        if isinstance(block, str):
            text = block
        elif isinstance(block, dict):
            block_type = block.get("type")
            if block_type not in (None, "text"):
                continue
            text = block.get("text")
            if not isinstance(text, str):
                continue
        else:
            text = getattr(block, "text", None)
            if not isinstance(text, str):
                continue
        if text.strip():
            text_parts.append(text.strip())
    return "\n".join(text_parts).strip()


def _bounded_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep the visible history full while bounding Gemini request context."""
    usable = [
        item for item in history
        if item.get("role") in {"user", "assistant"}
        and item.get("content") != WELCOME_MESSAGE
    ]
    return usable[-HISTORY_WINDOW_MESSAGES:]


def clear_chat_resource_caches() -> None:
    """Clear process-level chat and RAG caches for tests or process changes."""
    _RAG_CLIENT_CACHE.clear()
    _RAG_COLLECTION_CACHE.clear()
    _CHAT_MODEL_CACHE.clear()
    global _CHAT_MODEL_FACTORY
    _CHAT_MODEL_FACTORY = None
    _LATEST_CHAT_PERFORMANCE.clear()
    try:
        from src.gemini_config import clear_gemini_model_cache
        clear_gemini_model_cache()
    except ImportError:
        pass


def _get_cached_chat_model(config: GeminiConfig):
    global _CHAT_MODEL_FACTORY
    if _CHAT_MODEL_FACTORY is not _create_gemini_chat_model:
        _CHAT_MODEL_CACHE.clear()
        _CHAT_MODEL_FACTORY = _create_gemini_chat_model
    cache_key = (config.api_key, config.model)
    if cache_key not in _CHAT_MODEL_CACHE:
        _CHAT_MODEL_CACHE[cache_key] = _create_gemini_chat_model(config)
    return _CHAT_MODEL_CACHE[cache_key]


def get_latest_chat_performance_metrics() -> dict[str, float]:
    return dict(_LATEST_CHAT_PERFORMANCE)


def _invoke_chat(
    question: str,
    history: list[dict[str, str]],
    retrieved: list[dict] | None,
) -> str:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    started = time.perf_counter()
    config = load_gemini_config()
    config_elapsed = time.perf_counter() - started
    _LATEST_CHAT_PERFORMANCE["gemini_config_loading_seconds"] = config_elapsed
    model_started = time.perf_counter()
    model = _get_cached_chat_model(config)
    _LATEST_CHAT_PERFORMANCE["gemini_model_initialization_seconds"] = (
        time.perf_counter() - model_started
    )
    prompt_started = time.perf_counter()
    messages = [SystemMessage(content=_chat_system_prompt(retrieved))]
    for item in _bounded_history(history):
        if item.get("role") == "user":
            messages.append(HumanMessage(content=item["content"]))
        elif item.get("role") == "assistant":
            messages.append(AIMessage(content=item["content"]))
    _LATEST_CHAT_PERFORMANCE["prompt_construction_seconds"] = (
        time.perf_counter() - prompt_started
    )
    try:
        api_started = time.perf_counter()
        response = model.invoke(messages)
        _LATEST_CHAT_PERFORMANCE["gemini_api_invocation_seconds"] = (
            time.perf_counter() - api_started
        )
    except Exception as error:
        name = type(error).__name__.lower()
        if "auth" in name or "permission" in name or "api_key" in name:
            raise GeminiServiceError("Gemini authentication failed.") from error
        if "rate" in name or "quota" in name or "429" in str(error):
            raise GeminiServiceError("Gemini rate limit or quota was reached.") from error
        if "connection" in name or "timeout" in name or "network" in name:
            raise GeminiServiceError("Gemini network request failed.") from error
        raise GeminiServiceError(
            f"Gemini chat request failed ({type(error).__name__})."
        ) from error
    content = _normalize_gemini_content(getattr(response, "content", None))
    if not content:
        raise GeminiServiceError("Gemini returned an empty chat response.")
    return content


def _source_citations(sources: list[dict]) -> list[str]:
    """Format citations only from source metadata returned by the retriever."""
    citations = []
    for source in sources:
        metadata = source.get("metadata", {})
        section = metadata.get("section_name")
        chunk_index = metadata.get("chunk_index")
        if section is None or chunk_index is None:
            continue
        normalized_section = str(section).strip().rstrip(":;- ")
        citation = f"[{normalized_section}; chunk {chunk_index}]"
        if citation not in citations:
            citations.append(citation)
    return citations


def _append_source_citations(answer: str, sources: list[dict]) -> str:
    answer = MODEL_CITATION_PATTERN.sub("", answer).rstrip()
    citations = _source_citations(sources)
    if not citations:
        return answer
    return f"{answer.rstrip()}\n\nSources: " + "; ".join(citations)


def respond_to_user(
    question: str,
    history: list[dict[str, str]],
    *,
    responder: Callable | None = None,
) -> tuple[str, list[dict]]:
    """Answer General Chatbot messages with Gemini context only."""
    response_started = time.perf_counter()
    retrieved = None
    callback = responder or _invoke_chat
    response = callback(question, history, retrieved)
    if isinstance(response, tuple):
        if len(response) != 2:
            raise TypeError("Chat responder tuple must contain answer and sources.")
        answer, _ = response
        if not isinstance(answer, str):
            raise TypeError("Chat responder answer must be a string.")
    elif isinstance(response, str):
        answer = response
    else:
        raise TypeError("Chat responder must return an answer string.")
    _LATEST_CHAT_PERFORMANCE["complete_chat_processing_seconds"] = (
        time.perf_counter() - response_started
    )
    if retrieved is None:
        return answer, []
    return _append_source_citations(answer, retrieved), retrieved


def submit_user_message(
    state: MutableMapping[str, Any],
    message: str,
    *,
    request_id: str,
    responder: Callable | None = None,
) -> tuple[str, list[dict]]:
    """Save exactly one user turn, retain history on API failure, and deduplicate IDs."""
    if not message.strip():
        raise ValueError("Message cannot be empty.")
    initialize_chat_state(state)
    completed = state.setdefault("completed_request_ids", set())
    inflight = state.setdefault("inflight_request_ids", set())
    if request_id in completed or request_id in inflight:
        raise DuplicateMessageError("This message submission was already processed.")

    messages = get_active_messages(state)
    messages.append({"role": "user", "content": message.strip()})
    inflight.add(request_id)
    try:
        answer, sources = respond_to_user(
            message.strip(),
            list(messages),
            responder=responder,
        )
        messages.append({"role": "assistant", "content": answer})
        state["last_chat_sources"] = sources
        completed.add(request_id)
        return answer, sources
    finally:
        inflight.discard(request_id)
        state["conversations"][state["active_conversation_id"]] = messages
        state["chat_performance_metrics"] = get_latest_chat_performance_metrics()
