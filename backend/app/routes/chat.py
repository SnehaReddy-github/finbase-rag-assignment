from typing import Dict, List
from fastapi import APIRouter, HTTPException

from app.config import settings
from app.schemas.chat_schema import ChatRequest, ChatResponse, SourceCitation
from app.services.retriever import hybrid_retrieve
from app.services.llm_service import rewrite_follow_up_query, generate_grounded_answer

router = APIRouter(prefix="/api", tags=["Chat"])

# Simple in-memory conversation store keyed by conversation_id
_conversations: Dict[str, List[Dict[str, str]]] = {}

ABSTENTION_MSG = (
    "I couldn't find this information in the provided FinBase knowledge base. "
    "Please contact FinBase customer support for clarification."
)


def _get_confidence_label(top_score: float) -> str:
    if top_score >= 0.70:
        return "High"
    if top_score >= 0.40:
        return "Medium"
    if top_score >= settings.RELEVANCE_THRESHOLD:
        return "Low"
    return "None"


@router.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    conv_id = payload.conversation_id or "default_session"
    history = _conversations.setdefault(conv_id, [])

    # 1. Resolve follow-up questions into standalone queries
    standalone_query = rewrite_follow_up_query(question, history)

    # 2. Hybrid Retrieval + Cross-Encoder Reranking
    try:
        chunks = hybrid_retrieve(
            query=standalone_query,
            category_filter=payload.category_filter,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retrieval error: {str(exc)}")

    # 3. Confidence Gatekeeper: abstain without calling the LLM if relevance is too low
    if not chunks or chunks[0]["score"] < settings.RELEVANCE_THRESHOLD:
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": ABSTENTION_MSG})
        return ChatResponse(
            answer=ABSTENTION_MSG,
            sources=[],
            grounded=False,
            confidence_level="None",
            standalone_query=standalone_query,
            conversation_id=conv_id,
        )

    top_score = chunks[0]["score"]
    confidence_level = _get_confidence_label(top_score)

    # 4. Generate strictly grounded answer via Gemini
    try:
        answer = generate_grounded_answer(standalone_query, chunks)
    except ValueError as ve:
        raise HTTPException(status_code=500, detail=str(ve))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM service error: {str(exc)}")

    # 5. Build verified citations strictly from retrieved chunk metadata
    citations = [
        SourceCitation(
            document=c["metadata"]["source"],
            category=c["metadata"]["category"],
            section=c["metadata"]["section"],
            page=c["metadata"]["page"],
            effective_date=c["metadata"].get("effective_date", "2026-10-01"),
            confidence=c["score"],
            snippet=c["text"][:260].replace("\n", " ") + ("..." if len(c["text"]) > 260 else ""),
        )
        for c in chunks
    ]

    # Save turn to session history
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})

    is_grounded = "couldn't find this information" not in answer.lower()

    return ChatResponse(
        answer=answer,
        sources=citations if is_grounded else [],
        grounded=is_grounded,
        confidence_level=confidence_level if is_grounded else "None",
        standalone_query=standalone_query,
        conversation_id=conv_id,
    )


@router.delete("/chat/{conversation_id}")
def reset_conversation(conversation_id: str):
    _conversations.pop(conversation_id, None)
    return {"status": "cleared", "conversation_id": conversation_id}
