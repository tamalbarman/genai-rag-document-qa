import logging
import os

logger = logging.getLogger(__name__)

ENABLE_RERANKER = os.getenv("ENABLE_RERANKER", "true").strip().lower() in ("1", "true", "yes")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2").strip()

_cross_encoder = None
_load_failed = False


def _get_cross_encoder():
    """Lazy-load CrossEncoder so startup and offline tests do not block."""
    global _cross_encoder, _load_failed
    if _cross_encoder is not None:
        return _cross_encoder
    if _load_failed or not ENABLE_RERANKER:
        return None

    try:
        from sentence_transformers import CrossEncoder

        _cross_encoder = CrossEncoder(RERANKER_MODEL)
        return _cross_encoder
    except Exception as exc:
        _load_failed = True
        logger.warning("Cross-encoder reranker unavailable (%s); falling back to hybrid order.", exc)
        return None


def rerank(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    """Re-score candidate chunks with a cross-encoder and return the top_k results."""
    if not candidates:
        return []
    if len(candidates) <= 1 or not ENABLE_RERANKER:
        return candidates[:top_k]

    model = _get_cross_encoder()
    if model is None:
        return candidates[:top_k]

    pairs = [(query, c["text"]) for c in candidates]
    try:
        scores = model.predict(pairs)
    except Exception as exc:
        logger.warning("Reranker prediction failed (%s); falling back to hybrid order.", exc)
        return candidates[:top_k]

    rescored = []
    for candidate, r_score in zip(candidates, scores):
        item = dict(candidate)
        item["rerank_score"] = round(float(r_score), 4)
        rescored.append(item)

    rescored.sort(key=lambda item: item["rerank_score"], reverse=True)
    return rescored[:top_k]
