"""Reranker – plain helper (not a LangChain tool)."""
from typing import Any, List, Tuple


def reranker(
    query_norm: str,
    expanded: List[Tuple[Any, Any]],
    reranker_obj: Any,
) -> List[Tuple[Any, float]]:
    """Rerank docs against query_norm, return sorted list[(doc, score)]."""
    if not expanded:
        return []
    reranked = reranker_obj.rerank(query_norm, [doc for doc, _ in expanded])
    return sorted(reranked, key=lambda x: x[1], reverse=True)
