"""Parent expand – plain helper (not a LangChain tool)."""
from typing import Any, List, Tuple

from app.services.rag.fusion import aggregate_parents, top_parents_expand


def parent_expand(
    fused: List[Tuple[Any, float]],
    top_parents: int,
    max_child: int,
) -> List[Tuple[Any, float]]:
    groups, parent_scores = aggregate_parents(fused)
    return top_parents_expand(groups, parent_scores, top_parents, max_child)
