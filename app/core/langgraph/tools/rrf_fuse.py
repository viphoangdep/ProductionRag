"""RRF fusion – plain helper (not a LangChain tool)."""
from typing import Any, Dict, List, Tuple

from app.services.rag.fusion import rrf_fuse as _rrf_fuse


def rrf_fuse(
    rank_lists: Dict[str, List[Tuple[Any, float]]],
    rrf_k: int = 60,
    fused_k: int = 20,
) -> List[Tuple[Any, float]]:
    return _rrf_fuse(rank_lists, rrf_k=rrf_k, fused_k=fused_k)
