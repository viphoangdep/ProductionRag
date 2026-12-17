"""Multi-search – plain helper (not a LangChain tool)."""
from typing import Any, Dict, List, Tuple


def multi_search(
    query_norm: str,
    paraphrases: List[str],
    direct_k: int,
    hyde_k: int,
    filter: Any = None,
    retriever: Any = None,
) -> Dict[str, List[Tuple[Any, float]]]:
    """Run search for original query + each paraphrase. Returns dict query → [(doc, score)]."""
    rank_lists: Dict[str, List[Tuple[Any, float]]] = {}
    base = retriever.search(query_norm, direct_k, filter=filter)
    rank_lists[query_norm] = base
    for q in paraphrases:
        rank_lists[q] = retriever.search(q, hyde_k, filter=filter)
    return rank_lists
