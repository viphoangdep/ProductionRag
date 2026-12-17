"""HyDE paraphrase – plain helper (not a LangChain tool)."""
from typing import Any, List

from app.core.prompts import HYDE_PROMPT
from app.utils.string_util import dedupe_paraphrases


def hyde_paraphrase(query_norm: str, n: int, weak_model: Any) -> List[str]:
    """Generate `n` paraphrases of `query_norm` using `weak_model`."""
    prompt = HYDE_PROMPT.format(n=n, question=query_norm)
    res = weak_model.invoke(prompt) if weak_model else None
    raw = getattr(res, "content", str(res)) if res else ""
    return dedupe_paraphrases(raw.splitlines(), query_norm, n)
