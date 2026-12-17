"""Section tree: ten chuong/section -> node_id + subtree filter (doc output/section_tree.json).

Agent hoi 'o chuong 3...' -> search_tool resolve ten -> filter giu ca subtree.
Thieu file (corpus cu) -> store rong, resolve None, query chay khong filter.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Sequence

from langchain_core.stores import BaseStore
from app.services.rag.types import SearchFilter


class SectionStore(BaseStore[str, Any]):
    def __init__(self, nodes: dict | None = None, root_id: str | None = None):
        self.nodes = nodes or {}
        self.root_id = root_id

    # LangChain BaseStore key-value store compatibility methods
    def mget(self, keys: Sequence[str]) -> list[Any | None]:
        return [self.nodes.get(k) for k in keys]

    def mset(self, key_value_pairs: Sequence[tuple[str, Any]]) -> None:
        for k, v in key_value_pairs:
            self.nodes[k] = v

    def mdelete(self, keys: Sequence[str]) -> None:
        for k in keys:
            self.nodes.pop(k, None)

    def yield_keys(self, *, prefix: str | None = None) -> Iterator[str]:
        for k in self.nodes.keys():
            if prefix is None or k.startswith(prefix):
                yield k

    @classmethod
    def from_output_dir(cls, output_dir: str) -> "SectionStore":
        try:
            tree = json.loads((Path(output_dir) / "section_tree.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls()
        return cls(nodes=tree.get("nodes", {}), root_id=tree.get("root_id"))

    def resolve(self, name: str) -> str | None:
        """node_id của section khớp tên (không phân biệt hoa/thường).

        Ưu tiên title khớp chính xác, sau đó tới title chứa `name`; node sâu hơn thắng.
        Bỏ qua node ROOT (title = tên file PDF) để không match nhầm cả tài liệu.
        """
        kw = (name or "").strip().lower()
        if not kw:
            return None
        exact, partial = [], []
        for nid, n in self.nodes.items():
            title = str(n.get("title", "")).lower()
            if not title or nid == self.root_id:
                continue
            if title == kw:
                exact.append(nid)
            elif kw in title:
                partial.append(nid)
        for pool in (exact, partial):
            if pool:
                return max(pool, key=lambda nid: self.nodes[nid].get("level", 0))
        return None

    def subtree_filter(self, node_id: str) -> SearchFilter:
        """Filter specification cho chunk thuộc section hoặc con cháu (ancestor_ids)."""
        return SearchFilter(node_id=node_id)

    def depth_of(self, doc: Any) -> int:
        """Tính độ sâu cây phân cấp của một chunk tài liệu."""
        m = getattr(doc, "metadata", {}) or {}
        sid = m.get("section_id")
        if sid and sid in self.nodes:
            lvl = self.nodes[sid].get("level")
            if lvl is not None:
                return int(lvl)
        path = m.get("section_path") or ""
        if not path or path == "__ROOT__":
            return 0
        return path.count(" > ") + 1
