import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from config.settings import settings
from qdrant_client import QdrantClient

qc = QdrantClient(url=settings.qdrant_url)

print("--- 1. Quét các sections có nhiều chunks liên quan mật thiết trong Basic Photography ---")
offset = None
bp_sections = {}
while True:
    records, next_offset = qc.scroll(
        collection_name=settings.collection,
        limit=200,
        offset=offset,
        with_payload=True,
        with_vectors=False
    )
    for r in records:
        meta = r.payload.get("metadata", {})
        if "Basic" in meta.get("source_file", ""):
            st = meta.get("section_title", "__ROOT__")
            cid = meta.get("chunk_id")
            bp_sections.setdefault(st, []).append((cid, r.payload.get("page_content")[:100].replace("\n", " ")))
    if not next_offset:
        break
    offset = next_offset

for st, items in sorted(bp_sections.items()):
    if len(items) >= 2:
        print(f"\n[Section: {st}] ({len(items)} chunks):")
        for cid, prev in items:
            print(f"   • {cid}: {prev[:90]}")

