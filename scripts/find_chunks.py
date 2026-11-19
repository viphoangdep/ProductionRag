import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from config.settings import settings
from qdrant_client import QdrantClient

qc = QdrantClient(url=settings.qdrant_url)

# Tìm các chunk có chứa "white balance"
offset = None
matches = []
while True:
    records, next_offset = qc.scroll(
        collection_name=settings.collection,
        limit=200,
        offset=offset,
        with_payload=True,
        with_vectors=False
    )
    for r in records:
        content = r.payload.get("page_content", "").lower()
        if "white balance" in content:
            meta = r.payload.get("metadata", {})
            matches.append((
                meta.get("chunk_id"),
                meta.get("source_file"),
                meta.get("section_title"),
                r.payload.get("page_content")[:150]
            ))
    if not next_offset:
        break
    offset = next_offset

print(f"Tổng số chunks chứa 'white balance': {len(matches)}")
for cid, src, title, preview in matches[:10]:
    print(f"\n- Chunk: {cid} | Source: {src} | Title: {title}")
    print(f"  Preview: {preview!r}")

