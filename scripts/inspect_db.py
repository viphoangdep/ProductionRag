import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from config.settings import settings
from qdrant_client import QdrantClient

qc = QdrantClient(url=settings.qdrant_url)
info = qc.get_collection(collection_name=settings.collection)
print(f"Collection: {settings.collection}")
print(f"Points count: {info.points_count}")

# Scroll through all points and find all distinct source_files
sources = {}
offset = None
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
        sf = meta.get("source_file") or "UNKNOWN"
        sources[sf] = sources.get(sf, 0) + 1
    if not next_offset:
        break
    offset = next_offset

print("\n--- Tất cả các tài liệu (source files) trong DB ---")
for s, count in sorted(sources.items()):
    print(f"  - {s}: {count} chunks")
