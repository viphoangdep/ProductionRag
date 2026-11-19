import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from config.settings import settings
from web.deps import get_chat_service
from model.req.chat_req import ChatQueryRequest

service = get_chat_service()
q = "What lens does Joel Sartore prefer to use when traveling on assignment for National Geographic, and why does he choose it?"
print(f"Executing query: {q}")
req = ChatQueryRequest(query=q, role="student")

# Let's inspect the agent invocation directly
ctx = service.agent_context
input_query = q
res = service._invoke_agent({"messages": [{"role": "user", "content": input_query}]}, ctx=ctx)

messages = res["messages"]
print(f"Total messages returned by agent: {len(messages)}")
for i, m in enumerate(messages):
    print(f"\n--- Message #{i} ---")
    print("Type:", type(m))
    print("Class name:", m.__class__.__name__)
    if isinstance(m, dict):
        print("Keys:", list(m.keys()))
        print("Role:", m.get("role"))
        print("Content preview:", str(m.get("content"))[:100])
    else:
        print("dir attributes:", [a for a in dir(m) if not a.startswith("_")])
        print("name:", getattr(m, "name", None))
        print("artifact:", getattr(m, "artifact", None))
        print("content preview:", str(getattr(m, "content", ""))[:100])

resp = service.query(req)
print("\n=== ChatQueryResponse ===")
print("Answer:", resp.answer)
print("cited_chunk_ids:", resp.cited_chunk_ids)
print("citations count:", len(resp.citations))
print("citations:", resp.citations)

