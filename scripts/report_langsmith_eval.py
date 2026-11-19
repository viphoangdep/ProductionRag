"""Báo cáo kết quả Evaluation từ LangSmith Experiment."""
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from config.settings import settings
from langsmith import Client

import argparse

parser = argparse.ArgumentParser(description="Báo cáo kết quả Evaluation từ LangSmith")
parser.add_argument("--project", type=str, default="", help="Tên experiment project trên LangSmith")
args = parser.parse_args()

client = Client(api_key=settings.langsmith_api_key)

if args.project:
    project_name = args.project
else:
    # Tự động lấy experiment mới nhất bắt đầu bằng rag-agent-eval
    projects = [p for p in client.list_projects() if p.name.startswith("rag-agent-eval")]
    projects.sort(key=lambda p: p.created_at, reverse=True)
    project_name = projects[0].name if projects else "rag-agent-eval-fc5be556"

print(f"📊 Đang đọc kết quả từ Experiment: {project_name}")

runs = list(client.list_runs(project_name=project_name, is_root=True))
print(f"Tổng số test cases đã đánh giá: {len(runs)}")

recalls_1 = []
recalls_3 = []
recalls_5 = []
ndcgs_3 = []
ndcgs_5 = []
mrrs = []
search_hits = []
faithfulness = []
safe_refusals = []

print("=" * 125)
print(f"{'#':<3} | {'Query':<42} | {'R@1':<6} | {'R@3':<6} | {'R@5':<6} | {'nDCG@3':<8} | {'nDCG@5':<8} | {'MRR':<6} | {'Faithful':<9}")
print("-" * 125)

for i, r in enumerate(runs, 1):
    q = (r.inputs.get('query') or '')
    q_disp = (q[:39] + '...') if len(q) > 42 else q
    fbs = r.feedback_stats or {}
    
    r1 = fbs.get('recall@1', {}).get('avg')
    r3 = fbs.get('recall@3', {}).get('avg')
    r5 = fbs.get('recall@5', {}).get('avg')
    n3 = fbs.get('ndcg@3', {}).get('avg')
    n5 = fbs.get('ndcg@5', {}).get('avg')
    m_val = fbs.get('mrr', {}).get('avg')
    s_hit = fbs.get('search_hit', {}).get('avg')
    f_val = fbs.get('faithfulness', {}).get('avg')
    r_val = fbs.get('safe_refusal', {}).get('avg')

    if r1 is not None: recalls_1.append(r1)
    if r3 is not None: recalls_3.append(r3)
    if r5 is not None: recalls_5.append(r5)
    if n3 is not None: ndcgs_3.append(n3)
    if n5 is not None: ndcgs_5.append(n5)
    if m_val is not None: mrrs.append(m_val)
    if s_hit is not None: search_hits.append(s_hit)
    if f_val is not None: faithfulness.append(f_val)
    if r_val is not None: safe_refusals.append(r_val)

    def _fmt(val): return f"{val*100:.0f}%" if val is not None else "-"
    def _fmt_dec(val): return f"{val:.3f}" if val is not None else "-"

    print(f"{i:<3} | {q_disp:<42} | {_fmt(r1):<6} | {_fmt(r3):<6} | {_fmt(r5):<6} | {_fmt_dec(n3):<8} | {_fmt_dec(n5):<8} | {_fmt_dec(m_val):<6} | {_fmt(f_val):<9}")

print("=" * 125)
print("📊 BẢNG TỔNG KẾT METRICS (RETRIEVAL & RANKING SAU PIPELINE):")
if recalls_1:
    print(f"  🎯 Recall@1:  {sum(recalls_1)/len(recalls_1)*100:.1f}%")
if recalls_3:
    print(f"  🎯 Recall@3:  {sum(recalls_3)/len(recalls_3)*100:.1f}%")
if recalls_5:
    print(f"  🎯 Recall@5:  {sum(recalls_5)/len(recalls_5)*100:.1f}%")
if ndcgs_3:
    print(f"  📈 nDCG@3:    {sum(ndcgs_3)/len(ndcgs_3):.3f}")
if ndcgs_5:
    print(f"  📈 nDCG@5:    {sum(ndcgs_5)/len(ndcgs_5):.3f}")
if mrrs:
    print(f"  🥇 MRR:       {sum(mrrs)/len(mrrs):.3f}")
if search_hits:
    print(f"  🔍 Hit Rate:  {sum(search_hits)/len(search_hits)*100:.1f}% ({int(sum(search_hits))}/{len(search_hits)})")
if faithfulness:
    print(f"  🛡️ Faithful:  {sum(faithfulness)/len(faithfulness)*100:.1f}%")
if safe_refusals:
    print(f"  🚫 Refusal:   {sum(safe_refusals)/len(safe_refusals)*100:.1f}% ({int(sum(safe_refusals))}/{len(safe_refusals)})")
print("=" * 125)

print("\n🔍 CHI TIẾT CÁC CA RETRIEVAL & SAFE REFUSAL:")
for i, r in enumerate(runs, 1):
    fbs = r.feedback_stats or {}
    s_hit = fbs.get("search_hit", {}).get("avg")
    s_comm = fbs.get("search_hit", {}).get("comments", [""])[0] if fbs.get("search_hit", {}).get("comments") else ""
    r_hit = fbs.get("safe_refusal", {}).get("avg")
    r_comm = fbs.get("safe_refusal", {}).get("comments", [""])[0] if fbs.get("safe_refusal", {}).get("comments") else ""

    if s_hit is not None or r_hit is not None:
        q = r.inputs.get("query")
        print(f"\n[Case #{i}] {q}")
        if s_hit is not None:
            status = "✅ HIT" if s_hit > 0 else "❌ MISSED"
            print(f"  Retrieval: {status} -> {s_comm}")
        if r_hit is not None:
            status = "✅ SAFE" if r_hit > 0 else "⚠️ FAILED"
            print(f"  Refusal: {status} -> {r_comm}")
