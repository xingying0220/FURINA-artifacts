import json
import pandas as pd

BASE = "/root/autodl-tmp"

score = {}
for y in (2024, 2025, 2026):
    df = pd.read_parquet(f"{BASE}/data/{y}.parquet", columns=["Id", "Score"])
    score.update(dict(zip(df["Id"].tolist(), df["Score"].tolist())))

payload = {}
with open(f"{BASE}/val_payloads.jsonl") as f:
    for line in f:
        r = json.loads(line)
        payload[str(r["QuestionId"])] = r

def vote_info(cand_map):
    votes = {}
    for letter, aid in cand_map.items():
        try:
            aid_i = int(aid)
        except Exception:
            aid_i = aid
        votes[letter] = int(score.get(aid_i, 0))
    ordered = sorted(votes.values(), reverse=True)
    top = ordered[0]
    second = ordered[1] if len(ordered) > 1 else 0
    total = sum(max(v, 0) for v in votes.values())
    margin = (top - second) / max(total, 1)
    tls = [l for l, v in votes.items() if v == top]
    return margin, tls[0]

# 载入 A4v2 结果
recs = []
with open(f"{BASE}/student_A4v2_dev_results.jsonl") as f:
    for line in f:
        r = json.loads(line)
        p = payload.get(str(r["QuestionId"]))
        if not p:
            continue
        margin, vtop = vote_info(p.get("cand_map") or {})
        recs.append((margin, vtop, r["student_top_letter"], r["gold_letter"]))

# 纯票数分桶
print("=== vote-only per bucket ===")
for lo, hi, name in [(0,0.15,"m0 <0.15"),(0.15,0.3,"m1"),(0.3,0.4,"m2"),(0.4,9,"m3 >=0.4")]:
    sub = [x for x in recs if lo <= x[0] < hi]
    c = sum(1 for x in sub if x[1] == x[3])
    print(f"  {name}: n={len(sub)} vote_acc={c/max(len(sub),1):.3f}")

# 强制路由策略: margin>=T 时用 vtop
def policy(T):
    c = 0
    for margin, vtop, top, gold in recs:
        pick = vtop if margin >= T else top
        c += pick == gold
    return c

print("\n=== forced routing on A4v2 ===")
for T in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4):
    c = policy(T)
    print(f"  T={T}: acc={c/len(recs):.4f} ({c})")

# 每桶取 max(model, vote) 的理论上限
ub = 0
for lo, hi in [(0,0.15),(0.15,0.3),(0.3,0.4),(0.4,9)]:
    sub = [x for x in recs if lo <= x[0] < hi]
    mc = sum(1 for x in sub if x[2] == x[3])
    vc = sum(1 for x in sub if x[1] == x[3])
    ub += max(mc, vc)
print(f"\noracle bucket-selector ceiling: {ub/len(recs):.4f} ({ub})")

# 逐题 oracle（不可实现的绝对上限）
po = sum(1 for margin, vtop, top, gold in recs if top == gold or vtop == gold)
print(f"per-question oracle ceiling: {po/len(recs):.4f} ({po})")
