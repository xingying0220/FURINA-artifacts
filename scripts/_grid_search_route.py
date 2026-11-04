#!/usr/bin/env python3
"""网格搜索最优路由阈值: v_th x p_th, 双低桶策略对比"""
import json
import pyarrow.parquet as pq

STU_FILE = "/root/autodl-tmp/student_t3ret_retrieval_val_results.jsonl"
VAL_FILE = "/root/autodl-tmp/val_payloads.jsonl"
PARTS = ["/root/autodl-tmp/data/2024.parquet", "/root/autodl-tmp/data/2025.parquet", "/root/autodl-tmp/data/2026.parquet"]

id2score = {}
for p in PARTS:
    t = pq.read_table(p, columns=["Id", "Score"])
    for i, s in zip(t.column("Id").to_pylist(), t.column("Score").to_pylist()):
        id2score[i] = s

val = {}
with open(VAL_FILE) as f:
    for line in f:
        r = json.loads(line)
        val[r["QuestionId"]] = r

recs = []
with open(STU_FILE) as f:
    for line in f:
        r = json.loads(line)
        qid = r["QuestionId"]
        v = val.get(qid)
        if not v: continue
        gold = r.get("gold_letter")
        stu_top = r.get("student_top_letter")
        if not gold or not stu_top: continue
        cand_map = v.get("cand_map", {})
        vote_scores = {letter: id2score.get(aid, 0) for letter, aid in cand_map.items()}
        if not vote_scores: continue
        vote_top = max(vote_scores, key=vote_scores.get)
        sv = sorted(vote_scores.values(), reverse=True)
        v_margin = (sv[0] - sv[1]) / max(sum(sv), 1) if len(sv) >= 2 else 1.0
        ranking = r.get("a4_ranking", [])
        if len(ranking) < 2: continue
        ps = sorted([x.get("p_best", 0) for x in ranking], reverse=True)
        p_margin = ps[0] - ps[1] if len(ps) >= 2 else ps[0]
        recs.append({"qid": qid, "gold": gold, "stu": stu_top, "vote": vote_top,
                     "v_margin": v_margin, "p_margin": p_margin,
                     "stu_ok": stu_top == gold, "vote_ok": vote_top == gold})

N = len(recs)
print(f"N={N}, 学生={sum(r['stu_ok'] for r in recs)}, 票数={sum(r['vote_ok'] for r in recs)}")

# 细分桶: v_margin x p_margin 的 stu/vote acc (更细粒度)
print("\n--- 细分桶 ---")
print(f"{'v/p':>8}", end="")
pbins = [0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.01]
vbins = [0, 0.1, 0.2, 0.3, 0.4, 0.6, 1.01]
for j in range(len(pbins)-1):
    print(f"  p[{pbins[j]:.1f},{pbins[j+1]:.1f})", end="")
print()
for i in range(len(vbins)-1):
    print(f"v[{vbins[i]:.1f},{vbins[i+1]:.1f})", end="")
    for j in range(len(pbins)-1):
        sub = [r for r in recs if vbins[i] <= r["v_margin"] < vbins[i+1]
               and pbins[j] <= r["p_margin"] < pbins[j+1]]
        if not sub:
            print(f"    {'-':>12}", end="")
            continue
        sa = sum(r["stu_ok"] for r in sub)/len(sub)
        va = sum(r["vote_ok"] for r in sub)/len(sub)
        mark = "S" if sa > va else "V"
        print(f"  {sa:.2f}/{va:.2f}{mark}", end="")
    print()

# 网格搜索: 三段路由 [v>=v_th: 票] [v<v_th, p>=p_th: 学生] [else: 票]
print("\n--- 网格搜索三段路由 ---")
best = (0, None)
results = []
for v_th in [0.3, 0.35, 0.4, 0.45, 0.5]:
    for p_th in [0.3, 0.4, 0.5, 0.6]:
        correct = 0
        for r in recs:
            if r["v_margin"] >= v_th:
                correct += r["vote_ok"]
            elif r["p_margin"] >= p_th:
                correct += r["stu_ok"]
            else:
                correct += r["vote_ok"]
        acc = correct / N
        results.append((acc, v_th, p_th, correct))
        if acc > best[0]:
            best = (acc, (v_th, p_th), correct)
for acc, v_th, p_th, correct in sorted(results, reverse=True)[:8]:
    print(f"  v>={v_th} 票 | p>={p_th} 模 | else 票: {correct}/{N} = {acc:.4f}")

# 变体: else 桶用学生 (完全不信票)
print("\n--- 变体: else 桶用学生 ---")
for v_th in [0.4, 0.5]:
    for p_th in [0.4, 0.5]:
        correct = 0
        for r in recs:
            if r["v_margin"] >= v_th:
                correct += r["vote_ok"]
            elif r["p_margin"] >= p_th:
                correct += r["stu_ok"]
            else:
                correct += r["stu_ok"]
        print(f"  v>={v_th} 票 | p>={p_th} 模 | else 模: {correct}/{N} = {correct/N:.4f}")

# 检查最优路由下各桶构成
print("\n--- 最优路由桶构成检查 ---")
v_th, p_th = best[1]
for name, cond in [("v>=th", lambda r: r["v_margin"] >= v_th),
                   ("p>=th", lambda r: r["v_margin"] < v_th and r["p_margin"] >= p_th),
                   ("else", lambda r: r["v_margin"] < v_th and r["p_margin"] < p_th)]:
    sub = [r for r in recs if cond(r)]
    sa = sum(r["stu_ok"] for r in sub)
    va = sum(r["vote_ok"] for r in sub)
    print(f"  {name}: n={len(sub)} stu={sa} vote={va}")
