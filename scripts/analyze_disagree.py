import json
from collections import defaultdict

scenario_stats = defaultdict(lambda: {"agree": 0, "disagree": 0})
total_pt = 0
total_ct = 0
total_n = 0

with open("/root/autodl-tmp/no_accepted_a4_results_100.jsonl") as f:
    for line in f:
        r = json.loads(line)
        if "error" in r:
            continue
        scn = r["scenario"]
        if r["agree"]:
            scenario_stats[scn]["agree"] += 1
        else:
            scenario_stats[scn]["disagree"] += 1
        total_pt += r.get("pt", 0)
        total_ct += r.get("ct", 0)
        total_n += 1

print(f"=== 100 题 token 成本 ===")
print(f"  pt={total_pt} ct={total_ct} cost=¥{total_pt/1e6*1 + total_ct/1e6*4:.4f}")
print(f"  per question: pt={total_pt/total_n:.0f} ct={total_ct/total_n:.0f} cost=¥{(total_pt/1e6*1 + total_ct/1e6*4)/total_n*1000:.3f}/1000q")
print(f"  扩展到 1000 题: ¥{(total_pt/1e6*1 + total_ct/1e6*4)*10:.2f}")
print()
print(f"=== 分歧分布（A4 != 票数）===")
print(f"{'场景':<14} {'agree':>6} {'disagree':>9} {'total':>6} {'分歧率':>8}")
print("-" * 50)
total_disagree = 0
total_total = 0
for scn in ["zero_vote", "tied_vote", "clear"]:
    a = scenario_stats[scn]["agree"]
    d = scenario_stats[scn]["disagree"]
    t = a + d
    rate = d / t * 100 if t else 0
    print(f"{scn:<14} {a:>6} {d:>9} {t:>6} {rate:>7.1f}%")
    total_disagree += d
    total_total += t
print("-" * 50)
print(f"{'总计':<14} {sum(s['agree'] for s in scenario_stats.values()):>6} "
      f"{total_disagree:>9} {total_total:>6} {total_disagree/total_total*100:>7.1f}%")
print()
print(f"=== 分议题清单（供人工标注）===")
print("qid, scenario, vote_top1, a4_top1, max_score")
with open("/root/autodl-tmp/no_accepted_a4_results_100.jsonl") as f:
    for line in f:
        r = json.loads(line)
        if "error" in r:
            continue
        if not r["agree"]:
            print(f"  qid={r['qid']} {r['scenario']:<12} vote={r['vote_top1']} a4={r['a4_top1']} max_score={r.get('max_score','-')}")
