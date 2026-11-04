# -*- coding: utf-8 -*-
"""限定条件版退守: 仅在 [唯一最高票 且 margin>=th] 时改用票数
数据: ablation/student_full_single.jsonl (n=1857, 3ep 主配置)
"""
import json

PATH = "/root/autodl-tmp/ablation/student_full_single.jsonl"


def load(p):
    rows = []
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        if r.get("status") == "ok" and "student_top_letter" in r:
            rows.append(r)
    return rows


def margin_of(r):
    rk = r.get("a4_ranking") or []
    ps = sorted([float(x.get("p_best", 0)) for x in rk], reverse=True)
    return (ps[0] - ps[1]) if len(ps) >= 2 else 1.0


def unique_top(r):
    vs = list((r.get("votes") or {}).values())
    if not vs:
        return False
    mx = max(vs)
    return sum(1 for v in vs if v == mx) == 1


rows = load(PATH)
n = len(rows)
base = sum(1 for r in rows if r["student_top_letter"] == r["gold_letter"]) / n

S = [r for r in rows if unique_top(r)]
print(f"total n={n}  base_model={base:.4f}")
sm = sum(1 for r in S if r["student_top_letter"] == r["gold_letter"]) / len(S)
sv = sum(1 for r in S if r["vote_top_letter"] == r["gold_letter"]) / len(S)
print(f"[唯一最高票] n={len(S)}  model={sm:.4f}  votes={sv:.4f}  "
      f"diff={sum(1 for r in S if r['student_top_letter'] != r['vote_top_letter'])}")

print("\n[唯一最高票 内的 margin 桶]")
print("| margin桶 | n | model | votes | 谁赢 |")
print("|---|---|---|---|---|")
for lo, hi in [(0.0, 0.15), (0.15, 0.30), (0.30, 0.45), (0.45, 0.60),
               (0.60, 0.80), (0.80, 1.01)]:
    sub = [r for r in S if lo <= margin_of(r) < hi]
    if not sub:
        continue
    m = sum(1 for r in sub if r["student_top_letter"] == r["gold_letter"]) / len(sub)
    v = sum(1 for r in sub if r["vote_top_letter"] == r["gold_letter"]) / len(sub)
    win = "votes" if v > m else ("model" if m > v else "tie")
    print(f"| [{lo:.2f},{hi:.2f}) | {len(sub)} | {m:.4f} | {v:.4f} | {win} |")


def eval_on(sub_pred, th, need_diff=True):
    """sub_pred(r)=是否属于限定子集; 在子集内 margin>=th 时改用票数
    need_diff=是否要求 model/votes 分歧才改"""
    ok = 0
    gain = loss = 0
    for r in rows:
        st, vt, gd = r["student_top_letter"], r["vote_top_letter"], r["gold_letter"]
        flip = sub_pred(r) and margin_of(r) >= th
        if need_diff and st == vt:
            flip = False
        pick = vt if flip else st
        if pick == gd:
            ok += 1
        if flip:
            if vt == gd and st != gd:
                gain += 1
            elif st == gd and vt != gd:
                loss += 1
    return ok / len(rows), gain, loss, gain - loss


print("\n=== 规则C: 唯一最高票 且 margin>=th -> 改用票数 ===")
best = None
for i in range(0, 20):
    th = i * 0.05
    a, g, l, net = eval_on(unique_top, th, True)
    if best is None or a > best[1]:
        best = (th, a, g, l, net)
    if th in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        print(f"th={th:.2f} acc={a:.4f} 改对{g} 改错{l} 净{net:+d} Δ={a-base:+.4f}")
print(f"BEST th={best[0]:.2f} acc={best[1]:.4f} 改对{best[2]} 改错{best[3]} "
      f"净{best[4]:+d} Δ={best[1]-base:+.4f}")

# 对照组: 不加"唯一最高票"限定的 Rule B (全量 margin>=th)
print("\n=== 对照: 不加唯一最高票限定 (全量 margin>=th) ===")
bestB = None
for i in range(0, 20):
    th = i * 0.05
    a, g, l, net = eval_on(lambda r: True, th, True)
    if bestB is None or a > bestB[1]:
        bestB = (th, a, g, l, net)
print(f"BEST th={bestB[0]:.2f} acc={bestB[1]:.4f} 净{bestB[4]:+d} Δ={bestB[1]-base:+.4f}")

print("\n=== 窄带扫描: 唯一最高票 且 margin∈[a,b) -> 改用票数 ===")
print("| 带 | n带内 | 带内model | 带内votes | 改对 | 改错 | 净 | 全局Δ |")
print("|---|---|---|---|---|---|---|---|")
for a, b in [(0.15, 0.30), (0.30, 0.45), (0.45, 0.60), (0.60, 0.80),
             (0.60, 0.70), (0.70, 0.80), (0.80, 1.01), (0.55, 0.85)]:
    pred = (lambda a=a, b=b: (lambda r: unique_top(r) and a <= margin_of(r) < b))()
    band = [r for r in rows if pred(r)]
    if not band:
        continue
    m = sum(1 for r in band if r["student_top_letter"] == r["gold_letter"]) / len(band)
    v = sum(1 for r in band if r["vote_top_letter"] == r["gold_letter"]) / len(band)
    acc_g, g, l, net = eval_on(pred, 0.0, True)
    print(f"| [{a:.2f},{b:.2f}) | {len(band)} | {m:.4f} | {v:.4f} | {g} | {l} | {net:+d} | {acc_g-base:+.4f} |")
