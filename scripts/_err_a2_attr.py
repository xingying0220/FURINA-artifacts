# -*- coding: utf-8 -*-
"""错误 stage 归因: 对 535 道错题, 查 A2 阶段缓存中对 gold / 学生所选 的判决
分类:
  A2_kill_gold      A2 把 gold 判 fail -> 直接误导 A4
  A2_caught_ignored A2 把学生所选判 fail, 但 A4/路由仍选它 -> A4 层问题
  A2_no_signal      两者都 pass/unverifiable -> A2 没检出差异, 能力缺口
"""
import json

BASE = "/root/autodl-tmp"
STU = f"{BASE}/ablation/student_full_single.jsonl"
A2C = f"{BASE}/stage_cache/combo_A2.jsonl"

stu = {}
for line in open(STU, encoding="utf-8"):
    r = json.loads(line)
    if r.get("status") == "ok" and r.get("student_top_letter"):
        stu[int(r["QuestionId"])] = r

# 探测缓存 schema
a2 = {}
first = True
for line in open(A2C, encoding="utf-8"):
    r = json.loads(line)
    if first:
        print("A2 cache KEYS:", sorted(r.keys()))
        print("A2 cache SAMPLE:", json.dumps(r, ensure_ascii=False)[:600])
        first = False
    qid = r.get("QuestionId") or r.get("qid")
    a2[int(qid)] = r


def get_exam(rec):
    """从缓存记录中抽取 examinations dict, 兼容多种结构"""
    for k in ("a2_out", "out", "parsed", "output", "result", "response", "text", "raw"):
        v = rec.get(k)
        if v is None:
            continue
        if isinstance(v, str):
            s = v.find("{")
            if s < 0:
                continue
            try:
                v = json.loads(v[s:])
            except Exception:
                continue
        if isinstance(v, dict):
            if "examinations" in v:
                return v["examinations"]
            # 可能本身就是 examinations: {A: {...}, B: {...}}
            if all(isinstance(x, dict) and "code_verifiable" in x for x in v.values()):
                return v
    if "examinations" in rec:
        return rec["examinations"]
    return None


def verdict(exam, letter):
    if not exam:
        return "missing"
    e = exam.get(letter)
    if not isinstance(e, dict):
        return "missing"
    return e.get("code_verifiable", "missing")


def seg_of(votes):
    vs = list(votes.values())
    if not vs:
        return "none"
    mx = max(vs)
    if mx == 0:
        return "zero"
    return "tied" if sum(1 for v in vs if v == mx) > 1 else "top"


cats = {}
miss_cache = 0
for q, s in stu.items():
    if s["student_top_letter"] == s["gold_letter"]:
        continue
    rec = a2.get(q)
    if rec is None:
        miss_cache += 1
        continue
    exam = get_exam(rec)
    gold, chosen = s["gold_letter"], s["student_top_letter"]
    vg, vc = verdict(exam, gold), verdict(exam, chosen)
    if vg == "fail":
        cat = "A2_kill_gold"
    elif vc == "fail":
        cat = "A2_caught_ignored"
    elif vg == "missing":
        cat = "A2_schema_missing"
    else:
        cat = "A2_no_signal"
    seg = seg_of(s.get("votes", {}))
    key = (cat, seg)
    c = cats.setdefault(key, dict(n=0, routed=0, ex=[]))
    c["n"] += 1
    c["routed"] += bool(s.get("routed"))
    if len(c["ex"]) < 4:
        c["ex"].append((q, vg, vc))

print(f"\n错题总数=535  缓存未命中={miss_cache}")
print(f"{'category':22s} {'seg':5s} {'n':>4s} {'routed':>6s}  examples(qid,verdict_gold,verdict_chosen)")
for (cat, seg), c in sorted(cats.items(), key=lambda x: -x[1]["n"]):
    print(f"{cat:22s} {seg:5s} {c['n']:4d} {c['routed']:6d}  {c['ex'][:3]}")

# 汇总(跨段)
print("\n跨段汇总:")
agg = {}
for (cat, seg), c in cats.items():
    agg[cat] = agg.get(cat, 0) + c["n"]
for k, v in sorted(agg.items(), key=lambda x: -x[1]):
    print(f"  {k:22s} {v:4d}  ({v/535:.1%})")
