# -*- coding: utf-8 -*-
"""机制分析：为什么学生(0.7119)能反超老师(0.6399)?
- 逐题对齐 teacher vs student，拆 fixed/regressed，按票数分段归因
- 票数先验贡献（routed / vote_top）
- 训练轨迹的 gold 过滤保留率（老师自身错误被滤除的比例）
"""
import json

STU = "/root/autodl-tmp/ablation/student_full_single.jsonl"
TEA = "/root/autodl-tmp/teacher_val_trajectories.jsonl"
TRAJ_ALL = "/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl"
TRAJ_COR = "/root/autodl-tmp/teacher_trajectories_t3ret_correct.jsonl"


def load_stu(p):
    d = {}
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        if r.get("status") == "ok" and "student_top_letter" in r:
            d[int(r["QuestionId"])] = r
    return d


def load_tea(p):
    d = {}
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        d[int(r["QuestionId"])] = r
    return d


def seg_of(votes):
    vs = list(votes.values())
    if not vs:
        return "none"
    mx = max(vs)
    if mx == 0:
        return "zero"
    return "tied" if sum(1 for v in vs if v == mx) > 1 else "top"


stu = load_stu(STU)
tea = load_tea(TEA)
qids = sorted(set(stu) & set(tea))
print(f"student n={len(stu)}  teacher n={len(tea)}  joined n={len(qids)}")

segs = ["zero", "tied", "top", "ALL"]
agg = {s: dict(n=0, tea=0, stu=0, vot=0, fixed=0, regressed=0, both_ok=0, both_wr=0,
               fix_vot=0, dis_t=0, dis_s=0) for s in segs}

for q in qids:
    s, t = stu[q], tea[q]
    gold = s["gold_letter"]
    stutop = s["student_top_letter"]
    teatop = t["teacher_top_letter"]
    vtop = s.get("vote_top_letter")
    seg = seg_of(s.get("votes", {}))
    for key in (seg, "ALL"):
        a = agg[key]
        a["n"] += 1
        a["tea"] += (teatop == gold)
        a["stu"] += (stutop == gold)
        a["vot"] += (vtop == gold)
        tk, sk = (teatop == gold), (stutop == gold)
        if sk and not tk:
            a["fixed"] += 1
            a["fix_vot"] += (stutop == vtop)
        elif tk and not sk:
            a["regressed"] += 1
        elif sk and tk:
            a["both_ok"] += 1
        else:
            a["both_wr"] += 1
        a["dis_t"] += bool(t.get("disputed") in (True, "True"))
        a["dis_s"] += bool(s.get("disputed"))

print("\n分段 | n | teacher | student | votes | Δ(stu-tea) | fixed | regressed | net")
for s in ["zero", "tied", "top", "ALL"]:
    a = agg[s]
    n = max(a["n"], 1)
    d = (a["stu"] - a["tea"]) / n
    print(f"{s:6s} | {a['n']:4d} | {a['tea']/n:.4f} | {a['stu']/n:.4f} | {a['vot']/n:.4f} "
          f"| {d:+.4f} | {a['fixed']:4d} | {a['regressed']:4d} | {a['fixed']-a['regressed']:+4d}")

a = agg["ALL"]
print(f"\n净增益 = fixed-regressed = {a['fixed']-a['regressed']} "
      f"(fixed={a['fixed']}, regressed={a['regressed']})")
print(f"老师错学生对(fixed)中，学生选票数最高者: {a['fix_vot']}/{a['fixed']} = "
      f"{a['fix_vot']/max(a['fixed'],1):.4f}")

# routed（route_t=0.3 强制跟票）
routed = [r for r in stu.values() if r.get("routed")]
nrouted = [r for r in stu.values() if not r.get("routed")]
ra = sum(1 for r in routed if r["student_top_letter"] == r["gold_letter"])
na = sum(1 for r in nrouted if r["student_top_letter"] == r["gold_letter"])
print(f"\nroute_t=0.3 触发(routed): {len(routed)}  acc={ra/max(len(routed),1):.4f}")
print(f"未触发:                     {len(nrouted)}  acc={na/max(len(nrouted),1):.4f}")

# disputed
print(f"\nteacher disputed={a['dis_t']}/{a['n']}={a['dis_t']/a['n']:.4f}  "
      f"student disputed={a['dis_s']}/{a['n']}={a['dis_s']/a['n']:.4f}")

# gold 过滤保留率
def cnt(p):
    n = 0
    for _ in open(p, encoding="utf-8"):
        n += 1
    return n
try:
    na_all, na_cor = cnt(TRAJ_ALL), cnt(TRAJ_COR)
    print(f"\n训练轨迹 gold 过滤: all={na_all} correct={na_cor} "
          f"=> keep={na_cor/max(na_all,1):.4f} (滤除 {1-na_cor/max(na_all,1):.4f})")
except FileNotFoundError as e:
    print("traj file missing:", e)
