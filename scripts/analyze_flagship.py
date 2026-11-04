import json, random

PATH = "/root/autodl-tmp/flagship_baseline.jsonl"

zs = {}      # qid -> dict(gold, ranking p list, pt, ct)
cot = {}
for line in open(PATH, encoding="utf-8"):
    r = json.loads(line)
    if r.get("status") != "ok":
        continue
    ps = [x["p_best"] for x in r["ranking"]]
    rec = {"gold": bool(r["gold_agreement"]), "ps": ps,
           "gold_idx": next((i for i, x in enumerate(r["ranking"])
                             if x["candidate"] == r.get("gold_letter")), None)}
    if r["mode"] == "zs":
        zs[r["QuestionId"]] = rec
    elif r["mode"] == "cot":
        rec["gold_idx"] = next((i for i, x in enumerate(r["ranking"])
                                if x["candidate"] == r.get("gold_letter")), None)
        cot[r["QuestionId"]] = rec

def mrr_of(rec):
    gi = rec["gold_idx"]
    if gi is None:
        return 0.0
    order = sorted(range(len(rec["ps"])), key=lambda i: -rec["ps"][i])
    rank = order.index(gi) + 1
    return 1.0 / rank

def report(name, qids, src):
    n = len(qids)
    acc = sum(src[q]["gold"] for q in qids) / n
    mrr = sum(mrr_of(src[q]) for q in qids) / n
    print(f"{name:28s} n={n:4d}  gold@1={acc:.4f}  MRR={mrr:.4f}")
    return acc

paired = sorted(set(zs) & set(cot))
print("=" * 64)
print("OVERALL (each on its own covered set)")
print("=" * 64)
report("V4-Pro zero-shot", sorted(zs), zs)
report("V4-Pro +CoT", sorted(cot), cot)

print()
print("=" * 64)
print("PAIRED zs vs CoT (same questions)")
print("=" * 64)
acc_zs = report("zero-shot [paired]", paired, zs)
acc_cot = report("+CoT [paired]", paired, cot)

# margin strata based on ZERO-SHOT ranking (pre-registered rule)
def margin(q):
    ps = sorted(zs[q]["ps"], reverse=True)
    return ps[0] - ps[1]

disp = [q for q in paired if margin(q) < 0.15]
firm = [q for q in paired if margin(q) >= 0.15]

print()
print("=" * 64)
print("STRATIFIED BY DISPUTE (zs top1-top2 margin < 0.15)")
print("=" * 64)
for nm, grp in [("DISPUTED", disp), ("HIGH-CONSENSUS", firm)]:
    az = sum(zs[q]["gold"] for q in grp) / len(grp)
    ac = sum(cot[q]["gold"] for q in grp) / len(grp)
    n01 = sum((not zs[q]["gold"]) and cot[q]["gold"] for q in grp)   # cot fixed it
    n10 = sum(zs[q]["gold"] and (not cot[q]["gold"]) for q in grp)   # cot broke it
    print(f"{nm:16s} n={len(grp):4d}  zs={az:.4f} cot={ac:.4f} "
          f"diff={ac-az:+.4f}  cot_fixed={n01} cot_broke={n10}")

# bootstrap CIs + McNemar
def boot_ci(grp, B=8000):
    random.seed(1)
    d = []
    n = len(grp)
    for _ in range(B):
        idx = [random.randrange(n) for _ in range(n)]
        dz = sum(zs[grp[i]]["gold"] for i in idx) / n
        dc = sum(cot[grp[i]]["gold"] for i in idx) / n
        d.append(dc - dz)
    d.sort()
    return d[int(.025 * B)], d[int(.975 * B)]

def mcnemar(grp):
    n01 = sum((not zs[q]["gold"]) and cot[q]["gold"] for q in grp)
    n10 = sum(zs[q]["gold"] and (not cot[q]["gold"]) for q in grp)
    # two-sided exact binomial p on discordants
    from math import comb
    k = min(n01, n10); nn = n01 + n10
    p = 2 * sum(comb(nn, i) for i in range(k + 1)) / 2 ** nn
    return n01, n10, min(p, 1.0)

print()
print("=" * 64)
print("INFERENCE (bootstrap 95% CI of cot-zs diff; exact McNemar)")
print("=" * 64)
for nm, grp in [("ALL PAIRED", paired), ("DISPUTED", disp), ("FIRM", firm)]:
    lo, hi = boot_ci(grp)
    n01, n10, p = mcnemar(grp)
    print(f"{nm:16s} CI=[{lo:+.4f},{hi:+.4f}] ({lo*100:+.1f}..{hi*100:+.1f} pts) "
          f"discordant fixed/broke={n01}/{n10} McNemar_p={p:.4f}")

# INTERACTION: does the CoT effect differ by dispute stratum? (difference-in-differences)
print()
print("=" * 64)
print("MODERATION / INTERACTION (disputed effect minus firm effect)")
print("=" * 64)
random.seed(2)
contrasts = []
for _ in range(10000):
    def acc_diff(grp):
        idx = [random.randrange(len(grp)) for _ in range(len(grp))]
        dz = sum(zs[grp[i]]["gold"] for i in idx) / len(grp)
        dc = sum(cot[grp[i]]["gold"] for i in idx) / len(grp)
        return dc - dz
    contrasts.append(acc_diff(disp) - acc_diff(firm))
contrasts.sort()
lo, hi = contrasts[int(.025 * len(contrasts))], contrasts[int(.975 * len(contrasts))]
obs = (sum(cot[q]["gold"] for q in disp) - sum(zs[q]["gold"] for q in disp)) / len(disp) \
    - (sum(cot[q]["gold"] for q in firm) - sum(zs[q]["gold"] for q in firm)) / len(firm)
p_one = sum(1 for c in contrasts if c <= 0) / len(contrasts)
print(f"observed interaction contrast = {obs:+.4f} ({obs*100:+.1f} pts)")
print(f"bootstrap 95% CI = [{lo:+.4f},{hi:+.4f}] ({lo*100:+.1f}..{hi*100:+.1f} pts)")
print(f"one-sided P(contrast<=0) = {p_one:.4f}")
