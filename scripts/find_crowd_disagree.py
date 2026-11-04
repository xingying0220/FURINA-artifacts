#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""寻找：金标=采纳答案、采纳答案票数非最高、且教师高置信选对的真实案例"""
import json

VAL_PAYLOADS = "/root/autodl-tmp/val_payloads.jsonl"
TRAJ = "/root/autodl-tmp/teacher_val_trajectories.jsonl"

payloads = {}
for line in open(VAL_PAYLOADS, encoding="utf-8"):
    try:
        r = json.loads(line)
        payloads[int(r["QuestionId"])] = r
    except Exception:
        pass

trajs = {}
for line in open(TRAJ, encoding="utf-8"):
    try:
        r = json.loads(line)
        if r.get("status") == "ok":
            trajs[int(r["QuestionId"])] = r
    except Exception:
        pass

print(f"payloads={len(payloads)} trajs={len(trajs)}")

k0 = next(iter(payloads))
p0 = payloads[k0]
print("payload keys:", list(p0.keys()))
print("cand_map sample:", json.dumps(p0.get("cand_map"), ensure_ascii=False)[:800])
print("accepted sample:", repr(p0.get("accepted"))[:200])
print("gold_letter sample:", p0.get("gold_letter"))


def get_score(entry):
    if isinstance(entry, dict):
        for k in ("score", "votes", "up_votes", "upvote_count"):
            if k in entry:
                return entry[k]
    elif isinstance(entry, (int, float)):
        return entry
    return None


def find_accepted_letter(p):
    acc = p.get("accepted")
    cm = p.get("cand_map") or {}
    if isinstance(acc, str) and acc in cm:
        return acc
    if isinstance(acc, (int, str)):
        try:
            acc_id = int(acc)
            for L, e in cm.items():
                if isinstance(e, dict):
                    for k in ("answer_id", "id", "Id"):
                        if k in e and int(e[k]) == acc_id:
                            return L
        except Exception:
            pass
    for L, e in cm.items():
        if isinstance(e, dict) and (e.get("is_accepted") or e.get("accepted") or e.get("is_accepted_answer")):
            return L
    return None


results = []
relaxed = []
for qid, p in payloads.items():
    t = trajs.get(qid)
    if not t:
        continue
    traj = t.get("trajectory") or {}
    ranking = traj.get("ranking") or []
    if len(ranking) < 2:
        continue
    gold = p.get("gold_letter")
    cm = p.get("cand_map") or {}
    if not gold or gold not in cm:
        continue
    acc_letter = find_accepted_letter(p)
    scores = {L: get_score(e) for L, e in cm.items()}
    if any(v is None for v in scores.values()):
        continue
    others = {L: s for L, s in scores.items() if L != gold}
    if not others:
        continue
    top_vote_letter = max(others, key=lambda L: others[L])
    if others[top_vote_letter] <= scores[gold]:
        continue
    vote_gap = others[top_vote_letter] - scores[gold]
    p1 = ranking[0].get("p_best") or 0
    p2 = ranking[1].get("p_best") or 0
    top = ranking[0].get("candidate")
    disputed = bool(traj.get("disputed"))
    if top != gold or disputed:
        continue
    margin = p1 - p2
    row = {
        "qid": qid, "gold": gold, "acc_letter": acc_letter,
        "scores": scores, "top_vote_letter": top_vote_letter,
        "vote_gap": vote_gap, "p1": round(p1, 3), "p2": round(p2, 3),
        "margin": round(margin, 3), "n_cands": len(cm),
    }
    if acc_letter == gold and margin >= 0.25 and p1 >= 0.6:
        results.append(row)
    elif margin >= 0.15:
        relaxed.append(row)

results.sort(key=lambda r: (r["vote_gap"], r["margin"]), reverse=True)
relaxed.sort(key=lambda r: (r["vote_gap"], r["margin"]), reverse=True)
print(f"\n=== STRICT qualified (acc==gold, margin>=0.25, p1>=0.6): {len(results)} ===")
for r in results[:10]:
    print(json.dumps(r, ensure_ascii=False))
print(f"\n=== RELAXED (margin>=0.15): {len(relaxed)} ===")
for r in relaxed[:10]:
    print(json.dumps(r, ensure_ascii=False))

best = results[0] if results else (relaxed[0] if relaxed else None)
if best:
    qid = best["qid"]
    dump = {"meta": best, "payload": payloads[qid], "trajectory": trajs[qid].get("trajectory")}
    with open("/root/autodl-tmp/best_crowd_case.json", "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False, indent=1)
    print(f"\nsaved best qid={qid} -> /root/autodl-tmp/best_crowd_case.json")
    print("=== best trajectory ===")
    print(json.dumps(trajs[qid].get("trajectory"), ensure_ascii=False, indent=1)[:4000])
