#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CV woA4 离线重算（纯 CPU，秒级）——语义与补丁后 eval_student_pipeline --drop A4 完全一致：
跳过 A4 生成，final_pick 仅由 route_t=0.3 票数路由兜底（margin>=0.3 取票数 top1，否则 None）。
背景：_chain_cv.sh 的 woA4 格因 eval 脚本缺 drop-A4 支持而实际跑了完整 A4（产物语义错误），
本脚本从 cv_payloads 内嵌票数直接重算真值，输出 ablation/student_cv_woA4_true.jsonl。
"""
import json

IN = "/root/autodl-tmp/cv_payloads.jsonl"
OUT = "/root/autodl-tmp/ablation/student_cv_woA4_true.jsonl"
ROUTE_T = 0.3

ok = routed_n = 0
n = 0
with open(IN, encoding="utf-8") as f, open(OUT, "w", encoding="utf-8") as g:
    for line in f:
        it = json.loads(line)
        n += 1
        votes = {c: int(v) for c, v in it["votes"].items()}
        ordered = sorted(votes.values(), reverse=True)
        top, second = ordered[0], (ordered[1] if len(ordered) > 1 else 0)
        total = sum(max(v, 0) for v in votes.values())
        margin = (top - second) / max(total, 1)
        tops = [c for c, v in votes.items() if v == top]
        vtop = tops[0] if tops else None
        routed = vtop is not None and margin >= ROUTE_T
        final_pick = vtop if routed else None
        correct = (final_pick == it["gold_letter"])
        ok += correct
        routed_n += routed
        g.write(json.dumps({
            "status": "ok", "QuestionId": it["QuestionId"],
            "gold_letter": it["gold_letter"], "student_top_letter": final_pick,
            "correct": correct, "disputed": False, "a4_ranking": [],
            "sc_top1_count": None, "votes": votes, "vote_margin": round(margin, 4),
            "vote_top_letter": vtop, "routed": routed, "a1_ok": True, "a2_ok": True,
            "a3_ok": True, "a4_ok": False, "a4_preview": "", "a3_injected": False,
            "use_retrieval": False, "n_retrieved_cases": 0,
        }, ensure_ascii=False) + "\n")

print(f"n={n} acc={ok/max(n,1):.4f} routed={routed_n} "
      f"unrouted_none={n - routed_n} -> {OUT}")
