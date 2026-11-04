#!/usr/bin/env python3
"""基于真实数据测量各 agent 含检索的 token 成本，推算 Phase 3 总花费
抽样 N 题，用 V1 配置构建 A2/A3/A4 完整 prompt（含检索），tokenizer 实测 token。
"""
import json, os, sys
sys.path.insert(0, "/root/autodl-tmp/scripts")
from ablation_config import get_deps, get_sys, build_user_text, get_traj_report
from transformers import AutoTokenizer

BASE = "/root/autodl-tmp"
N_SAMPLE = 25
IN_TRAJ = f"{BASE}/teacher_trajectories_t3_retrieval.jsonl"
PAYLOADS = f"{BASE}/teacher_payloads.jsonl"

def compact(o): return json.dumps(o, ensure_ascii=False, separators=(",", ":"))

# tokenizer
tok = AutoTokenizer.from_pretrained(f"{BASE}/models/Qwen3.8-27B", trust_remote_code=True)

# payloads
qid2item = {}
with open(PAYLOADS) as f:
    for line in f:
        r = json.loads(line); qid2item[int(r["QuestionId"])] = r

# retriever
from retriever import Retriever, build_injection_text
retriever = Retriever()

# sample ok trajectories
samples = []
with open(IN_TRAJ) as f:
    for line in f:
        r = json.loads(line)
        if r.get("status") == "ok":
            samples.append(r)
            if len(samples) >= N_SAMPLE: break

# system prompt token (same COMMON, measure once per agent)
sys_tok = {a: len(tok.encode(get_sys("v1", a))) for a in ["A2", "A3", "A4"]}

# accumulate
inp = {"A2": 0, "A3": 0, "A4": 0}   # user prompt tokens (incl retrieval)
out = {"A2": 0, "A3": 0, "A4": 0}   # output JSON tokens
n = 0
for r in samples:
    qid = int(r["QuestionId"]); t = r["trajectory"]; item = qid2item[qid]
    user_text = item["user"]
    cases = retriever.retrieve(item)
    cases_text = build_injection_text(cases) if cases else ""

    # V1: A2 deps=[] (no A1), A3 deps=[A2], A4 deps=[A2,A3]
    reports = {}
    # build in order
    # A2
    a2_user = build_user_text(user_text, [], {}, cases_text)
    inp["A2"] += len(tok.encode(a2_user))
    out["A2"] += len(tok.encode(compact(t["examinations"])))
    reports["A2"] = get_traj_report(t, "A2")
    # A3
    a3_user = build_user_text(user_text, ["A2"], {"A2": reports["A2"]}, cases_text)
    inp["A3"] += len(tok.encode(a3_user))
    out["A3"] += len(tok.encode(compact(t["critiques"])))
    reports["A3"] = get_traj_report(t, "A3")
    # A4
    a4_user = build_user_text(user_text, ["A2", "A3"],
                              {"A2": reports["A2"], "A3": reports["A3"]}, cases_text)
    inp["A4"] += len(tok.encode(a4_user))
    out["A4"] += len(tok.encode(compact({"ranking": t["ranking"], "disputed": t.get("disputed"),
                                         "dispute_reason": t.get("dispute_reason", "")})))
    n += 1

# average per question (add system tokens once per agent call)
avg = {}
for a in ["A2", "A3", "A4"]:
    avg[a] = {"in": inp[a]/n + sys_tok[a], "out": out[a]/n}

print(f"=== Per-agent token cost (avg over {n} sampled questions, V1 with retrieval) ===")
tot_in = tot_out = 0
for a in ["A2", "A3", "A4"]:
    c = avg[a]
    print(f"{a}: input={c['in']:.0f} output={c['out']:.0f}  cost=¥{(c['in']*1+c['out']*4)/1e6:.6f}")
    tot_in += c["in"]; tot_out += c["out"]

# variant bundles (per question, off-peak ¥1/M in ¥4/M out)
def bundle_cost(agents):
    i = sum(avg[a]["in"] for a in agents)
    o = sum(avg[a]["out"] for a in agents)
    return i, o, (i*1 + o*4)/1e6

TOTAL_Q = 14754
v1i, v1o, v1pq = bundle_cost(["A2", "A3", "A4"])
v2i, v2o, v2pq = bundle_cost(["A3", "A4"])
v3i, v3o, v3pq = bundle_cost(["A4"])

print()
print("=== Per-question & full-variant cost (14754 questions, off-peak) ===")
for name, agents, pq in [("V1 (A2+A3+A4)", ["A2","A3","A4"], v1pq),
                         ("V2 (A3+A4)", ["A3","A4"], v2pq),
                         ("V3 (A4)", ["A4"], v3pq)]:
    print(f"{name}: ¥{pq:.6f}/q -> ¥{pq*TOTAL_Q:.2f} full")

v1_full = v1pq*TOTAL_Q; v2_full = v2pq*TOTAL_Q; v3_full = v3pq*TOTAL_Q
p3_total = v1_full + v2_full + v3_full

print()
print(f"Phase 3 total: V1 ¥{v1_full:.0f} + V2 ¥{v2_full:.0f} + V3 ¥{v3_full:.0f} = ¥{p3_total:.0f}")

# reconcile with user's actual spend: Phase2 + V1@51.5% = ¥150
# measured V1 full implies Phase2 via ratio; just present both
print()
print("=== Reconciliation with actual bill ===")
print(f"Measured V1 full = ¥{v1_full:.0f}; V1 already spent (~51.5%) ~= ¥{v1_full*0.515:.0f}")
print(f"User says Phase2 + V1-so-far = ¥150")
# infer phase2
phase2_inferred = 150 - v1_full*0.515
print(f"-> implied Phase2 one-time = ¥{phase2_inferred:.0f}")
print()
grand = phase2_inferred + p3_total
print(f"=== GRAND TOTAL (Phase2 + all Phase3) ===")
print(f"¥{phase2_inferred:.0f} (Phase2) + ¥{p3_total:.0f} (Phase3) = ¥{grand:.0f}")
print(f"Already spent: ¥150 | Remaining to finish: ¥{grand-150:.0f}")
