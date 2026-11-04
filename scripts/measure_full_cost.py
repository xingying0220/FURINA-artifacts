#!/usr/bin/env python3
"""补测 Phase2 full（A1+A2+A3+A4，下游含 A1 报告）每题 token，
与 V1 实测配合，用真实账单 150 精确校准，给出无歧义总预算。"""
import json, sys
sys.path.insert(0, "/root/autodl-tmp/scripts")
from ablation_config import get_sys, build_user_text, get_traj_report
from transformers import AutoTokenizer

BASE = "/root/autodl-tmp"; N_SAMPLE = 25
def compact(o): return json.dumps(o, ensure_ascii=False, separators=(",", ":"))
tok = AutoTokenizer.from_pretrained(f"{BASE}/models/Qwen3.8-27B", trust_remote_code=True)

qid2item = {}
with open(f"{BASE}/teacher_payloads.jsonl") as f:
    for line in f:
        r = json.loads(line); qid2item[int(r["QuestionId"])] = r
from retriever import Retriever, build_injection_text
retriever = Retriever()

samples = []
with open(f"{BASE}/teacher_trajectories_t3_retrieval.jsonl") as f:
    for line in f:
        r = json.loads(line)
        if r.get("status") == "ok":
            samples.append(r)
            if len(samples) >= N_SAMPLE: break

sys_tok = {a: len(tok.encode(get_sys("full", a))) for a in ["A1","A2","A3","A4"]}
inp = {a:0 for a in ["A1","A2","A3","A4"]}; out = dict(inp); n=0
for r in samples:
    qid=int(r["QuestionId"]); t=r["trajectory"]; item=qid2item[qid]; u=item["user"]
    cases=retriever.retrieve(item); ct=build_injection_text(cases) if cases else ""
    reps={}
    # A1 no retrieval
    inp["A1"]+=len(tok.encode(build_user_text(u,[],[], "")))+0
    out["A1"]+=len(tok.encode(compact(t["profile"]))); reps["A1"]=get_traj_report(t,"A1")
    # A2
    inp["A2"]+=len(tok.encode(build_user_text(u,["A1"],{"A1":reps["A1"]},ct)))
    out["A2"]+=len(tok.encode(compact(t["examinations"]))); reps["A2"]=get_traj_report(t,"A2")
    # A3
    inp["A3"]+=len(tok.encode(build_user_text(u,["A1","A2"],{"A1":reps["A1"],"A2":reps["A2"]},ct)))
    out["A3"]+=len(tok.encode(compact(t["critiques"]))); reps["A3"]=get_traj_report(t,"A3")
    # A4
    inp["A4"]+=len(tok.encode(build_user_text(u,["A1","A2","A3"],reps,ct)))
    out["A4"]+=len(tok.encode(compact({"ranking":t["ranking"],"disputed":t.get("disputed"),
                                       "dispute_reason":t.get("dispute_reason","")})))
    n+=1

avg={a:{"in":inp[a]/n+sys_tok[a],"out":out[a]/n} for a in ["A1","A2","A3","A4"]}
def bcost(agents):
    i=sum(avg[a]["in"] for a in agents); o=sum(avg[a]["out"] for a in agents)
    return i,o,(i+o*4)/1e6
TQ=14754
p2i,p2o,p2pq=bcost(["A1","A2","A3","A4"])
# V1 from prior measurement (recompute here for ratio robustness)
v1i,v1o,v1pq=bcost(["A2","A3","A4"])  # NOTE: full-style; V1 actually drops A1 reports.
print("Per-agent full avg:", {a:(round(avg[a]['in']),round(avg[a]['out'])) for a in avg})
print(f"Phase2(full) ¥{p2pq:.6f}/q ; sum-A2A3A4(full-style) ¥{v1pq:.6f}/q")
print(f"measured ratio Phase2 / (A2A3A4) = {p2pq/v1pq:.3f}")

# Calibrate with actual bill: Phase2_actual + 0.515*V1_actual = 150
# Assume true per-question costs scale measured values by common factor k (tokenizer<->billing)
# Phase2_actual = k*p2pq*TQ ; V1_actual = k*MEASURED_V1pq*TQ (use prior dedicated V1=0.006745)
V1PQ_DEDICATED=0.006745
k = 150/(p2pq*TQ + 0.515*V1PQ_DEDICATED*TQ)
phase2_actual = k*p2pq*TQ
v1_actual = k*V1PQ_DEDICATED*TQ
# V2/V3 dedicated from prior measurement
V2PQ=0.004713; V3PQ=0.002289
v2_actual=k*V2PQ*TQ; v3_actual=k*V3PQ*TQ
print()
print(f"calibration factor k (billing/measured) = {k:.3f}")
print(f"Phase2 actual = ¥{phase2_actual:.0f}")
print(f"V1 actual = ¥{v1_actual:.0f} (spent so far ¥{0.515*v1_actual:.0f})")
print(f"V2 = ¥{v2_actual:.0f}  V3 = ¥{v3_actual:.0f}")
p3=v1_actual+v2_actual+v3_actual
grand=phase2_actual+p3
print()
print(f"Phase3 total = ¥{p3:.0f}")
print(f"GRAND TOTAL = ¥{grand:.0f}")
print(f"Already spent ¥150 -> remaining ¥{grand-150:.0f}")
