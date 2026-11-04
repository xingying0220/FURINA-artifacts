#!/usr/bin/env python
"""快速诊断：跑 1 题看 M1 完整输出"""
import json
from vllm import LLM, SamplingParams

MODEL_PATH = "/root/autodl-tmp/models/Qwen3.8-27B"
VAL = "/root/autodl-tmp/val_payloads.jsonl"

SYSTEM_PROMPT = (
    "You are a Stack Overflow answer arbitration engine impersonating four sequential roles. "
    "Be extremely terse; this is machine-reading data, not prose.\n"
    "A1 Profiler: intent, explicit/strongly-implied version constraints, success criteria, possible X-Y problem; "
    "all grounded in the question; one quoted evidence <=15 words.\n"
    "A2 Examiner per candidate: code_verifiable = pass / fail / unverifiable; at most 2 issues, each <=12 words with a "
    "short quoted snippet; version_consistency <=10 words.\n"
    "A3 Devil's Advocate per candidate: scores A timeliness, B generality, C depth/WHY, D completeness/failure modes, "
    "E alternatives, F sycophancy as integers 1-5. Give evidence only for scores other than 3, each <=10 words; "
    "no evidence means the score must be 3. top_concern <=15 words.\n"
    "A4 Arbiter: rank by p_best summing to 1.0 using only the three reports; reason <=12 words each. "
    "disputed=true iff top two p_best differ by <0.15.\n"
    "HARD RULES: votes, posting time, order and length are never evidence; do not invent APIs. "
    "Return exactly one compact JSON object, no fences, no extra text. Schema:\n"
    '{"profile": {"intent_type": "bug_fix|how_to|conceptual|code_review|other", "version_constraints": [], '
    '"success_criteria": "...", "xy_problem_suspected": false, "evidence": "...", "confidence": "high|medium|low"}, '
    '"examinations": {"X": {"code_verifiable": "pass|fail|unverifiable", "issues": [], "version_consistency": ""}}, '
    '"critiques": {"X": {"scores": {"A": 1, "B": 1, "C": 1, "D": 1, "E": 1, "F": 1}, "evidence": {"A": ""}, '
    '"top_concern": ""}}, '
    '"ranking": [{"candidate": "X", "p_best": 0.0, "reason": ""}], '
    '"disputed": false, "dispute_reason": ""}'
)

with open(VAL, encoding="utf-8") as f:
    it = json.loads(f.readline())

msgs = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": it["user"]},
]

llm = LLM(
    model=MODEL_PATH,
    quantization="mxfp4",
    quantization_config={"ignore": ["visual*", "*vision*"]},
    tensor_parallel_size=1,
    gpu_memory_utilization=0.92,
    max_model_len=4096,
    enforce_eager=True,
    trust_remote_code=True,
)
prompt = llm.get_tokenizer().apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
sp = SamplingParams(temperature=0, max_tokens=2048)
out = llm.generate([prompt], sp)[0]
print("=== FINISH:", out.outputs[0].finish_reason)
print("=== LEN:", len(out.outputs[0].text))
print("=== OUTPUT START ===")
print(out.outputs[0].text[:3000])
print("=== OUTPUT END ===")
