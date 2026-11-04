"""诊断：对 eval 中 A3 失败的题，重跑单题推理看实际输出"""
import json, sys, os
sys.path.insert(0, "/root/autodl-tmp/scripts")
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

MODEL_PATH = "/root/autodl-tmp/models/Qwen3.8-27B"
A3_ADAPTER = "/root/autodl-tmp/adapters/A3_t1a3fix_seed42/final"
A1_ADAPTER = "/root/autodl-tmp/adapters/A1_t1a3fix_seed42/final"
A2_ADAPTER = "/root/autodl-tmp/adapters/A2_t1a3fix_seed42/final"

COMMON = ("HARD RULES: votes, posting time, answer order and answer length are never evidence; "
          "do not invent APIs, versions or behaviors not stated in the input. Be extremely terse; "
          "this is machine-reading data, not prose. Return exactly one compact JSON object, no fences, no extra text. ")

SYS = {
    "A1": ("You are the A1 Profiler of a Stack Overflow answer arbitration pipeline. "
           "Given a question with candidate answers, extract intent, explicit/strongly-implied version constraints, "
           "success criteria, possible X-Y problem; all grounded in the question; one quoted evidence <=15 words. "
           + COMMON +
           'Schema: {"profile": {"intent_type": "bug_fix|how_to|conceptual|code_review|other", '
           '"version_constraints": [], "success_criteria": "...", "xy_problem_suspected": false, '
           '"evidence": "...", "confidence": "high|medium|low"}}'),
    "A2": ("You are the A2 Examiner of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates and the A1 profile report, examine EACH candidate: "
           "code_verifiable = pass|fail|unverifiable; at most 2 issues, each <=12 words with a short quoted snippet; "
           "version_consistency <=10 words. "
           + COMMON +
           'Schema: {"examinations": {"X": {"code_verifiable": "pass|fail|unverifiable", "issues": [], '
           '"version_consistency": ""}}}'),
    "A3": ("You are the A3 Devil's Advocate of a Stack Overflow answer arbitration pipeline. "
           "Given the question, candidates, A1 profile and A2 examinations, score EACH candidate 1-5 overall, "
           "weighing: timeliness, generality, depth/WHY, completeness/failure modes, alternatives, sycophancy. "
           "Provide one concise concern <=25 words explaining the single biggest weakness or 'none' if none. "
           + COMMON +
           'Schema: {"critiques": {"X": {"score": 3, "concern": ""}}}'),
}

def extract_json(text):
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except Exception:
                        return None
    return None

def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

def build_prompt(tok, system, user_text):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user_text}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def main():
    # Load eval results - find failed A3 cases
    failed_qids = []
    with open("/root/autodl-tmp/student_t1_a3fix_val_results_200.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if not r.get("a3_ok"):
                failed_qids.append(r["QuestionId"])

    print(f"Failed A3 count: {len(failed_qids)}")
    print(f"First 5 failed QIDs: {failed_qids[:5]}")

    # Load payloads
    qid2item = {}
    with open("/root/autodl-tmp/val_payloads.jsonl") as f:
        for line in f:
            r = json.loads(line)
            qid2item[int(r["QuestionId"])] = r

    llm = LLM(
        model=MODEL_PATH,
        quantization="mxfp4",
        quantization_config={"ignore": ["visual*", "*vision*"]},
        tensor_parallel_size=1,
        gpu_memory_utilization=0.93,
        max_model_len=8192,
        enforce_eager=True,
        trust_remote_code=True,
        enable_lora=True,
        max_loras=1,
        max_cpu_loras=4,
        max_lora_rank=32,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )

    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0, max_tokens=1024)

    # Test 5 failed cases: regenerate A1 -> A2 -> A3 for each
    for qid in failed_qids[:5]:
        item = qid2item.get(qid)
        if not item:
            print(f"\nQ{qid}: payload not found")
            continue
        user = item["user"]

        # A1
        p1 = build_prompt(tok, SYS["A1"], user)
        lora1 = LoRARequest("A1", 1, A1_ADAPTER)
        out1 = llm.generate([p1], sp, lora_request=lora1)
        a1_raw = out1[0].outputs[0].text
        a1_data = extract_json(a1_raw)
        print(f"\n=== Q{qid} ===")
        print(f"A1 parse: {'OK' if a1_data else 'FAIL'} ({len(a1_raw)} chars)")
        if not a1_data:
            print(f"A1 raw[:300]: {a1_raw[:300]}")
            continue

        # A2
        prof = compact(a1_data.get("profile", {}))
        a2_user = user + "\n\n[A1 Profile Report]\n" + prof
        p2 = build_prompt(tok, SYS["A2"], a2_user)
        lora2 = LoRARequest("A2", 2, A2_ADAPTER)
        out2 = llm.generate([p2], sp, lora_request=lora2)
        a2_raw = out2[0].outputs[0].text
        a2_data = extract_json(a2_raw)
        print(f"A2 parse: {'OK' if a2_data else 'FAIL'} ({len(a2_raw)} chars)")
        if not a2_data:
            print(f"A2 raw[:300]: {a2_raw[:300]}")
            continue

        # A3
        exam = compact(a2_data.get("examinations", {}))
        a3_user = user + "\n\n[A1 Profile Report]\n" + prof + "\n\n[A2 Examination Report]\n" + exam
        p3 = build_prompt(tok, SYS["A3"], a3_user)
        lora3 = LoRARequest("A3", 3, A3_ADAPTER)
        out3 = llm.generate([p3], sp, lora_request=lora3)
        a3_raw = out3[0].outputs[0].text
        a3_data = extract_json(a3_raw)
        print(f"A3 parse: {'OK' if a3_data else 'FAIL'} ({len(a3_raw)} chars)")
        print(f"A3 raw[:500]: {a3_raw[:500]}")
        print(f"A3 finish_reason: {out3[0].outputs[0].finish_reason}")

if __name__ == "__main__":
    main()
