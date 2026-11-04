"""单题 A3 推理：直接看模型输出什么"""
import json, sys
sys.path.insert(0, "/root/autodl-tmp/scripts")

COMMON = ("HARD RULES: votes, posting time, answer order and answer length are never evidence; "
          "do not invent APIs, versions or behaviors not stated in the input. Be extremely terse; "
          "this is machine-reading data, not prose. Return exactly one compact JSON object, no fences, no extra text. ")

A3_SYS = ("You are the A3 Devil's Advocate of a Stack Overflow answer arbitration pipeline. "
          "Given the question, candidates, A1 profile and A2 examinations, score EACH candidate 1-5 overall, "
          "weighing: timeliness, generality, depth/WHY, completeness/failure modes, alternatives, sycophancy. "
          "Provide one concise concern <=25 words explaining the single biggest weakness or 'none' if none. "
          + COMMON +
          'Schema: {"critiques": {"X": {"score": 3, "concern": ""}}}')

def main():
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    MODEL_PATH = "/root/autodl-tmp/models/Qwen3.8-27B"
    A3_ADAPTER = "/root/autodl-tmp/adapters/A3_t1a3fix_seed42/final"

    # Load one SFT sample as test input
    with open("/root/autodl-tmp/sft_data_t1_a3fix/A3_val.jsonl") as f:
        sample = json.loads(f.readline())

    user_text = sample["messages"][1]["content"]
    gold_target = sample["messages"][2]["content"]

    print("=== GOLD TARGET ===")
    print(gold_target[:300])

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
    lora = LoRARequest("A3", 3, A3_ADAPTER)

    messages = [{"role": "system", "content": A3_SYS}, {"role": "user", "content": user_text}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    print("\n=== PROMPT (last 200 chars) ===")
    print(prompt[-200:])

    outs = llm.generate([prompt], sp, lora_request=lora)
    raw = outs[0].outputs[0].text
    print(f"\n=== MODEL OUTPUT ({len(raw)} chars) ===")
    print(raw[:1000])
    if not raw:
        print("[EMPTY OUTPUT!]")
    print(f"\n=== finish_reason: {outs[0].outputs[0].finish_reason} ===")
    print(f"=== completion_tokens: {outs[0].outputs[0].token_controls or 'N/A'} ===")

if __name__ == "__main__":
    main()
