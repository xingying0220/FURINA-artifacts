#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A3 原始输出诊断：16 题，dump 长度/finish_reason/原文前段"""
import os, json, subprocess, time, sys

MODEL_PATH = "/root/autodl-tmp/models/Qwen3.8-27B"
ADAPTER = "/root/autodl-tmp/adapters/A3_t3ret_seed42/final"
VAL = "/root/autodl-tmp/val_payloads.jsonl"


def main():
    sys.path.insert(0, "/root/autodl-tmp/scripts")
    from qc_agent import SYS, extract_json

    # 等 GPU 空
    used = 99999
    for _ in range(30):
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True)
        used = int(r.stdout.strip().splitlines()[0])
        if used < 2000:
            break
        time.sleep(10)
    print("GPU used:", used, flush=True)

    items = []
    for line in open(VAL):
        items.append(json.loads(line))
        if len(items) >= 16:
            break

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    llm = LLM(model=MODEL_PATH, quantization="mxfp4",
              quantization_config={"ignore": ["visual*", "*vision*"]},
              gpu_memory_utilization=0.93, max_model_len=8192,
              enforce_eager=True, trust_remote_code=True,
              enable_lora=True, max_loras=1, max_lora_rank=32,
              limit_mm_per_prompt={"image": 0, "video": 0})

    prompts = []
    for it in items:
        msgs = [{"role": "system", "content": SYS["A3"]},
                {"role": "user", "content": it["user"]}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False,
                                               add_generation_prompt=True,
                                               enable_thinking=False))

    sp = SamplingParams(temperature=0, max_tokens=1024)
    outs = llm.generate(prompts, sp, lora_request=LoRARequest("A3", 1, ADAPTER))

    for i, o in enumerate(outs):
        txt = o.outputs[0].text
        fr = o.outputs[0].finish_reason
        parsed = extract_json(txt) is not None
        print(f"\n===== #{i} len={len(txt)} chars finish={fr} parse_ok={parsed} =====")
        print(repr(txt[:500]))


if __name__ == "__main__":
    main()
