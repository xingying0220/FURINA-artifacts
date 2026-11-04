#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A3 输出失败原因精确分类（n=64），保存原始输出，测试修复后解析率"""
import os, json, subprocess, time, sys, re
from collections import Counter

MODEL_PATH = "/root/autodl-tmp/models/Qwen3.8-27B"
ADAPTER = "/root/autodl-tmp/adapters/A3_t3ret_seed42/final"
VAL = "/root/autodl-tmp/val_payloads.jsonl"
DUMP = "/root/autodl-tmp/diag_a3_raw.jsonl"


def main():
    sys.path.insert(0, "/root/autodl-tmp/scripts")
    from qc_agent import SYS, extract_json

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
        if len(items) >= 64:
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

    cats = Counter()
    n_strict_ok = n_repaired_ok = 0
    saved = []
    for i, (it, o) in enumerate(zip(items, outs)):
        txt = o.outputs[0].text
        fr = o.outputs[0].finish_reason
        d = extract_json(txt)
        if d is not None:
            n_strict_ok += 1
            cats["strict_ok"] += 1
        else:
            # 精确分类
            s = txt.find("{")
            frag = txt[s:] if s >= 0 else txt
            reason = "other"
            try:
                json.loads(frag)
            except json.JSONDecodeError as e:
                msg = e.msg
                if "Expecting ',' delimiter" in msg and "\\'" in frag:
                    reason = "bad_escape_apos"
                elif "Expecting property name" in msg:
                    reason = "brace_or_structure"
                elif "Unterminated string" in msg:
                    reason = "truncated_string"
                else:
                    reason = f"json:{msg[:40]}"
            cats[reason] += 1
            # 修复尝试：把 \' 还原
            repaired = frag.replace("\\'", "'")
            try:
                json.loads(repaired)
                n_repaired_ok += 1
            except Exception:
                # 再试尾部去括号
                try:
                    json.loads(repaired.rstrip().rstrip("}") + "}")
                    n_repaired_ok += 1
                except Exception:
                    pass
        saved.append({"idx": i, "finish": fr, "text": txt,
                      "strict_parse": d is not None})

    with open(DUMP, "w") as f:
        for x in saved:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    n = len(saved)
    print(f"\nn={n}")
    print(f"严格解析率: {n_strict_ok/n:.4f}")
    print(f"宽容修复后可解析: {(n_strict_ok+n_repaired_ok)/n:.4f}")
    for k, v in cats.most_common():
        print(f"  {k}: {v}")
    print("dump ->", DUMP)


if __name__ == "__main__":
    main()
