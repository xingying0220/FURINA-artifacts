#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""最小诊断：跑 2 题，保存原始输出，看 adapter 是否正常输出 JSON 还是 rambling"""
import json, time, sys


def main():
    sys.path.insert(0, "/root/autodl-tmp/scripts")
    from qc_agent import SYS, MODEL_PATH
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    items = []
    with open("/root/autodl-tmp/val_payloads.jsonl", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
            if len(items) >= 2:
                break

    llm = LLM(
        model=MODEL_PATH,
        quantization="mxfp4",
        quantization_config={"ignore": ["visual*", "*vision*"]},
        gpu_memory_utilization=0.93,
        max_model_len=8192,
        enforce_eager=True,
        trust_remote_code=True,
        enable_lora=True,
        max_loras=1,
        max_lora_rank=32,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )

    sp = SamplingParams(temperature=0, max_tokens=1024)
    adapter = "/root/autodl-tmp/adapters/A2_t3ret_seed42/final"

    for i, it in enumerate(items):
        msgs = [{"role": "system", "content": SYS["A2"]},
                {"role": "user", "content": it["user"]}]
        t0 = time.time()
        r = llm.chat([msgs], sp, lora_request=LoRARequest("A2", 1, adapter))[0].outputs[0]
        dt = time.time() - t0
        out = r.text
        print(f"\n===== ITEM {i} WITH LORA (finish={r.finish_reason}, len={len(out)}, {dt:.1f}s) =====", flush=True)
        print(out[:1500], flush=True)
        with open(f"/tmp/diag_item{i}_lora.txt", "w") as f:
            f.write(out)

        t0 = time.time()
        r2 = llm.chat([msgs], sp)[0].outputs[0]
        print(f"\n===== ITEM {i} BASE ONLY (finish={r2.finish_reason}, len={len(r2.text)}, {time.time()-t0:.1f}s) =====", flush=True)
        print(r2.text[:800], flush=True)


if __name__ == "__main__":
    main()
