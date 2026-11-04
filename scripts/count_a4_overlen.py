#!/usr/bin/env python
"""加载真实 Qwen tokenizer，复现 trl SFTTrainer 的 tokenization，
统计被丢弃的样本（超 max_length=1536 的行数）。
trl 在 packing=False + completion_only_loss=True 时，对 prompt(completion)
拼接后的 token 序列超过 max_length 的样本会做处理——本脚本测每条全对话
token 长度，数 >1536 的条数，验证是否 ≈200 (=14156-13956)。"""
import json
from transformers import AutoTokenizer

PATH = "/root/autodl-tmp/sft_data/A4_train.jsonl"
MODEL = "/root/autodl-tmp/models/Qwen3.8-27B"
MAXLEN = 1536

print("loading tokenizer...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

# 复现 trl completion_only_loss 的拼接：prompt = messages[:-1] + add_generation_prompt,
# completion = messages[-1:]；总长 = tokenize(prompt_text) + tokenize(completion_text)
data = []
with open(PATH, encoding="utf-8") as f:
    for line in f:
        data.append(json.loads(line))
print(f"loaded {len(data)} examples", flush=True)

lens = []
over = 0
empty_completion = 0
for ex in data:
    msgs = ex["messages"]
    prompt_msgs = msgs[:-1]
    completion_msgs = msgs[-1:]
    # trl: prompt 带 generation prompt
    try:
        prompt_text = tok.apply_chat_template(prompt_msgs, tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False)
        comp_text = tok.apply_chat_template(completion_msgs, tokenize=False,
                                             add_generation_prompt=False, enable_thinking=False)
    except Exception:
        # 兜底：直接拼 raw content
        prompt_text = "".join(m["content"] for m in prompt_msgs)
        comp_text = "".join(m["content"] for m in completion_msgs)
    p_ids = tok.encode(prompt_text, add_special_tokens=False)
    c_ids = tok.encode(comp_text, add_special_tokens=False)
    total = len(p_ids) + len(c_ids)
    lens.append(total)
    if total == 0:
        empty_completion += 1
    if total > MAXLEN:
        over += 1

lens.sort()
print(f"\n=== token length distribution (prompt+completion) ===")
print(f"n={len(lens)}  min={lens[0]}  max={lens[-1]}  median={lens[len(lens)//2]}")
print(f"mean={sum(lens)/len(lens):.0f}")
print(f"> {MAXLEN} (over-length): {over}  ({over/len(lens)*100:.2f}%)")
print(f"empty (total==0): {empty_completion}")
print(f"<= {MAXLEN} (kept): {len(lens)-over}")
import math
kept = len(lens) - over
print(f"\nceil(kept/4) x 1epoch = {math.ceil(kept/4)}   (trainer_state max_steps=3489)")
print(f"match: {math.ceil(kept/4) == 3489}")

# 分位数
for q in (0.50, 0.90, 0.95, 0.99):
    idx = min(int(q * len(lens)), len(lens) - 1)
    print(f"  p{int(q*100)}: {lens[idx]}")
