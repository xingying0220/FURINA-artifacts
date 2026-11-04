import json

p = "/root/autodl-tmp/sft_data_t3_retrieval/A4_train.jsonl"
with open(p, encoding="utf-8") as f:
    r = json.loads(f.readline())

msgs = r["messages"]
sysc = msgs[0]["content"]
u = msgs[1]["content"]
a = msgs[2]["content"]

print("=== SYSTEM 含 vote counts? ===", "vote counts" in sysc.lower())
print("=== USER 含 [Vote Counts]? ===", "[Vote Counts]" in u)
print("=== USER 含 [Retrieved Solved Cases]? ===", "[Retrieved Solved Cases]" in u)
print("\n--- USER tail 600 ---")
print(u[-600:])
print("\n--- ASSISTANT ---")
print(a)

# 统计全文件：各标记覆盖率 + 文本中 'candidate X' 字样出现率
import re
n = 0
n_vote = n_cases = 0
n_candidate_word = 0
n_letters = {}
with open(p, encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        u = r["messages"][1]["content"]
        aa = r["messages"][2]["content"]
        n += 1
        n_vote += "[Vote Counts]" in u
        n_cases += "[Retrieved Solved Cases]" in u
        blob = u + aa
        if re.search(r"(?i)candidate\s+[A-E]", blob):
            n_candidate_word += 1
        d = json.loads(aa)
        for item in d.get("ranking", []):
            n_letters[item["candidate"]] = n_letters.get(item["candidate"], 0) + 1

print(f"\n总行数={n}")
print(f"含Vote Counts={n_vote} ({n_vote/n:.4f})")
print(f"含Cases块={n_cases} ({n_cases/n:.4f})")
print(f"文本中出现 candidate X 字样={n_candidate_word} ({n_candidate_word/n:.4f})")
print(f"ranking 字母分布={n_letters}")
