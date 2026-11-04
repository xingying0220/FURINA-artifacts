import json

# 查看结果文件字段
path = "/root/autodl-tmp/student_A4v2_dev_results.jsonl"
with open(path) as f:
    r = json.loads(f.readline())
print("fields:", list(r.keys()))
rank = r.get("a4_ranking")
if rank:
    print("ranking[0] keys:", list(rank[0].keys()))
    print("sample:", json.dumps(rank[0], ensure_ascii=False)[:300])
