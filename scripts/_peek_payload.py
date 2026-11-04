import json
with open("/root/autodl-tmp/val_payloads.jsonl") as f:
    p = json.loads(f.readline())
print("qid:", p["QuestionId"])
cm = p["cand_map"]
print("cand_map type:", type(cm).__name__)
if isinstance(cm, dict):
    k0 = list(cm.keys())[0]
    print("sample key:", k0, "value type:", type(cm[k0]).__name__)
    print("sample value:", json.dumps(cm[k0], ensure_ascii=False)[:400])
elif isinstance(cm, list):
    print("list len:", len(cm))
    print("sample:", json.dumps(cm[0], ensure_ascii=False)[:400])
print("top keys:", list(p.keys()))
