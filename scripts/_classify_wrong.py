import json, re
from collections import Counter

with open(r"d:\SO\stackoverflow_agree_disagree_2years\scripts\all_wrong_cases.json", encoding="utf-8") as f:
    cases = json.load(f)

print(f"总案例数: {len(cases)}")

# 1. stu_p=0 的案例（A4为空/解析失败）
zero_p = [c for c in cases if c["stu_p"] == 0]
print(f"\n[A4为空/解析失败] stu_p=0: {len(zero_p)} ({len(zero_p)/len(cases)*100:.1f}%)")
# 看看这些案例的margin分布
zm = Counter()
for c in zero_p:
    if c["margin"] >= 1.0: zm[">=1.0"] += 1
    elif c["margin"] >= 0.5: zm["0.5-1.0"] += 1
    else: zm["<0.5"] += 1
print(f"  margin分布: {dict(zm)}")

# 2. 验证幻觉模式：学生声称金标答案 invalid/fail/non-existent/invent/wrong API
halluc_kw = ["non-existent", "invent", "nonexistent", "does not exist", "not exist", "invalid API",
             "uses unsupported", "invalid syntax", "fails to compile", "will not run", "syntax error"]
halluc_cases = []
for c in cases:
    reason = (c["stu_reason"] + " " + c["gold_reason"]).lower()
    if any(kw in reason for kw in halluc_kw):
        halluc_cases.append(c)
print(f"\n[验证幻觉模式] 声称金标答案不存在/无效/编译失败: {len(halluc_cases)} ({len(halluc_cases)/len(cases)*100:.1f}%)")
for c in halluc_cases[:15]:
    print(f"  Q{c['qid']} gold={c['gold']} stu={c['stu']} sp={c['stu_p']} | stu:{c['stu_reason'][:70]}")
    print(f"      gold:{c['gold_reason'][:70]}")

# 3. "更正确"模式：学生选了技术上更正确的答案（root cause/mechanism/semantic）
better_kw = ["root cause", "mechanism", "semantic", "correctly identifies", "correctly explains",
             "correctly diagnoses", "correctly handles", "addresses the root"]
better_cases = []
for c in cases:
    if c["stu_p"] == 0: continue
    reason = c["stu_reason"].lower()
    if any(kw in reason for kw in better_kw):
        better_cases.append(c)
print(f"\n[技术更正确模式] 学生声称找到了根因/机制: {len(better_cases)}")

# 4. 学生提到金标答案有具体缺陷
print(f"\n--- stu_p>=0.6 的案例中，学生对金标答案的断言分类 ---")
gold_assertions = Counter()
for c in cases:
    if c["stu_p"] < 0.6: continue
    gr = c["gold_reason"].lower()
    if any(k in gr for k in ["non-existent", "invent", "nonexistent", "does not exist", "not exist"]):
        gold_assertions["声称API不存在"] += 1
    elif any(k in gr for k in ["invalid", "unsupported", "syntax error", "compile"]):
        gold_assertions["声称代码无效/编译失败"] += 1
    elif any(k in gr for k in ["fail", "wrong", "incorrect", "broken"]):
        gold_assertions["声称有缺陷/错误"] += 1
    elif any(k in gr for k in ["deprecated", "outdated"]):
        gold_assertions["声称已弃用"] += 1
    elif gr.strip() == "":
        gold_assertions["(空)"] += 1
    else:
        gold_assertions["其他"] += 1
for k, v in gold_assertions.most_common():
    print(f"  {k}: {v}")

# 5. 高margin（票数差距大）但学生仍错的案例
high_margin = [c for c in cases if c["margin"] >= 0.9 and c["stu_p"] > 0]
print(f"\n[高margin且学生有判断] margin>=0.9 且 stu_p>0: {len(high_margin)}")
for c in high_margin[:20]:
    print(f"  Q{c['qid']} gold={c['gold']} stu={c['stu']} margin={c['margin']} sp={c['stu_p']} | {c['title'][:40]}")
    print(f"      stu:{c['stu_reason'][:65]}")
