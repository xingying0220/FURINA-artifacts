import sys
sys.path.insert(0, "/root/autodl-tmp/scripts")
import importlib

import eval_student_pipeline as ev
import prepare_sft_data_t3 as pr

a4_eval = ev.SYS["A4"]
a4_sft = pr.SYS_A4_VOTES
if a4_eval == a4_sft:
    print("A4 SYS: IDENTICAL")
else:
    print("A4 SYS: MISMATCH!")
    # 找出第一个差异位置
    for i, (x, y) in enumerate(zip(a4_eval, a4_sft)):
        if x != y:
            print(f"  at {i}: eval={a4_eval[i:i+40]!r} sft={a4_sft[i:i+40]!r}")
            break
    print(f"  len: eval={len(a4_eval)} sft={len(a4_sft)}")

a2_eval = ev.SYS["A2"]
a2_sft = pr.SYS["A2"]
print("A2 SYS:", "IDENTICAL" if a2_eval == a2_sft else "MISMATCH!")

# 关键规则存在性检查
for kw in ["VOTE STRATEGY", "SINGLE-PASS RULE", "ZERO-VOTE RULE",
           "A2-VERIFICATION PRIORITY", "vote_margin >= 0.3", "vote_margin < 0.15"]:
    print(f"  A4 contains {kw!r}:", kw in a4_eval)
for kw in ["FAIL SEVERITY", "RETRIEVED CASES ARE NOT EVIDENCE", "STRONG CLAIM RULE"]:
    print(f"  A2 contains {kw!r}:", kw in a2_eval)
