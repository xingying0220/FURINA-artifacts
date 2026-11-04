#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""审稿第5条：student beats teacher = 选择效应还是蒸馏增益（纯CPU，服务器端跑）。
切分口径A（按教师对错）：teacher-wrong 子集上学生的任何正确都非复制教师；
切分口径B（按学生与教师是否同选）：disagree 子集配对比较。
输出 paper_data/teacher_subset_report.json（随后 scp 拉回）。"""
import json, math, os

BASE = "/root/autodl-tmp"
TEA = os.path.join(BASE, "teacher_val_trajectories.jsonl")
ABL = os.path.join(BASE, "ablation")
STUDENTS = {
    "full": "student_full_single.jsonl",
    "woA2": "student_woA2.jsonl",
    "woA2_a3route": "student_woA2_a3route.jsonl",
}


def load_teacher():
    d = {}
    for line in open(TEA, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        d[str(r["QuestionId"])] = r
    return d


def load_student(fn):
    d = {}
    for line in open(os.path.join(ABL, fn), encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") != "ok":
            continue
        d[str(r.get("QuestionId", r.get("qid")))] = r
    return d


def ci95(p, n):
    return 1.96 * math.sqrt(p * (1 - p) / n) if n else 0.0


def main():
    tea = load_teacher()
    rep = {"n_teacher": len(tea), "students": {}}
    for name, fn in STUDENTS.items():
        stu = load_student(fn)
        qs = sorted(set(tea) & set(stu))
        tea_ok = {q: tea[q].get("teacher_top_letter") == tea[q].get("gold_letter")
                  for q in qs}
        stu_ok = {q: bool(stu[q].get("correct")) for q in qs}
        agree = {q: stu[q].get("student_top_letter") == tea[q].get("teacher_top_letter")
                 for q in qs}

        out = {"n_joined": len(qs)}
        for label, subset in (("teacher_correct", [q for q in qs if tea_ok[q]]),
                              ("teacher_wrong", [q for q in qs if not tea_ok[q]])):
            n = len(subset)
            k = sum(stu_ok[q] for q in subset)
            p = k / n if n else 0.0
            out[label] = {"n": n, "student_acc": round(p, 4),
                          "ci95_half": round(ci95(p, n), 4)}

        dis = [q for q in qs if not agree[q]]
        n = len(dis)
        ks = sum(stu_ok[q] for q in dis)
        kt = sum(tea_ok[q] for q in dis)
        both = sum(1 for q in dis if stu_ok[q] and tea_ok[q])
        s_only = sum(1 for q in dis if stu_ok[q] and not tea_ok[q])
        t_only = sum(1 for q in dis if tea_ok[q] and not stu_ok[q])
        from scipy.stats import binomtest
        m = s_only + t_only
        pv = float(binomtest(min(s_only, t_only), m, 0.5).pvalue) if m else 1.0
        out["disagree_with_teacher"] = {
            "n": n, "student_acc": round(ks / n, 4) if n else 0.0,
            "teacher_acc": round(kt / n, 4) if n else 0.0,
            "both": both, "student_only": s_only, "teacher_only": t_only,
            "sign_p": pv}
        rep["students"][name] = out
        print(f"== {name} (joined {len(qs)}) ==")
        print(f"  teacher-correct n={out['teacher_correct']['n']:4d} "
              f"student acc={out['teacher_correct']['student_acc']:.4f}")
        print(f"  teacher-WRONG   n={out['teacher_wrong']['n']:4d} "
              f"student acc={out['teacher_wrong']['student_acc']:.4f} "
              f"(+/-{out['teacher_wrong']['ci95_half']:.4f})  [teacher=0]")
        d = out["disagree_with_teacher"]
        print(f"  disagree n={d['n']:4d} student={d['student_acc']:.4f} "
              f"teacher={d['teacher_acc']:.4f} "
              f"(+{d['student_only']}/-{d['teacher_only']}, p={pv:.2e})")

    dst = os.path.join(BASE, "paper_data", "teacher_subset_report.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print("->", dst)


if __name__ == "__main__":
    main()
