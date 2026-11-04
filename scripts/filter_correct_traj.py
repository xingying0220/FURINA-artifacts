#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""错题过滤：从 t3ret 教师轨迹中只保留「教师裁决与 accepted(gold) 一致」的轨迹。

口径（用户明确选定）：
  保留条件：status == "ok" 且 gold_agreement 为真
  其余（教师答错 / 流程异常）全部丢弃，不做 relabel。

输出记录与原文件逐字一致，仅做筛选。
"""
import argparse, json, sys

DEFAULT_SRC = "/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl"
DEFAULT_OUT = "/root/autodl-tmp/teacher_trajectories_t3ret_correct.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    n_in = n_ok = n_keep = n_wrong = n_bad = 0
    with open(args.src, encoding="utf-8") as fi, \
            open(args.out, "w", encoding="utf-8") as fo:
        for line in fi:
            n_in += 1
            try:
                r = json.loads(line)
            except Exception:
                n_bad += 1
                continue
            if r.get("status") != "ok":
                n_bad += 1
                continue
            n_ok += 1
            if r.get("gold_agreement"):
                fo.write(line if line.endswith("\n") else line + "\n")
                n_keep += 1
            else:
                n_wrong += 1

    print(f"src={args.src}")
    print(f"输入={n_in}  ok={n_ok}  异常/非ok={n_bad}")
    print(f"保留(答对)={n_keep}  丢弃(答错)={n_wrong}")
    print(f"保留率={n_keep/n_in:.4f}")
    print(f"out={args.out}")
    if n_keep < 7000:
        print("ERROR: 保留样本少于 7000，口径可能异常，终止。", file=sys.stderr)
        sys.exit(1)
    print("FILTER_DONE")


if __name__ == "__main__":
    main()
