#!/usr/bin/env python
"""SemEval-2017 Task 3 Subtask A (Qatar Living) -> FURINA payload format.

每个 Thread 是一个问题 + 固定 10 条候选评论（Good/Bad 金标）。
转换目标：与 CV payload 逐字一致的 user 模板，额外写出金标 key 供打分
（我们的选择器只输出一个字母，故用 Acc@1 = 首选是否为 Good）。

无票数：Qatar Living 没有投票信号，votes 全 0（A4 的 ZERO-VOTE 规则因此
对所有候选一视同仁，不构成额外信息）。
"""
import argparse
import json
import os
import re
import xml.etree.ElementTree as ET

Q_BODY_CHARS = 2600
PER_CAND_CHARS = 2200
LETTERS = "ABCDEFGHIJ"

CAND_HEADER = ("Candidates (anonymized; votes, time, order and length carry no meaning "
               "and must be ignored):\n")


def norm(s):
    s = s or ""
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def truncate(s, n):
    s = s or ""
    return s if len(s) <= n else s[:n] + f"\n...[truncated, {len(s)-n} more chars]"


def text_of(elem, path):
    x = elem.find(path)
    if x is None:
        return ""
    return norm("".join(x.itertext()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--key", type=str, required=True)
    args = ap.parse_args()

    payloads, keys = [], []
    n_thread, n_comment, n_good, no_good, long_cands = 0, 0, 0, 0, 0
    max_cand = 0

    for thread in ET.parse(args.xml).getroot().iter("Thread"):
        q = thread.find("RelQuestion")
        if q is None:
            continue
        relq_id = q.get("RELQ_ID")
        title = text_of(q, "RelQSubject")
        body = truncate(text_of(q, "RelQBody"), Q_BODY_CHARS)

        comments = thread.findall("RelComment")
        if not comments:
            continue
        n_thread += 1
        blocks, cand_map, votes, labels, good = [], {}, {}, {}, []
        for j, c in enumerate(comments):
            letter = LETTERS[j] if j < len(LETTERS) else f"C{j}"
            txt = truncate(norm("".join(c.find("RelCText").itertext())), PER_CAND_CHARS)
            max_cand = max(max_cand, len(txt))
            if len(txt) > 1200:
                long_cands += 1
            lab = c.get("RELC_RELEVANCE2RELQ") or ""
            cid = n_thread * 100 + j
            blocks.append(f"[Candidate {letter}]\n{txt}")
            cand_map[letter] = cid
            votes[letter] = 0
            labels[letter] = lab
            if lab == "Good":
                good.append(letter)
            n_comment += 1
        n_good += len(good)
        if not good:
            no_good += 1

        payloads.append({
            "QuestionId": n_thread,
            "semeval_qid": relq_id,
            "user": (f"Title: {title}\nTags: \nQuestion body:\n{body}\n\n"
                     + CAND_HEADER + "\n\n".join(blocks)),
            "cand_map": cand_map,
            "votes": votes,
            # gold_letter 取第一个 Good（便于复用现有评测脚本的 correct 判定）；
            # 真正的 SemEval 打分用 key 里的 gold_good 集合（任一 Good 即算对）
            "gold_letter": good[0] if good else cand_map[LETTERS[0]],
            "gold_good": good,
        })
        keys.append({
            "QuestionId": n_thread,
            "semeval_qid": relq_id,
            "labels": labels,
            "gold_good": good,
            "n_candidates": len(comments),
        })

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in payloads:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.key, "w", encoding="utf-8") as f:
        for r in keys:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    q_with_good = n_thread - no_good
    print(f"[semeval] threads={n_thread} comments={n_comment} good={n_good} "
          f"threads_without_good={no_good} max_cand_chars={max_cand} "
          f"cands_over_1200={long_cands}", flush=True)
    print(f"[semeval] scorable threads (>=1 Good) = {q_with_good} "
          f"({q_with_good/n_thread:.2%})", flush=True)
    print(f"[semeval] wrote {args.out} and {args.key}", flush=True)


if __name__ == "__main__":
    main()
