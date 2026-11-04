#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CrossValidated (stats.stackexchange.com) 评测 payload 构造 —— 与 SO 版同口径

用途：SO 上训练的仲裁模型直接在 CV payload 上推理（零样本迁移实验）。

口径来源（SO 版脚本，逐字对齐）：
- 选题过滤器：multi_splits/split_summary.json 记录 "AcceptedAnswerId 非空 且 候选答案数>=2"；
  时间窗对齐 SO 的 2 年窗（2024-09-11 ~ 2026-09-10，问题与答案的 CreationDate 均须在窗内，
  与 SO 版受年度 parquet 覆盖范围限制的口径一致）。
- 候选集构造：_ref_build_payloads.py —— 该题全部答案（AnswerId 去重），accepted 必须在候选中
  且候选数 >= 2；确定性 shuffle：random.Random((qid * 2654435761) & 0xFFFFFFFF)；
  letter 按 A/B/C... 顺序分配；gold_letter = 被采纳答案（AcceptedAnswerId）对应的 letter。
- user 模板 / html_to_text / 截断预算（问题 2600 字符、候选各 2200 字符）：
  与 _ref_build_payloads.py 逐字一致。
- 规模：默认 ~1800 题（对齐 SO test split 的 1860 题），seed=42 均匀随机抽样；
  满足条件的题不足时全量输出并在报告中说明。

与 SO 版的差异（payload 中 "votes" 为 CV 新增字段，详见报告）：
- SO 版输入为年度 parquet + multi_*_pairs.parquet；CV 版直接流式解析 SE dump 的
  Posts.xml（xml.etree.ElementTree.iterparse 两遍扫描，不全量读入内存）。
- SO 版候选票数不在 payload 中，评测时由外部 score_map（parquet 辅助表）注入
  "[Vote Counts]"；CV 场景没有该辅助表，改为在 payload 每行内嵌 "votes"
  （letter -> Score），供评测端等价注入，其余字段与 SO 版完全一致。

用法示例：
  python scripts/build_cv_payload.py --posts-path D:\\dumps\\crossvalidated\\Posts.xml ^
      --out cv_payloads.jsonl --report cv_payloads_report.json
  python scripts/build_cv_payload.py --posts-path Posts.xml --start 2024-09-11 ^
      --end 2026-09-10 --target 1800 --seed 42
"""
import os, sys, json, re, html, random, argparse, itertools
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, date

# 截断预算（与 _ref_build_payloads.py 一致）
Q_BODY_CHARS = 2600
PER_CAND_CHARS = 2200

# user 模板固定句（与 _ref_build_payloads.py 逐字一致）
CAND_HEADER = ("Candidates (anonymized; votes, time, order and length carry no meaning "
               "and must be ignored):\n")


def letter_iter():
    base = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for ch in base:
        yield ch
    for n in range(2, 4):
        for tup in itertools.product(base, repeat=n):
            yield "".join(tup)


def html_to_text(raw):
    if not isinstance(raw, str):
        return ""
    s = raw
    s = re.sub(r"(?is)<pre[^>]*>(.*?)</pre>",
               lambda m: "\n```\n" + re.sub(r"<[^>]+>", "", m.group(1)) + "\n```\n", s)
    s = re.sub(r"(?is)<code[^>]*>(.*?)</code>",
               lambda m: "`" + re.sub(r"<[^>]+>", "", m.group(1)) + "`", s)
    s = re.sub(r"(?is)<img[^>]*alt=[\"']([^\"']*)[\"'][^>]*>", r"[image: \1]", s)
    s = re.sub(r"(?is)<(li|p|br|h[1-6]|tr|div)[^>]*>", "\n", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def truncate(s, n):
    s = s or ""
    return s if len(s) <= n else s[:n] + f"\n...[truncated, {len(s)-n} more chars]"


def parse_dt(s):
    # SE dump 时间格式: 2024-09-11T03:57:29.123（毫秒可省略）
    return datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S")


def scan_questions(posts_path, in_window, min_answers):
    """第一遍 iterparse：窗口内 AcceptedAnswerId 非空 且 AnswerCount>=min_answers 的问题。"""
    questions = {}
    n_rows = n_q_window = 0
    for _, el in ET.iterparse(posts_path, events=("end",)):
        if el.tag != "row":
            el.clear()
            continue
        a = el.attrib
        if a.get("PostTypeId") == "1":
            cd = parse_dt(a["CreationDate"])
            if in_window(cd):
                n_q_window += 1
                acc = a.get("AcceptedAnswerId")
                ac = int(a.get("AnswerCount", "0"))
                if acc and ac >= min_answers:
                    qid = int(a["Id"])
                    questions[qid] = {
                        "title": a.get("Title", ""),
                        "tags": a.get("Tags", ""),
                        "body": a.get("Body", ""),
                        "accepted": int(acc),
                        "date": cd.date().isoformat(),
                    }
        el.clear()
        n_rows += 1
        if n_rows % 500000 == 0:
            print(f"[cv] pass1 rows={n_rows} q_window={n_q_window} kept={len(questions)}",
                  flush=True)
    print(f"[cv] pass1 done: rows={n_rows} 窗口内问题={n_q_window} "
          f"预筛保留={len(questions)}", flush=True)
    return questions, n_q_window


def scan_answers(posts_path, wanted, in_window):
    """第二遍 iterparse：候选问题的窗口内答案。qid -> {aid: (score, date, body)}"""
    answers = defaultdict(dict)
    n_rows = 0
    for _, el in ET.iterparse(posts_path, events=("end",)):
        if el.tag != "row":
            el.clear()
            continue
        a = el.attrib
        if a.get("PostTypeId") == "2":
            pid = a.get("ParentId")
            if pid is not None and int(pid) in wanted:
                cd = parse_dt(a["CreationDate"])
                if in_window(cd):
                    answers[int(pid)][int(a["Id"])] = (
                        int(a.get("Score", "0")), cd.date().isoformat(), a.get("Body", ""))
        el.clear()
        n_rows += 1
        if n_rows % 500000 == 0:
            print(f"[cv] pass2 rows={n_rows} answers_q={len(answers)}", flush=True)
    print(f"[cv] pass2 done: rows={n_rows} 有候选答案的问题={len(answers)}", flush=True)
    return answers


def main():
    ap = argparse.ArgumentParser(
        description="CrossValidated Posts.xml -> 评测 payload jsonl（与 SO 版同口径）")
    ap.add_argument("--posts-path", required=True, help="CrossValidated 的 Posts.xml 路径")
    ap.add_argument("--out", default="cv_payloads.jsonl", help="输出 jsonl 路径")
    ap.add_argument("--report", default="cv_payloads_report.json", help="分布核对报告路径")
    ap.add_argument("--start", default="2024-09-11", help="时间窗起点（含），YYYY-MM-DD")
    ap.add_argument("--end", default="2026-09-10", help="时间窗终点（含），YYYY-MM-DD")
    ap.add_argument("--target", type=int, default=1800, help="目标题数（对齐 SO test 1860）")
    ap.add_argument("--seed", type=int, default=42, help="抽样种子（与 SO 版一致）")
    ap.add_argument("--min-answers", type=int, default=2, help="最少候选答案数（含 gold）")
    args = ap.parse_args()

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)

    def in_window(dt):
        return start <= dt.date() <= end

    # ---- 第一遍：选题（窗口内 + AcceptedAnswerId 非空 + AnswerCount>=min_answers 预筛）----
    questions, n_q_window = scan_questions(args.posts_path, in_window, args.min_answers)

    # ---- 第二遍：取这些问题的窗口内答案 ----
    answers = scan_answers(args.posts_path, set(questions), in_window)

    # ---- 终筛（与 _ref_build_payloads.py 一致：accepted 必须在候选中且候选数>=min_answers）----
    skipped = Counter()
    eligible = []
    for qid in sorted(questions):
        amap = answers.get(qid, {})
        if len(amap) < args.min_answers:
            skipped["lt_min_answers"] += 1
            continue
        if questions[qid]["accepted"] not in amap:
            skipped["accepted_not_in_window_cands"] += 1
            continue
        eligible.append(qid)
    print(f"[cv] eligible={len(eligible)} skipped={dict(skipped)}", flush=True)

    # ---- 抽样（seed 与 SO 版一致；不足 target 时全取）----
    n_sample = min(args.target, len(eligible))
    sampled = set(random.Random(args.seed).sample(sorted(eligible), n_sample))
    if len(eligible) < args.target:
        print(f"[cv] WARNING: 满足条件的题不足 target={args.target}，"
              f"全量输出 {len(eligible)} 题", flush=True)

    # ---- 逐题构建 payload（shuffle / letter / user 模板与 SO 版逐字一致）----
    out_recs = []
    for qid in sorted(sampled):
        q = questions[qid]
        amap = answers[qid]
        order = sorted(amap.keys())          # 按 Id 序（= 创建时间序），shuffle 前的确定顺序
        random.Random((int(qid) * 2654435761) & 0xFFFFFFFF).shuffle(order)
        cand_map = {L: aid for L, aid in zip(letter_iter(), order)}
        accepted = q["accepted"]
        gold_letter = next(k for k, v in cand_map.items() if v == accepted)
        blocks = []
        votes = {}
        for letter, aid in cand_map.items():
            score, _, abody = amap[aid]
            txt = truncate(html_to_text(abody), PER_CAND_CHARS)
            blocks.append(f"[Candidate {letter}]\n{txt}")
            votes[letter] = score
        body_txt = truncate(html_to_text(q["body"]), Q_BODY_CHARS)
        user = (
            f"Title: {q['title']}\nTags: {q['tags']}\nQuestion body:\n{body_txt}\n\n"
            + CAND_HEADER
            + "\n\n".join(blocks)
        )
        out_recs.append({
            "QuestionId": int(qid),
            "user": user,
            "cand_map": cand_map,
            "accepted": int(accepted),
            "gold_letter": gold_letter,
            "votes": votes,               # CV 新增：替代 SO 版评测端的外部 score_map
        })

    with open(args.out, "w", encoding="utf-8") as f:
        for r in out_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[cv] wrote {len(out_recs)} payloads -> {args.out}", flush=True)

    # ---- 分布核对统计（口径参考 build_no_accepted_eval.py 的输出统计）----
    cand_dist = Counter(len(r["cand_map"]) for r in out_recs)
    gold_dist = Counter(r["gold_letter"] for r in out_recs)
    month_dist = Counter(questions[r["QuestionId"]]["date"][:7] for r in out_recs)
    ans_month_dist = Counter(
        d[:7] for r in out_recs for (_, d, _) in answers[r["QuestionId"]].values())
    score_hist = Counter()
    for r in out_recs:
        for v in r["votes"].values():
            score_hist[min(v, 50)] += 1    # 50 封顶分桶
    zero = sum(1 for r in out_recs if max(r["votes"].values()) == 0)
    tied = 0
    for r in out_recs:
        vs = list(r["votes"].values())
        mx = max(vs)
        if mx > 0 and vs.count(mx) > 1:
            tied += 1
    report = {
        "params": {"posts_path": args.posts_path, "start": args.start, "end": args.end,
                   "target": args.target, "seed": args.seed, "min_answers": args.min_answers},
        "questions_in_window": n_q_window,
        "prescreen_kept": len(questions),
        "eligible": len(eligible),
        "skipped": dict(skipped),
        "sampled": len(sampled),
        "written": len(out_recs),
        "short_of_target": len(eligible) < args.target,
        "cand_count_dist": {str(k): v for k, v in sorted(cand_dist.items())},
        "gold_letter_dist": {k: v for k, v in sorted(gold_dist.items())},
        "question_month_dist": {k: v for k, v in sorted(month_dist.items())},
        "answer_month_dist": {k: v for k, v in sorted(ans_month_dist.items())},
        "vote_score_hist_le50": {str(k): v for k, v in sorted(score_hist.items())},
        "zero_vote_questions": zero,
        "tied_top_questions": tied,
        "vote_fail_total": zero + tied,
        "vote_fail_pct": round((zero + tied) / max(len(out_recs), 1) * 100, 1),
        "notes": [
            "votes 字段为 CV 新增：替代 SO 版评测端由 parquet 构建的外部 score_map，"
            "供注入 [Vote Counts] 使用；其余字段（QuestionId/user/cand_map/accepted/gold_letter）"
            "与 SO 版 _ref_build_payloads.py 输出完全一致。",
            "抽样为均匀随机（seed=42），与 SO split 的 random_state=42 口径一致；"
            "SO 用 pandas sample、本脚本用 random.Random.sample，实现不同但同为均匀抽样。",
        ],
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"[cv] report -> {args.report}", flush=True)
    print(f"[cv] 候选数分布: {dict(sorted(cand_dist.items()))}", flush=True)
    print(f"[cv] gold 位置分布: {dict(sorted(gold_dist.items()))}", flush=True)
    print(f"[cv] 零票题: {zero} 同票题: {tied} "
          f"票数失效合计: {zero + tied} ({report['vote_fail_pct']}%)", flush=True)


if __name__ == "__main__":
    main()
