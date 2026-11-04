#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A4 去偏 SFT 构建（最小实验专用，只产出 A4_train/val）。

两道处理合并：
  1. 错题过滤：只保留 qid ∈ gold_agreement=true 轨迹的样本
  2. 位置去偏：每题对候选字母做确定性 permutation（与 qid+seed 绑定，非恒等），
     候选块物理重排；A2/A3 报告键、A4 target ranking 键、Vote Counts 键全部重映射；
     字符串叶子中的 "candidate X" 指代同步改写；检索块/A1画像不含候选字母，不动。

输入：sft_data_t3_retrieval/A4_{train,val}.jsonl（现有 t3ret 全量 SFT）
输出：sft_data_a4deb/A4_{train,val}.jsonl
纯文件后处理，不加载模型、不调 API、不重新检索。
"""
import argparse, json, os, sys

from debias import make_perm, permute_raw, remap_refs_deep

M1 = "\n\n[A1 Profile Report]\n"
M2 = "\n\n[A2 Examination Report]\n"
M3 = "\n\n[A3 Critique Report]\n"
MC = "\n\n[Retrieved Solved Cases]\n"
MV = "\n\n[Vote Counts]\n"


def compact_dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def process_one(rec, pm, stats):
    msgs = rec["messages"]
    sys_text, u, a = msgs[0]["content"], msgs[1]["content"], msgs[2]["content"]

    # --- 切块 ---
    i1 = u.find(M1)
    i2 = u.find(M2, i1)
    i3 = u.find(M3, i2)
    ic = u.find(MC, i3)
    iv = u.find(MV, i3)
    if min(i1, i2, i3, ic, iv) < 0:
        stats["bad_mark"] += 1
        return None
    raw = u[:i1]
    prof = u[i1 + len(M1):i2]
    exam_s = u[i2 + len(M2):i3]
    crit_s = u[i3 + len(M3):ic]
    cases_blob = u[ic:iv]
    vote_core = u[iv + len(MV):]

    try:
        exam_d = json.loads(exam_s)
        crit_d = json.loads(crit_s)
        rank_d = json.loads(a)
    except Exception:
        stats["bad_json"] += 1
        return None

    # 注意：A4 user 中嵌入的 A2/A3 块是「内层 dict」{letter: obj}，
    # 不带 "examinations"/"critiques" 外层（与 prepare_sft_data_t3.py 口径一致）
    old_letters = sorted(exam_d.keys())
    if set(old_letters) != set(pm):
        stats["letter_mismatch"] += 1
        return None
    if set(crit_d.keys()) != set(pm):
        stats["letter_mismatch"] += 1
        return None

    hit = [0]

    # --- 候选正文块物理重排 ---
    new_raw, ok = permute_raw(raw, pm)
    if not ok:
        stats["no_cand_block"] += 1
        return None

    # --- A2 块：键重映射 + 叶子指代（保持内层 dict 格式）---
    new_exam_inner = {}
    for old in old_letters:
        new_exam_inner[pm[old]] = remap_refs_deep(exam_d[old], pm, hit)
    new_exam_blob = {k: new_exam_inner[k] for k in sorted(new_exam_inner)}

    # --- A3 块 ---
    new_crit_inner = {}
    for old in old_letters:
        new_crit_inner[pm[old]] = remap_refs_deep(crit_d[old], pm, hit)
    new_crit_blob = {k: new_crit_inner[k] for k in sorted(new_crit_inner)}

    # --- A4 target ranking：candidate 值映射 + reason/dispute_reason 指代 ---
    if {it.get("candidate") for it in rank_d.get("ranking", [])} != set(pm):
        stats["letter_mismatch"] += 1
        return None
    for item in rank_d["ranking"]:
        item["candidate"] = pm[item["candidate"]]
        if isinstance(item.get("reason"), str):
            item["reason"] = remap_refs_deep(item["reason"], pm, hit)
    if isinstance(rank_d.get("dispute_reason"), str):
        rank_d["dispute_reason"] = remap_refs_deep(rank_d["dispute_reason"], pm, hit)

    # --- Vote Counts：字母重映射后按字母排序 ---
    vparts = []
    for x in vote_core.split(","):
        x = x.strip()
        if not x:
            continue
        c, s = x.split(":", 1)
        c = c.strip()
        if c not in pm:
            stats["letter_mismatch"] += 1
            return None
        vparts.append((pm[c], s.strip()))
    vparts.sort(key=lambda x: x[0])
    new_vote = MV + ", ".join(f"{c}: {s}" for c, s in vparts)

    # --- 重组（与原 SFT 同构：raw + A1 + A2 + A3 + cases + vote）---
    new_u = (new_raw + M1 + prof + M2 + compact_dump(new_exam_blob)
             + M3 + compact_dump(new_crit_blob) + cases_blob + new_vote)
    new_a = compact_dump(rank_d)

    # --- 自检 ---
    assert set(new_exam_blob) == set(pm.values())
    assert set(new_crit_blob) == set(pm.values())
    assert all(it["candidate"] in pm.values() for it in rank_d["ranking"])
    assert 0.5 < len(new_u) / len(u) < 2.0
    # ranking p_best 保序且求和≈1
    tot = sum(it.get("p_best", 0) for it in rank_d["ranking"])
    assert abs(tot - 1.0) < 0.02, f"sum p_best={tot}"

    if hit[0]:
        stats["refs_hit"] += 1
    new_rec = dict(rec)
    new_rec["messages"] = [
        msgs[0],
        {"role": "user", "content": new_u},
        {"role": "assistant", "content": new_a},
    ]
    return new_rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_dir", default="/root/autodl-tmp/sft_data_t3_retrieval")
    ap.add_argument("--correct_traj", default="/root/autodl-tmp/teacher_trajectories_t3ret_correct.jsonl")
    ap.add_argument("--out_dir", default="/root/autodl-tmp/sft_data_a4deb")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    correct_qids = set()
    with open(args.correct_traj, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("status") == "ok" and r.get("gold_agreement"):
                correct_qids.add(int(r["QuestionId"]))
    print(f"correct qids={len(correct_qids)}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    for split in ["train", "val"]:
        src = os.path.join(args.src_dir, f"A4_{split}.jsonl")
        out = os.path.join(args.out_dir, f"A4_{split}.jsonl")
        stats = {"total": 0, "kept": 0, "filtered_wrong": 0, "bad_mark": 0,
                 "bad_json": 0, "letter_mismatch": 0, "no_cand_block": 0,
                 "refs_hit": 0}
        with open(src, encoding="utf-8") as fi, open(out, "w", encoding="utf-8") as fo:
            for line in fi:
                stats["total"] += 1
                rec = json.loads(line)
                qid = int(rec["QuestionId"])
                if qid not in correct_qids:
                    stats["filtered_wrong"] += 1
                    continue
                # 字母集合从嵌入的 A2 块解析（内层 dict，与该题候选集合等价）
                u = rec["messages"][1]["content"]
                try:
                    old_letters = sorted(json.loads(
                        u.split(M2, 1)[1].split(M3, 1)[0]).keys())
                except Exception:
                    stats["bad_mark"] += 1
                    continue
                pm = make_perm(old_letters, qid, args.seed)
                new_rec = process_one(rec, pm, stats)
                if new_rec is None:
                    continue
                fo.write(json.dumps(new_rec, ensure_ascii=False) + "\n")
                stats["kept"] += 1
        print(f"[{split}] {stats}", flush=True)
        if split == "train" and stats["kept"] < 6000:
            print("ERROR: train 保留过少，终止。", file=sys.stderr)
            sys.exit(1)
        if split == "val" and stats["kept"] < 200:
            print("ERROR: val 保留过少，终止。", file=sys.stderr)
            sys.exit(1)
    print("BUILD_A4DEB_DONE", flush=True)


if __name__ == "__main__":
    main()
