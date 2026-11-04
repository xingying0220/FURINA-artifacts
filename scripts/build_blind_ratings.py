#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""R2: 人工盲评包构建（200 条，单臂）。

  arm_gold   学生干净答案 vs 采纳答案 -> 人评“模型写的 vs 人写的谁好”
             （两侧均无审查 notes、无任何来源标记；长度线索无法消除，
             两侧同截 3000 字符并在论文中显式报告长度比）
  arm_report 单稿 vs 单稿+审查报告 -> 复现 judge 的 −1.47

产出（rater 可见 / 仅分析）：
  blind_rating_items.jsonl   题面（选项匿名+随机顺序，无 condition 标签）
  blind_rating_key.jsonl     映射与分析字段（judge 分数、condition、item 真身）
  blind_rating_manifest.json 抽样/批次/重叠设计参数
"""
import json, os, random, argparse

B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "a5gen")
SEED = 20261031
BODY_CAP, ANS_CAP = 1500, 3000  # 与闸门 trunc 口径一致


def trunc(s, n):
    """截断到 n 字符；优先落在段落边界，且不留任何“被截断”痕迹
    （截断提示只出现在长答案上，会成为来源线索）。"""
    if len(s) <= n:
        return s
    cut = s.rfind("\n\n", 0, n)
    if cut < n * 0.6:  # 找不到合适段落边界就硬切
        cut = n
    return s[:cut].rstrip()


def load():
    recs = {}
    for line in open(os.path.join(B, "records_expand300.jsonl"), encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            recs[str(r["QuestionId"])] = r
    gates = {}
    for line in open(os.path.join(B, "gates_expand300.jsonl"), encoding="utf-8"):
        if line.strip():
            g = json.loads(line)
            sc = g.get("scores") or {}
            if isinstance(sc, str):
                sc = json.loads(sc.replace("'", '"'))
            gates[str(g["QuestionId"])] = sc
    return recs, gates


def opt_answer(title, body, ans):
    """C1 臂：只有答案（与 judge 的 blind_user 模板同构）。"""
    return f"Question title: {title}\n\nQuestion body:\n{trunc(body, BODY_CAP)}\n\nAnswer:\n{trunc(ans, ANS_CAP)}"


def opt_answer_with_notes(title, body, draft, a2, a3):
    notes = ("--- Supplementary verification notes accompanying this answer ---\n"
             f"Verification findings: {json.dumps(a2, ensure_ascii=False)}\n"
             f"Critique: {json.dumps(a3, ensure_ascii=False)}")
    return (f"Question title: {title}\n\nQuestion body:\n{trunc(body, BODY_CAP)}\n\n"
            f"Answer:\n{trunc(draft, ANS_CAP)}\n\n{notes}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["arm_gold", "arm_report"], default="arm_gold")
    ap.add_argument("--n-items", type=int, default=200)
    ap.add_argument("--overlap", type=int, default=20, help="两批共用的 IRR 重叠题数")
    ap.add_argument("--rater-batches", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "eval_human"))
    args = ap.parse_args()

    recs, gates = load()
    rng = random.Random(SEED)
    qids = sorted(recs.keys())
    rng.shuffle(qids)
    if args.n_items > len(qids):
        raise SystemExit(f"need {args.n_items} items, have {len(qids)}")
    sel = qids[:args.n_items]

    items, key = [], []
    idx = 0
    for qid in sel:
        r = recs[qid]
        sc = gates.get(qid, {})
        if args.arm == "arm_gold":
            left = ("student", opt_answer(r["title"], r["body"], r["draft"]))
            right = ("gold", opt_answer(r["title"], r["body"], r["target"]))
        else:
            left = ("student", opt_answer(r["title"], r["body"], r["draft"]))
            right = ("student+notes", opt_answer_with_notes(
                r["title"], r["body"], r["draft"], r.get("a2"), r.get("a3")))
        swap = rng.random() < 0.5
        o1, o2 = (right, left) if swap else (left, right)
        idx += 1
        iid = f"R{idx:03d}"
        items.append({"item_id": iid, "arm": args.arm,
                      "option_1": o1[1], "option_2": o2[1]})
        key.append({"item_id": iid, "arm": args.arm, "QuestionId": qid,
                    "option_1_source": o1[0], "option_2_source": o2[0],
                    "judge_s1_single": sc.get("s1_single"),
                    "judge_s0_gold": sc.get("s0_gold"),
                    "judge_s2_reports": sc.get("s2_reports"),
                    "body_chars": len(r["body"]), "draft_chars": len(r["draft"]),
                    "gold_chars": len(r["target"])})

    # 批次划分：前 overlap 题在两批中都出现（算 IRR），其余题平均分到各批
    nb = args.rater_batches
    ov = [it["item_id"] for it in items[:args.overlap]]
    late = [it["item_id"] for it in items if it["item_id"] not in ov]
    rng.shuffle(late)
    batches, chunk = [], (len(late) + nb - 1) // nb
    for b in range(nb):
        ids = ov + late[b * chunk:(b + 1) * chunk]
        rng.shuffle(ids)
        batches.append({"batch": f"batch{b+1}", "item_ids": ids})

    os.makedirs(args.out, exist_ok=True)
    for name, obj in (("blind_rating_items.jsonl", items), ("blind_rating_key.jsonl", key)):
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
            for o in obj:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "blind_rating_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"seed": SEED, "n_items": len(items), "arms": [args.arm],
                   "overlap_items": ov,
                   "batches": [{"batch": b["batch"], "n": len(b["item_ids"]),
                                "item_ids": b["item_ids"]} for b in batches],
                   "body_cap": BODY_CAP, "ans_cap": ANS_CAP}, f, indent=1, ensure_ascii=False)

    print(f"[blind] items={len(items)} arm={args.arm} overlap={len(ov)} batches={nb}")
    for b in batches:
        print(f"  {b['batch']}: {len(b['item_ids'])} items")
    print(f"[blind] wrote items/key/manifest -> {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
