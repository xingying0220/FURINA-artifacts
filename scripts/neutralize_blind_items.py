#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把盲评包里的审查报告从原始 JSON 改成中性自然语言（保留原有 item_id 与批次）。

原格式：--- Supplementary verification notes accompanying this answer ---
        Verification findings: {"code_verifiable": ..., "issues": [...], ...}
        Critique: {"score": ..., "concern": ...}

新格式：--- Review notes on this answer ---
        - 是否可对代码核对：...
        - 待澄清问题：...
        - 版本说明：...
        - 评审分数与主要疑点：...

同时把原格式留档为 blind_rating_items_raw.jsonl，供论文报告"原始格式"那一版。
"""
import json, os, re, shutil

D = os.path.dirname(os.path.abspath(__file__))
E = os.path.join(D, "..", "eval_human")
ITEMS = os.path.join(E, "blind_rating_items.jsonl")
RAW = os.path.join(E, "blind_rating_items_raw.jsonl")

MARKER = "--- Supplementary verification notes accompanying this answer ---"
NEW_MARKER = "--- Review notes on this answer ---"


def parse_notes(text):
    """从选项中取出 a2 / a3 两个 JSON 对象；没有报告则返回 (正文, None, None)。"""
    if MARKER not in text:
        return text, None, None
    head, tail = text.split(MARKER, 1)
    dec = json.JSONDecoder()
    a2 = a3 = None
    for tag, name in (("Verification findings:", "a2"), ("Critique:", "a3")):
        i = tail.find(tag)
        if i < 0:
            continue
        obj, _ = dec.raw_decode(tail[i + len(tag):].lstrip())
        if name == "a2":
            a2 = obj
        else:
            a3 = obj
    return head, a2, a3


CV_TEXT = {
    "pass": "the code-related claims were checked and no problem was found",
    "fail": "the code-related claims were checked and a problem was found",
    "unverifiable": "the code-related claims could not be checked from the question alone",
}


def render(a2, a3):
    a2, a3 = a2 or {}, a3 or {}
    out = [NEW_MARKER]
    cv = str(a2.get("code_verifiable", "")).lower()
    if cv:
        out.append("- Code claims: " + CV_TEXT.get(cv, cv.replace("_", " ")))
    issues = [i for i in (a2.get("issues") or []) if str(i).strip()]
    if issues:
        out.append("- Points left open: " + "; ".join(str(i) for i in issues[:3]))
    vc = str(a2.get("version_consistency") or "").strip()
    if vc:
        out.append("- Version note: " + vc)
    score = a3.get("score")
    concern = str(a3.get("concern") or "").strip()
    if concern and concern.lower() not in ("none", "no", ""):
        out.append(f"- Reviewer rating: {score}/10, main concern: {concern}")
    elif score is not None:
        out.append(f"- Reviewer rating: {score}/10, no major concern")
    return "\n".join(out)


def main():
    items = [json.loads(l) for l in open(ITEMS, encoding="utf-8") if l.strip()]
    if not os.path.exists(RAW):
        shutil.copyfile(ITEMS, RAW)

    changed = 0
    for it in items:
        for k in ("option_1", "option_2"):
            body, a2, a3 = parse_notes(it[k])
            if a2 is None and a3 is None:
                continue
            it[k] = body.rstrip() + "\n\n" + render(a2, a3)
            changed += 1

    with open(ITEMS, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    left = sum(1 for it in items if NEW_MARKER in it["option_1"])
    right = sum(1 for it in items if NEW_MARKER in it["option_2"])
    print(f"[neutral] items={len(items)} options_rewritten={changed} "
          f"marker_left={left} marker_right={right}")
    print(f"[neutral] raw kept at {os.path.basename(RAW)}")


if __name__ == "__main__":
    main()
