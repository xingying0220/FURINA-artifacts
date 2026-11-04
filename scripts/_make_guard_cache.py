# -*- coding: utf-8 -*-
"""A2 引用校验 guard: 构建 stage_cache_guard/
- 复制 combo_A1/A3/RET 缓存, A2 缓存中"幻觉 fail"降级为 unverifiable
- 幻觉 fail = code_verifiable==fail 且其 issues 的引用 snippet 无法在题目原文中命中
- 降级只动 parsed.examinations, 降级清单记录在记录顶层 guard_demoted 字段(不进 A4 prompt)
"""
import json, os, re, shutil

BASE = "/root/autodl-tmp"
SRC = f"{BASE}/stage_cache_full"  # 干净备份（主 stage_cache 已被 woA1/woA2/woRET 消融覆盖）
DST = f"{BASE}/stage_cache_guard"
PAY = f"{BASE}/val_payloads.jsonl"

os.makedirs(DST, exist_ok=True)
for f in ("combo_A1.jsonl", "combo_A3.jsonl", "combo_RET.json"):
    src, dst = f"{SRC}/{f}", f"{DST}/{f}"
    if os.path.exists(src):
        shutil.copyfile(src, dst)
    print(f"copy {f}: {'ok' if os.path.exists(dst) else 'MISSING'}")


def norm(s):
    return re.sub(r"\s+", " ", (s or "")).strip().lower()


def snippet_in_text(snip, text):
    sn, tx = norm(snip), norm(text)
    if len(sn) < 4:
        return None
    if sn in tx:
        return True
    sn2 = re.sub(r"[`'\"()\[\]{}]", "", sn)
    tx2 = re.sub(r"[`'\"()\[\]{}]", "", tx)
    return sn2 in tx2


pay = {}
for line in open(PAY, encoding="utf-8"):
    r = json.loads(line)
    pay[int(r["QuestionId"])] = r.get("user", "")

stats = dict(q=0, fail_before=0, fail_after=0, demoted=0, q_demoted=0,
             kept_quote=0, nosnip_demoted=0)
out = open(f"{DST}/combo_A2.jsonl", "w", encoding="utf-8")
for line in open(f"{SRC}/combo_A2.jsonl", encoding="utf-8"):
    r = json.loads(line)
    qid = int(r["QuestionId"])
    parsed = r.get("parsed")
    demoted = []
    if isinstance(parsed, dict) and isinstance(parsed.get("examinations"), dict):
        text = pay.get(qid, "")
        for letter, e in parsed["examinations"].items():
            if not isinstance(e, dict) or e.get("code_verifiable") != "fail":
                continue
            stats["fail_before"] += 1
            issues = e.get("issues") or []
            snips = []
            for it in issues:
                if isinstance(it, dict):
                    snips.append(it.get("snippet") or it.get("quote") or it.get("evidence") or "")
                elif isinstance(it, str):
                    snips.append(it)
            snips = [x for x in snips if x]
            checks = [snippet_in_text(x, text) for x in snips]
            checks = [c for c in checks if c is not None]
            if not snips or not any(checks):
                e["code_verifiable"] = "unverifiable"
                e["issues"] = []
                demoted.append(letter)
                stats["demoted"] += 1
                if not snips:
                    stats["nosnip_demoted"] += 1
            else:
                stats["kept_quote"] += 1
        stats["q_demoted"] += bool(demoted)
    stats["fail_after"] = stats["fail_before"] - stats["demoted"]
    if demoted:
        r["guard_demoted"] = demoted
    out.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["q"] += 1
out.close()

print(json.dumps(stats, ensure_ascii=False))
print(f"DONE -> {DST}/combo_A2.jsonl")
