# -*- coding: utf-8 -*-
import json, sys, re
sys.path.insert(0, "/root/autodl-tmp/scripts")
from a2_toolcheck import (split_candidates, extract_blocks, HARD, HARD_RE,
                          detect_lang, question_tags, JSX_TAG_RE, HTML_TAG_RE)

targets = {78976018: ("B", 4), 78979600: ("A", 1), 78985113: ("B", 1),
           78976609: ("B", 1), 78985829: ("A", 1)}
want = {q: (l, i - 1) for q, (l, i) in targets.items()}

for line in open("/root/autodl-tmp/val_payloads.jsonl", encoding="utf-8"):
    r = json.loads(line)
    qid = int(r["QuestionId"])
    if qid not in want:
        continue
    tags = question_tags(r["user"])
    letter, bi = want[qid]
    cands = dict(split_candidates(r["user"]))
    blocks = extract_blocks(cands[letter])
    if bi >= len(blocks):
        print(qid, "block idx overflow", len(blocks)); continue
    info, code = blocks[bi]
    print(f"===== Q{qid} cand {letter} block#{bi+1} tags={tags[:5]}")
    print("detect ->", detect_lang(info, code, tags))
    for lg, regs in HARD_RE.items():
        pats = HARD[lg]
        hits = [p for p, rgx in zip(pats, regs) if rgx.search(code)]
        if hits:
            print(f"  {lg}: {hits}")
    print("  n_html=", len(HTML_TAG_RE.findall(code)), "n_jsx=", len(JSX_TAG_RE.findall(code)))
    print("  first 3 lines:", [l.strip()[:60] for l in code.splitlines()[:3]])
