#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""R3: cross-encoder (BERT) 有监督排序基线 —— 回应"0.72 是强还是弱"。
训练: teacher_payloads.jsonl (2024-2026 训练窗, 与 SFT 同 split, 与 val/test 不重叠)
  每条问题展开为 (question, candidate, label) 点对, label=1 当且仅当该候选为 gold。
评测: val_payloads.jsonl (1858) + test_payloads.jsonl (1860), 按分排序取 top-1,
  口径与 pipeline 一致 (top-1 letter == gold_letter)。
产物:
  /root/autodl-tmp/paper_data/xenc_baseline_report.json   (acc 汇总)
  /root/autodl-tmp/xenc_predictions_{val,test}.jsonl      (逐题, 供 McNemar)
"""
import json, os, re, random, argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)

B = "/root/autodl-tmp"
SEED = 20261031
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

CAND_RE = re.compile(r"^\[Candidate ([A-Z])\]\s*$", re.M)
HDR = "Candidates (anonymized"


def parse_payload(rec):
    """user prompt -> (question_text, [(letter, cand_text), ...])；解析失败返回 None。"""
    u = rec["user"]
    i = u.find(HDR)
    if i < 0:
        return None
    q = u[:i].strip()
    parts = CAND_RE.split(u[i:])
    # parts: [prefix, L1, text1, L2, text2, ...]
    cands = [(parts[j], parts[j + 1].strip()) for j in range(1, len(parts) - 1, 2)]
    if not cands:
        return None
    letters = set(rec.get("cand_map", {}).keys())
    if letters and set(l for l, _ in cands) != set(letters):
        return None
    return q, cands


def load_pairs(path, is_train):
    pairs, skipped = [], 0
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        p = parse_payload(r)
        g = r.get("gold_letter")
        if p is None or not g:
            skipped += 1
            continue
        q, cands = p
        if is_train:
            for l, t in cands:
                pairs.append((q, t, 1 if l == g else 0))
        else:
            pairs.append({"qid": str(r["QuestionId"]), "q": q,
                          "cands": cands, "gold": g})
    return pairs, skipped


class PairDS(Dataset):
    def __init__(self, pairs, tok, ml=512):
        self.p, self.tok, self.ml = pairs, tok, ml

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        q, a, y = self.p[i]
        enc = self.tok(q, a, truncation="longest_first", max_length=self.ml,
                       padding="max_length", return_tensors="pt")
        return {k: v.squeeze(0) for k, v in enc.items()}, torch.tensor(y, dtype=torch.float)


@torch.no_grad()
def score_questions(model, tok, qs, device, ml=512):
    model.eval()
    out = []
    for item in qs:
        texts = [(item["q"], t) for _, t in item["cands"]]
        scores = []
        for j in range(0, len(texts), 8):
            batch = texts[j:j + 8]
            enc = tok([b[0] for b in batch], [b[1] for b in batch],
                      truncation="longest_first", max_length=ml, padding=True,
                      return_tensors="pt").to(device)
            s = model(**enc).logits.squeeze(-1)
            scores.extend(s.float().cpu().tolist())
        best = max(range(len(scores)), key=lambda k: scores[k])
        out.append({"QuestionId": item["qid"],
                    "xenc_top_letter": item["cands"][best][0],
                    "gold_letter": item["gold"],
                    "correct": bool(item["cands"][best][0] == item["gold"])})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bert-base-uncased")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--device", default="auto",
                    help="auto(默认) | cpu（与训练链共用机器时用 cpu，不占显存）")
    args = ap.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"[xenc] device={device} model={args.model}", flush=True)

    train, sk_tr = load_pairs(os.path.join(B, "teacher_payloads.jsonl"), True)
    val, sk_v = load_pairs(os.path.join(B, "val_payloads.jsonl"), False)
    test, sk_t = load_pairs(os.path.join(B, "test_payloads.jsonl"), False)
    pos = sum(y for _, _, y in train)
    print(f"[xenc] train pairs={len(train)} (pos={pos}, {pos/len(train):.3f}) "
          f"skip={sk_tr}; val={len(val)} (skip {sk_v}); test={len(test)} (skip {sk_t})",
          flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=1).to(device)
    dl = DataLoader(PairDS(train, tok), batch_size=args.bs, shuffle=True,
                    num_workers=2, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(dl) * args.epochs
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    lossf = torch.nn.BCEWithLogitsLoss()

    model.train()
    st = 0
    for ep in range(args.epochs):
        for batch, y in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits.squeeze(-1)
            loss = lossf(logits, y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            st += 1
            if st % 200 == 0:
                print(f"[xenc] step {st}/{steps} loss={loss.item():.4f}", flush=True)
        print(f"[xenc] epoch {ep+1} done", flush=True)

    rep = {"model": args.model, "epochs": args.epochs, "train_pairs": len(train),
           "train_questions": pos, "splits": {}}
    for name, qs in (("val", val), ("test", test)):
        preds = score_questions(model, tok, qs, device)
        acc = sum(p["correct"] for p in preds) / len(preds)
        rep["splits"][name] = {"n": len(preds), "acc": round(acc, 4)}
        dst = os.path.join(B, f"xenc_predictions_{name}.jsonl")
        with open(dst, "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"[xenc] {name}: acc={acc:.4f} n={len(preds)} -> {dst}", flush=True)

    os.makedirs(os.path.join(B, "paper_data"), exist_ok=True)
    with open(os.path.join(B, "paper_data", "xenc_baseline_report.json"), "w",
              encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print("[xenc] report -> paper_data/xenc_baseline_report.json", flush=True)


if __name__ == "__main__":
    main()
