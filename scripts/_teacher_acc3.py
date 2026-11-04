import json

def acc_of(path, name, filt=None):
    n = ok = 0
    n_disp = ok_disp = 0
    n_nondisp = ok_nondisp = 0
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("status") != "ok":
                    continue
                ga = r.get("gold_agreement")
                if ga is None:
                    continue
                if filt and not filt(r):
                    continue
                n += 1
                ok += bool(ga)
                if r.get("disputed"):
                    n_disp += 1
                    ok_disp += bool(ga)
                else:
                    n_nondisp += 1
                    ok_nondisp += bool(ga)
    except FileNotFoundError:
        print(f"{name}: 不存在")
        return
    print(f"{name}: n={n} acc={ok/n:.4f}" if n else f"{name}: 无记录")
    if n:
        if n_disp:
            print(f"  disputed子集: n={n_disp} acc={ok_disp/n_disp:.4f}")
        if n_nondisp:
            print(f"  非disputed: n={n_nondisp} acc={ok_nondisp/n_nondisp:.4f}")

acc_of("/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl", "t3ret 全量")
acc_of("/root/autodl-tmp/teacher_trajectories_t3_retrieval_v1.jsonl", "t3ret_v1")
acc_of("/root/autodl-tmp/teacher_trajectories_t3.jsonl", "t3 无检索")
acc_of("/root/autodl-tmp/teacher_trajectories.jsonl", "t1")
acc_of("/root/autodl-tmp/teacher_trajectories_correct.jsonl", "correct(可能只留正确)")

# 与 SFT 实际使用数据的交集（A4_train）
sft_qids = set()
try:
    with open("/root/autodl-tmp/sft_data/A4_train.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            # SFT 数据里 qid 可能在字段里
            for k in ("QuestionId", "qid"):
                if k in r:
                    sft_qids.add(int(r[k]))
                    break
    print(f"\nA4_train SFT 条数={len(sft_qids)}")
    acc_of("/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl",
           "t3ret ∩ A4_train", filt=lambda r: int(r.get("QuestionId", -1)) in sft_qids)
except FileNotFoundError:
    print("\nA4_train.jsonl 不在 sft_data，尝试 t3ret 目录")
    try:
        with open("/root/autodl-tmp/sft_data_t3ret/A4_train.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                for k in ("QuestionId", "qid"):
                    if k in r:
                        sft_qids.add(int(r[k]))
                        break
        print(f"A4_train(t3ret) 条数={len(sft_qids)}")
        acc_of("/root/autodl-tmp/teacher_trajectories_t3_retrieval.jsonl",
               "t3ret ∩ A4_train(t3ret)", filt=lambda r: int(r.get("QuestionId", -1)) in sft_qids)
    except FileNotFoundError:
        print("A4_train(t3ret) 也不存在")
