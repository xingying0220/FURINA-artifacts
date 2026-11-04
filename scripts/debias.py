#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""候选位置去偏共享原语：训练数据构建（build_a4_debias.py）与评测
（eval_student_pipeline.py --permute_candidates）两端共用，保证口径逐字一致。

约定：
  permutation 映射 pm: old_letter -> new_letter
  - 由 (letters, qid, seed) 确定性生成，非恒等
  - 候选正文块物理重排 + 标签重写
  - A2/A3 报告键、A4 ranking 键、Vote Counts 键同步重映射
  - 字符串叶子中的 "candidate X" 指代同步改写
  - A1 画像块 / 检索案例块不含候选字母，不动
"""
import random, re

REF_PAT = re.compile(r"(?i)(candidate\s+)([A-E])")
CAND_SPLIT = re.compile(r"(?=\[Candidate [A-Z]\])")
CAND_TAG = re.compile(r"^\[Candidate ([A-Z])\]$")


def make_perm(letters, qid, base_seed):
    """确定性非恒等 permutation：old -> new。

    使用独立 Random 实例，不消耗/污染调用方 RNG，保证无论调用顺序如何
    结果只取决于 (letters, qid, base_seed)。
    """
    letters = sorted(letters)
    # 单候选题不存在位置偏差，唯一排列即恒等，正常放行
    if len(letters) <= 1:
        return {x: x for x in letters}
    rng = random.Random((base_seed + 7919) * 1_000_003 + int(qid))
    out = letters[:]
    rng.shuffle(out)
    if out == letters:
        # 确定性兜底：循环左移一位（n>=2 必非恒等），避免重试概率失败
        out = letters[1:] + letters[:1]
    return dict(zip(letters, out))


def permute_raw(raw, pm):
    """重写 payload user 文本：候选块按新字母物理重排并重写标签。

    返回 (new_text, ok)；问题头（Title/Tags/Question body/Candidates 引导语）不动。
    """
    i = raw.find("Candidates (anonymized")
    if i < 0:
        return raw, False
    head, block = raw[:i], raw[i:]
    parts = CAND_SPLIT.split(block)
    pref, cands = parts[0], parts[1:]
    rebuilt = []
    for p in cands:
        nl = p.find("\n")
        if nl < 0:
            continue
        tag, body = p[:nl], p[nl + 1:]
        m = CAND_TAG.match(tag)
        if not m:
            continue
        old = m.group(1)
        if old not in pm:
            return raw, False
        rebuilt.append((pm[old], f"[Candidate {pm[old]}]\n{body}"))
    if len(rebuilt) != len(pm):
        return raw, False
    rebuilt.sort(key=lambda x: x[0])
    return head + pref + "".join(x[1] for x in rebuilt), True


def remap_refs_deep(obj, pm, hit=None):
    """递归遍历 JSON 结构，改写字符串叶子中的 candidate X 指代。

    hit: 可选列表 [count]，用于统计发生改写的次数。
    """
    if hit is None:
        hit = [0]

    if isinstance(obj, str):
        def sub(m):
            nl = m.group(2)
            if nl in pm:
                hit[0] += 1
                return m.group(1) + pm[nl]
            return m.group(0)
        return REF_PAT.sub(sub, obj)
    if isinstance(obj, list):
        return [remap_refs_deep(x, pm, hit) for x in obj]
    if isinstance(obj, dict):
        return {k: remap_refs_deep(v, pm, hit) for k, v in obj.items()}
    return obj
