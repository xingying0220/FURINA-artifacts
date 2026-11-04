"""
p_best 校准分析 —— 票数版教师（a4_votes_full_results.jsonl）
复刻 calibrate_pbest_v2.py 的口径，教师来源替换为票数先验版 A4 全量结果。
输入:
  /root/autodl-tmp/a4_votes_full_results.jsonl (qid, gold, top1, ranking[{candidate,p_best}])
  /root/autodl-tmp/teacher_payloads.jsonl (QuestionId, cand_map)
  /root/autodl-tmp/data/20*.parquet (Id, Score)
输出:
  /root/autodl-tmp/calibration_v2.csv / vote_calibration_v2.csv / calibration_metrics_v2.json
  （与 plot_calibration_v2.py 约定的路径一致，覆盖原无票数版结果）
"""
import glob
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc
import pyarrow as pa

A4_RESULTS = '/root/autodl-tmp/a4_votes_full_results.jsonl'
PAYLOADS = '/root/autodl-tmp/teacher_payloads.jsonl'
VOTE_GLOB = '/root/autodl-tmp/data/20*.parquet'
OUT_TEACHER = '/root/autodl-tmp/calibration_v2.csv'
OUT_VOTE = '/root/autodl-tmp/vote_calibration_v2.csv'
OUT_METRICS = '/root/autodl-tmp/calibration_metrics_v2.json'
N_BINS = 15
B_BOOT = 2000
SEED = 42

# ---------- 1. 读教师票数版结果 ----------
qid2a4 = {}
with open(A4_RESULTS) as f:
    for line in f:
        d = json.loads(line)
        qid2a4[int(d['qid'])] = d

# 读 payload 取 cand_map
qid2cand = {}
with open(PAYLOADS) as f:
    for line in f:
        d = json.loads(line)
        qid2cand[int(d['QuestionId'])] = d.get('cand_map', {})

p_list, hit_list, cmap_list = [], [], []
n_skip = 0
for qid, d in qid2a4.items():
    ranking = d.get('ranking') or []
    cmap = qid2cand.get(qid, {})
    gold = d.get('gold')
    if not ranking or not cmap or gold is None:
        n_skip += 1
        continue
    p_list.append(max(float(x.get('p_best', 0)) for x in ranking))
    hit_list.append(1 if d.get('top1') == gold else 0)
    cmap_list.append((cmap, gold))

p_best = np.array(p_list, dtype=float)
hit = np.array(hit_list, dtype=float)
N = len(p_best)
print(f'有效票数版教师裁定: {N}（跳过 {n_skip}）')

# ---------- 2. 票数基线 ----------
need_ids = sorted({int(aid) for cm, _ in cmap_list for aid in cm.values()})
votes = {}
for fp in sorted(glob.glob(VOTE_GLOB)):
    t = pq.read_table(fp, columns=['Id', 'PostTypeId', 'Score'])
    t = t.filter(pc.and_(pc.equal(t['PostTypeId'], 2),
                         pc.is_in(t['Id'], value_set=pa.array(need_ids))))
    votes.update(zip(t['Id'].to_pylist(), t['Score'].to_pylist()))
print(f'命中候选答案票数: {len(votes)}/{len(need_ids)}')

v_conf, v_hit = [], []
vote_keep_idx = []
n_no_votes = 0
for idx, (cmap, gold) in enumerate(cmap_list):
    vmap = {L: int(votes.get(int(aid)) or 0) for L, aid in cmap.items()}
    total_v = sum(vmap.values())
    if total_v <= 0:
        n_no_votes += 1
        continue
    vote_keep_idx.append(idx)
    top_letter = max(sorted(vmap), key=lambda L: vmap[L])
    v_conf.append(vmap[top_letter] / total_v)
    v_hit.append(1 if top_letter == gold else 0)
v_conf = np.array(v_conf, dtype=float)
v_hit = np.array(v_hit, dtype=float)
print(f'票数基线样本: {len(v_conf)}（全零票跳过 {n_no_votes}）')
vote_keep_idx = np.array(vote_keep_idx, dtype=int)


# ---------- 3. 统计工具 ----------
def discrete_bins(conf, h):
    df = pd.DataFrame({'c': conf, 'h': h})
    g = df.groupby('c')['h'].agg(['mean', 'size']).sort_index()
    return [(float(c), float(r['mean']), int(r['size'])) for c, r in g.iterrows()]


def equal_mass_bins(conf, h, n_bins=N_BINS):
    order = np.argsort(conf, kind='stable')
    cs, hs = conf[order], h[order]
    out = []
    for idx in np.array_split(np.arange(len(cs)), n_bins):
        if len(idx) == 0:
            continue
        out.append((float(cs[idx].mean()), float(hs[idx].mean()), int(len(idx))))
    return out


def ece_from_bins(bins):
    total = sum(b[2] for b in bins)
    return sum(b[2] / total * abs(b[0] - b[1]) for b in bins)


def ece_stat(conf, h, bin_fn):
    return ece_from_bins(bin_fn(conf, h))


def brier_stat(conf, h):
    return float(np.mean((conf - h) ** 2))


def boot_ci(conf, h, stat_fn, b_boot=B_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(conf)
    vals = np.empty(b_boot)
    for b in range(b_boot):
        idx = rng.integers(0, n, n)
        vals[b] = stat_fn(conf[idx], h[idx])
    return [round(float(np.percentile(vals, 2.5)), 4),
            round(float(np.percentile(vals, 97.5)), 4)]


def pack(name, conf, h, bin_fn):
    bins = bin_fn(conf, h)
    acc = float(np.mean(h))
    metrics = {
        'n': int(len(conf)),
        'n_groups': len(bins),
        'acc': round(acc, 4),
        'acc_ci': boot_ci(conf, h, lambda c, x: float(np.mean(x))),
        'mean_conf': round(float(np.mean(conf)), 4),
        'ece': round(ece_from_bins(bins), 4),
        'ece_ci': boot_ci(conf, h, lambda c, x: ece_stat(c, x, bin_fn)),
        'brier': round(brier_stat(conf, h), 4),
        'brier_ci': boot_ci(conf, h, brier_stat),
    }
    print(f'\n[{name}]')
    for k, v in metrics.items():
        print(f'  {k}: {v}')
    return metrics, bins


teacher_metrics, teacher_bins = pack('teacher A4 p_best (votes-aware)', p_best, hit, discrete_bins)
vote_metrics, vote_bins = pack('vote-share baseline', v_conf, v_hit, equal_mass_bins)
teacher_vote_metrics, _ = pack('teacher A4 p_best (vote-valid subset)',
                                p_best[vote_keep_idx], hit[vote_keep_idx], discrete_bins)

# ---------- 4. 落盘 ----------
pd.DataFrame({
    'p_best_center': [b[0] for b in teacher_bins],
    'accuracy': [b[1] for b in teacher_bins],
    'n_samples': [b[2] for b in teacher_bins],
}).to_csv(OUT_TEACHER, index=False)

pd.DataFrame({
    'vote_share_center': [b[0] for b in vote_bins],
    'accuracy': [b[1] for b in vote_bins],
    'n_samples': [b[2] for b in vote_bins],
}).to_csv(OUT_VOTE, index=False)

with open(OUT_METRICS, 'w') as f:
    json.dump({
        'teacher': {**teacher_metrics, 'binning': 'discrete (unique stated values)'},
        'teacher_vote_subset': {**teacher_vote_metrics,
                                'binning': 'discrete (unique stated values)',
                                'note': 'same question subset as vote_baseline (total_v>0)'},
        'vote_baseline': {**vote_metrics, 'binning': 'equal-mass', 'n_bins': N_BINS,
                          'tie_break': 'letter order (A<B<C)'},
        'b_boot': B_BOOT, 'seed': SEED,
    }, f, indent=1)

print(f'\n已保存: {OUT_TEACHER}, {OUT_VOTE}, {OUT_METRICS}')
