"""
p_best 校准分析 v2（顶刊加固版）
相对 v1 的变化：
1. 教师 p_best 是离散值 → 按唯一置信度值分组（无分桶伪影）；票数占比连续 → equal-mass 15 桶
2. ECE / acc / Brier 全部加题目级 bootstrap 95% CI（B=2000）
3. 新增票数基线（vote-share baseline）：与论文前提直接对齐——
   基线置信度 = top-voted 候选的票数占比，命中 = top-voted 是否为 gold。
   若教师 p_best 校准显著优于票数信号，即支撑「人群投票有偏、
   仲裁模型置信度可用」的核心命题。
输入：/root/autodl-tmp/teacher_trajectories.jsonl（字段：candidate_map,
      gold_letter, teacher_top_letter, trajectory.ranking[{candidate,p_best}]）
票数：/root/autodl-tmp/data/20*.parquet（answers 的 Score，按 Id isin 过滤）
输出：calibration_v2.csv / vote_calibration_v2.csv / calibration_metrics_v2.json
"""
import glob
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc
import pyarrow as pa

TT = '/root/autodl-tmp/teacher_trajectories.jsonl'
VOTE_GLOB = '/root/autodl-tmp/data/20*.parquet'
OUT_TEACHER = '/root/autodl-tmp/calibration_v2.csv'
OUT_VOTE = '/root/autodl-tmp/vote_calibration_v2.csv'
OUT_METRICS = '/root/autodl-tmp/calibration_metrics_v2.json'
N_BINS = 15
B_BOOT = 2000
SEED = 42

# ---------- 1. 读教师轨迹 ----------
p_list, hit_list, cmap_list = [], [], []
n_skip = 0
with open(TT) as f:
    for line in f:
        d = json.loads(line)
        ranking = d.get('trajectory', {}).get('ranking', [])
        cmap = d.get('candidate_map') or {}
        gold = d.get('gold_letter')
        if not ranking or not cmap or gold is None:
            n_skip += 1
            continue
        p_list.append(max(x['p_best'] for x in ranking))
        hit_list.append(1 if d.get('teacher_top_letter') == gold else 0)
        cmap_list.append((cmap, gold))

p_best = np.array(p_list, dtype=float)
hit = np.array(hit_list, dtype=float)
N = len(p_best)
print(f'有效教师裁定: {N}（因缺 ranking/gold 跳过 {n_skip}）')

# ---------- 2. 票数基线 ----------
need_ids = sorted({aid for cm, _ in cmap_list for aid in cm.values()})
votes = {}
for fp in sorted(glob.glob(VOTE_GLOB)):
    t = pq.read_table(fp, columns=['Id', 'PostTypeId', 'Score'])
    t = t.filter(pc.and_(pc.equal(t['PostTypeId'], 2),
                         pc.is_in(t['Id'], value_set=pa.array(need_ids))))
    votes.update(zip(t['Id'].to_pylist(), t['Score'].to_pylist()))
print(f'命中候选答案票数: {len(votes)}/{len(need_ids)}')

v_conf, v_hit = [], []
vote_keep_idx = []  # 票数基线有效的题目索引（用于教师 vote 子集口径）
n_no_votes = 0
for idx, (cmap, gold) in enumerate(cmap_list):
    vmap = {L: int(votes.get(aid) or 0) for L, aid in cmap.items()}
    total_v = sum(vmap.values())
    if total_v <= 0:
        n_no_votes += 1
        continue
    vote_keep_idx.append(idx)
    # 票数并列时按字母序打破（与教师判断无关，保持基线中立）
    top_letter = max(sorted(vmap), key=lambda L: vmap[L])
    v_conf.append(vmap[top_letter] / total_v)
    v_hit.append(1 if top_letter == gold else 0)
v_conf = np.array(v_conf, dtype=float)
v_hit = np.array(v_hit, dtype=float)
print(f'票数基线样本: {len(v_conf)}（全零票跳过 {n_no_votes}）')
vote_keep_idx = np.array(vote_keep_idx, dtype=int)  # 票数基线有效题目索引


# ---------- 3. 统计工具 ----------
def discrete_bins(conf, hit):
    """教师 p_best 是离散值：按唯一置信度值分组，无分桶伪影。
    返回 [(置信度, 命中率, n), ...] 按置信度升序。"""
    df = pd.DataFrame({'c': conf, 'h': hit})
    g = df.groupby('c')['h'].agg(['mean', 'size']).sort_index()
    return [(float(c), float(r['mean']), int(r['size'])) for c, r in g.iterrows()]


def equal_mass_bins(conf, hit, n_bins=N_BINS):
    """连续置信度（票数占比）用等样本分桶；返回 [(桶内均值置信度, 桶内命中率, n), ...]"""
    order = np.argsort(conf, kind='stable')
    cs, hs = conf[order], hit[order]
    out = []
    for idx in np.array_split(np.arange(len(cs)), n_bins):
        if len(idx) == 0:
            continue
        out.append((float(cs[idx].mean()), float(hs[idx].mean()), int(len(idx))))
    return out


def ece_from_bins(bins):
    total = sum(b[2] for b in bins)
    return sum(b[2] / total * abs(b[0] - b[1]) for b in bins)


def ece_stat(conf, hit, bin_fn):
    return ece_from_bins(bin_fn(conf, hit))


def brier_stat(conf, hit):
    return float(np.mean((conf - hit) ** 2))


def boot_ci(conf, hit, stat_fn, b_boot=B_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(conf)
    vals = np.empty(b_boot)
    for b in range(b_boot):
        idx = rng.integers(0, n, n)
        vals[b] = stat_fn(conf[idx], hit[idx])
    return [round(float(np.percentile(vals, 2.5)), 4),
            round(float(np.percentile(vals, 97.5)), 4)]


def pack(name, conf, hit, bin_fn):
    bins = bin_fn(conf, hit)
    acc = float(np.mean(hit))
    metrics = {
        'n': int(len(conf)),
        'n_groups': len(bins),
        'acc': round(acc, 4),
        'acc_ci': boot_ci(conf, hit, lambda c, h: float(np.mean(h))),
        'mean_conf': round(float(np.mean(conf)), 4),
        'ece': round(ece_from_bins(bins), 4),
        'ece_ci': boot_ci(conf, hit, lambda c, h: ece_stat(c, h, bin_fn)),
        'brier': round(brier_stat(conf, hit), 4),
        'brier_ci': boot_ci(conf, hit, brier_stat),
    }
    print(f'\n[{name}]')
    for k, v in metrics.items():
        print(f'  {k}: {v}')
    return metrics, bins


teacher_metrics, teacher_bins = pack('teacher A4 p_best', p_best, hit, discrete_bins)
vote_metrics, vote_bins = pack('vote-share baseline', v_conf, v_hit, equal_mass_bins)

# 教师指标（vote 子集口径）：与票数基线在相同题目上 paired 对比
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
