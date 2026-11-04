"""
学生 A4 p_best 校准分析 v2
口径与教师 calibrate_pbest_v2.py 完全一致：
  置信度 = max(ranking 中 p_best)，命中 = student_top_letter == gold
  (学生结果里 correct 字段即 student_top_letter==gold，直接用)
输入：student_t1_val_results.jsonl（T1 评测拉回本地）
  字段：status, QuestionId, gold_letter, student_top_letter, correct,
       disputed, a4_ranking[{candidate,p_best,reason}], a1_ok-a4_ok
过滤：status!=ok 或 a4_ranking 为空或无 p_best → 跳过（与教师 n_skip 同口径）
输出：student_calibration_v2.csv / student_metrics_v2.json
注：全集 acc（含解析失败）由 eval_student_pipeline.py 末尾打印，
    此处 acc 为校准口径（有 ranking 子集），与教师 ECE/Brier 直接可比。
"""
import json

import numpy as np
import pandas as pd

BASE = r'd:\SO\stackoverflow_agree_disagree_2years'
IN = BASE + r'\student_t1_val_results.jsonl'
OUT_CSV = BASE + r'\student_calibration_v2.csv'
OUT_METRICS = BASE + r'\student_metrics_v2.json'
B_BOOT = 2000
SEED = 42

# ---------- 1. 读学生结果 ----------
p_list, hit_list, skip_reasons = [], [], {'no_ranking': 0, 'no_pbest': 0}
n_total = 0
n_full_correct = 0  # 全集正确数（含解析失败记错误），与 eval 脚本口径对齐
with open(IN, encoding='utf-8') as f:
    for line in f:
        d = json.loads(line)
        n_total += 1
        if d.get('correct'):
            n_full_correct += 1
        ranking = d.get('a4_ranking') or []
        if not ranking:
            skip_reasons['no_ranking'] += 1
            continue
        ps = [x.get('p_best') for x in ranking if x.get('p_best') is not None]
        if not ps:
            skip_reasons['no_pbest'] += 1
            continue
        p_list.append(max(ps))
        hit_list.append(1 if d.get('correct') else 0)

p_best = np.array(p_list, dtype=float)
hit = np.array(hit_list, dtype=float)
N = len(p_best)
print(f'学生有效裁定: {N}（全集 {n_total}, 跳过 {sum(skip_reasons.values())} {skip_reasons}）')
print(f'全集 acc (含解析失败, 与 eval 脚本口径): {n_full_correct}/{n_total} = {n_full_correct/n_total:.4f}')


# ---------- 2. 统计工具（与教师口径一致） ----------
def discrete_bins(conf, hit):
    """p_best 离散值：按唯一置信度值分组，无分桶伪影"""
    df = pd.DataFrame({'c': conf, 'h': hit})
    g = df.groupby('c')['h'].agg(['mean', 'size']).sort_index()
    return [(float(c), float(r['mean']), int(r['size'])) for c, r in g.iterrows()]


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


# ---------- 3. 计算 ----------
bins = discrete_bins(p_best, hit)
acc = float(np.mean(hit))
metrics = {
    'n': int(N),
    'n_total': int(n_total),
    'n_skip': sum(skip_reasons.values()),
    'skip_reasons': skip_reasons,
    'full_acc': round(n_full_correct / n_total, 4),  # 全集口径，与 eval 脚本对比
    'acc': round(acc, 4),  # 校准口径（有 ranking 子集）
    'acc_ci': boot_ci(p_best, hit, lambda c, h: float(np.mean(h))),
    'mean_conf': round(float(np.mean(p_best)), 4),
    'ece': round(ece_from_bins(bins), 4),
    'ece_ci': boot_ci(p_best, hit, lambda c, h: ece_stat(c, h, discrete_bins)),
    'brier': round(brier_stat(p_best, hit), 4),
    'brier_ci': boot_ci(p_best, hit, brier_stat),
    'binning': 'discrete (unique stated values)',
    'b_boot': B_BOOT,
    'seed': SEED,
}
print('\n[student A4 p_best]')
for k, v in metrics.items():
    print(f'  {k}: {v}')


# ---------- 4. 落盘 ----------
pd.DataFrame({
    'p_best_center': [b[0] for b in bins],
    'accuracy': [b[1] for b in bins],
    'n_samples': [b[2] for b in bins],
}).to_csv(OUT_CSV, index=False)

with open(OUT_METRICS, 'w') as f:
    json.dump(metrics, f, indent=1)

print(f'\n已保存: {OUT_CSV}, {OUT_METRICS}')
