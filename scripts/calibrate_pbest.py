"""
p_best 校准分析脚本
- 从教师轨迹中提取 A4 top1 的 p_best
- 判断 top1 是否为正确答案（gold）
- 按 p_best 分桶，统计每桶实际正确率
- 绘制校准散点图：x=p_best 预测值，y=实际正确率，y=x 为完美校准参考线
"""
import json
import numpy as np
import pandas as pd

TT_PATH = '/root/autodl-tmp/teacher_trajectories.jsonl'
OUT_CSV = '/root/autodl-tmp/pbest_calibration.csv'

# 教师轨迹覆盖全量训练集（14,868 qid），验证集无教师轨迹。
# 此处校准的是"教师 A4"的 p_best 分布，使用全量轨迹。

records = []
with open(TT_PATH) as f:
    for line in f:
        d = json.loads(line)
        ranking = d.get('trajectory', {}).get('ranking', [])
        if not ranking:
            continue
        top = max(ranking, key=lambda x: x['p_best'])
        p_best = top['p_best']
        correct = 1 if d.get('teacher_top_letter') == d.get('gold_letter') else 0
        records.append((p_best, correct))

total = len(records)
print(f'有 A4 输出的题数: {total}')

if not records:
    print('无数据，退出')
    raise SystemExit(0)

arr = np.array(records)
p_best_all = arr[:, 0]
correct_all = arr[:, 1]

# 3. 分桶（bin width = 0.05）
bin_edges = np.arange(0.45, 1.01, 0.05)
# 如果 p_best 范围更小，自适应
min_p, max_p = p_best_all.min(), p_best_all.max()
print(f'p_best 范围: {min_p:.3f} ~ {max_p:.3f}')

bin_centers = []
accs = []
ns = []
for lo in np.arange(0.45, 1.0, 0.05):
    hi = lo + 0.05
    mask = (p_best_all >= lo) & (p_best_all < hi)
    n = mask.sum()
    if n >= 5:  # 样本量太少的桶不画
        bin_centers.append((lo + hi) / 2)
        accs.append(correct_all[mask].mean())
        ns.append(n)

print(f'\n分桶统计（中心 p_best / 正确率 / 样本数）:')
for c, a, n in zip(bin_centers, accs, ns):
    print(f'  p_best={c:.3f}  acc={a:.3f}  n={n}')

# 整体准确率
overall_acc = correct_all.mean()
print(f'\n整体 top1 准确率（教师 A4）: {overall_acc:.4f}')
print(f'整体平均 p_best: {p_best_all.mean():.4f}')

# 4. ECE (Expected Calibration Error)
ece = 0.0
total_n = len(records)
for c, a, n in zip(bin_centers, accs, ns):
    ece += (n / total_n) * abs(a - c)
print(f'ECE (Expected Calibration Error): {ece:.4f}')

# 5. 保存 CSV
df = pd.DataFrame({
    'p_best_center': bin_centers,
    'accuracy': accs,
    'n_samples': ns,
})
df.to_csv(OUT_CSV, index=False)
print(f'\nCSV 已保存: {OUT_CSV}')
print('完成。请将 CSV 传回本地运行 plot_calibration.py 画图。')
