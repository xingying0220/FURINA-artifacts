"""
本地绘制 p_best 校准散点图
输入：pbest_calibration.csv（从远端传回）
输出：pbest_calibration.png
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.family'] = 'DejaVu Sans'

CSV = r'd:\SO\stackoverflow_agree_disagree_2years\pbest_calibration.csv'
OUT = r'd:\SO\stackoverflow_agree_disagree_2years\pbest_calibration.png'

df = pd.read_csv(CSV)

# 用整体数据（从远端输出硬编码，若需要可改从额外文件读）
overall_acc = 0.6405
overall_pbest = 0.6672
ece = 0.0455
total_n = 14739

fig, ax = plt.subplots(figsize=(9, 6.8))

# 完美校准线
ax.plot([0.4, 1.0], [0.4, 1.0], 'k--', linewidth=1.2, label='Perfect calibration (y = x)', zorder=2)

# 散点，大小按样本数
sizes = [max(60, n / 6) for n in df['n_samples']]
sc = ax.scatter(df['p_best_center'], df['accuracy'], s=sizes,
                c=df['accuracy'], cmap='RdYlGn', vmin=0.4, vmax=1.0,
                edgecolors='black', linewidths=0.6, zorder=3)

# 标注样本数：统一偏向对角线下方（数据点全部位于线下侧），加白色衬底避免压线/压泡
for _, row in df.iterrows():
    below = row['accuracy'] <= row['p_best_center']
    dx, dy = (10, -16) if below else (-10, 14)
    ha = 'left' if below else 'right'
    ax.annotate(f"n={int(row['n_samples'])}",
                (row['p_best_center'], row['accuracy']),
                textcoords='offset points', xytext=(dx, dy), fontsize=8.5,
                ha=ha, va='center', zorder=4,
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                          edgecolor='none', alpha=0.75))

ax.set_xlabel('A4 predicted p_best (top1)', fontsize=12)
ax.set_ylabel('Empirical accuracy (top1 = gold)', fontsize=12)
ax.set_title(f'p_best Calibration (teacher A4, n={total_n})\n'
             f'overall acc={overall_acc:.3f}, mean p_best={overall_pbest:.3f}, ECE={ece:.3f}',
             fontsize=11)
ax.set_xlim(0.42, 1.0)
ax.set_ylim(0.42, 1.0)
ax.grid(True, alpha=0.3)
ax.legend(loc='lower right', fontsize=9)
plt.colorbar(sc, ax=ax, label='Bin accuracy')
plt.tight_layout()
plt.savefig(OUT, dpi=150)
print(f'图已保存: {OUT}')
