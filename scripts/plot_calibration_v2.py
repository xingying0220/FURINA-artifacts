"""
本地绘制校准对比图 v2：教师 A4 p_best vs 票数基线 vs 学生 A4 p_best
输入：calibration_v2.csv / vote_calibration_v2.csv / calibration_metrics_v2.json（远端传回）
      student_calibration_v2.csv / student_metrics_v2.json（学生校准产出，可选——
      T1 未跑完时不存在，则只画教师+票数两系列）
输出：pbest_calibration_v2.png
"""
import json
import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.rcParams['font.family'] = 'DejaVu Sans'

BASE = r'd:\SO\stackoverflow_agree_disagree_2years'
TEACHER_CSV = BASE + r'\calibration_v2.csv'
VOTE_CSV = BASE + r'\vote_calibration_v2.csv'
METRICS_JSON = BASE + r'\calibration_metrics_v2.json'
STUDENT_CSV = BASE + r'\student_calibration_v2.csv'
STUDENT_METRICS = BASE + r'\student_metrics_v2.json'
OUT = BASE + r'\pbest_calibration_v2.png'

t = pd.read_csv(TEACHER_CSV)
v = pd.read_csv(VOTE_CSV)
m = json.load(open(METRICS_JSON))
tm, vm = m['teacher'], m['vote_baseline']
# 学生系列容错：T1 未跑完时文件不存在，跳过
has_student = os.path.exists(STUDENT_CSV) and os.path.exists(STUDENT_METRICS)
if has_student:
    s = pd.read_csv(STUDENT_CSV)
    sm = json.load(open(STUDENT_METRICS))
    print(f'[plot] 学生系列已加载: n={sm["n"]}')
else:
    s, sm = None, None
    print('[plot] 学生系列不存在（T1 未完成），只画教师+票数')

fig, ax = plt.subplots(figsize=(9, 6.8))

lo = 0.36
hi = 1.02
ax.plot([lo, hi], [lo, hi], 'k--', linewidth=1.2, zorder=1,
        label='Perfect calibration (y = x)')

# 票数基线：灰色方块（不连线——相邻桶均值接近时连线会产生垂直乱线）
ax.scatter(v['vote_share_center'], v['accuracy'], s=55, marker='s',
           c='#888888', edgecolors='black', linewidths=0.5, zorder=2,
           label='Vote-share baseline (top-voted candidate)')

# 教师 A4：圆点，颜色 = 组内准确率，面积 ∝ 组内题数；只显示 n≥20 的组（小样本组
# 纯噪声且会压扁坐标轴），指标框中的 ECE/CI 仍基于全部数据
t_show = t[t['n_samples'] >= 20]
sizes = 30 + 190 * (t_show['n_samples'] / t['n_samples'].max())
sc = ax.scatter(t_show['p_best_center'], t_show['accuracy'], s=sizes, marker='o',
                c=t_show['accuracy'], cmap='RdYlGn', vmin=0.4, vmax=1.0,
                edgecolors='black', linewidths=0.7, zorder=3,
                label='Teacher A4 p_best (area ∝ n)')
for _, row in t_show[t_show['n_samples'] >= 1000].iterrows():
    ax.annotate(f"n={int(row['n_samples'])}",
                (row['p_best_center'], row['accuracy']),
                textcoords='offset points', xytext=(9, -13), fontsize=8,
                ha='left', va='center', zorder=4,
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                          edgecolor='none', alpha=0.75))

# 学生 A4：蓝色三角，同口径 discrete groups，同样只显示 n≥20
if has_student:
    s_show = s[s['n_samples'] >= 20]
    ax.scatter(s_show['p_best_center'], s_show['accuracy'], s=70, marker='^',
               c='#1f77b4', edgecolors='black', linewidths=0.7, zorder=4,
               label=f'Student A4 p_best (QLoRA, n={sm["n"]:,})')

ax.set_xlabel('Stated confidence', fontsize=12)
ax.set_ylabel('Empirical accuracy (top1 = gold)', fontsize=12)
title_n = f'n={tm["n"]:,} / {vm["n"]:,}' + (f' / {sm["n"]:,}' if has_student else '')
if has_student:
    title_main = 'Confidence Calibration: Teacher vs Student A4 p_best vs Vote-share Baseline'
else:
    title_main = 'Confidence Calibration: Teacher A4 p_best vs Vote-share Baseline'
ax.set_title(f'{title_main}\n'
             f'(discrete confidence groups · vote: 15 equal-mass bins · {title_n})',
             fontsize=11)
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.grid(True, alpha=0.3)
ax.legend(loc='lower right', fontsize=9,
          title='Groups with n<20 omitted from display\n(metrics use full data)',
          title_fontsize=7.5)

txt = ('Teacher A4 p_best\n'
       f'  acc={tm["acc"]:.3f} [{tm["acc_ci"][0]:.3f}, {tm["acc_ci"][1]:.3f}]\n'
       f'  ECE={tm["ece"]:.3f} [{tm["ece_ci"][0]:.3f}, {tm["ece_ci"][1]:.3f}]\n'
       f'  Brier={tm["brier"]:.3f} [{tm["brier_ci"][0]:.3f}, {tm["brier_ci"][1]:.3f}]\n'
       'Vote-share baseline\n'
       f'  acc={vm["acc"]:.3f} [{vm["acc_ci"][0]:.3f}, {vm["acc_ci"][1]:.3f}]\n'
       f'  ECE={vm["ece"]:.3f} [{vm["ece_ci"][0]:.3f}, {vm["ece_ci"][1]:.3f}]\n'
       f'  Brier={vm["brier"]:.3f} [{vm["brier_ci"][0]:.3f}, {vm["brier_ci"][1]:.3f}]')
if has_student:
    txt += ('\nStudent A4 p_best (QLoRA)\n'
            f'  acc={sm["acc"]:.3f} [{sm["acc_ci"][0]:.3f}, {sm["acc_ci"][1]:.3f}]\n'
            f'  ECE={sm["ece"]:.3f} [{sm["ece_ci"][0]:.3f}, {sm["ece_ci"][1]:.3f}]\n'
            f'  Brier={sm["brier"]:.3f} [{sm["brier_ci"][0]:.3f}, {sm["brier_ci"][1]:.3f}]')
ax.text(0.03, 0.97, txt, transform=ax.transAxes, fontsize=8.5,
        va='top', ha='left', family='monospace',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                  edgecolor='#999999', alpha=0.9))

plt.colorbar(sc, ax=ax, label='Teacher bin accuracy')
plt.tight_layout()
plt.savefig(OUT, dpi=200)
print(f'图已保存: {OUT}')
