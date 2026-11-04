import json

# 找几道有代表性的轨迹：disputed=true 且候选数适中，或 p_best 分布悬殊的
cands = []
with open('/root/autodl-tmp/teacher_trajectories.jsonl', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        if r['status'] != 'ok':
            continue
        ranking = r['trajectory'].get('ranking', [])
        if len(ranking) < 2 or len(ranking) > 4:
            continue
        p = [x['p_best'] for x in ranking]
        top2_margin = p[0] - p[1]
        # 优先选：disputed=true 且 margin<0.15，或高共识 margin>0.5
        score = 0
        if r['disputed'] and top2_margin < 0.15:
            score = 3
        elif top2_margin > 0.5:
            score = 2
        else:
            score = 1
        cands.append((score, r['QuestionId'], len(ranking), round(p[0],3), round(p[1],3), round(top2_margin,3), r['gold_agreement']))

# 按 score 排序，取前几名
cands.sort(reverse=True)
for c in cands[:10]:
    print(c)
