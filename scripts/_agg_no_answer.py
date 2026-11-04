import json, glob, statistics

BASE = '/root/autodl-tmp'

def summarize(dirname, label):
    files = sorted(glob.glob(f'{BASE}/{dirname}/*.json'))
    n = len(files)
    stats = dict(n=n, gate_ok=0, gate_rawfail=0, passed=0)
    hs, acs, des, ovs = [], [], [], []
    a2_fail = a2_unverif = a2_pass = 0
    tok_prompt = tok_comp = 0
    for f in files:
        try:
            d = json.load(open(f, encoding='utf-8'))
        except Exception:
            continue
        g = d.get('gate', {})
        if 'raw' in g and 'pass' not in g:
            stats['gate_rawfail'] += 1
            continue
        stats['gate_ok'] += 1
        if g.get('pass') is True:
            stats['passed'] += 1
        if all(k in g for k in ('helpfulness', 'accuracy', 'detail', 'overall')):
            hs.append(g['helpfulness']); acs.append(g['accuracy'])
            des.append(g['detail']); ovs.append(g['overall'])
        cv = None
        rt = d.get('review_traj') or {}
        # A2 判定可能在 review_traj 或单独字段里
        for key in ('a2', 'examinations'):
            if isinstance(rt, dict) and key in rt:
                cv = rt[key]
        if isinstance(cv, str):
            if cv == 'fail': a2_fail += 1
            elif cv == 'unverifiable': a2_unverif += 1
            elif cv == 'pass': a2_pass += 1
        t = d.get('tokens', {})
        for v in t.values():
            if isinstance(v, dict):
                tok_prompt += v.get('prompt', 0)
                tok_comp += v.get('completion', 0)
    print(f'== {label} ({dirname}) ==')
    print(f'  files={n} gate_parsed={stats["gate_ok"]} gate_parse_fail={stats["gate_rawfail"]}')
    if stats['gate_ok']:
        print(f'  GATE PASS RATE: {stats["passed"]}/{stats["gate_ok"]} = {stats["passed"]/stats["gate_ok"]:.4f}')
    if ovs:
        print(f'  mean helpfulness={statistics.mean(hs):.2f} accuracy={statistics.mean(acs):.2f} detail={statistics.mean(des):.2f} overall={statistics.mean(ovs):.2f}')
        dist = {}
        for o in ovs:
            dist[o] = dist.get(o, 0) + 1
        print(f'  overall dist: {dict(sorted(dist.items()))}')
    print(f'  A2: pass={a2_pass} fail={a2_fail} unverifiable={a2_unverif}')
    print(f'  tokens: prompt={tok_prompt} completion={tok_comp} (sum over {n} files)')
    print()
    return stats

s1 = summarize('no_answer_results', 'DeepSeek judge')
s2 = summarize('no_answer_results_qwen', 'Qwen-Max judge')
