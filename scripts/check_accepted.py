#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json, os
from collections import Counter
import pandas as pd

TEMP = os.environ.get('TEMP', r'C:\Users\Y9000P\AppData\Local\Temp')
PAYLOADS = os.path.join(TEMP, 'val_payloads.jsonl')

types = Counter()
vals = Counter()
q79243535 = None
rows = []
for line in open(PAYLOADS, encoding='utf-8'):
    r = json.loads(line)
    a = r.get('accepted')
    types[type(a).__name__] += 1
    if isinstance(a, float) and pd.isna(a):
        vals['NaN'] += 1
    else:
        vals[repr(a)[:40]] += 1
    if int(r['QuestionId']) == 79243535:
        q79243535 = {k: r[k] for k in ('QuestionId', 'cand_map', 'accepted', 'gold_letter')}
print('accepted types:', dict(types))
print('accepted top values:', vals.most_common(12))
print('Q79243535:', json.dumps(q79243535))
