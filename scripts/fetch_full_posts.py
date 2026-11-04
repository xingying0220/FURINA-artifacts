import pyarrow.parquet as pq
import pyarrow.compute as pc
import re, html

TARGETS = {79243535: 'Q', 78973068: 'Q'}
COLS = ['Id', 'PostTypeId', 'ParentId', 'Title', 'Body', 'Score', 'AnswerCount',
        'CreationDate', 'Tags']

def clean(h, n=3000):
    if not h: return ''
    t = re.sub(r'<[^>]+>', ' ', html.unescape(h))
    t = re.sub(r'\s+', ' ', t).strip()
    return t[:n]

for y in ['2024']:
    t = pq.read_table(f'/root/autodl-tmp/data/{y}.parquet', columns=COLS)
    for qid in TARGETS:
        qrow = t.filter(pc.and_(pc.equal(t['Id'], qid), pc.equal(t['PostTypeId'], 1)))
        for r in qrow.to_pylist():
            print(f"\n########## Q{qid} BODY ##########")
            print(clean(r['Body'], 8000))
        arows = t.filter(pc.and_(pc.equal(t['ParentId'], qid), pc.equal(t['PostTypeId'], 2)))
        for i, r in enumerate(arows.to_pylist()):
            print(f"\n--- Answer {i+1} (AnsId={r['Id']}) BODY ---")
            print(clean(r['Body'], 8000))
print('\ndone')
