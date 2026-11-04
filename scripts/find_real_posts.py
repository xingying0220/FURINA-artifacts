import pyarrow.parquet as pq
import pyarrow.compute as pc

COLS = ['Id', 'PostTypeId', 'Title', 'Tags', 'Score', 'AnswerCount',
        'CommentCount', 'CreationDate', 'AcceptedAnswerId', 'ParentId', 'Body']

no_accept = []   # multi-answer, no accepted
zero_ans = []    # zero-answer

for y in ['2024', '2025']:
    t = pq.read_table(f'/root/autodl-tmp/data/{y}.parquet', columns=COLS)
    q = t.filter(pc.equal(t['PostTypeId'], 1))
    acc_null = pc.field('AcceptedAnswerId').is_null()
    # multi-answer no-accepted
    m1 = q.filter(pc.and_(pc.greater_equal(q['AnswerCount'], 2),
                          pc.is_null(q['AcceptedAnswerId'])))
    for r in m1.to_pylist():
        no_accept.append(r)
    # zero-answer
    m2 = q.filter(pc.equal(q['AnswerCount'], 0))
    for r in m2.to_pylist():
        zero_ans.append(r)
    print(y, 'no_accept so far:', len(no_accept), 'zero so far:', len(zero_ans))

print('\n===== MULTI-ANSWER NO-ACCEPTED (top by Score) =====')
no_accept.sort(key=lambda r: -(r['Score'] or 0))
for r in no_accept[:12]:
    print(f"Q{r['Id']} | score={r['Score']} ans={r['AnswerCount']} cmt={r['CommentCount']} | {r['CreationDate']} | {r['Title']}")
    print('   tags:', r['Tags'])

print('\n===== ZERO-ANSWER (oldest, score>=2) =====')
zero_ans.sort(key=lambda r: r['CreationDate'])
shown = 0
for r in zero_ans:
    if (r['Score'] or 0) >= 2 and shown < 12:
        print(f"Q{r['Id']} | score={r['Score']} cmt={r['CommentCount']} | {r['CreationDate']} | {r['Title']}")
        print('   tags:', r['Tags'])
        shown += 1
print('done')
