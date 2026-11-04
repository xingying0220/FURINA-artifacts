import pyarrow.parquet as pq
import pyarrow.compute as pc
for y in ['2024', '2025', '2026']:
    t = pq.read_table(f'/root/autodl-tmp/data/{y}.parquet', columns=['Id', 'PostTypeId', 'Title'])
    mask = pc.equal(t['Id'], 78972013)
    filt = t.filter(mask)
    if filt.num_rows > 0:
        for r in filt.to_pylist():
            print(y, r)
print('scan done')
