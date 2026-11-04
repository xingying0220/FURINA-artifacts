import pandas as pd
for split in ['multi_train_pairs', 'multi_val_pairs']:
    df = pd.read_parquet(f'/root/autodl-tmp/multi_splits/{split}.parquet')
    hit = df[df['QuestionId'] == 78972013]
    print(split, 'rows:', len(hit))
    if len(hit) > 0:
        print(hit.to_string())
