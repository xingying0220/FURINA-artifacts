import pandas as pd

for year in [2024, 2025, 2026]:
    pq = f"/root/autodl-tmp/data/{year}.parquet"
    df = pd.read_parquet(pq)
    print(f"=== {year} ===")
    print("columns:", list(df.columns))
    print("rows:", len(df))
    print(df.head(2).to_string())
    print()
    break  # 先看一年的结构
