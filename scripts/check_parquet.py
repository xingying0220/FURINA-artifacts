import pandas as pd
df = pd.read_parquet("/root/autodl-tmp/data/2024.parquet")
print("columns:", list(df.columns))
print("n rows:", len(df))
# check for vote-related columns
for c in df.columns:
    if "vote" in c.lower() or "score" in c.lower() or "upvote" in c.lower():
        print(f"  {c}: {df[c].iloc[:3].tolist()}")
# show first row
print("\nfirst row sample:")
for c in df.columns:
    print(f"  {c}: {str(df[c].iloc[0])[:100]}")
