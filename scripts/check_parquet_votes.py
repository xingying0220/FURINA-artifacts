import pandas as pd

# Check parquet columns and sample
df = pd.read_parquet("/root/autodl-tmp/data/2024.parquet")
print("Columns:", list(df.columns))
print(f"Shape: {df.shape}")
print(df[["Id", "Score", "ParentId"]].head(5).to_string() if "Score" in df.columns else "No Score column")
print()
# Check if answer IDs from cand_map exist
sample_ids = [78975357, 78971953]
for aid in sample_ids:
    row = df[df["Id"] == aid]
    if len(row) > 0:
        print(f"Answer {aid}: Score={row.iloc[0].get('Score', 'N/A')}")
