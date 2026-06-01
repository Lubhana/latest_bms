import pandas as pd
from pathlib import Path

base = Path("processed_nasa")

soh = pd.read_csv(base / "soh.csv")
soh.to_excel(base / "soh.xlsx", index=False)
print(f"soh.xlsx: {len(soh)} rows")

files = sorted((base / "processed_final").glob("cycle_*.csv"))
print(f"Combining {len(files)} files...")
combined = pd.concat(
    [pd.read_csv(f).assign(cycle_file=f.stem) for f in files],
    ignore_index=True,
)
combined.to_csv(base / "all_cycles_combined.csv", index=False)
print(f"CSV: {len(combined):,} rows")
combined.iloc[:1_000_000].to_excel(base / "all_cycles_combined.xlsx", index=False)
print("xlsx: done (first 1M rows, Excel row limit)")
