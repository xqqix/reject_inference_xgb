"""探索数据：字段、行数、loan_status 分布。"""
import pandas as pd

DATA = "data/loan_data_sample.csv"

print("加载数据...")
df = pd.read_csv(DATA, low_memory=False, on_bad_lines="skip")
print(f"形状：{df.shape}")
print(f"总行数：{len(df):,}")

print(f"\n字段列表（共 {len(df.columns)} 个）：")
for i, c in enumerate(df.columns):
    dtype = df[c].dtype
    n_miss = df[c].isna().sum()
    miss_pct = n_miss / len(df) * 100
    print(f"  [{i:2d}] {c:30s} dtype={str(dtype):10s} missing={n_miss:>7d} ({miss_pct:5.1f}%)")

print("\n" + "=" * 60)
print("loan_status 分布：")
print(df["loan_status"].value_counts(dropna=False))

print("\n" + "=" * 60)
print("数值字段统计（前 15 个）：")
num_cols = df.select_dtypes(include=["number"]).columns.tolist()[:15]
print(df[num_cols].describe().T[["mean", "std", "min", "50%", "max"]])

print("\n" + "=" * 60)
print("分类字段示例（前 5 个）：")
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()[:5]
for c in cat_cols:
    print(f"\n{c}:")
    print(df[c].value_counts(dropna=False).head(10))
