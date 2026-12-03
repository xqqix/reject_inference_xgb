"""
信用评分卡 A卡 + XGBoost + 拒绝推断（Reject Inference / Parceling）

数据：Lending Club 2007-2014 贷款数据（ID/X Partners 公开样本，44k 条）
流程：
  1. 数据加载与清洗（删除 100% 缺失字段、贷后字段避免数据泄露）
  2. 目标编码：loan_status -> 0/1（排除 Current，无最终结果）
  3. 特征工程：分类变量编码、缺失值填充
  4. 合成被拒样本：按高风险特征抽取 30% 已批准客户，去掉标签 -> 模拟"被拒无表现"
  5. 初版 XGBoost（仅已批准样本，KGB 模型 / Known-Good-Bad model）
  6. 拒绝推断 - 包裹法（Parceling）：用初版模型给被拒样本打分，按概率分箱赋标签
  7. 合并样本重训 XGBoost（TTD 模型 / Through-the-Door）
  8. 对照逻辑回归（同流程）
  9. 效果对比：KS / AUC，评估拒绝推断带来的增益
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

DATA = "data/loan_data_sample.csv"
RANDOM_STATE = 42

# ============================================================
# 1. 数据加载与清洗
# ============================================================
print("=" * 70)
print("步骤 1：数据加载与清洗")
print("=" * 70)

df = pd.read_csv(DATA, low_memory=False, on_bad_lines="skip")
print(f"原始数据形状：{df.shape}")

# 1a. 删除 100% 缺失的列
all_missing = [c for c in df.columns if df[c].isna().all()]
df = df.drop(columns=all_missing)
print(f"删除 {len(all_missing)} 个全空字段，剩余 {df.shape[1]} 字段")

# 1b. 删除缺失率 > 90% 的列
high_missing = [c for c in df.columns if df[c].isna().mean() > 0.9]
df = df.drop(columns=high_missing)
print(f"删除 {len(high_missing)} 个缺失率>90%字段，剩余 {df.shape[1]} 字段")

# 1c. 删除贷后字段（数据泄露：这些是放款后才有的信息，申请评分卡不能用）
leakage_cols = [
    "Unnamed: 0", "id", "member_id", "url", "desc", "title",
    "funded_amnt", "funded_amnt_inv",  # 实际放款金额，申请时点未知
    "pymnt_plan", "initial_list_status",
    "out_prncp", "out_prncp_inv",
    "total_pymnt", "total_pymnt_inv",
    "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
    "recoveries", "collection_recovery_fee",
    "last_pymnt_d", "last_pymnt_amnt",
    "next_pymnt_d", "last_credit_pull_d",
    "collections_12_mths_ex_med", "policy_code",
    "zip_code",  # 高基数，不用于建模
    "emp_title",  # 高基数文本
]
leakage_cols = [c for c in leakage_cols if c in df.columns]
df = df.drop(columns=leakage_cols)
print(f"删除 {len(leakage_cols)} 个贷后/泄露/高基数字段，剩余 {df.shape[1]} 字段")
print(f"清洗后数据：{df.shape}")

# ============================================================
# 2. 目标编码：loan_status -> 0/1
# ============================================================
print("\n" + "=" * 70)
print("步骤 2：目标编码 loan_status -> good(0)/bad(1)")
print("=" * 70)

good_status = ["Fully Paid", "Does not meet the credit policy. Status:Fully Paid"]
bad_status = [
    "Charged Off", "Does not meet the credit policy. Status:Charged Off",
    "Default", "Late (31-120 days)", "Late (16-30 days)", "In Grace Period",
]
# 排除 Current（还在还款中，无最终表现）
df = df[df["loan_status"].isin(good_status + bad_status)].copy()
df["target"] = df["loan_status"].apply(lambda x: 0 if x in good_status else 1)

print(f"清洗后样本量：{len(df):,}")
print(f"好坏分布：")
print(df["target"].value_counts())
bad_rate = df["target"].mean()
print(f"整体坏样本率：{bad_rate:.4f} ({bad_rate*100:.2f}%)")

# ============================================================
# 3. 特征工程
# ============================================================
print("\n" + "=" * 70)
print("步骤 3：特征工程")
print("=" * 70)

# 3a. emp_length 文本 -> 数值（"< 1 year"->0, "10+ years"->10, "5 years"->5）
def parse_emp_length(x):
    if pd.isna(x):
        return np.nan
    x = str(x)
    if "< 1" in x:
        return 0
    if "10+" in x:
        return 10
    for n in range(1, 10):
        if f"{n} year" in x:
            return n
    return np.nan

df["emp_length"] = df["emp_length"].apply(parse_emp_length)

# 3b. term 文本 -> 数值（"36 months"->36）
df["term"] = df["term"].str.extract(r"(\d+)").astype(float)

# 3c. earliest_cr_line -> 信用历史长度（月），用 issue_d 作参考
def parse_date(s):
    if pd.isna(s):
        return np.nan
    try:
        return pd.to_datetime(s, format="%b-%y")
    except Exception:
        return np.nan

df["issue_d_dt"] = df["issue_d"].apply(parse_date)
df["earliest_cr_line_dt"] = df["earliest_cr_line"].apply(parse_date)
df["cr_hist_months"] = ((df["issue_d_dt"] - df["earliest_cr_line_dt"]).dt.days / 30).round()
df = df.drop(columns=["issue_d_dt", "earliest_cr_line_dt", "earliest_cr_line"])

# 3d. 分类变量 one-hot 编码
cat_cols = ["grade", "sub_grade", "home_ownership", "verification_status",
            "purpose", "addr_state", "application_type"]
cat_cols = [c for c in cat_cols if c in df.columns]
print(f"one-hot 编码的分类字段：{cat_cols}")

# 保留 issue_d 用于 OOT 切分（后面用），先单独拿出来
issue_d_raw = df["issue_d"].copy()
df = df.drop(columns=["issue_d", "loan_status"])

# 数值字段缺失值用中位数填充
num_cols = df.select_dtypes(include=["number"]).columns.tolist()
num_cols = [c for c in num_cols if c != "target"]
for c in num_cols:
    df[c] = df[c].fillna(df[c].median())

# one-hot
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
print(f"特征工程后形状：{df.shape}")
print(f"特征数：{df.shape[1] - 1}（不含 target）")

# ============================================================
# 4. 合成被拒样本（模拟 Reject Inference 场景）
# ============================================================
print("\n" + "=" * 70)
print("步骤 4：合成被拒样本（按高风险特征抽取，去掉标签）")
print("=" * 70)

# 真实风控逻辑：高风险客户更可能被拒
# 用风险信号构造"被拒概率"，按概率抽样
df_full = df.copy()
df_full["issue_d"] = issue_d_raw

# 风险打分（越高越可能被拒）：低 sub_grade、高 dti、低年收入、多近期查询、短工龄、有逾期记录
# 用 grade 的字母序反序：A=1, B=2, ..., G=7
grade_map = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7}
# 从 sub_grade 提取等级
df_full["_grade_letter"] = df_full.get("sub_grade", pd.Series(index=df_full.index)).astype(str).str[0]
# 如果 sub_grade 已经 one-hot 了，从原始 issue_d 之前的 grade 推断
# 重新加载原始 grade 用于风险打分
df_grade = pd.read_csv(DATA, low_memory=False, usecols=["grade"], on_bad_lines="skip")
df_grade = df_grade.iloc[df_full.index].copy()
df_full["_grade_num"] = df_grade["grade"].map(grade_map).fillna(4)

# 风险打分（标准化后加权）
risk_score = (
    (df_full["_grade_num"] / 7) * 3.0 +               # 等级权重最大
    (df_full["dti"] / df_full["dti"].max()) * 1.5 +    # 高 dti
    (-np.log1p(df_full["annual_inc"]) / 12) * 1.5 +    # 低收入
    (df_full["inq_last_6mths"].fillna(0) / 5).clip(0, 2) * 1.0 +  # 多查询
    (df_full["delinq_2yrs"].fillna(0) > 0).astype(int) * 1.0 +    # 有逾期
    (df_full["emp_length"].fillna(0) < 2).astype(int) * 0.5        # 短工龄
)
# 加入随机性，避免完全确定
risk_prob = risk_score / risk_score.max()
risk_prob = (risk_prob * 0.6 + np.random.RandomState(RANDOM_STATE).uniform(0, 1, len(df_full)) * 0.4)
# 调整到 30% 拒绝率
threshold = np.percentile(risk_prob, 70)
reject_mask = risk_prob >= threshold

print(f"合成被拒样本数：{reject_mask.sum():,} ({reject_mask.mean()*100:.1f}%)")
print(f"已批准样本数：(~reject_mask).sum()={(~reject_mask).sum():,}")

# 已批准样本：保留真实 target
# 被拒样本：标签置为 -1（未知）
df_full["known_target"] = df_full["target"].where(~reject_mask, -1)
df_full["is_rejected"] = reject_mask.astype(int)

print(f"\n被拒样本真实坏样本率（用于事后验证，实际建模看不到）：")
bad_rate_rejected_true = df_full.loc[reject_mask, 'target'].mean()
bad_rate_approved_true = df_full.loc[~reject_mask, 'target'].mean()
print(f"  被拒真实坏样本率：{bad_rate_rejected_true:.4f}")
print(f"  已批准真实坏样本率：{bad_rate_approved_true:.4f}")
print(f"  -> 被拒样本的真实坏账率更高，符合风控逻辑")

# 删除辅助列
df_full = df_full.drop(columns=["_grade_letter", "_grade_num", "target", "issue_d"])

# ============================================================
# 5. 切分开发集/测试集（仅已批准样本）
# ============================================================
print("\n" + "=" * 70)
print("步骤 5：切分开发集/测试集（仅已批准样本，模拟真实建模场景）")
print("=" * 70)

approved = df_full[df_full["known_target"] != -1].copy()
rejected = df_full[df_full["known_target"] == -1].copy()

X = approved.drop(columns=["known_target", "is_rejected"])
y = approved["known_target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
)
print(f"训练集（已批准）：{X_train.shape}, 坏样本率 {y_train.mean():.4f}")
print(f"测试集（已批准）：{X_test.shape}, 坏样本率 {y_test.mean():.4f}")
print(f"被拒样本（无标签）：{rejected.shape}")

X_rejected = rejected.drop(columns=["known_target", "is_rejected"])

# ============================================================
# 6. 评估函数
# ============================================================
def ks_score(y_true, y_pred_prob):
    """计算 KS 统计量。"""
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    return max(tpr - fpr)

def evaluate(model, X_, y_, name):
    proba = model.predict_proba(X_)[:, 1]
    auc = roc_auc_score(y_, proba)
    ks = ks_score(y_, proba)
    print(f"  [{name}] AUC = {auc:.4f}, KS = {ks:.4f}")
    return auc, ks, proba

# ============================================================
# 7. 初版 XGBoost（KGB 模型 - Known Good Bad）
# ============================================================
print("\n" + "=" * 70)
print("步骤 7：初版 XGBoost（KGB 模型，仅用已批准样本训练）")
print("=" * 70)

xgb_base = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_lambda=1.0,
    random_state=RANDOM_STATE,
    eval_metric="auc",
    use_label_encoder=False,
    n_jobs=-1,
)
xgb_base.fit(X_train, y_train)
print("\n测试集表现（仅已批准）：")
auc_base, ks_base, _ = evaluate(xgb_base, X_test, y_test, "KGB-XGB")

# ============================================================
# 8. 拒绝推断 - 包裹法（Parceling）
# ============================================================
print("\n" + "=" * 70)
print("步骤 8：拒绝推断 - 包裹法（Parceling）")
print("=" * 70)

# 8a. 用 KGB 模型给被拒样本打分
rejected_proba = xgb_base.predict_proba(X_rejected)[:, 1]
print(f"被拒样本预测概率分布：")
print(f"  mean={rejected_proba.mean():.4f}, median={np.median(rejected_proba):.4f}")
print(f"  min={rejected_proba.min():.4f}, max={rejected_proba.max():.4f}")

# 8b. 按预测概率分箱（5 档），每箱按已批准样本的坏样本率赋标签
# 这是包裹法的核心：用已知样本的箱内坏样本率作为被拒样本的标签概率
bins = pd.qcut(rejected_proba, q=5, duplicates="drop", labels=False)
# 对训练集已批准样本也分同样的箱，算每箱真实坏样本率
train_proba = xgb_base.predict_proba(X_train)[:, 1]
train_bins = pd.qcut(train_proba, q=5, duplicates="drop", labels=False)
bin_bad_rate = pd.Series(y_train).groupby(train_bins).mean()
print(f"\n各分箱的已批准样本坏样本率（作为被拒样本的赋标签依据）：")
for b, r in bin_bad_rate.items():
    n_rej = (bins == b).sum()
    print(f"  箱 {b}: 已批准坏率 {r:.4f}, 被拒样本数 {n_rej}")

# 8c. 给被拒样本赋标签（按箱内坏样本率随机二项分布抽样）
np.random.seed(RANDOM_STATE)
rejected_labels = np.zeros(len(rejected_proba))
bins_arr = np.asarray(bins)
for b in bin_bad_rate.index:
    mask = (bins_arr == b)
    n = mask.sum()
    if n > 0:
        # 按坏样本率二项抽样赋标签
        rejected_labels[mask] = np.random.binomial(1, bin_bad_rate[b], size=n)

rejected_assigned = pd.Series(rejected_labels)
print(f"\n被拒样本赋标签后分布：")
print(f"  好(0): {(rejected_assigned == 0).sum()}, 坏(1): {(rejected_assigned == 1).sum()}")
print(f"  赋标签坏样本率：{rejected_assigned.mean():.4f}")
print(f"  真实坏样本率（事后验证，建模时看不到）：{bad_rate_rejected_true:.4f}")

# ============================================================
# 9. 合并样本重训 XGBoost（TTD 模型 - Through the Door）
# ============================================================
print("\n" + "=" * 70)
print("步骤 9：合并样本重训 XGBoost（TTD 模型，含拒绝推断后的被拒样本）")
print("=" * 70)

# 构造 TTD 训练集：原已批准训练集 + 赋标签的被拒样本
X_rej_labeled = X_rejected.copy()
y_rej_labeled = rejected_assigned

X_ttd = pd.concat([X_train, X_rej_labeled], axis=0)
y_ttd = pd.concat([y_train.reset_index(drop=True), y_rej_labeled], axis=0)
print(f"TTD 训练集：{X_ttd.shape}, 坏样本率 {y_ttd.mean():.4f} "
      f"(原 KGB {y_train.mean():.4f})")

xgb_ttd = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_lambda=1.0,
    random_state=RANDOM_STATE,
    eval_metric="auc",
    use_label_encoder=False,
    n_jobs=-1,
)
xgb_ttd.fit(X_ttd, y_ttd)
print("\n测试集表现（TTD 模型，在原已批准测试集上评估）：")
auc_ttd, ks_ttd, _ = evaluate(xgb_ttd, X_test, y_test, "TTD-XGB")

# ============================================================
# 10. 对照：逻辑回归（同样流程）
# ============================================================
print("\n" + "=" * 70)
print("步骤 10：对照模型 - 逻辑回归（KGB vs TTD）")
print("=" * 70)

lr_base = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
lr_base.fit(X_train, y_train)
print("LR KGB 测试集：")
auc_lr_base, ks_lr_base, _ = evaluate(lr_base, X_test, y_test, "KGB-LR")

lr_ttd = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
lr_ttd.fit(X_ttd, y_ttd)
print("LR TTD 测试集：")
auc_lr_ttd, ks_lr_ttd, _ = evaluate(lr_ttd, X_test, y_test, "TTD-LR")

# ============================================================
# 11. 事后验证：被拒样本的真实标签 vs 赋标签
# ============================================================
print("\n" + "=" * 70)
print("步骤 11：事后验证（被拒样本真实坏样本率 vs 赋标签坏样本率）")
print("=" * 70)

# 事后验证：对比赋标签 vs 真实标签（合成时我们知道真实标签，只是建模时假装不知道）
print(f"被拒样本事后验证：")
print(f"  赋标签坏样本率：{rejected_assigned.mean():.4f}")
print(f"  真实坏样本率：{bad_rate_rejected_true:.4f}")
print(f"  绝对误差：{abs(rejected_assigned.mean() - bad_rate_rejected_true):.4f}")
print(f"  已批准坏样本率：{bad_rate_approved_true:.4f}")
print(f"  -> 拒绝推断的核心价值：让模型'看到'被拒样本（真实坏账率 {bad_rate_rejected_true:.2%}）")

# ============================================================
# 12. 汇总结果
# ============================================================
print("\n" + "=" * 70)
print("步骤 12：汇总结果")
print("=" * 70)

results = pd.DataFrame({
    "模型": ["XGBoost (KGB)", "XGBoost (TTD+拒绝推断)", "逻辑回归 (KGB)", "逻辑回归 (TTD+拒绝推断)"],
    "AUC": [auc_base, auc_ttd, auc_lr_base, auc_lr_ttd],
    "KS": [ks_base, ks_ttd, ks_lr_base, ks_lr_ttd],
})
results["AUC提升"] = results["AUC"] - results["AUC"].iloc[0]
results["KS提升"] = results["KS"] - results["KS"].iloc[0]
print(results.to_string(index=False))

# 保存结果
results.to_csv("data/reject_inference_results.csv", index=False)
print(f"\n结果已保存：data/reject_inference_results.csv")

# 保存特征重要性（XGBoost TTD）
fi = pd.DataFrame({
    "feature": X_ttd.columns,
    "importance": xgb_ttd.feature_importances_,
}).sort_values("importance", ascending=False).head(20)
fi.to_csv("data/feature_importance_top20.csv", index=False)
print(f"特征重要性 Top20 已保存：data/feature_importance_top20.csv")
print("\nTop 10 重要特征：")
print(fi.head(10).to_string(index=False))

print("\n" + "=" * 70)
print("完成！")
print("=" * 70)
print("""
关键观察点：
1. XGBoost vs 逻辑回归：XGBoost 通常 AUC/KS 更高
2. KGB vs TTD：加入拒绝推断后，模型在已批准测试集上的表现可能略变（因为训练集分布变了）
   - 真实业务里，TTD 模型是对"全部申请者"打分，所以应该在"全部样本"上评估
   - 但我们只有已批准样本的真实标签，所以这里只在已批准测试集上评估
3. 真实价值：TTD 模型能对被拒客户打分（KGB 模型不能），这是最大的业务意义
""")
