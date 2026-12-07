"""
【练习版】信用评分卡 + XGBoost + 拒绝推断

这不是直接能跑的代码 —— 这是给你填空的练习。

规则：
  1. 找到每个 "# ===== TODO N ====="，把下面的 ______ 换成你自己敲的代码
  2. 卡住了去《提示手册.md》查对应编号，先看第一档 💡思路，实在不行再往下看
  3. 全部敲完运行，对照《参考答案.py》和屏幕输出
  4. 详细玩法见《怎么练.md》

配套文件：
  提示手册.md   —— 分档提示（按 TODO 编号）
  参考答案.py   —— 全部敲完再打开对照
  怎么练.md     —— 练习方法说明
"""
import numpy as np
import pandas as pd

# ===== TODO 1：导入 4 个东西（热身）=====
# 提示：train_test_split 从 sklearn.model_selection 导入
#       roc_auc_score、roc_curve 从 sklearn.metrics 导入
#       LogisticRegression 从 sklearn.linear_model 导入
#       xgboost 简写成 xgb
______
______
______
______

import warnings
warnings.filterwarnings("ignore")

DATA = "data/loan_data_sample.csv"
RANDOM_STATE = 42


# ============================================================
# 关卡 1：数据准备（TODO 2 ~ 11）
# ============================================================
print("=" * 70)
print("步骤 1：数据加载与清洗")
print("=" * 70)

# ===== TODO 2：读数据 =====
# 提示：用 pandas 读 DATA，加 on_bad_lines="skip" 跳过格式坏的行
df = ______
print(f"原始数据形状：{df.shape}")

# ===== TODO 3：删除 100% 缺失的列 =====
# 提示：列表推导收集全空的列名，再 drop 掉
all_missing = ______
df = ______
print(f"删除 {len(all_missing)} 个全空字段，剩余 {df.shape[1]} 字段")

# ===== TODO 4：删除缺失率 > 90% 的列 =====
# 提示：isna().mean() 得到每列缺失比例
high_missing = ______
df = ______
print(f"删除 {len(high_missing)} 个缺失率>90%字段，剩余 {df.shape[1]} 字段")

# ===== TODO 5：删除贷后字段（防数据泄露）=====
# 下面这些字段已经列好了，你只需：过滤出"确实在 df 里的"，然后 drop
leakage_cols = [
    "Unnamed: 0", "id", "member_id", "url", "desc", "title",
    "funded_amnt", "funded_amnt_inv",
    "pymnt_plan", "initial_list_status",
    "out_prncp", "out_prncp_inv",
    "total_pymnt", "total_pymnt_inv",
    "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
    "recoveries", "collection_recovery_fee",
    "last_pymnt_d", "last_pymnt_amnt",
    "next_pymnt_d", "last_credit_pull_d",
    "collections_12_mths_ex_med", "policy_code",
    "zip_code", "emp_title",
]
leakage_cols = ______      # 提示：列表推导，只保留在 df.columns 里的
df = ______
print(f"删除 {len(leakage_cols)} 个贷后/泄露/高基数字段，剩余 {df.shape[1]} 字段")


print("\n" + "=" * 70)
print("步骤 2：目标编码 loan_status -> good(0)/bad(1)")
print("=" * 70)

good_status = ["Fully Paid", "Does not meet the credit policy. Status:Fully Paid"]
bad_status = [
    "Charged Off", "Does not meet the credit policy. Status:Charged Off",
    "Default", "Late (31-120 days)", "Late (16-30 days)", "In Grace Period",
]

# ===== TODO 6：只保留好坏两种状态，并生成 target =====
# 提示：isin() 筛选行；apply(lambda x: ...) 逐行判断打 0/1
#       Current 状态不在两个列表里，会被自动排除
df = ______
df["target"] = ______
print(f"清洗后样本量：{len(df):,}")
print(df["target"].value_counts())
bad_rate = df["target"].mean()
print(f"整体坏样本率：{bad_rate:.4f} ({bad_rate*100:.2f}%)")


print("\n" + "=" * 70)
print("步骤 3：特征工程")
print("=" * 70)

# ===== TODO 7：把 emp_length 文本转成数字 =====
# "< 1 year"->0, "10+ years"->10, "5 years"->5，缺失->NaN
# 补全下面这个函数体
def parse_emp_length(x):
    if pd.isna(x):
        ______
    x = ______
    if "< 1" in x:
        ______
    if "10+" in x:
        ______
    for n in range(1, 10):
        if f"{n} year" in x:
            ______
    return ______

df["emp_length"] = df["emp_length"].apply(parse_emp_length)

# ===== TODO 8：term "36 months" -> 36 =====
# 提示：str.extract(r"(\d+)") 提取数字，返回 DataFrame，再取 [0] 列
df["term"] = ______

# ===== TODO 9：把两个日期列转成"信用历史长度（月）"=====
# parse_date 把 "Dec-11" 这种文本转成日期对象；格式 "%b-%y"
def parse_date(s):
    if pd.isna(s):
        ______
    try:
        ______
    except Exception:
        ______

df["issue_d_dt"] = df["issue_d"].apply(parse_date)
df["earliest_cr_line_dt"] = df["earliest_cr_line"].apply(parse_date)
# 两个日期相减得到天数，除以30得月数
df["cr_hist_months"] = ______
df = df.drop(columns=["issue_d_dt", "earliest_cr_line_dt", "earliest_cr_line"])

# ===== TODO 10：分类变量 one-hot 编码 =====
cat_cols = ["grade", "sub_grade", "home_ownership", "verification_status",
            "purpose", "addr_state", "application_type"]
cat_cols = [c for c in cat_cols if c in df.columns]

# 先把 issue_d 单独存起来（后面合成被拒要用），再从 df 里删掉 issue_d 和 loan_status
issue_d_raw = df["issue_d"].copy()
df = ______

# 数值字段缺失值用中位数填充（排除 target）
num_cols = df.select_dtypes(include=["number"]).columns.tolist()
num_cols = [c for c in num_cols if c != "target"]
for c in num_cols:
    df[c] = ______

# ===== TODO 11：one-hot =====
# 提示：pd.get_dummies，drop_first=True 避免虚拟变量陷阱
df = ______
print(f"特征工程后形状：{df.shape}")


# ============================================================
# 关卡 2：合成被拒样本（TODO 12 ~ 15）
# ============================================================
print("\n" + "=" * 70)
print("步骤 4：合成被拒样本（按高风险特征抽取，去掉标签）")
print("=" * 70)

df_full = df.copy()
df_full["issue_d"] = issue_d_raw

# 用 grade 字母算风险等级：A=1 ... G=7
grade_map = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7}
df_grade = pd.read_csv(DATA, low_memory=False, usecols=["grade"], on_bad_lines="skip")
df_grade = df_grade.iloc[df_full.index].copy()
df_full["_grade_num"] = df_grade["grade"].map(grade_map).fillna(4)

# ===== TODO 12：构造风险打分（越高越可能被拒）=====
# 6 个风险信号加权求和：低 grade、高 dti、低收入、多查询、有逾期、短工龄
# 提示：np.log1p 对收入取对数；.clip(0,2) 截断；.astype(int) 布尔转 0/1
risk_score = (
    ______        # 等级：_grade_num / 7 * 3.0
    + ______      # dti：/ max * 1.5
    + ______      # 收入：-log1p(annual_inc) / 12 * 1.5（负号=收入越低分越高）
    + ______      # 查询：inq_last_6mths / 5，clip(0,2)，*1.0
    + ______      # 逾期：(delinq_2yrs > 0) 转 int，*1.0
    + ______      # 工龄：(emp_length < 2) 转 int，*0.5
)

# ===== TODO 13：加随机性 → 取 70 分位作阈值 → 得到被拒掩码 =====
# 提示：risk_prob = 风险分/最大分 * 0.6 + 随机数 * 0.4
#       threshold = np.percentile(risk_prob, 70)
#       reject_mask = risk_prob >= threshold
risk_prob = ______
threshold = ______
reject_mask = ______
print(f"合成被拒样本数：{reject_mask.sum():,} ({reject_mask.mean()*100:.1f}%)")

# ===== TODO 14：被拒样本的标签设为 -1（假装不知道）=====
# 提示：Series.where(条件, 其他值)：条件为 True 保留原值，否则填其他值
#       这里条件是 ~reject_mask（不是被拒的保留真标签，被拒的填 -1）
df_full["known_target"] = ______
df_full["is_rejected"] = ______
print(f"已批准样本数：{(~reject_mask).sum():,}")

# ===== TODO 15：事后验证用 —— 算被拒/已批准的真实坏账率 =====
# 注意：这两行只是"事后验证"用，实际建模时被拒标签是未知的
bad_rate_rejected_true = ______
bad_rate_approved_true = ______
print(f"被拒真实坏账率：{bad_rate_rejected_true:.4f}")
print(f"已批准真实坏账率：{bad_rate_approved_true:.4f}")

df_full = df_full.drop(columns=["_grade_num", "target", "issue_d"])


# ============================================================
# 关卡 3：切分 + 评估函数 + KGB 模型（TODO 16 ~ 19）
# ============================================================
print("\n" + "=" * 70)
print("步骤 5：切分开发集/测试集（仅已批准样本）")
print("=" * 70)

# ===== TODO 16：拆出已批准/被拒，再切 train/test =====
approved = df_full[df_full["known_target"] != -1].copy()
rejected = df_full[df_full["known_target"] == -1].copy()
X = approved.drop(columns=["known_target", "is_rejected"])
y = approved["known_target"]
X_train, X_test, y_train, y_test = ______   # 提示：train_test_split，test_size=0.3，stratify=y
X_rejected = rejected.drop(columns=["known_target", "is_rejected"])
print(f"训练集：{X_train.shape}, 坏样本率 {y_train.mean():.4f}")
print(f"测试集：{X_test.shape}, 坏样本率 {y_test.mean():.4f}")
print(f"被拒样本：{X_rejected.shape}")


print("\n" + "=" * 70)
print("步骤 6：评估函数")
print("=" * 70)

# ===== TODO 17：KS 函数 =====
# 提示：roc_curve 返回 (fpr, tpr, 阈值)，KS = max(tpr - fpr)
def ks_score(y_true, y_pred_prob):
    fpr, tpr, _ = ______
    return ______

# ===== TODO 18：评估函数 =====
# 提示：predict_proba(X)[:, 1] 取正类概率；roc_auc_score 算 AUC
def evaluate(model, X_, y_, name):
    proba = ______
    auc = ______
    ks = ______
    print(f"  [{name}] AUC = {auc:.4f}, KS = {ks:.4f}")
    return auc, ks, proba


print("\n" + "=" * 70)
print("步骤 7：初版 XGBoost（KGB 模型，仅用已批准样本）")
print("=" * 70)

# ===== TODO 19：建 XGBClassifier 并训练 =====
# 参考参数（提示手册有每个参数的意思）：n_estimators=300, max_depth=5,
# learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
# min_child_weight=5, reg_lambda=1.0, eval_metric="auc", n_jobs=-1
xgb_base = ______
xgb_base.fit(X_train, y_train)
auc_base, ks_base, _ = evaluate(xgb_base, X_test, y_test, "KGB-XGB")


# ============================================================
# 关卡 4：包裹法核心（TODO 20 ~ 22）
# ============================================================
print("\n" + "=" * 70)
print("步骤 8：拒绝推断 - 包裹法（Parceling）")
print("=" * 70)

# ===== TODO 20：用 KGB 模型给被拒样本打分 =====
rejected_proba = ______
print(f"被拒样本预测概率：mean={rejected_proba.mean():.4f}, max={rejected_proba.max():.4f}")

# ===== TODO 21：分箱 + 算每箱已批准样本的坏样本率 =====
# 提示：pd.qcut(概率, q=5, labels=False) 分成 5 箱，返回箱号 0~4
#       groupby(箱号)["target列"].mean() 算每箱坏率
bins = ______
train_proba = xgb_base.predict_proba(X_train)[:, 1]
train_bins = ______
bin_bad_rate = ______
for b, r in bin_bad_rate.items():
    n_rej = (bins == b).sum()
    print(f"  箱 {b}: 已批准坏率 {r:.4f}, 被拒样本数 {n_rej}")

# ===== TODO 22：给被拒样本赋标签（按箱内坏率二项抽样）=====
# 提示：np.random.binomial(1, p, size=n) 按概率 p 生成 n 个 0/1
#       对每个箱：找出属于这个箱的被拒样本，按该箱坏率抽样赋标签
np.random.seed(RANDOM_STATE)
rejected_labels = ______
for b in bin_bad_rate.index:
    mask = ______
    n = mask.sum()
    if n > 0:
        rejected_labels[mask] = ______
rejected_assigned = pd.Series(rejected_labels)
print(f"赋标签坏样本率：{rejected_assigned.mean():.4f}")
print(f"真实坏样本率（事后验证）：{bad_rate_rejected_true:.4f}")


# ============================================================
# 关卡 5：TTD + 对照 + 汇总（TODO 23 ~ 25）
# ============================================================
print("\n" + "=" * 70)
print("步骤 9：合并样本重训 XGBoost（TTD 模型）")
print("=" * 70)

# ===== TODO 23：把已批准训练集 + 赋标签被拒样本拼起来，重训 =====
X_ttd = ______      # 提示：pd.concat([X_train, X_rejected], axis=0)
y_ttd = ______      # 提示：y_train 要 reset_index(drop=True) 再拼
print(f"TTD 训练集：{X_ttd.shape}, 坏样本率 {y_ttd.mean():.4f}")
xgb_ttd = ______    # 和 TODO 19 一样的参数
xgb_ttd.fit(X_ttd, y_ttd)
auc_ttd, ks_ttd, _ = evaluate(xgb_ttd, X_test, y_test, "TTD-XGB")


print("\n" + "=" * 70)
print("步骤 10：对照 —— 逻辑回归")
print("=" * 70)

# ===== TODO 24：LR 也跑 KGB 和 TTD 两遍 =====
lr_base = ______    # 提示：LogisticRegression(max_iter=1000, class_weight="balanced", random_state=...)
lr_base.fit(X_train, y_train)
auc_lr_base, ks_lr_base, _ = evaluate(lr_base, X_test, y_test, "KGB-LR")
lr_ttd = ______
lr_ttd.fit(X_ttd, y_ttd)
auc_lr_ttd, ks_lr_ttd, _ = evaluate(lr_ttd, X_test, y_test, "TTD-LR")


print("\n" + "=" * 70)
print("步骤 11 & 12：汇总结果")
print("=" * 70)

# ===== TODO 25：把 4 个模型结果拼成表 =====
results = ______
print(results.to_string(index=False))
results.to_csv("data/reject_inference_results.csv", index=False)

fi = pd.DataFrame({
    "feature": X_ttd.columns,
    "importance": xgb_ttd.feature_importances_,
}).sort_values("importance", ascending=False).head(20)
fi.to_csv("data/feature_importance_top20.csv", index=False)
print("\nTop 10 重要特征：")
print(fi.head(10).to_string(index=False))

print("\n" + "=" * 70)
print("完成！对照《参考答案.py》和输出，看哪里不一样。")
print("=" * 70)
