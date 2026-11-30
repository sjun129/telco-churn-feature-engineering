# %% [markdown]
# # Telco Customer Churn — 특성 공학(Feature Engineering) 파이프라인 비교 실험
#
# - 데이터: IBM Telco Customer Churn (Kaggle `blastchar/telco-customer-churn`)
# - 목표: 고객 이탈(`Churn`) 이진 분류
# - 구성: STEP01 데이터 준비 → STEP02 EDA → STEP03 특성 공학 비교 → STEP04 변수 선택 → STEP05 모델 비교 → 가산점(Pipeline, GridSearchCV, SHAP, AutoML, 중요도 시각화)
#
# 모든 전처리는 `sklearn.pipeline.Pipeline` 안에서 train fold에만 fit 되므로 데이터 누수(leakage)가 없다.

# %%
import os, time, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn import set_config
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, OrdinalEncoder, TargetEncoder,
                                   StandardScaler, MinMaxScaler, RobustScaler)
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.feature_selection import SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             RocCurveDisplay)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")
set_config(transform_output="pandas")          # 파이프라인 전 구간에서 컬럼 이름 유지
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110

SEED = 42
DATA_PATH = "data/Telco-Customer-Churn.csv"
FIG = "figures"; RES = "results"
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

def savefig(name):
    plt.tight_layout()
    plt.savefig(f"{FIG}/{name}.png", dpi=150, bbox_inches="tight")
    plt.show()

# %% [markdown]
# ## STEP 01. 데이터 준비

# %%
raw = pd.read_csv(DATA_PATH)
print("shape:", raw.shape)
raw.head()

# %%
raw.info()

# %% [markdown]
# `TotalCharges`가 숫자가 아닌 문자열(object/str) 타입이다. 공백 문자열(" ")이 섞여 있어 숫자로 읽히지 않은 것으로, 숨은 결측치다.

# %%
blank_tc = (raw["TotalCharges"].str.strip() == "").sum()
print("TotalCharges 공백 문자열 개수:", blank_tc)
print("공백 행의 tenure 값:", raw.loc[raw["TotalCharges"].str.strip() == "", "tenure"].unique())

df = raw.copy()
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["Churn"] = (df["Churn"] == "Yes").astype(int)          # 타겟: 이탈=1
df = df.drop(columns=["customerID"])                       # 식별자 제거
TARGET = "Churn"

# %% [markdown]
# ### 컬럼 설명 표

# %%
desc = {
    "gender": "성별 (Male/Female)", "SeniorCitizen": "65세 이상 여부 (0/1)", "Partner": "배우자 유무",
    "Dependents": "부양가족 유무", "tenure": "가입 개월 수", "PhoneService": "전화 서비스 가입",
    "MultipleLines": "다회선 여부", "InternetService": "인터넷 종류 (DSL/Fiber optic/No)",
    "OnlineSecurity": "온라인 보안 부가서비스", "OnlineBackup": "온라인 백업 부가서비스",
    "DeviceProtection": "기기 보호 부가서비스", "TechSupport": "기술 지원 부가서비스",
    "StreamingTV": "TV 스트리밍", "StreamingMovies": "영화 스트리밍",
    "Contract": "계약 형태 (Month-to-month/One year/Two year)", "PaperlessBilling": "전자 청구서 여부",
    "PaymentMethod": "결제 수단 (4종)", "MonthlyCharges": "월 요금 ($)", "TotalCharges": "누적 요금 ($)",
    "Churn": "[타겟] 지난 1개월 내 이탈 여부 (1=이탈)",
}
col_table = pd.DataFrame({
    "column": df.columns,
    "dtype": df.dtypes.astype(str).values,
    "type": ["타겟" if c == TARGET else ("수치형" if c in ["tenure", "MonthlyCharges", "TotalCharges"] else "범주형")
             for c in df.columns],
    "n_unique": df.nunique().values,
    "missing": df.isna().sum().values,
    "example": [str(df[c].iloc[0]) for c in df.columns],
    "description": [desc[c] for c in df.columns],
})
col_table.to_csv(f"{RES}/column_table.csv", index=False)
col_table

# %%
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT_COLS = [c for c in df.columns if c not in NUM_COLS + [TARGET]]   # SeniorCitizen 포함(이진 범주)
print(f"수치형 {len(NUM_COLS)}개, 범주형 {len(CAT_COLS)}개, 샘플 {len(df)}개")

# %% [markdown]
# ## STEP 02. 탐색적 데이터 분석 (EDA)
# ### 2-1. 결측치 비율

# %%
miss = (df.isna().mean() * 100).sort_values(ascending=False)
miss = miss[miss > 0]
print(miss.round(3))
fig, ax = plt.subplots(figsize=(6, 2.2))
miss.plot.barh(ax=ax, color="#4C72B0")
ax.set_xlabel("Missing ratio (%)"); ax.set_title("Missing values (after converting blank strings)")
savefig("01_missing")

# %% [markdown]
# 결측치는 `TotalCharges` 11건(0.16%)뿐이며, 모두 `tenure=0`(신규 가입, 아직 청구 전)이다. 즉 **무작위 결측이 아니라 구조적 결측(MNAR)** 이고 실제 값은 0에 가깝다.
# 또한 범주형 컬럼의 `"No internet service"`, `"No phone service"`는 결측은 아니지만 상위 서비스 미가입을 뜻하는 중복 정보다.

# %% [markdown]
# ### 2-2. 타겟 분포 (불균형 확인)

# %%
fig, ax = plt.subplots(figsize=(4.5, 3.2))
vc = df[TARGET].value_counts()
sns.countplot(x=TARGET, data=df, ax=ax, palette=["#4C72B0", "#DD8452"])
for i, v in enumerate(vc.sort_index()):
    ax.text(i, v + 60, f"{v} ({v/len(df):.1%})", ha="center")
ax.set_title("Target distribution (Churn)"); ax.set_xticklabels(["No (0)", "Yes (1)"])
savefig("02_target")
print(vc / len(df))

# %% [markdown]
# 이탈 비율 26.5% → **중간 정도의 불균형(약 2.8:1)**. Accuracy만으로는 판단이 왜곡되므로 ROC-AUC, F1, Recall을 함께 본다. 분할은 stratified로 수행.

# %% [markdown]
# ### 2-3. 수치형 분포 (Histogram) & 이상치 (Boxplot)

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
for ax, c in zip(axes, NUM_COLS):
    sns.histplot(data=df, x=c, hue=TARGET, bins=40, kde=True, ax=ax, element="step", stat="density", common_norm=False)
    ax.set_title(f"{c} by Churn")
savefig("03_hist")

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
for ax, c in zip(axes, NUM_COLS):
    sns.boxplot(data=df, x=TARGET, y=c, ax=ax, palette=["#4C72B0", "#DD8452"])
    ax.set_title(f"{c} by Churn")
savefig("04_box")

# %%
def iqr_outliers(s):
    q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return ((s < lo) | (s > hi)).sum(), lo, hi

out_rows = []
for c in NUM_COLS:
    n, lo, hi = iqr_outliers(df[c].dropna())
    out_rows.append({"column": c, "IQR_lower": round(lo, 2), "IQR_upper": round(hi, 2), "n_outliers": n,
                     "skew": round(df[c].skew(), 3), "min": df[c].min(), "max": df[c].max()})
outlier_table = pd.DataFrame(out_rows)
outlier_table.to_csv(f"{RES}/outlier_table.csv", index=False)
outlier_table

# %% [markdown]
# IQR 기준 이상치는 **0건**. 다만 `TotalCharges`는 왜도 0.96으로 오른쪽 꼬리가 길고, `tenure`는 0과 72 근처에 몰린 쌍봉 분포다.
# 이탈 고객은 tenure가 짧고 MonthlyCharges가 높은 쪽에 몰려 있다.
# 이상치가 거의 없으므로 RobustScaler의 이점은 크지 않을 것으로 예상된다(→ STEP03에서 검증).

# %% [markdown]
# ### 2-4. 범주형 변수 (Countplot + 이탈률)

# %%
key_cats = ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity",
            "PaperlessBilling", "SeniorCitizen", "Partner", "gender"]
fig, axes = plt.subplots(3, 3, figsize=(15, 11))
for ax, c in zip(axes.ravel(), key_cats):
    order = df[c].value_counts().index
    sns.countplot(data=df, x=c, hue=TARGET, order=order, ax=ax, palette=["#4C72B0", "#DD8452"])
    rate = df.groupby(c)[TARGET].mean().reindex(order)
    top = df[c].value_counts().max()
    ax.set_ylim(0, top * 1.22)
    for i, r in enumerate(rate):
        ax.text(i, top * 1.08, f"churn {r:.0%}", ha="center", fontsize=9, color="#C44E52", fontweight="bold")
    ax.get_legend().remove()
    ax.set_title(c); ax.tick_params(axis="x", rotation=15, labelsize=8); ax.set_xlabel("")
handles, _ = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, ["Churn = 0 (stay)", "Churn = 1 (churn)"], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
savefig("05_countplot")

# %%
churn_rate = pd.concat([df.groupby(c)[TARGET].agg(["mean", "size"]).assign(feature=c)
                        for c in CAT_COLS]).reset_index().rename(columns={"index": "level", "mean": "churn_rate"})
churn_rate["level"] = churn_rate["level"].astype(str)
churn_rate.sort_values("churn_rate", ascending=False).head(10)

# %% [markdown]
# ### 2-5. 상관관계 (Heatmap)
# 수치형은 Pearson 상관, 범주형-타겟 연관성은 Cramér's V로 측정한다.

# %%
num_corr = df[NUM_COLS + ["SeniorCitizen", TARGET]].corr()
fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.heatmap(num_corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
ax.set_title("Pearson correlation (numeric + target)")
savefig("06_heatmap_numeric")

# %%
from scipy.stats import chi2_contingency
def cramers_v(x, y):
    ct = pd.crosstab(x, y); chi2 = chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum(); r, k = ct.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1)))

cat_all = CAT_COLS + [TARGET]
cv_mat = pd.DataFrame([[cramers_v(df[a], df[b]) for b in cat_all] for a in cat_all], index=cat_all, columns=cat_all)
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(cv_mat, annot=True, fmt=".2f", cmap="YlOrRd", ax=ax, annot_kws={"size": 7})
ax.set_title("Cramér's V (categorical association)")
savefig("07_heatmap_cramersv")
print(cv_mat[TARGET].drop(TARGET).sort_values(ascending=False).round(3))

# %% [markdown]
# **EDA 요약**
# - 데이터 품질: `TotalCharges` 숨은 결측 11건(공백 문자열, tenure=0), `customerID` 식별자 제거, "No internet service" 범주 중복.
# - `TotalCharges` ≈ `tenure × MonthlyCharges` (r=0.83 with tenure) → **다중공선성**. 선형모델 계수 해석 시 주의.
# - 이탈과 가장 강하게 연관: Contract(V≈0.41), OnlineSecurity, TechSupport, InternetService(Fiber), PaymentMethod(Electronic check), tenure(r=-0.35).
# - `gender`, `PhoneService`는 이탈과 거의 무관(V<0.02) → 변수 선택에서 제거 후보.
# - 불균형 26.5% → AUC/F1/Recall 중심 평가.

# %% [markdown]
# ## STEP 03. 특성 공학 파이프라인 구현
# ### 3-0. 학습/테스트 분할 & 파생 변수 정의

# %%
X = df.drop(columns=[TARGET]); y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print(X_train.shape, X_test.shape, f"train churn={y_train.mean():.3f}, test churn={y_test.mean():.3f}")

# %%
SERVICE_COLS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"]

def add_derived(X):
    """행 단위(row-wise) 파생 변수 → 다른 행 정보를 쓰지 않으므로 누수 없음."""
    X = X.copy()
    # 1) 가입기간 평균 월 청구액 (tenure=0 이면 NaN → 이후 imputer가 처리)
    X["AvgMonthlyCharge"] = X["TotalCharges"] / X["tenure"].replace(0, np.nan)
    # 2) 현재 요금 - 과거 평균 요금 : 최근 요금 인상 신호
    X["ChargeDiff"] = X["MonthlyCharges"] - X["AvgMonthlyCharge"]
    # 3) 가입한 부가 서비스 수 (고착도 lock-in)
    X["NumServices"] = (X[SERVICE_COLS] == "Yes").sum(axis=1) + (X["InternetService"] != "No").astype(int)
    # 4) 보안/지원 계열 서비스 수 (이탈과 연관 큰 서비스만)
    X["NumProtect"] = (X[["OnlineSecurity", "TechSupport", "OnlineBackup", "DeviceProtection"]] == "Yes").sum(axis=1)
    # 5) 가입기간 구간 (Age Group 아이디어의 tenure 버전)
    X["TenureGroup"] = pd.cut(X["tenure"], bins=[-1, 12, 24, 48, 72],
                              labels=["0-12m", "13-24m", "25-48m", "49-72m"]).astype(str)
    # 6) 가족 여부 (Family Size 아이디어)
    X["HasFamily"] = np.where((X["Partner"] == "Yes") | (X["Dependents"] == "Yes"), "Yes", "No")
    # 7) 자동이체 여부
    X["AutoPay"] = np.where(X["PaymentMethod"].str.contains("automatic"), "Yes", "No")
    return X

DERIVED_NUM = ["AvgMonthlyCharge", "ChargeDiff", "NumServices", "NumProtect"]
DERIVED_CAT = ["TenureGroup", "HasFamily", "AutoPay"]
add_derived(X_train).head(3)[NUM_COLS + DERIVED_NUM + DERIVED_CAT]

# %%
dtr = add_derived(X_train).assign(Churn=y_train.values)
fig, axes = plt.subplots(1, 4, figsize=(17, 3.4))
sns.barplot(data=dtr, x="TenureGroup", y="Churn", order=["0-12m", "13-24m", "25-48m", "49-72m"], ax=axes[0], color="#4C72B0")
sns.barplot(data=dtr, x="NumServices", y="Churn", ax=axes[1], color="#55A868")
sns.barplot(data=dtr, x="AutoPay", y="Churn", ax=axes[2], color="#8172B2")
sns.histplot(data=dtr, x="ChargeDiff", hue="Churn", bins=50, ax=axes[3], stat="density", common_norm=False, element="step")
for a, t in zip(axes, ["TenureGroup", "NumServices", "AutoPay", "ChargeDiff"]):
    a.set_title(f"Churn rate by {t}" if t != "ChargeDiff" else "ChargeDiff by Churn")
savefig("08_derived")

# %% [markdown]
# ### 3-0'. 파이프라인 빌더
# 결측치 처리 / 인코딩 / 스케일링 / 파생 변수 / 변수 선택을 인자로 바꿔가며 동일 조건에서 비교할 수 있게 하나의 함수로 만든다.

# %%
def make_imputer(kind):
    return {"mean": SimpleImputer(strategy="mean"), "median": SimpleImputer(strategy="median"),
            "most_frequent": SimpleImputer(strategy="most_frequent"), "knn": KNNImputer(n_neighbors=5),
            "none": "passthrough"}[kind]

def make_encoder(kind):
    return {"onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            "label": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            "target": TargetEncoder(random_state=SEED)}[kind]

def make_scaler(kind):
    return {"standard": StandardScaler(), "minmax": MinMaxScaler(), "robust": RobustScaler(),
            "none": "passthrough"}[kind]

def build_pipeline(model, imputer="median", encoder="onehot", scaler="standard",
                   derived=True, fs=None, k=15):
    num = NUM_COLS + (DERIVED_NUM if derived else [])
    cat = CAT_COLS + (DERIVED_CAT if derived else [])
    num_pipe = Pipeline([("imp", make_imputer(imputer)), ("scale", make_scaler(scaler))])
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("enc", make_encoder(encoder))])
    prep = ColumnTransformer([("num", num_pipe, num), ("cat", cat_pipe, cat)], verbose_feature_names_out=False)
    if fs == "rf":       # Random Forest 중요도 상위 k개
        selector = SelectFromModel(RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
                                   max_features=k, threshold=-np.inf)
    elif fs == "kbest":  # 상호정보량 상위 k개
        selector = SelectKBest(lambda X, y: mutual_info_classif(X, y, random_state=SEED), k=k)
    else:
        selector = "passthrough"
    return Pipeline([("derive", FunctionTransformer(add_derived) if derived else "passthrough"),
                     ("prep", prep), ("fs", selector), ("model", model)])

def models():
    return {
        "LogReg": LogisticRegression(max_iter=3000),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.9,
                                 colsample_bytree=0.8, eval_metric="logloss", random_state=SEED, n_jobs=-1),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.9,
                                   subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1, n_jobs=-1),
    }

def cv_auc(pipe, X_, y_):
    s = cross_validate(pipe, X_, y_, cv=CV, scoring="roc_auc", return_train_score=True, n_jobs=1)
    return s["test_score"].mean(), s["test_score"].std(), s["train_score"].mean()

# %% [markdown]
# 이후 3-1 ~ 3-4는 **한 번에 한 요소만 바꾸는(one-factor-at-a-time)** 방식으로, 학습셋 5-fold CV ROC-AUC로 비교한다(테스트셋은 최종 비교에서만 사용).
# 기준 설정: median / one-hot / standard / 파생변수 O / 변수선택 X.
#
# ### 3-1. 결측치 처리 비교
# 원본 결측은 0.16%(11건)뿐이라 전략 간 차이가 드러나지 않는다. 그래서 (a) 원본 데이터와 (b) 학습셋 수치형 3개 컬럼에 **인위적 MCAR 결측 15%**를 주입한 데이터, 두 조건에서 비교한다.

# %%
def inject_mcar(X_, cols, rate, seed=SEED):
    X_ = X_.copy(); rng = np.random.default_rng(seed)
    for c in cols:
        X_.loc[rng.random(len(X_)) < rate, c] = np.nan
    return X_

X_train_mcar = inject_mcar(X_train, NUM_COLS, 0.15)
print("MCAR 주입 후 결측률:\n", X_train_mcar[NUM_COLS].isna().mean().round(3))

rows = []
for cond, Xd in [("original (0.16% NA)", X_train), ("MCAR 15% injected", X_train_mcar)]:
    for imp in ["mean", "median", "most_frequent", "knn", "drop"]:
        for mname in ["LogReg", "LightGBM"]:
            if imp == "drop":
                mask = Xd.isna().any(axis=1)
                Xi, yi, impk = Xd[~mask], y_train[~mask], "none"
            else:
                Xi, yi, impk = Xd, y_train, imp
            m, s, tr = cv_auc(build_pipeline(models()[mname], imputer=impk), Xi, yi)
            rows.append({"condition": cond, "imputer": imp, "model": mname, "n_rows": len(Xi),
                         "cv_auc": m, "cv_std": s})
imp_res = pd.DataFrame(rows)
imp_res.to_csv(f"{RES}/exp_imputation.csv", index=False)
imp_res.pivot_table(index=["condition", "imputer"], columns="model", values="cv_auc").round(4)

# %% [markdown]
# > 주의: `drop` 은 결측 행을 버린 만큼 학습/평가 행 수가 다르고, **추론 시 결측이 있는 고객은 예측 자체가 불가능**하다. MCAR 15%×3컬럼이면 약 39%의 행이 사라진다.

# %%
fig, ax = plt.subplots(figsize=(9, 3.6))
sns.barplot(data=imp_res[imp_res.condition.str.startswith("MCAR")], x="imputer", y="cv_auc", hue="model", ax=ax)
ax.set_ylim(0.80, 0.86); ax.set_title("Imputation strategy (MCAR 15% injected) — 5-fold CV ROC-AUC")
savefig("09_imputation")

# %% [markdown]
# ### 3-2. 범주형 인코딩 비교 (One-Hot vs Label vs Target)

# %%
rows = []
for enc in ["onehot", "label", "target"]:
    for mname in ["LogReg", "RandomForest", "LightGBM"]:
        pipe = build_pipeline(models()[mname], encoder=enc)
        m, s, tr = cv_auc(pipe, X_train, y_train)
        n_feat = pipe[:-1].fit(X_train, y_train).transform(X_train.head()).shape[1]
        rows.append({"encoder": enc, "model": mname, "n_features": n_feat, "cv_auc": m, "cv_std": s, "train_auc": tr})
enc_res = pd.DataFrame(rows)
enc_res.to_csv(f"{RES}/exp_encoding.csv", index=False)
enc_res.pivot_table(index=["encoder", "n_features"], columns="model", values="cv_auc").round(4)

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
sns.barplot(data=enc_res, x="model", y="cv_auc", hue="encoder", ax=ax)
ax.set_ylim(0.80, 0.86); ax.set_title("Categorical encoding — 5-fold CV ROC-AUC")
savefig("10_encoding")

# %% [markdown]
# ### 3-3. 스케일링 비교
# 스케일에 민감한 모델(LogReg, KNN)과 둔감한 트리 모델(RandomForest)을 함께 비교한다. KNN은 스케일링 효과를 보여주기 위한 참고용 모델이다.

# %%
rows = []
scale_models = {"LogReg": LogisticRegression(max_iter=3000),
                "KNN(k=25)": KNeighborsClassifier(n_neighbors=25),
                "RandomForest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)}
for sc in ["none", "standard", "minmax", "robust"]:
    for mname, mdl in scale_models.items():
        m, s, tr = cv_auc(build_pipeline(mdl, scaler=sc), X_train, y_train)
        rows.append({"scaler": sc, "model": mname, "cv_auc": m, "cv_std": s})
sc_res = pd.DataFrame(rows)
sc_res.to_csv(f"{RES}/exp_scaling.csv", index=False)
sc_res.pivot_table(index="scaler", columns="model", values="cv_auc").round(4)

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
sns.barplot(data=sc_res, x="model", y="cv_auc", hue="scaler", ax=ax)
ax.set_ylim(0.70, 0.86); ax.set_title("Scaling — 5-fold CV ROC-AUC")
savefig("11_scaling")

# %% [markdown]
# ### 3-4. 파생 변수 효과 (Ablation)

# %%
rows = []
for der in [False, True]:
    for mname in ["LogReg", "RandomForest", "XGBoost", "LightGBM"]:
        m, s, tr = cv_auc(build_pipeline(models()[mname], derived=der), X_train, y_train)
        rows.append({"derived": "with derived" if der else "original only", "model": mname, "cv_auc": m, "cv_std": s})
der_res = pd.DataFrame(rows)
der_res.to_csv(f"{RES}/exp_derived.csv", index=False)
der_pv = der_res.pivot_table(index="model", columns="derived", values="cv_auc")
der_pv["delta"] = der_pv["with derived"] - der_pv["original only"]
der_pv.round(4)

# %% [markdown]
# ## STEP 04. 변수 선택 (Feature Selection)
# ### 4-1. Random Forest Feature Importance

# %%
prep_only = build_pipeline(LogisticRegression())[:-1]   # derive + prep (fs=passthrough)
Xtr_t = prep_only.fit_transform(X_train, y_train)
rf_full = RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1).fit(Xtr_t, y_train)
rf_imp = pd.Series(rf_full.feature_importances_, index=Xtr_t.columns).sort_values(ascending=False)
print("전체 변수 수:", len(rf_imp))
fig, ax = plt.subplots(figsize=(8, 7))
rf_imp.head(25)[::-1].plot.barh(ax=ax, color=["#DD8452" if c in DERIVED_NUM or any(c.startswith(d) for d in DERIVED_CAT) else "#4C72B0"
                                             for c in rf_imp.head(25).index[::-1]])
ax.set_title("Random Forest impurity importance — top 25 (orange = derived feature)")
savefig("12_rf_importance")
rf_imp.head(15).round(4)

# %% [markdown]
# ### 4-2. 상위 N개 선택 개수에 따른 성능 (SelectFromModel-RF vs SelectKBest-MI)

# %%
n_all = len(rf_imp)
rows = []
for k in [5, 10, 15, 20, 30, n_all]:
    for fs in ["rf", "kbest"]:
        for mname in ["LogReg", "RandomForest", "LightGBM"]:
            pipe = build_pipeline(models()[mname], fs=fs if k < n_all else None, k=k)
            m, s, tr = cv_auc(pipe, X_train, y_train)
            rows.append({"k": k, "method": fs if k < n_all else "all", "model": mname, "cv_auc": m, "cv_std": s,
                         "train_auc": tr, "gap": tr - m})
fs_res = pd.DataFrame(rows).drop_duplicates(subset=["k", "method", "model"])
fs_res.to_csv(f"{RES}/exp_feature_selection.csv", index=False)
fs_res.pivot_table(index=["method", "k"], columns="model", values="cv_auc").round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
for ax, met in zip(axes, ["cv_auc", "gap"]):
    for (mname, fs), g in fs_res[fs_res.method != "all"].groupby(["model", "method"]):
        allv = fs_res[(fs_res.method == "all") & (fs_res.model == mname)][met].iloc[0]
        g = pd.concat([g, pd.DataFrame({"k": [n_all], met: [allv]})])
        ax.plot(g["k"], g[met], marker="o", ls="-" if fs == "rf" else "--", label=f"{mname}-{fs}")
    ax.set_xlabel("number of selected features (k)")
    ax.set_title("CV ROC-AUC vs k" if met == "cv_auc" else "Overfitting gap (train AUC − CV AUC) vs k")
axes[0].legend(fontsize=8, ncol=2)
savefig("13_fs_curve")

# %% [markdown]
# - k=5~10에서는 성능이 뚜렷하게 떨어지고, k=20 이상이면 전체(58개)와 사실상 같다.
# - **K_TOP = 15** 선정: 변수 수를 약 1/4로 줄이면서 CV AUC 손실은 LogReg 기준 약 0.003 수준. 해석성·학습비용 대비 손실이 작은 지점이다.
# - 오른쪽 그래프: 트리 모델의 과적합 갭은 k를 줄여도 거의 줄지 않는다 → 이 데이터에서 트리 과적합의 원인은 변수 수가 아니라 모델 복잡도(깊이·리프 수)다.

# %%
K_TOP = 15
sel_pipe = build_pipeline(LogisticRegression(max_iter=3000), fs="rf", k=K_TOP).fit(X_train, y_train)
selected = sel_pipe.named_steps["fs"].get_feature_names_out()
print(list(selected))

# %% [markdown]
# ## STEP 05. 모델 학습 및 평가 — 실험 조합 비교표
#
# | 실험 | 결측치 | 인코딩 | 스케일링 | 파생변수 | Feature Selection |
# |---|---|---|---|---|---|
# | Base | 없음(결측행 제거) | 없음(범주형 미사용) | 없음 | X | X |
# | Exp-1 | Mean | One-Hot | Standard | O | X |
# | Exp-2 | Median | Label | MinMax | O | O (RF top-15) |
# | Exp-3 | Most Frequent | One-Hot | Robust | O | O (RF top-15) |
#
# Base는 "전처리 없음"을 그대로 구현한다: 인코딩이 없으면 범주형을 모델에 넣을 수 없으므로 수치형 4개(tenure, MonthlyCharges, TotalCharges, SeniorCitizen)만 사용하고 결측행은 제거한다.

# %%
BASE_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]

def base_pipeline(model):
    return Pipeline([("select", ColumnTransformer([("num", "passthrough", BASE_COLS)], verbose_feature_names_out=False)),
                     ("model", model)])

EXPERIMENTS = {
    "Base":  None,
    "Exp-1": dict(imputer="mean", encoder="onehot", scaler="standard", derived=True, fs=None),
    "Exp-2": dict(imputer="median", encoder="label", scaler="minmax", derived=True, fs="rf", k=K_TOP),
    "Exp-3": dict(imputer="most_frequent", encoder="onehot", scaler="robust", derived=True, fs="rf", k=K_TOP),
}

def evaluate(pipe, Xtr, ytr, Xte, yte):
    t0 = time.time(); pipe.fit(Xtr, ytr); fit_t = time.time() - t0
    p = pipe.predict_proba(Xte)[:, 1]; yhat = (p >= 0.5).astype(int)
    ptr = pipe.predict_proba(Xtr)[:, 1]
    return {"Accuracy": accuracy_score(yte, yhat), "Precision": precision_score(yte, yhat),
            "Recall": recall_score(yte, yhat), "F1": f1_score(yte, yhat), "ROC-AUC": roc_auc_score(yte, p),
            "Train-AUC": roc_auc_score(ytr, ptr), "fit_sec": fit_t}

rows, fitted = [], {}
for ename, cfg in EXPERIMENTS.items():
    for mname, mdl in models().items():
        if cfg is None:
            tr_mask, te_mask = X_train[BASE_COLS].notna().all(1), X_test[BASE_COLS].notna().all(1)
            Xtr, ytr, Xte, yte = X_train[tr_mask], y_train[tr_mask], X_test[te_mask], y_test[te_mask]
            pipe = base_pipeline(mdl)
        else:
            Xtr, ytr, Xte, yte = X_train, y_train, X_test, y_test
            pipe = build_pipeline(mdl, **cfg)
        cvm, cvs, _ = cv_auc(pipe, Xtr, ytr)
        r = evaluate(pipe, Xtr, ytr, Xte, yte)
        r.update({"Experiment": ename, "Model": mname, "CV-AUC": cvm, "CV-std": cvs, "n_test": len(Xte)})
        rows.append(r); fitted[(ename, mname)] = pipe
main = pd.DataFrame(rows)[["Experiment", "Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC",
                           "CV-AUC", "CV-std", "Train-AUC", "fit_sec", "n_test"]]
main["Overfit-gap"] = main["Train-AUC"] - main["ROC-AUC"]
main.to_csv(f"{RES}/main_comparison.csv", index=False)
main.round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.barplot(data=main, x="Experiment", y="ROC-AUC", hue="Model", ax=axes[0]); axes[0].set_ylim(0.75, 0.87)
axes[0].set_title("Test ROC-AUC by experiment")
sns.barplot(data=main, x="Experiment", y="F1", hue="Model", ax=axes[1]); axes[1].set_ylim(0.45, 0.65)
axes[1].set_title("Test F1 by experiment")
for a in axes: a.legend(fontsize=8)
savefig("14_main_comparison")

# %% [markdown]
# ### Feature Selection 전/후 비교 (같은 전처리에서 FS만 on/off)
# Exp-1 설정(mean/one-hot/standard/파생 O)에 FS만 추가해, 성능과 과적합 갭(Train AUC − Test AUC)을 비교한다.

# %%
rows = []
for fs_flag in [None, "rf"]:
    for mname, mdl in models().items():
        pipe = build_pipeline(mdl, imputer="mean", encoder="onehot", scaler="standard", derived=True, fs=fs_flag, k=K_TOP)
        r = evaluate(pipe, X_train, y_train, X_test, y_test)
        n_feat = pipe[:-1].transform(X_test.head()).shape[1]
        r.update({"FS": f"RF top-{K_TOP}" if fs_flag else "none", "Model": mname, "n_features": n_feat})
        rows.append(r)
fs_ba = pd.DataFrame(rows)
fs_ba["Overfit-gap"] = fs_ba["Train-AUC"] - fs_ba["ROC-AUC"]
fs_ba = fs_ba[["FS", "Model", "n_features", "ROC-AUC", "F1", "Train-AUC", "Overfit-gap", "fit_sec"]]
fs_ba.to_csv(f"{RES}/fs_before_after.csv", index=False)
fs_ba.round(4)

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
for i, (mname, g) in enumerate(fs_ba.groupby("Model", sort=False)):
    ax.bar(np.array([0, 1]) + i * 2.6, g["ROC-AUC"], color=["#4C72B0", "#DD8452"])
    ax.bar(np.array([0, 1]) + i * 2.6, g["Overfit-gap"], bottom=g["ROC-AUC"], color=["#4C72B0", "#DD8452"], alpha=0.3)
    ax.text(0.5 + i * 2.6, 0.70, mname, ha="center")
ax.set_ylim(0.72, 1.02); ax.set_xticks([])
ax.set_title("Test AUC (solid) + overfit gap to train AUC (faded) | blue: all features, orange: RF top-15")
savefig("15_fs_before_after")

# %% [markdown]
# ## 가산점 ① GridSearchCV — 전처리 선택까지 하이퍼파라미터로 탐색
# Pipeline 덕분에 전처리 옵션(인코더, 스케일러, 선택 변수 수)과 모델 하이퍼파라미터를 **한 번에** 교차검증으로 탐색할 수 있다.

# %%
gs_results = {}
# (a) Logistic Regression: 인코더 × 스케일러 × FS k × C
lr_pipe = build_pipeline(LogisticRegression(max_iter=3000), fs="rf", k=K_TOP)
lr_grid = {
    "prep__cat__enc": [OneHotEncoder(handle_unknown="ignore", sparse_output=False), TargetEncoder(random_state=SEED)],
    "prep__num__scale": [StandardScaler(), MinMaxScaler()],
    "fs": ["passthrough",
           SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1), max_features=15, threshold=-np.inf),
           SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1), max_features=25, threshold=-np.inf)],
    "model__C": [0.1, 0.5, 1.0],
}
t0 = time.time()
gs_lr = GridSearchCV(lr_pipe, lr_grid, cv=CV, scoring="roc_auc", n_jobs=-1).fit(X_train, y_train)
print(f"LogReg grid: {len(gs_lr.cv_results_['params'])} combos, {time.time()-t0:.0f}s, best CV AUC={gs_lr.best_score_:.4f}")
print({k: (type(v).__name__ if not isinstance(v, (int, float, str)) else v) for k, v in gs_lr.best_params_.items()})

# %%
# (b) LightGBM: 트리 하이퍼파라미터 + 인코더
lgb_pipe = build_pipeline(models()["LightGBM"], encoder="onehot", scaler="none")
lgb_pipe.set_params(model__n_jobs=1)   # GridSearch가 병렬 처리하므로 모델은 단일 스레드
lgb_grid = {
    "prep__cat__enc": [OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                       OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)],
    "model__n_estimators": [200, 400],
    "model__learning_rate": [0.02, 0.05],
    "model__num_leaves": [7, 15],
    "model__min_child_samples": [20, 60],
    "model__reg_lambda": [0, 5],
}
t0 = time.time()
gs_lgb = GridSearchCV(lgb_pipe, lgb_grid, cv=CV, scoring="roc_auc", n_jobs=-1).fit(X_train, y_train)
print(f"LightGBM grid: {len(gs_lgb.cv_results_['params'])} combos, {time.time()-t0:.0f}s, best CV AUC={gs_lgb.best_score_:.4f}")
print({k: (type(v).__name__ if not isinstance(v, (int, float, str)) else v) for k, v in gs_lgb.best_params_.items()})

# %%
def fmt_params(p):
    return ", ".join(f"{k.split('__')[-1]}={type(v).__name__ if not isinstance(v, (int, float, str)) else v}" for k, v in p.items())

rows = []
for name, gs in [("LogReg (tuned)", gs_lr), ("LightGBM (tuned)", gs_lgb)]:
    r = evaluate(gs.best_estimator_, X_train, y_train, X_test, y_test)
    r.update({"Model": name, "CV-AUC": gs.best_score_, "best_params": fmt_params(gs.best_params_)})
    rows.append(r)
tuned = pd.DataFrame(rows)[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV-AUC", "Train-AUC", "best_params"]]
tuned.to_csv(f"{RES}/tuned.csv", index=False)
tuned.round(4)

# %% [markdown]
# ### 임계값(threshold) 조정 — 불균형 대응
# 기본 0.5 임계값은 이탈 Recall이 낮다. 이탈 방지 캠페인 관점에서는 놓치는 이탈자(FN)가 더 비싸므로, **학습셋 OOF 예측으로** F1 최대 임계값을 찾아 테스트에 적용한다(테스트셋으로 임계값을 고르지 않음).

# %%
from sklearn.model_selection import cross_val_predict
best_lr = gs_lr.best_estimator_
oof = cross_val_predict(best_lr, X_train, y_train, cv=CV, method="predict_proba")[:, 1]
ths = np.linspace(0.15, 0.7, 56)
f1s = [f1_score(y_train, (oof >= t).astype(int)) for t in ths]
th_best = ths[int(np.argmax(f1s))]
p_te = best_lr.predict_proba(X_test)[:, 1]
thr_tbl = pd.DataFrame([{"threshold": t, "Precision": precision_score(y_test, p_te >= t), "Recall": recall_score(y_test, p_te >= t),
                         "F1": f1_score(y_test, p_te >= t), "Accuracy": accuracy_score(y_test, p_te >= t)} for t in [0.5, th_best]])
thr_tbl.to_csv(f"{RES}/threshold.csv", index=False)
print(f"OOF 기준 최적 threshold = {th_best:.2f}")
thr_tbl.round(4)

# %% [markdown]
# ## 가산점 ② AutoML 비교 (FLAML, 120초 예산)

# %%
from flaml import AutoML
X_tr_auto = add_derived(X_train); X_te_auto = add_derived(X_test)
for c in X_tr_auto.select_dtypes("object").columns:
    X_tr_auto[c] = X_tr_auto[c].astype("category"); X_te_auto[c] = pd.Categorical(X_te_auto[c], categories=X_tr_auto[c].cat.categories)
automl = AutoML()
automl.fit(X_tr_auto, y_train, task="classification", metric="roc_auc", time_budget=120, eval_method="cv", n_splits=5,
           seed=SEED, verbose=0, estimator_list=["lgbm", "xgboost", "rf", "extra_tree", "lrl1"])
p_auto = automl.predict_proba(X_te_auto)[:, 1]
automl_row = {"Model": f"FLAML AutoML (best={automl.best_estimator})", "Accuracy": accuracy_score(y_test, p_auto >= .5),
              "Precision": precision_score(y_test, p_auto >= .5), "Recall": recall_score(y_test, p_auto >= .5),
              "F1": f1_score(y_test, p_auto >= .5), "ROC-AUC": roc_auc_score(y_test, p_auto), "CV-AUC": 1 - automl.best_loss}
pd.DataFrame([automl_row]).to_csv(f"{RES}/automl.csv", index=False)
pd.DataFrame([automl_row]).round(4)

# %% [markdown]
# ## 가산점 ③ ROC 곡선 비교

# %%
fig, ax = plt.subplots(figsize=(6, 5))
for (e, m) in [("Base", "LogReg"), ("Exp-1", "LogReg"), ("Exp-1", "LightGBM"), ("Exp-3", "XGBoost")]:
    RocCurveDisplay.from_estimator(fitted[(e, m)], X_test if e != "Base" else X_test[X_test[BASE_COLS].notna().all(1)],
                                   y_test if e != "Base" else y_test[X_test[BASE_COLS].notna().all(1)], ax=ax, name=f"{e} {m}")
RocCurveDisplay.from_estimator(best_lr, X_test, y_test, ax=ax, name="LogReg tuned")
ax.plot([0, 1], [0, 1], "k:", lw=1); ax.set_title("ROC curves (test set)")
savefig("16_roc")

# %% [markdown]
# ## 가산점 ④ SHAP 설명 가능성 분석 + 중요도 시각화 고도화

# %%
import shap
best_lgb = gs_lgb.best_estimator_
Xte_t = best_lgb[:-1].transform(X_test)
explainer = shap.TreeExplainer(best_lgb.named_steps["model"])
sv = explainer.shap_values(Xte_t)
sv = sv[1] if isinstance(sv, list) else sv

plt.figure()
shap.summary_plot(sv, Xte_t, max_display=15, show=False)
plt.title("SHAP summary (tuned LightGBM, test set)")
savefig("17_shap_beeswarm")

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, f in zip(axes, ["tenure", "MonthlyCharges", "ChargeDiff"]):
    shap.dependence_plot(f, sv, Xte_t, ax=ax, show=False, interaction_index="auto")
    ax.set_title(f"SHAP dependence: {f}")
savefig("18_shap_dependence")

# %%
# 세 가지 중요도(불순도 / 순열 / SHAP)를 정규화해서 한 그림에 비교
model_lgb = best_lgb.named_steps["model"]
imp_gain = pd.Series(model_lgb.booster_.feature_importance("gain"), index=Xte_t.columns)
perm = permutation_importance(best_lgb, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=SEED, n_jobs=-1)
perm_s = pd.Series(perm.importances_mean, index=X_test.columns)  # 원본 컬럼 단위 (파이프라인 전체를 permute)
shap_s = pd.Series(np.abs(sv).mean(0), index=Xte_t.columns)

# 원본 컬럼 단위로 묶기 (one-hot 열을 원래 변수로 합산)
orig_names = list(X_test.columns) + DERIVED_NUM + DERIVED_CAT
def to_orig(c):
    for o in sorted(orig_names, key=len, reverse=True):
        if c == o or c.startswith(o + "_"):
            return o
    return c
agg = pd.DataFrame({"LightGBM gain": imp_gain.groupby(to_orig).sum(),
                    "|SHAP| mean": shap_s.groupby(to_orig).sum()})
agg["Permutation (ΔAUC)"] = perm_s.reindex(agg.index)   # 파생변수는 원본 컬럼 permute에 흡수되므로 NaN
agg_n = agg / agg.max()
top = agg_n.sort_values("|SHAP| mean", ascending=False).head(15)
fig, ax = plt.subplots(figsize=(9, 6))
top[::-1].plot.barh(ax=ax, width=0.8)
ax.set_title("Feature importance — 3 methods (normalized, grouped to original feature)")
ax.set_xlabel("relative importance (max = 1)")
savefig("19_importance_compare")
agg.sort_values("|SHAP| mean", ascending=False).round(4).head(15).to_csv(f"{RES}/importance_compare.csv")
agg.sort_values("|SHAP| mean", ascending=False).round(4).head(15)

# %%
# 개별 고객 설명 (이탈 확률 가장 높은 고객 1명)
i = int(np.argmax(best_lgb.predict_proba(X_test)[:, 1]))
ev = explainer.expected_value; ev = ev[1] if np.ndim(ev) else ev
plt.figure()
shap.plots.waterfall(shap.Explanation(values=sv[i], base_values=ev, data=Xte_t.iloc[i].values,
                                      feature_names=list(Xte_t.columns)), max_display=12, show=False)
plt.title("Local explanation — highest-risk customer (log-odds)")
savefig("20_shap_waterfall")

# %% [markdown]
# ## 최종 요약 테이블

# %%
summary = pd.concat([
    main[["Experiment", "Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV-AUC"]],
    tuned.assign(Experiment="GridSearch")[["Experiment", "Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV-AUC"]],
    pd.DataFrame([automl_row]).assign(Experiment="AutoML")[["Experiment", "Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV-AUC"]],
])
summary.to_csv(f"{RES}/summary_all.csv", index=False)
summary.sort_values("ROC-AUC", ascending=False).round(4).head(10)
