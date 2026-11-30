"""results/*.csv + figures/*.png -> report/report.pdf (WeasyPrint)"""
import base64, pathlib
import pandas as pd
from weasyprint import HTML

ROOT = pathlib.Path(__file__).resolve().parents[1]
R, F = ROOT / "results", ROOT / "figures"
REPO = "https://github.com/sjun129/telco-churn-feature-engineering"

def img(name, w=100, cap=""):
    b = base64.b64encode((F / f"{name}.png").read_bytes()).decode()
    c = f"<figcaption>{cap}</figcaption>" if cap else ""
    return f'<figure><img src="data:image/png;base64,{b}" style="width:{w}%">{c}</figure>'

def tbl(df, fmt="{:.4f}", bold_max=None, small=False):
    df = df.copy()
    best = {c: df[c].max() for c in (bold_max or []) if c in df}
    rows = []
    for _, r in df.iterrows():
        tds = []
        for c in df.columns:
            v = r[c]
            s = fmt.format(v) if isinstance(v, float) else str(v)
            if c in best and isinstance(v, float) and abs(v - best[c]) < 1e-12:
                s = f"<b>{s}</b>"
            tds.append(f"<td>{s}</td>")
        rows.append("<tr>" + "".join(tds) + "</tr>")
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    return f'<table class="{"small" if small else ""}"><tr>{head}</tr>{"".join(rows)}</table>'

col = pd.read_csv(R / "column_table.csv")
out = pd.read_csv(R / "outlier_table.csv")
imp = pd.read_csv(R / "exp_imputation.csv")
enc = pd.read_csv(R / "exp_encoding.csv")
sc = pd.read_csv(R / "exp_scaling.csv")
der = pd.read_csv(R / "exp_derived.csv")
fsba = pd.read_csv(R / "fs_before_after.csv")
main = pd.read_csv(R / "main_comparison.csv")
tuned = pd.read_csv(R / "tuned.csv")
auto = pd.read_csv(R / "automl.csv")
thr = pd.read_csv(R / "threshold.csv")
impc = pd.read_csv(R / "importance_compare.csv").rename(columns={"Unnamed: 0": "feature"})

imp_p = imp.pivot_table(index=["condition", "imputer"], columns="model", values="cv_auc").reset_index()
imp_n = imp.drop_duplicates(["condition", "imputer"]).set_index(["condition", "imputer"])["n_rows"]
imp_p["n_rows"] = [imp_n[(a, b)] for a, b in zip(imp_p.condition, imp_p.imputer)]
enc_p = enc.pivot_table(index=["encoder", "n_features"], columns="model", values="cv_auc").reset_index()
sc_p = sc.pivot_table(index="scaler", columns="model", values="cv_auc").reindex(["none", "standard", "minmax", "robust"]).reset_index()
der_p = der.pivot_table(index="model", columns="derived", values="cv_auc").reset_index()
der_p["Δ (with − orig)"] = der_p["with derived"] - der_p["original only"]
main_t = main[["Experiment", "Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV-AUC", "Train-AUC", "Overfit-gap"]]
fsba_t = fsba[["FS", "Model", "n_features", "ROC-AUC", "F1", "Train-AUC", "Overfit-gap"]]
fsba_t["n_features"] = fsba_t["n_features"].astype(str)
final = pd.concat([
    main[main.Experiment == "Base"].sort_values("ROC-AUC").tail(1)[["Experiment", "Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV-AUC"]],
    main[main.Experiment != "Base"].sort_values("ROC-AUC").tail(1)[["Experiment", "Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV-AUC"]],
    tuned.assign(Experiment="GridSearch")[["Experiment", "Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV-AUC"]],
    auto.assign(Experiment="AutoML")[["Experiment", "Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV-AUC"]],
])
tuned_t = tuned[["Model", "best_params"]]
col_t = col[["column", "type", "dtype", "n_unique", "missing", "description"]]

CSS = """
@page { size: A4; margin: 18mm 16mm; @bottom-center { content: counter(page); font-size: 9pt; color:#888 } }
body { font-family: 'Noto Sans CJK KR'; font-size: 10.5pt; line-height: 1.55; color:#222 }
h1 { font-size: 20pt; margin: 0 0 4px } h2 { font-size: 14.5pt; border-bottom: 2px solid #4C72B0; padding-bottom: 3px; margin-top: 22px; page-break-after: avoid }
h3 { font-size: 11.5pt; margin: 14px 0 4px; color:#2b4a7a; page-break-after: avoid }
table { border-collapse: collapse; width: 100%; margin: 6px 0 10px; font-size: 8.8pt; page-break-inside: avoid }
table.small { font-size: 8pt } th { background:#eef2f8; } th, td { border: 1px solid #cfd6e0; padding: 3px 5px; text-align: center }
figure { margin: 6px 0 10px; text-align: center; page-break-inside: avoid } figcaption { font-size: 8.5pt; color:#666 }
.box { background:#f6f8fb; border-left: 4px solid #4C72B0; padding: 7px 11px; margin: 8px 0; page-break-inside: avoid }
.meta { color:#555; font-size: 10pt } ul { margin: 4px 0 } li { margin: 2px 0 } code { font-size: 9pt; background:#f1f1f1; padding: 0 3px }
.pb { page-break-before: always }
"""

b_lr = main.query("Experiment=='Base' and Model=='LogReg'").iloc[0]
e1_lr = main.query("Experiment=='Exp-1' and Model=='LogReg'").iloc[0]
lgb_t = tuned.iloc[1]; lr_t = tuned.iloc[0]
th = thr.iloc[1]

html = f"""<html><head><meta charset="utf-8"><style>{CSS}</style></head><body>
<h1>특성 공학 파이프라인 비교 실험 보고서</h1>
<div class="meta">데이터셋: Telco Customer Churn (고객 이탈 예측, 이진 분류)<br>
동아대학교 컴퓨터공학과 2243152 서상준<br>
소스코드: <a href="{REPO}">{REPO}</a> (노트북 실행 결과 포함, SEED=42 고정)</div>

<h2>1. 데이터셋 소개</h2>
<p>IBM이 공개한 통신사 고객 데이터로, 고객 7,043명의 인구통계 정보, 가입 서비스, 계약·결제 정보와 <b>지난 1개월 내 이탈 여부(Churn)</b>를 담고 있다.
범주형 변수가 많고 실제 서비스 데이터 형태라 인코딩 실험에 적합하다. 과제 조건(지도학습, 수치형+범주형, 500개 이상)을 모두 만족한다.</p>
<ul><li><b>shape: (7043, 21)</b>. 식별자 <code>customerID</code>를 빼면 입력 변수 19개(수치형 3, 범주형 16) + 타겟 1개</li>
<li>타겟: <code>Churn</code> (Yes→1, No→0), 이탈률 26.5%</li>
<li>평가 분할: stratified 80/20 (train 5,634 / test 1,409). 단일 요소 비교는 train 5-fold CV ROC-AUC, 최종 비교는 test셋</li></ul>
<h3>컬럼 설명 표</h3>
{tbl(col_t, small=True)}

<h2 class="pb">2. 탐색적 데이터 분석 (EDA)</h2>
<h3>2-1. 결측치 및 데이터 품질</h3>
<p><code>TotalCharges</code>가 문자열로 읽혔다. 공백 문자열(" ") 11건(0.16%)이 섞여 있었기 때문이고, 숫자로 변환하면 결측이 된다.
11건 모두 <code>tenure=0</code>인 신규 가입자라 아직 청구액이 없는 <b>구조적 결측</b>이다. 그 밖의 컬럼에는 결측이 없다.
또 "No internet service"나 "No phone service"는 결측은 아니지만, 상위 서비스에 가입하지 않았다는 뜻이 6~7개 컬럼에 반복되는 중복 정보다.</p>
<h3>2-2. 타겟 분포 (불균형)</h3>
{img("02_target", 42, "이탈 1,869명(26.5%) / 유지 5,174명(73.5%)")}
<p>약 2.8:1의 <b>중간 정도 불균형</b>이다. 전부 "유지"로 찍어도 Accuracy가 73.5%이므로 Accuracy는 참고만 하고, <b>ROC-AUC를 주 지표</b>로 삼아 F1과 Recall을 함께 본다.
분할과 CV는 모두 stratified로 했다.</p>
<h3>2-3. 수치형 분포와 이상치 (Histogram, Boxplot)</h3>
{img("03_hist", 100)}
{img("04_box", 100)}
{tbl(out)}
<p>IQR 기준 이상치는 세 변수 모두 0건이다. <code>TotalCharges</code>는 오른쪽 꼬리가 길고(skew 0.96), <code>tenure</code>는 신규(0~5개월)와 장기(70개월 이상)에 몰린 쌍봉 분포다.
이탈 고객은 tenure가 짧고 MonthlyCharges가 높은 구간에 집중된다. 이상치가 없으니 RobustScaler의 이점도 작을 것으로 예상했다(3-3에서 확인).</p>
<h3>2-4. 범주형 변수 (Countplot + 범주별 이탈률)</h3>
{img("05_countplot", 100)}
<p>월 단위 계약(이탈률 43%), 광랜(Fiber optic, 42%), 전자수표 결제(45%), 보안·기술지원 미가입(42%) 고객의 이탈률이 매우 높다.
반면 2년 계약 고객의 이탈률은 3%에 불과하다. <code>gender</code>는 남녀 26%와 27%로 사실상 차이가 없다.</p>
<h3>2-5. 상관관계 (Heatmap)</h3>
{img("06_heatmap_numeric", 50, "수치형 Pearson 상관")}
{img("07_heatmap_cramersv", 82, "범주형 Cramér's V (범주형 변수 간, 범주형-타겟 간 연관성)")}
<div class="box"><b>EDA 요약</b><ul>
<li><b>데이터 품질</b>: 숨은 결측 11건(공백 문자열), 식별자 컬럼, "No ... service" 중복 범주가 있다.</li>
<li><b>다중공선성</b>: TotalCharges는 tenure와 r=0.83, MonthlyCharges와 r=0.65로, 사실상 둘의 곱이다.</li>
<li><b>주요 변수</b>: Contract(V=0.41), OnlineSecurity(0.35), TechSupport(0.34), InternetService(0.32), PaymentMethod(0.30), tenure(r=−0.35)</li>
<li><b>무관 변수</b>: gender(V=0.009), PhoneService(0.012)는 변수 선택에서 제거 후보다.</li>
<li><b>불균형</b>: 이탈 26.5%로, AUC·F1·Recall 중심으로 평가한다.</li></ul></div>

<h2 class="pb">3. Feature Engineering 과정</h2>
<h3>3-0. 파이프라인 구조</h3>
<p>모든 전처리를 <code>sklearn.pipeline.Pipeline</code> 하나로 묶었다. CV fold마다 train 부분에만 fit되므로 테스트 정보가 새지 않는다(누수 방지).
<code>build_pipeline(model, imputer, encoder, scaler, derived, fs, k)</code> 함수 하나로 모든 조합을 만든다.</p>
<p style="text-align:center"><code>FunctionTransformer(파생변수)</code> → <code>ColumnTransformer[ 수치형: Imputer→Scaler | 범주형: Imputer→Encoder ]</code> → <code>Selector(FS)</code> → <code>Model</code></p>
<p>3-1~3-4는 기준 설정(median / one-hot / standard / 파생 O / FS X)에서 <b>한 번에 한 요소만 바꿔</b> train 5-fold CV ROC-AUC로 비교했다.</p>

<h3>3-4. 파생 변수 생성 (7개)</h3>
<table><tr><th>파생 변수</th><th>정의</th><th>의도</th></tr>
<tr><td>AvgMonthlyCharge</td><td>TotalCharges / tenure</td><td>가입기간 평균 월 청구액</td></tr>
<tr><td>ChargeDiff</td><td>MonthlyCharges − AvgMonthlyCharge</td><td>최근 요금 인상 신호</td></tr>
<tr><td>NumServices</td><td>가입한 서비스 수 (0~9)</td><td>고착도(lock-in)</td></tr>
<tr><td>NumProtect</td><td>보안·백업·기기보호·기술지원 가입 수</td><td>이탈과 연관이 큰 서비스 묶음</td></tr>
<tr><td>TenureGroup</td><td>0-12m / 13-24m / 25-48m / 49-72m</td><td>가입기간 구간화 (Age Group 아이디어)</td></tr>
<tr><td>HasFamily</td><td>Partner 또는 Dependents 여부</td><td>가족 여부 (Family Size 아이디어)</td></tr>
<tr><td>AutoPay</td><td>자동이체(은행·카드) 여부</td><td>결제 습관</td></tr></table>
<p>모두 행 단위 계산이라 누수가 없다. tenure=0이면 AvgMonthlyCharge가 NaN이 되는데, 이 값은 뒤의 Imputer가 처리한다.</p>
{img("08_derived", 100, "파생 변수별 이탈률: 가입 1년 이내 47%, 자동이체 고객의 이탈률이 낮음")}
{tbl(der_p, bold_max=["original only", "with derived"])}
<p><b>결과</b>: 파생 변수를 넣었을 때 변화는 −0.005~+0.007로 작았다. RandomForest는 +0.007 올랐지만 XGBoost는 −0.005 떨어졌다.
파생 변수가 이미 있는 변수(tenure, 요금, 서비스 가입 여부)의 결정적 함수라서, 부스팅 트리나 로지스틱 회귀가 원본만으로도 같은 정보를 학습하기 때문으로 보인다.
RandomForest는 노드마다 변수를 무작위로 일부만 보기 때문에, 정보를 압축한 변수가 도움이 된 것으로 해석된다.
그래도 SHAP에서 AvgMonthlyCharge는 상위 10위 안에 들었다(5장).</p>

<h3>3-1. 결측치 처리 비교</h3>
<p>원본 결측은 11건뿐이라 전략 간 차이가 드러나지 않는다. 그래서 학습셋의 수치형 3개 컬럼에 <b>인위적 MCAR 결측 15%</b>를 주입한 조건도 추가했다.
비교한 전략은 Mean, Median, Most Frequent, KNN, Drop 5가지다.</p>
{tbl(imp_p, bold_max=["LogReg", "LightGBM"])}
{img("09_imputation", 75)}
<p><b>결과</b>: 원본 데이터에서는 다섯 전략의 차이가 0.001 이하로 무의미했다. MCAR 15%를 주입해도 Mean, Median, Most Frequent, KNN 사이 차이는 0.001 수준이었다.
Drop의 LogReg 점수가 가장 높아 보이지만, 행이 <b>38% 줄어든</b>(5,634→3,496) 다른 데이터로 평가한 값이라 직접 비교할 수 없다.
게다가 추론 시점에 결측이 있는 고객은 예측 자체를 할 수 없어 실무에서는 쓸 수 없다.
이 데이터에서는 결측이 tenure=0이라는 구조적 원인에서 생기므로, 원리상 0으로 채우는 것이 가장 정확한 처리다.</p>

<h3>3-2. 범주형 인코딩 비교</h3>
{tbl(enc_p, bold_max=["LightGBM", "LogReg", "RandomForest"])}
{img("10_encoding", 70)}
<p><b>결과</b>: LogReg에서는 One-Hot이 가장 좋았다(0.8454). Label 인코딩은 PaymentMethod 같은 명목형 변수에 없는 순서를 부여하는데도 차이가 0.001로 작았다.
이 데이터의 범주형 변수는 대부분 2~3개 수준이기 때문이다.
트리 모델에서는 One-Hot이 오히려 불리했다. Target Encoding이 RandomForest(+0.012)와 LightGBM(+0.004)에서 가장 좋았고, 변수 수도 58개에서 26개로 줄었다.</p>

<h3>3-3. 스케일링 비교</h3>
{tbl(sc_p, bold_max=["KNN(k=25)", "LogReg", "RandomForest"])}
{img("11_scaling", 70)}
<p><b>결과</b>: 트리 기반 RandomForest는 분할 기준이 순서에만 의존하므로 차이가 0.0004 이내였다.
LogReg도 0.0002 이내로 거의 차이가 없었다. 변수가 3~7개뿐인 데다 수치형 범위 차이가 크지 않고, L2 규제가 약하게(C=1) 걸려 있기 때문이다.
반면 거리 기반인 KNN은 스케일링이 없을 때 0.786이었다가 Standard나 MinMax를 적용하면 0.830으로 <b>+0.044</b> 올랐다.
TotalCharges(최대 8,684)가 거리 계산을 지배하는 문제가 사라졌기 때문이다. 이상치가 없어서 Robust는 Standard와 비슷하거나 약간 낮았다.</p>

<h2 class="pb">4. 변수 선택 (Feature Selection)</h2>
<h3>4-1. Random Forest Feature Importance</h3>
{img("12_rf_importance", 72, "주황색 = 파생 변수")}
<p>불순도 기반 중요도에서는 연속형 변수(TotalCharges, MonthlyCharges, tenure)와 파생 변수(AvgMonthlyCharge, ChargeDiff)가 상위를 차지했다.
다만 불순도 중요도는 분할 후보가 많은 연속형 변수를 과대평가하는 경향이 있다. 그래서 5장에서 순열 중요도, SHAP과 교차 확인했다.</p>
<h3>4-2. 상위 N개 선택 (SelectFromModel-RF vs SelectKBest-상호정보량)</h3>
{img("13_fs_curve", 100)}
<p>k를 5~10개로 줄이면 성능이 뚜렷하게 떨어지고, k가 20 이상이면 전체 58개와 같다. <b>상위 15개(K_TOP=15)</b>를 선정했다.
변수 수를 약 1/4로 줄이면서 CV AUC 손실은 0.003 이내다. 오른쪽 그래프를 보면 트리 모델의 과적합 갭은 k를 줄여도 거의 변하지 않는다.</p>
<h3>4-3. 제거 전/후 성능 비교 (테스트셋, Exp-1 설정에서 FS만 on/off)</h3>
{tbl(fsba_t)}
{img("15_fs_before_after", 72)}
<p><b>결과</b>: 58개에서 15개로 줄여도 테스트 AUC 변화는 −0.006~0.000으로 작았고, LightGBM은 F1이 0.563에서 0.578로 올랐다.
과적합 갭은 XGBoost가 0.076→0.072, LightGBM이 0.105→0.097로 소폭 줄었다. RandomForest는 오히려 0.174→0.180으로 늘었다.
<b>변수 선택만으로는 과적합이 의미 있게 줄지 않았다.</b> 이 데이터에서 트리 과적합의 원인은 변수 수가 아니라 모델 복잡도였다(5-3 참고).</p>

<h2 class="pb">5. 모델 학습 및 평가</h2>
<h3>5-1. 실험 조합 설계</h3>
<table><tr><th>실험</th><th>결측치 처리</th><th>인코딩</th><th>스케일링</th><th>파생 변수</th><th>Feature Selection</th></tr>
<tr><td>Base</td><td>없음 (결측행 제거)</td><td>없음 (범주형 미사용)</td><td>없음</td><td>X</td><td>X</td></tr>
<tr><td>Exp-1</td><td>Mean</td><td>One-Hot</td><td>Standard</td><td>O</td><td>X</td></tr>
<tr><td>Exp-2</td><td>Median</td><td>Label</td><td>MinMax</td><td>O</td><td>O (RF top-15)</td></tr>
<tr><td>Exp-3</td><td>Most Frequent</td><td>One-Hot</td><td>Robust</td><td>O</td><td>O (RF top-15)</td></tr></table>
<p>Base는 "전처리 없음"을 그대로 구현했다. 인코딩이 없으면 범주형을 모델에 넣을 수 없으므로 수치형 4개(tenure, MonthlyCharges, TotalCharges, SeniorCitizen)만 사용했다.
결측행도 제거했기 때문에 Base만 테스트셋이 1,406행이다(나머지는 1,409행).
모델 4종(LogReg, RandomForest 300트리, XGBoost, LightGBM)은 고정된 기본 하이퍼파라미터로 학습했다.</p>
<h3>5-2. 성능 비교표 (테스트셋, threshold 0.5)</h3>
{tbl(main_t, bold_max=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV-AUC"], small=True)}
{img("14_main_comparison", 100)}
<p><b>관찰</b></p><ul>
<li><b>Base → Exp-1</b>: 범주형 정보를 넣는 것만으로 LogReg AUC가 {b_lr['ROC-AUC']:.3f}에서 {e1_lr['ROC-AUC']:.3f}로, Recall이 {b_lr['Recall']:.3f}에서 {e1_lr['Recall']:.3f}로 올랐다. 4개 모델 모두 AUC가 +0.018~0.050 상승했다.</li>
<li><b>Exp-1이 가장 안정적</b>이었다. 테스트 AUC 최고는 Exp-1 XGBoost(0.844)다.</li>
<li><b>Exp-2</b>(Label + MinMax + FS)는 LogReg가 0.830으로 가장 크게 떨어졌다. Label 인코딩과 변수 선택이 겹치면서 선형 모델이 쓸 수 있는 정보가 줄었다. 반면 XGBoost는 F1 0.588로 전체 최고였다.</li>
<li><b>Exp-3</b>(Most Frequent + Robust + FS)은 Exp-1 대비 AUC가 0.004~0.015 낮았다. 변수 선택에 따른 손실이 대부분이고, 결측 대체 방식이나 Robust 스케일링의 영향은 거의 없었다(3-1, 3-3 결과와 일치).</li>
<li>CV-AUC와 Test AUC의 차이는 대부분 0.01 이내라 평가가 안정적이다.</li></ul>

<h3>5-3. GridSearchCV (가산점): 전처리 옵션까지 하이퍼파라미터로 탐색</h3>
<p>Pipeline 덕분에 인코더, 스케일러, 선택 변수 수를 모델 파라미터와 함께 한 번에 교차검증으로 탐색했다.
LogReg는 36개 조합(인코더 2 × 스케일러 2 × FS 3 × C 3), LightGBM은 64개 조합(인코더 2 × 트리 파라미터 32)을 5-fold로 돌렸다.</p>
{tbl(tuned_t, small=True)}
<p>LogReg는 One-Hot + Standard + RF top-25 + C=1.0이 선택됐다.
LightGBM은 <b>num_leaves 7, learning_rate 0.02, reg_lambda 5</b>로 모델을 단순하게 만드는 조합이 선택됐다.
그 결과 Train AUC가 0.944에서 {lgb_t['Train-AUC']:.3f}로 내려가면서 <b>과적합 갭이 0.105에서 {lgb_t['Train-AUC']-lgb_t['ROC-AUC']:.3f}로 줄었고</b>, 테스트 AUC는 {lgb_t['ROC-AUC']:.4f}로 전체 최고였다.
변수 선택보다 규제가 과적합을 훨씬 효과적으로 줄였다.</p>

<h3>5-4. 임계값 조정 (불균형 대응)</h3>
<p>threshold 0.5에서는 이탈자의 절반 가까이를 놓친다. 학습셋의 OOF 예측으로 F1을 최대화하는 임계값을 찾아 테스트셋에 적용했다(테스트셋으로 임계값을 고르지 않음).</p>
{tbl(thr.assign(threshold=thr.threshold.map(lambda v: f"{v:.2f}")))}
<p>튜닝된 LogReg에서 threshold를 0.35로 낮추면 Recall이 0.529에서 <b>{th['Recall']:.3f}</b>로, F1이 0.585에서 <b>{th['F1']:.3f}</b>로 오른다.
이탈 방지 캠페인처럼 놓친 이탈자(FN)의 비용이 큰 상황에서는 이 설정이 더 적합하다.</p>

<h3>5-5. AutoML 비교 (가산점, FLAML 120초)</h3>
{tbl(final, bold_max=["ROC-AUC", "CV-AUC", "Recall", "F1"], small=True)}
<p>FLAML은 120초 동안 LightGBM, XGBoost, RF, ExtraTrees, L1-LogReg를 탐색했고 최종적으로 LightGBM을 선택했다. 테스트 AUC는 {auto.iloc[0]['ROC-AUC']:.4f}였다.
직접 설계한 파이프라인 + GridSearch(0.8473)와 동급이었고, 직접 튜닝한 LogReg(0.8428)와도 차이가 0.003 이내다.
<b>이 데이터는 성능 상한이 AUC 0.85 근처에 있고</b>, 어떤 모델을 쓰느냐보다 범주형 정보를 제대로 넣느냐가 성능을 결정했다.</p>
{img("16_roc", 55)}

<h3>5-6. SHAP 설명 가능성 분석 + 중요도 시각화 고도화 (가산점)</h3>
{img("17_shap_beeswarm", 66, "튜닝된 LightGBM, 테스트셋 SHAP beeswarm")}
<ul><li>월 단위 계약은 이탈 확률(log-odds)을 약 +0.6 올리고, 2년 계약은 약 −0.4 낮춘다. 가장 강력한 요인이다.</li>
<li>tenure가 짧을수록(파란색) 이탈 방향으로 크게 기여한다. 보안 서비스 미가입, Fiber optic, 기술지원 미가입, 전자수표 결제가 그 뒤를 잇는다.</li>
<li>MonthlyCharges는 높을수록 이탈 쪽으로 작용한다. 파생 변수 AvgMonthlyCharge도 상위 11번째로 기여한다.</li></ul>
{img("18_shap_dependence", 100, "SHAP dependence: tenure는 가입 초기 12개월에 이탈 위험이 급격히 높고, 이후 완만하게 감소")}
{img("19_importance_compare", 72, "LightGBM gain / |SHAP| 평균 / 순열 중요도(ΔAUC), 원본 변수 단위로 합산 후 정규화")}
<p>세 가지 중요도 모두 1위는 Contract, 2위는 tenure로 일치한다.
반면 4-1의 RF 불순도 중요도에서 1위였던 TotalCharges는 순열 중요도 기준으로 하위권이다. tenure·MonthlyCharges와 정보가 겹쳐서, 하나를 섞어도 나머지가 정보를 대신하기 때문이다.
<b>불순도 중요도만 보고 변수를 고르면 오판할 수 있다</b>는 점을 보여준다.</p>
{img("20_shap_waterfall", 62, "위험도가 가장 높은 고객 1명에 대한 개별 설명 (waterfall)")}

<h2 class="pb">6. 최종 결론</h2>
<div class="box"><b>Q1. 어떤 전처리 전략이 가장 효과적이었는가?</b><br>
<b>범주형 변수를 인코딩해서 모델에 넣는 것</b> 자체가 가장 효과적이었다(Base 대비 AUC +0.02~0.05).
전략 조합으로는 Exp-1(Mean + One-Hot + Standard, FS 없음)이 4개 모델 평균 기준으로 가장 좋았다.
결측치 처리 방법과 스케일러 종류는 이 데이터에서 차이가 0.001 수준이라 사실상 영향이 없었다. 결측이 0.16%뿐이고 IQR 기준 이상치도 없는 깨끗한 데이터이기 때문이다.
최종 최고 성능은 GridSearch로 튜닝한 LightGBM(Test AUC 0.847)이다.</div>
<div class="box"><b>Q2. One-Hot Encoding이 항상 좋은가?</b><br>
아니다. 선형 모델(LogReg)에서는 One-Hot이 가장 좋았지만, 트리 모델에서는 Target Encoding이 One-Hot보다 높았다(RF +0.012, LightGBM +0.004).
Label 인코딩도 트리에서는 One-Hot과 같거나 더 좋았다. One-Hot은 차원을 58개로 늘리고 트리 분할 효율을 떨어뜨린다.
따라서 <b>모델 종류에 따라 인코딩을 다르게 선택해야 한다</b>.</div>
<div class="box"><b>Q3. Feature Selection이 과적합 감소에 기여했는가?</b><br>
기여는 미미했다. 변수 수를 58개에서 15개로 줄였을 때 과적합 갭은 XGBoost −0.004, LightGBM −0.008 줄었지만 RandomForest는 +0.006 늘었다. 테스트 AUC는 유지되거나 소폭 하락했다.
과적합을 실제로 줄인 것은 <b>모델 복잡도 규제</b>였다. GridSearch로 LightGBM의 num_leaves와 학습률을 낮추고 L2 규제를 넣자 갭이 0.105에서 0.017로 줄었다.
변수 선택의 실익은 과적합 감소보다 <b>모델 단순화와 해석성</b>에 있었다.</div>
<div class="box"><b>Q4. 스케일링이 모델별로 어떤 영향을 미쳤는가?</b><br>
트리 모델(RF, XGB, LGBM)은 분할이 값의 순서에만 의존하므로 영향이 없었다.
거리 기반인 KNN은 스케일링 유무에 따라 AUC 차이가 0.044로 가장 민감했다.
LogReg는 이론적으로 민감하지만 이 데이터에서는 차이가 0.0002로 미미했다. 수치형 변수가 적고 규제가 약하기 때문이다.
이상치가 없어 RobustScaler의 장점은 나타나지 않았다.</div>
<div class="box"><b>Q5. Feature Engineering이 실제 성능 향상에 얼마나 기여했는가?</b><br>
전체 파이프라인 기준으로 Base 최고(XGBoost, AUC 0.826, F1 0.556)에서 튜닝된 LightGBM(AUC 0.847)까지 <b>AUC +0.021</b>, 최고 F1 기준으로 +0.032 올랐다.
임계값 조정까지 더하면 Recall이 0.47에서 0.71, F1이 0.556에서 0.624로 오른다.
반면 직접 만든 파생 변수 7개의 순수 기여는 ±0.005로 작았다. 원본 변수의 결정적 함수라서 모델이 이미 학습할 수 있는 정보였기 때문이다.
결론적으로 이 데이터에서 성능을 좌우한 것은 <b>①범주형 정보의 활용, ②모델에 맞는 인코딩, ③규제와 임계값 조정</b>이었고, 결측·스케일링·변수 선택의 세부 선택은 부차적이었다.
AutoML(FLAML)도 같은 수준(0.846)에 머물러, AUC 0.85 근처가 이 데이터의 실질적 상한으로 보인다.</div>
<h3>한계 및 개선 방향</h3>
<ul><li>단일 train/test 분할 결과라 모델 간 0.005 이하의 차이는 통계적으로 의미 있다고 보기 어렵다(CV 표준편차 약 0.01).</li>
<li>결측치 실험의 MCAR 주입은 인위적인 조건이다. 실제 결측(tenure=0)은 0으로 대체하는 도메인 지식 기반 처리가 가장 타당하다.</li>
<li>추가 개선 방향: 비용 민감 학습(class_weight), 이탈 방지 비용을 반영한 threshold 최적화, 고객 생애가치(CLV) 기반 평가.</li></ul>
</body></html>"""

HTML(string=html, base_url=str(ROOT)).write_pdf(ROOT / "report" / "report.pdf")
print("saved", ROOT / "report" / "report.pdf")
