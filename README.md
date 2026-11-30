# Telco Customer Churn — Feature Engineering Pipeline 비교 실험

머신러닝 과제: 결측치 처리 · 범주형 인코딩 · 스케일링 · 파생 변수 · 변수 선택 전략에 따른 성능 차이를 비교·분석한다.

- 데이터: [IBM Telco Customer Churn](https://www.kaggle.com/blastchar/telco-customer-churn) (7,043행 × 21열, 이탈률 26.5%)
- 과제 유형: 이진 분류 (`Churn` = Yes/No)
- 모델: Logistic Regression, Random Forest, XGBoost, LightGBM (+ 스케일링 실험용 KNN, FLAML AutoML)

## 구성

```
.
├── telco_feature_engineering.ipynb   # 전체 실험 (실행 결과 포함)
├── telco_feature_engineering.py      # 같은 내용의 jupytext(py:percent) 버전
├── data/Telco-Customer-Churn.csv
├── figures/                          # 노트북이 저장한 그림 (01~20)
├── results/                          # 실험별 결과 CSV
├── report/                           # PDF 보고서와 생성 스크립트
└── requirements.txt
```

## 실행 방법

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute telco_feature_engineering.ipynb --ExecutePreprocessor.timeout=3000
# 또는 Jupyter에서 열어 위에서부터 실행
```

- 모든 난수는 `SEED = 42`로 고정 (train/test split, CV fold, 모델, MCAR 주입).
- 2코어 CPU 기준 전체 실행 약 20분 (GridSearchCV, AutoML 120초 포함).

## 실험 설계 요약

| 실험 | 결측치 | 인코딩 | 스케일링 | 파생변수 | Feature Selection |
|---|---|---|---|---|---|
| Base | 없음 (결측행 제거) | 없음 (수치형 4개만) | 없음 | X | X |
| Exp-1 | Mean | One-Hot | Standard | O | X |
| Exp-2 | Median | Label (Ordinal) | MinMax | O | RF 중요도 top-15 |
| Exp-3 | Most Frequent | One-Hot | Robust | O | RF 중요도 top-15 |

- 모든 전처리는 `Pipeline` + `ColumnTransformer` 안에서 수행되어 CV fold마다 train에만 fit (누수 없음).
- 단일 요소 비교(3-1~3-4, 4-2)는 학습셋 5-fold CV ROC-AUC, 최종 비교는 20% hold-out 테스트셋.
- 가산점 항목: Pipeline 객체, GridSearchCV(전처리 옵션까지 탐색), SHAP(beeswarm/dependence/waterfall), FLAML AutoML 비교, 불순도·순열·SHAP 3종 중요도 비교 시각화.
