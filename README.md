# SECOM 불량 예측 — 비용 기반 Threshold 최적화 & MLflow

반도체 SECOM 공정 센서 데이터로 **불량 예측 모델의 운영 임계값(threshold)을 비용 기준으로 최적화**하고, MLflow로 실험을 추적·관리하는 프로젝트입니다.

## 프로젝트 개요

| 항목 | 내용 |
|------|------|
| 데이터 | [UCI SECOM Dataset](https://archive.ics.uci.edu/dataset/179/secom) (반도체 공정 센서 446개 피처, 1567 샘플) |
| 분할 방식 | 시간순(timeseries) 분할 — 앞 50% 학습 / 뒤 50% 검증 (누수 방지) |
| 비교 모델 | RandomForest · LightGBM · CatBoost |
| 선정 기준 | 비용 최소 (`total_cost = FN×100 + FP×10`, FN:FP = 10:1) → 동률 시 recall 우선 |
| 최종 모델 | **RandomForest** (threshold=0.16, recall=0.933, 총비용=1180) |
| 실험 관리 | MLflow (3모델 × 16 threshold = 48 runs 로깅 + 모델 레지스트리 등록) |

## 주요 결과

- RandomForest가 AUC(0.603)·총비용(1180) 모두 1위
- 비용비 민감도 분석(10:1, 30:1, 100:1)에서도 RF가 전 구간 최소비용 → 비용 가정에 견고
- 시간순 분할로 데이터 누수를 방지한 정직한 평가

## 파일 구조

```
├── SECOM_불량예측_비용최적화_MLflow.ipynb   # 메인 노트북
├── probabilities_final_half.csv           # 3모델 예측 확률 (입력 데이터)
├── model_comparison_timesplit.csv         # 모델 비교 결과 (노트북 출력)
├── requirements.txt
└── .gitignore
```

> `X_preprocessed_final_half.csv`(전처리 데이터, 4.9MB)는 용량 문제로 미포함.
> UCI SECOM 원본 데이터를 전처리하여 생성하거나, 별도로 준비해야 합니다.

## 실행 방법

```bash
pip install -r requirements.txt
jupyter notebook SECOM_불량예측_비용최적화_MLflow.ipynb
```

MLflow UI 확인:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## 기술 스택

Python, scikit-learn, LightGBM, CatBoost, MLflow, pandas, matplotlib
