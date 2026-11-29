# MIMIC-IV로 ICU 환자의 감염 의심 예측하기

중환자실(ICU) 환자의 **직전 24시간 생체신호와 혈액검사**만 보고, 의료진이 감염을 의심하게 될 환자를 미리 골라낼 수 있는지 확인한 대학 수업 프로젝트의 코드입니다.

- 예측 대상: **감염 의심** (확진된 감염이 아님, 아래 "정답(label) 정의" 참고)
- 최종 모델: XGBoost, test AUROC **0.810 (95% CI 0.797–0.821)**
- 임계값 **0.431**: 감염 의심 환자의 **75.9%**를 찾아냄 (재현율 75.9%, 특이도 71.1%)

> 이 저장소에는 **코드만** 있습니다. MIMIC-IV 원자료와 거기서 만든 중간 CSV는 데이터 이용 약정(DUA) 때문에 올리지 않았습니다. 직접 실행하려면 PhysioNet에서 MIMIC-IV 접근 권한을 받아야 합니다.

---

## 1. 한눈에 보는 흐름

```
MIMIC-IV 원자료 (hosp, icu)
   │  ① 정리: 필요한 열·검사·항생제만 남기기          clean_*.py
   ▼
   │  ② 예측 시점 정하기 (감염 의심 시점 / 비감염 기준 시점) make_prediction_time.py
   ▼
   │  ③ 최종 환자 고르기 (성인 + ICU 생체신호 있음)    build_cohort.py
   ▼
   │  ④ 입력 변수 만들기 (직전 24h 요약)              make_features.py
   ▼
   │  ⑤ train/test 나누기 + 결측 채우기(MICE)        train_model.py
   ▼
   │  ⑥ 세 모델 학습·평가 (LR / RF / XGBoost)        evaluate_models.py, cv_ci.py
   ▼
   │  ⑦ 결과가 튼튼한지 확인 (강건성 분석)              compare_ridge_lasso.py, sensitivity_nocode.py,
                                                      group_models.py, group_select.py, compare_gap.py
```

## 2. 자료와 실행 환경

| 항목 | 내용 |
|---|---|
| 자료 | MIMIC-IV **[확인 필요: 버전, 예 v2.2 / v3.1]** (PhysioNet), `hosp`·`icu` 모듈 |
| 사용한 표 | admissions, patients, diagnoses_icd, d_icd_diagnoses, prescriptions, microbiologyevents, labevents, d_labitems, chartevents |
| 파일 형식 | 모든 `.csv.gz`를 **압축 해제해서 `.csv`로** 사용 |
| 운영체제 | Windows (PowerShell) |
| 파이썬 | Anaconda 가상환경 `univ`, Python 3.13 |
| 라이브러리 | pandas, numpy, scikit-learn, xgboost, shap, statsmodels, scipy, matplotlib |

라이브러리 설치 예시:

```bash
conda activate univ
pip install pandas numpy scikit-learn xgboost shap statsmodels scipy matplotlib
```

> 그림의 한글은 `Malgun Gothic`(Windows 기본 글꼴)로 그립니다. Mac은 AppleGothic, Linux는 NanumGothic이 있으면 자동으로 씁니다.
>
> Windows에서 `python`이 Microsoft Store 창을 띄우면, `conda activate univ`를 먼저 하거나 `& C:\Users\USER\anaconda3\envs\univ\python.exe 스크립트.py`처럼 전체 경로로 실행하세요.

## 3. 폴더 구성

```
├── preprocessing/          전처리 (원자료 → 모델 입력)
│   ├── clean_admissions.py
│   ├── clean_patients_micro.py
│   ├── clean_prescriptions.py
│   ├── clean_labevents.py
│   ├── make_prediction_time.py
│   ├── build_cohort.py
│   ├── make_features.py
│   ├── make_infection_label.py   (질환군 분석용 진단코드 분류)
│   └── train_model.py            (나누기 + 결측 채우기)
├── modeling/               모델 학습·평가·강건성 분석
│   ├── evaluate_models.py
│   ├── cv_ci.py
│   ├── compare_ridge_lasso.py
│   ├── sensitivity_nocode.py
│   ├── group_models.py
│   ├── group_select.py
│   └── compare_gap.py
└── README.md
```

같은 폴더 안의 스크립트끼리 서로 함수를 가져다 씁니다 (예: `train_model.py`는 `make_features.py`를, `compare_ridge_lasso.py`는 `evaluate_models.py`를 import). **폴더 구조를 그대로 두고** 실행하세요.

## 4. 정답(label) 정의

**감염 의심(label 1)**: 입원 중 "배양검사 + 항생제"가 짝으로 나온 경우 (Sepsis-3 연구, Seymour 2016의 방식)

- 배양검사를 먼저 했으면: 그 뒤 **72시간 안에** 항생제 시작 → 감염 의심 시점 = 배양 시각
- 항생제를 먼저 줬으면: 그 뒤 **24시간 안에** 배양검사 → 감염 의심 시점 = 항생제 시각

**비감염(label 0)**: 입원 중 위와 같은 짝이 한 번도 없는 경우. 비교할 "기준 시점"은 감염 의심 환자들의 "입원 후 몇 시간 만에 의심됐나" 분포에서 무작위로 뽑습니다. (그래야 모델이 감염 대신 "입원한 지 얼마나 됐나"를 배우지 않습니다.)

**입력에 쓰는 정보**: 예측 시점 **직전 24시간**의 생체신호, **직전 72시간**의 혈액검사, 나이·성별·입원 유형·입원 경로. 예측 시점 이후에 생기는 정보(퇴원 진단코드, 배양 결과, 사망 등)는 입력에 넣지 않습니다.

> 진단코드(ICD)는 퇴원 때 붙는 정보라 입력으로는 쓰지 않고, `make_infection_label.py`로 **질환군(폐렴·요로감염 등)을 나눌 때만** 씁니다.

## 5. 실행 순서

아래 명령은 MIMIC-IV CSV가 있는 폴더(`hosp/`, `icu/`가 보이는 곳)에서 실행한다고 가정합니다. 결과 파일 이름은 각 스크립트의 기본값입니다.

### 5-1. 전처리 (`preprocessing/`)

```powershell
# ① 원자료 정리
python clean_admissions.py     hosp/admissions.csv admissions_clean.csv
python clean_patients_micro.py hosp/patients.csv hosp/microbiologyevents.csv
#   → patients_clean.csv, microbiologyevents_clean.csv
python clean_prescriptions.py  hosp/prescriptions.csv prescriptions_abx.csv --admissions hosp/admissions.csv
python clean_labevents.py      hosp/labevents.csv hosp/d_labitems.csv hosp/admissions.csv labevents_clean.csv

# ② 예측 시점 (감염 의심 시점 / 비감염 기준 시점)
python make_prediction_time.py prescriptions_abx.csv microbiologyevents_clean.csv admissions_clean.csv prediction_time.csv

# ③ 최종 코호트 (18세 이상 + 직전 24시간 ICU 생체신호 있음)
python build_cohort.py admissions_clean.csv patients_clean.csv prediction_time.csv chartevents_final.csv cohort.csv
#   → cohort.csv, cohort_flow_counts.csv (단계별 인원)

# ④ 입력 변수 (생체신호 24h, 혈액검사 72h를 최소·최대·평균·마지막 값으로 요약)
python make_features.py cohort.csv chartevents_final.csv admissions_clean.csv features.csv --labs labevents_clean.csv --lab-hours 72
#   → features.csv, feature_missing.csv

# ⑤ train 80% / test 20% 나누기 + MICE로 결측 채우기
python train_model.py --impute mice
#   → train_imputed_mice.csv (fold 열 포함), test_imputed_mice.csv

# (질환군 분석용) 진단코드로 질환군 나누기
python make_infection_label.py hosp/diagnoses_icd.csv hosp/d_icd_diagnoses.csv infection_label.csv --admissions hosp/admissions.csv
```

> `chartevents_final.csv`는 ICU chartevents에서 심박수·호흡수·체온·SpO2·혈압을 **1시간 간격 표**로 만든 파일입니다. 이 파일을 만든 코드는 팀원이 따로 작성했고 이 저장소에는 없습니다. **[확인 필요: 코드 추가 여부]**

### 5-2. 모델링 (`modeling/`)

`train_imputed_mice.csv`, `test_imputed_mice.csv`가 있는 폴더에서 실행합니다.

```powershell
# ⑥ 세 모델: 5-fold 교차검증, test 성능 + bootstrap 95% CI, 임계값 비교, 변수 중요도(SHAP), 오즈비
python evaluate_models.py --train train_imputed_mice.csv --test test_imputed_mice.csv --out-dir eval_mice --groups infection_label.csv
python cv_ci.py eval_mice/cv_folds.csv        # 교차검증 결과를 평균 (95% CI)로 표기

# ⑦ 강건성 분석
python compare_ridge_lasso.py --train train_imputed_mice.csv --test test_imputed_mice.csv --out-dir eval_ridge_lasso
python sensitivity_nocode.py  --train train_imputed_mice.csv --test test_imputed_mice.csv --groups infection_label.csv
python group_models.py        --train train_imputed_mice.csv --test test_imputed_mice.csv --groups infection_label.csv
python group_select.py        --train train_imputed_mice.csv --test test_imputed_mice.csv --groups infection_label.csv

# (예측 시점 직전 12시간을 비워도 예측되는지) 공백 설정 변수를 먼저 만든 뒤 비교
python ../preprocessing/make_features.py cohort.csv chartevents_final.csv admissions_clean.csv features_gap12.csv --labs labevents_clean.csv --lab-hours 72 --gap-hours 12 --window-hours 12
python compare_gap.py --base features.csv --gap features_gap12.csv --cohort cohort.csv
```

빨리 돌아가는지만 확인하고 싶으면 `--n-boot 200`(bootstrap 횟수 줄이기)을 붙이세요.

### 5-3. 걸리는 시간

| 단계 | 대략 걸리는 시간 |
|---|---|
| ① clean_labevents.py (labevents가 가장 큼) | [확인 필요] |
| ① 나머지 clean_*.py | [확인 필요] |
| ②~④ 예측 시점·코호트·변수 만들기 | [확인 필요] |
| ⑤ train_model.py (MICE) | [확인 필요] |
| ⑥ evaluate_models.py (bootstrap 2,000회 + SHAP) | [확인 필요] |
| ⑦ 강건성 분석 각각 | [확인 필요] |

(실행 PC 사양: [확인 필요: CPU·메모리])

## 6. 결과를 똑같이 재현하기 위한 설정 (random_state)

무작위가 들어가는 곳은 전부 **42**로 고정했습니다.

| 어디서 | 무엇 | 값 |
|---|---|---|
| make_prediction_time.py | 비감염 기준 시점 무작위 추출 | `--seed 42` (numpy `default_rng`) |
| train_model.py | train/test 나누기 (`StratifiedGroupKFold`, 5등분 중 1개 = test) | `random_state=42` |
| train_model.py | train 안 5-fold 교차검증 나누기 | `random_state=42` |
| make_features.py `impute_mice` | MICE (`IterativeImputer`, `sample_posterior=True`, 최대 10회 반복) | `random_state=42` |
| evaluate_models.py | 랜덤 포레스트 | `random_state=42` |
| evaluate_models.py | XGBoost | `random_state=42` |
| evaluate_models.py | 로지스틱 회귀 (`liblinear`) | 무작위 없음 |
| evaluate_models.py, compare_ridge_lasso.py, sensitivity_nocode.py, group_models.py, group_select.py, compare_gap.py | bootstrap 재표본 | numpy `default_rng(42)` |
| evaluate_models.py | SHAP 계산용 표본 뽑기 | `random_state=42` |
| compare_gap.py | train/test·5-fold 나누기 | `random_state=42` |

**나누기 방식**: 같은 환자(`subject_id`)의 여러 입원은 train과 test 중 한쪽에만 들어가고, 감염 의심 비율이 양쪽에서 비슷하도록 나눴습니다 (`StratifiedGroupKFold`). 결측 채우기(MICE)는 **train으로만 학습**하고 test에는 적용만 했습니다.

## 7. 모델 설정

하이퍼파라미터 탐색은 하지 않고 아래 고정값을 썼습니다.

| 모델 | 설정 |
|---|---|
| 로지스틱 회귀 | 표준화 + `LogisticRegression(class_weight="balanced", solver="liblinear", max_iter=5000)` |
| 랜덤 포레스트 | `n_estimators=300, min_samples_leaf=5, class_weight="balanced"` |
| XGBoost | `n_estimators=300, max_depth=4, learning_rate=0.05, scale_pos_weight=비감염 수/감염 의심 수` |

- 클래스 불균형(감염 의심 28.9%)은 다운샘플링 없이 가중치(`class_weight`, `scale_pos_weight`)로 처리했습니다.
- 결측: train에서 결측이 70%를 넘는 검사는 뺐습니다(호중구). 단, 해석에 중요한 빌리루빈·젖산은 남겼습니다. 나머지는 MICE로 채우고, "측정 안 함" 여부를 0/1 변수로 따로 넣었습니다.
- 임계값 **0.431**은 test가 아니라 **train 교차검증 예측**에서 "재현율 75%"가 되도록 정한 값입니다.

## 8. 주요 결과 (test 6,455명: 감염 의심 1,916 / 비감염 4,539)

| 모델 | test AUROC (95% CI) | 교차검증 AUROC (95% CI) |
|---|---|---|
| 로지스틱 회귀 | 0.782 (0.769–0.794) | 0.780 (0.774–0.787) |
| 랜덤 포레스트 | 0.803 | 0.803 (0.799–0.808) |
| **XGBoost** | **0.810 (0.797–0.821)** | **0.813 (0.808–0.818)** |

XGBoost, 임계값 0.431 기준: 재현율 75.9%, 특이도 71.1%, 양성예측도 52.6% (놓친 환자 461명, 오경보 1,312건)

강건성 분석 요약:
- 로지스틱 회귀에 릿지·라쏘·엘라스틱넷 규제를 줘도 AUROC 0.782로 같음 → 과적합 문제 없음
- "감염 진단코드 없는 감염 의심 환자"를 빼거나 0으로 바꿔도 결론 같음 → 기존 정답 정의 유지
- 질환군마다 따로 모델을 만들어도 기존 모델 하나와 비슷함
- 직전 12시간을 가려도 AUROC 0.76 정도로 예측됨

## 9. 한계

- ICU 생체신호가 있는 입원만 분석해서(32,412건), **ICU 환자에게만** 적용할 수 있습니다.
- 예측 대상은 확진 감염이 아니라 **감염 의심**(배양검사 + 항생제)입니다.
- MIMIC-IV는 미국 한 병원(Beth Israel Deaconess Medical Center)의 자료입니다.

## 10. AI 사용

코드 작성과 정리, README 작성에 AI(Anthropic Claude)의 도움을 받았으며, 모든 코드는 팀이 직접 실행하고 결과를 확인했습니다.

## 참고 문헌

- Johnson AEW et al. MIMIC-IV, a freely accessible electronic health record dataset. *Scientific Data* 2023.
- Seymour CW et al. Assessment of Clinical Criteria for Sepsis (Sepsis-3). *JAMA* 2016.
