"""모델링 준비: features.csv를 train/test로 나누고 결측 채운 뒤 저장.

- 나누는 비율: train 80% / test 20%, 감염 비율(label)을 두 쪽에 비슷하게 맞춤
- 같은 환자(subject_id)의 여러 입원은 한쪽에만 들어가게 나눔 (재입원 환자가 양쪽에 있으면 test 정보가 샘)
- validation은 따로 떼지 않고, 하이퍼파라미터 조정은 train 안에서 5-fold 교차검증으로 함
  (folds 열: train 행마다 0~4 fold 번호, 같은 환자는 같은 fold)
- test는 마지막 성능 확인에 한 번만 사용

make_features.py와 같은 폴더에 두고 실행합니다 (impute_median을 거기서 가져옴).

사용법 (PowerShell):
    & C:\\Users\\USER\\anaconda3\\envs\\univ\\python.exe train_model.py

    # make_features.py를 --out-dir output으로 돌렸으면
    & C:\\Users\\USER\\anaconda3\\envs\\univ\\python.exe train_model.py --in-dir output --out-dir output

    # 결측을 중앙값 대신 정상값으로 (→ train_imputed_normal.csv / test_imputed_normal.csv)
    & C:\\Users\\USER\\anaconda3\\envs\\univ\\python.exe train_model.py --impute normal

    # MICE(다른 변수로 추정해 채우기) + 결측 70% 넘는 검사 제거, 빌리루빈·젖산은 유지
    # (→ train_imputed_mice.csv / test_imputed_mice.csv)
    & C:\\Users\\USER\\anaconda3\\envs\\univ\\python.exe train_model.py --impute mice

출력:
    train_imputed.csv   결측 채운 train (fold 열 포함)
    test_imputed.csv    결측 채운 test
"""
import argparse
import os

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from make_features import impute_median, impute_normal, impute_mice, drop_high_missing

p = argparse.ArgumentParser()
p.add_argument("--in-dir", default=".", help="features.csv가 있는 폴더")
p.add_argument("--out-dir", default=".", help="train/test를 저장할 폴더 (없으면 만듦)")
p.add_argument("--impute", choices=["median", "normal", "mice"], default="median",
               help="결측 채우기: median = train 중앙값(예전), normal = 임상 정상값 (make_features.NORMAL), "
                    "mice = 다른 변수로 추정해 분포에서 뽑아 채움")
p.add_argument("--drop-missing", type=float, default=None,
               help="train 결측 비율이 이 값을 넘는 검사는 제거 (mice 기본 0.7, 다른 방법은 기본 제거 안 함)")
p.add_argument("--keep", default="Bilirubin,Lactate",
               help="결측이 많아도 남길 검사 (쉼표로 구분, 기본: 오즈비 해석에 쓰는 빌리루빈·젖산)")
a = p.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
suffix = {"median": "", "normal": "_normal", "mice": "_mice"}[a.impute]
if a.drop_missing is None and a.impute == "mice":
    a.drop_missing = 0.7
train_path = os.path.join(a.out_dir, f"train_imputed{suffix}.csv")
test_path = os.path.join(a.out_dir, f"test_imputed{suffix}.csv")

df = pd.read_csv(os.path.join(a.in_dir, "features.csv"))

# 5등분 중 1개를 test로 → 80:20
outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, test_idx = next(outer.split(df, df["label"], groups=df["subject_id"]))
train, test = df.iloc[train_idx].copy(), df.iloc[test_idx].copy()

# train 안 5-fold (교차검증용)
inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train["fold"] = -1
for k, (_, va) in enumerate(inner.split(train, train["label"], groups=train["subject_id"])):
    train.iloc[va, train.columns.get_loc("fold")] = k

cat_cols = [c for c in ["admission_type", "admission_location"] if c in df]
num_cols = [c for c in df.columns if c not in ["subject_id", "hadm_id", "label", "fold"] + cat_cols]

# 반드시 나눈 뒤에 채움 (train 중앙값/최빈값만 사용)
# 교차검증에서 더 엄격하게 하려면 fold마다 다시 채워도 되지만, 결측이 5% 미만이라 차이는 작음
if a.drop_missing is not None:
    print(f"결측 {a.drop_missing:.0%} 넘는 검사 제거 (유지: {a.keep})")
    keep = [k.strip() for k in a.keep.split(",") if k.strip()]
    train, test, num_cols = drop_high_missing(train, test, num_cols, a.drop_missing, keep)
impute = {"median": impute_median, "normal": impute_normal, "mice": impute_mice}[a.impute]
train, test = impute(train, test, num_cols, cat_cols)
print("결측 채우기:", {"median": "train 중앙값", "normal": "임상 정상값", "mice": "MICE (다른 변수로 추정)"}[a.impute])

train.to_csv(train_path, index=False)
test.to_csv(test_path, index=False)

print(f"train {len(train):,}행 (감염 {train['label'].mean():.1%}), test {len(test):,}행 (감염 {test['label'].mean():.1%})")
print("train·test에 같이 있는 환자 수:", len(set(train["subject_id"]) & set(test["subject_id"])))
print("남은 결측:", int(train.isna().sum().sum()), "/", int(test.isna().sum().sum()))
print("추가된 결측 표시 열:", [c for c in train.columns if c.endswith("_missing")])
print(f"저장: {train_path}, {test_path}")
