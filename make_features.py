"""모델 입력 변수 만들기: 예측 시점 직전 24시간 생체신호를 입원 1건 = 1행으로 요약.

순서
    1) 팀원 wide 표(chartevents_final.csv)를 입원별 window_start <= 시각 < t_pred 로 자름
    2) 혈압 합치기: SBP / DBP / MAP = 비침습 값 기본, 빈 칸만 동맥압 값으로 채움
    3) 입원별 요약: 최소(min)·최대(max)·평균(mean)·마지막 값(last). 측정된 값만으로 계산
       (시간 단위 빈 칸은 채우지 않음)
    4) 혈액검사(labevents_clean.csv, clean_labevents.py 결과)도 같은 창으로 잘라 같은 방식으로 요약
       누수 방지: 검체 채취 charttime >= 창 시작 이고 결과 확인 storetime < 자료 마감 시각 인 결과만 사용
       (자료 마감 시각에 아직 결과가 안 나온 검사는 쓰지 않음)

예측 시점 앞당기기 (교수님 피드백: '의료진이 검사를 결정하는 순간'을 맞히는 것 아닌지 확인)
    --gap-hours G --window-hours W 를 주면
        자료 마감 시각 = t_pred - G시간 (직전 G시간은 비워 둠, 아무 기록도 안 씀)
        생체신호 창   = [t_pred - G - W, t_pred - G)
        혈액검사 창   = [t_pred - G - lab_hours, t_pred - G), 결과 확인(storetime)도 t_pred - G 전
    기본값 G=0, W=24 는 예전과 똑같음 (cohort.csv 의 window_start = t_pred - 24h).
    예: 직전 12시간 비우고 그 앞 12시간(−24~−12h)만 →  --gap-hours 12 --window-hours 12
    창 안에 기록이 하나도 없는 입원도 행은 남기고(빈 칸), 몇 명인지 출력 + window_coverage.csv 에 저장
    5) 요약 후에도 남은 입원 단위 결측을 변수별로 출력
    이상치: 시간 단위 값 중 생리적으로 불가능한 값(VALID_RANGE 밖)은 요약 전에 결측 처리
            (끄려면 --no-range-filter). 혈액검사는 음수 값만 제거

나이·성별·입원 정보도 함께 붙여서 features.csv 하나로 저장합니다.
결측 채우기(중앙값)는 train/test를 나눈 뒤 impute_median()으로 하세요. 전체 데이터 중앙값을 쓰면
test 정보가 새어 들어갑니다.

입력:
    cohort.csv             build_cohort.py 결과 (hadm_id, label, t_pred, window_start, age, gender 또는 gender_male)
    chartevents_final.csv  팀원이 만든 1시간 간격 wide 표 (hadm_id, hour, Heart Rate, ...)
    admissions_clean.csv   admission_type, admission_location, (hour가 숫자일 때) admittime
    labevents_clean.csv    clean_labevents.py 결과 (hadm_id, charttime, storetime, valuenum, lab_name)
                           --labs 로 경로 지정. 파일이 없으면 혈액검사 없이 진행

`hour` 열이 날짜·시각이면 그대로 쓰고, 숫자면 admittime 기준 경과 시간으로 봅니다.

사용법 (PowerShell, 파일들이 있는 폴더에서):
    & C:\\Users\\USER\\anaconda3\\envs\\univ\\python.exe make_features.py
    & C:\\Users\\USER\\anaconda3\\envs\\univ\\python.exe make_features.py cohort.csv chartevents_final.csv admissions_clean.csv features.csv --labs labevents_clean.csv
    # 입력은 input 폴더에서 읽고 결과는 output 폴더에 저장
    & C:\\Users\\USER\\anaconda3\\envs\\univ\\python.exe make_features.py --in-dir input --out-dir output --lab-hours 72

출력:
    features.csv           hadm_id 1행: subject_id, hadm_id, label, age, gender_male, admission_type,
                           admission_location, <변수>_min/_max/_mean/_last (생체신호 + 혈액검사:
                           WBC, Neutrophils, Bands, Lactate, CRP, Platelet, Creatinine, Bilirubin,
                           Bicarbonate, Procalcitonin),
                           art_line (직전 24시간 동맥압 기록 여부, 교란 점검용이며 모델 입력은 선택)
    feature_missing.csv    변수별 입원 단위 결측 수·비율 (감염군/비감염군)
"""
import argparse
import os

import pandas as pd

RAW = {
    "Heart Rate": "HR",
    "Respiratory Rate": "RR",
    "Temperature": "Temp",
    "O2 saturation pulseoxymetry": "SpO2",
}
BP = {  # 합친 이름: (비침습, 동맥압)
    "SBP": ("Non Invasive Blood Pressure systolic", "Arterial Blood Pressure systolic"),
    "DBP": ("Non Invasive Blood Pressure diastolic", "Arterial Blood Pressure diastolic"),
    "MAP": ("Non Invasive Blood Pressure mean", "Arterial Blood Pressure mean"),
}
STATS = ["min", "max", "mean", "last"]
# 생리적으로 가능한 범위 (이 밖의 값은 기록 오류로 보고 결측 처리). 체온은 화씨→섭씨 변환 뒤 적용
VALID_RANGE = {
    "HR": (20, 300), "RR": (1, 80), "Temp": (25, 45), "SpO2": (50, 100),
    "SBP": (30, 300), "DBP": (10, 200), "MAP": (20, 250),
}


def load_window(vitals_path, cohort, adm, range_filter=True):
    header = pd.read_csv(vitals_path, nrows=0).columns
    wanted = list(RAW) + [c for pair in BP.values() for c in pair]
    cols = [c for c in wanted if c in header]
    missing = [c for c in wanted if c not in header]
    if missing:
        print(f"chartevents_final.csv에 없는 열 (무시): {missing}")
    win = cohort[["hadm_id", "cutoff", "window_start"]].merge(adm[["hadm_id", "admittime"]], on="hadm_id", how="left")

    parts = []
    print("생체신호 읽는 중 (200만 행씩, 파일이 커서 몇 분 걸림)...", flush=True)
    for i, chunk in enumerate(pd.read_csv(vitals_path, usecols=["hadm_id", "hour"] + cols, chunksize=2_000_000), 1):
        print(f"  생체신호 {i * 2}00만 행까지 처리", flush=True)
        chunk = chunk.merge(win, on="hadm_id")
        if chunk.empty:
            continue
        if pd.api.types.is_numeric_dtype(chunk["hour"]):
            chunk["time"] = chunk["admittime"] + pd.to_timedelta(chunk["hour"], unit="h")
        else:
            chunk["time"] = pd.to_datetime(chunk["hour"])
        ok = (chunk["time"] >= chunk["window_start"]) & (chunk["time"] < chunk["cutoff"])
        parts.append(chunk.loc[ok, ["hadm_id", "time"] + cols])
    if not parts:
        raise SystemExit("관찰 창 안에 들어오는 행이 없습니다. hadm_id·hour 형식을 확인해 주세요.")
    v = pd.concat(parts, ignore_index=True)

    # 동맥관 여부: 직전 24시간에 동맥압이 한 번이라도 기록됨 (중증도 대리 지표, 교란 점검용)
    art_cols = [art for _, art in BP.values() if art in v]
    v["art_line"] = v[art_cols].notna().any(axis=1).astype(int) if art_cols else 0

    if range_filter:
        # 혈압은 비침습·동맥압 각각에 먼저 적용 → 비침습 값이 오류면 동맥압으로 채워짐
        for name, (nibp, art) in BP.items():
            for c in (nibp, art):
                if c in v:
                    v[c] = drop_out_of_range(v[c], *VALID_RANGE[name], c)
    for name, (nibp, art) in BP.items():
        a = v[nibp] if nibp in v else pd.Series(float("nan"), index=v.index)
        b = v[art] if art in v else pd.Series(float("nan"), index=v.index)
        v[name] = a.fillna(b)
    v = v.rename(columns=RAW)
    if "Temp" in v:
        # 화씨로 기록된 값(대략 90~110)이 섞여 있으면 섭씨로 바꿈
        f = v["Temp"] > 50
        if f.any():
            print(f"체온 {int(f.sum()):,}개 값이 화씨로 보여 섭씨로 변환함")
            v.loc[f, "Temp"] = (v.loc[f, "Temp"] - 32) * 5 / 9
    if range_filter:
        for n in ["HR", "RR", "Temp", "SpO2"]:
            if n in v:
                v[n] = drop_out_of_range(v[n], *VALID_RANGE[n], n)
    names = [n for n in list(RAW.values()) + list(BP) if n in v]
    return v[["hadm_id", "time", "art_line"] + names].sort_values(["hadm_id", "time"]), names


def drop_out_of_range(s, lo, hi, label):
    """범위 밖 값을 결측으로 바꾸고 몇 개였는지 출력."""
    bad = s.notna() & ((s < lo) | (s > hi))
    if bad.any():
        print(f"  이상치 제거 {label}: {int(bad.sum()):,}개 ({bad.sum() / s.notna().sum():.2%}), 허용 {lo}~{hi}")
    return s.mask(bad)


def load_labs(lab_path, cohort, hours=24, exclude=(), chunksize=5_000_000):
    """혈액검사를 입원별 창(cutoff - hours <= charttime, storetime < cutoff)으로 잘라 long 표로 반환.
    cutoff = 자료 마감 시각 (t_pred - gap). cohort 에 cutoff 열이 없으면 t_pred 를 씀

    hours    혈액검사는 보통 하루 1번이라 24시간 창이면 빠지는 입원이 많음 → 48·72시간으로 늘릴 수 있음
             (창 시작은 입원 시각보다 앞서지 않게 자름)
    exclude  결측이 너무 많아 뺄 검사 이름 (예: CRP, Bands, Procalcitonin)
    """
    win = cohort[["hadm_id"]].copy()
    win["cutoff"] = cohort["cutoff"] if "cutoff" in cohort else cohort["t_pred"]
    win["lab_start"] = win["cutoff"] - pd.Timedelta(hours=hours)
    if "admittime" in cohort:
        win["lab_start"] = win[["lab_start"]].join(cohort["admittime"]).max(axis=1)
    parts = []
    print("혈액검사 읽는 중 (500만 행씩, 파일이 커서 몇 분 걸림)...", flush=True)
    for i, chunk in enumerate(pd.read_csv(lab_path, usecols=["hadm_id", "charttime", "storetime", "valuenum", "lab_name"],
                             chunksize=chunksize), 1):
        print(f"  혈액검사 {i * chunksize // 10_000:,}만 행까지 처리", flush=True)
        chunk = chunk[~chunk["lab_name"].isin(exclude)].dropna(subset=["hadm_id", "valuenum"])
        chunk = chunk[chunk["valuenum"] >= 0]  # 음수 검사값은 기록 오류
        chunk["hadm_id"] = chunk["hadm_id"].astype("int64")
        chunk = chunk.merge(win, on="hadm_id")
        if chunk.empty:
            continue
        chunk["charttime"] = pd.to_datetime(chunk["charttime"], errors="coerce")
        chunk["storetime"] = pd.to_datetime(chunk["storetime"], errors="coerce").fillna(chunk["charttime"])
        ok = ((chunk["charttime"] >= chunk["lab_start"]) & (chunk["charttime"] < chunk["cutoff"])
              & (chunk["storetime"] < chunk["cutoff"]))
        parts.append(chunk.loc[ok, ["hadm_id", "charttime", "lab_name", "valuenum"]])
    if not parts:
        print(f"경고: 창({hours}시간) 안에 결과가 나온 혈액검사가 없습니다. hadm_id·시각 형식을 확인해 주세요.")
        return pd.DataFrame(columns=["hadm_id"]), []
    lab = pd.concat(parts, ignore_index=True).sort_values(["hadm_id", "charttime"])
    # 같은 시각에 같은 검사가 여러 번이면(예: WBC 51300·51301) 평균
    lab = lab.groupby(["hadm_id", "charttime", "lab_name"], as_index=False)["valuenum"].mean()
    wide = lab.pivot(index=["hadm_id", "charttime"], columns="lab_name", values="valuenum").reset_index()
    wide.columns.name = None
    names = sorted(c for c in wide.columns if c not in ("hadm_id", "charttime"))
    print(f"혈액검사: 자료 마감 시각 전 {hours}시간, 제외 {list(exclude)}")
    print(f"혈액검사 {len(lab):,}건 사용 (검사 {len(names)}종: {', '.join(names)})")
    return wide.rename(columns={"charttime": "time"}), names


def summarize(v, names):
    g = v.groupby("hadm_id")[names]
    # last는 pandas가 결측을 건너뛰고 마지막으로 측정된 값을 줌
    agg = g.agg(STATS)
    agg.columns = [f"{n}_{s}" for n, s in agg.columns]
    if "art_line" in v:
        agg["art_line"] = v.groupby("hadm_id")["art_line"].max()
    return agg.reset_index()


def impute_median(train, test, cols, cat_cols=()):
    """train 기준으로 train/test 결측 채우기. 모델링 코드에서 train/test를 나눈 뒤 사용.

    cols      숫자 열 → train 중앙값
    cat_cols  범주 열 → train 최빈값
    생체신호(HR_min, HR_max, ...)는 24시간 동안 안 재면 네 요약값이 같이 비므로
    <생체신호>_missing(1/0) 열을 생체신호마다 하나만 추가함 (예: Temp_missing).
    """
    train, test = train.copy(), test.copy()
    vitals = sorted({c.rsplit("_", 1)[0] for c in cols
                     if "_" in c and c.rsplit("_", 1)[1] in STATS})
    for d in (train, test):  # 채우기 전에 표시 열부터 만듦
        for n in vitals:
            d[f"{n}_missing"] = d[f"{n}_mean"].isna().astype(int)
    med = train[list(cols)].median()
    mode = {c: train[c].mode().iloc[0] for c in cat_cols}
    for d in (train, test):
        d[list(cols)] = d[list(cols)].fillna(med)
        for c in cat_cols:
            d[c] = d[c].fillna(mode[c])
    return train, test


# 정상값 대체용: 성인 참고범위의 가운데 값 (24시간 안에 안 쟀으면 '정상이었을 것'으로 봄)
# 단위는 MIMIC-IV 기준 (WBC·Platelet K/uL, Neutrophils/Bands %, Creatinine·Bilirubin mg/dL,
# Bicarbonate mEq/L, Lactate mmol/L, CRP mg/L, Procalcitonin ng/mL)
NORMAL = {
    "HR": 80, "RR": 16, "Temp": 37.0, "SpO2": 97, "SBP": 120, "DBP": 70, "MAP": 87,
    "WBC": 7.5, "Neutrophils": 60, "Bands": 0, "Platelet": 250, "Creatinine": 0.9,
    "Bilirubin": 0.6, "Bicarbonate": 24, "Lactate": 1.0, "CRP": 1.0, "Procalcitonin": 0.05,
}


def impute_normal(train, test, cols, cat_cols=()):
    """impute_median과 같지만, 생체신호·혈액검사 결측을 '정상값'(NORMAL)으로 채움.

    - <변수>_missing(1/0) 열은 똑같이 만듦 → 모델은 '안 잰 환자'를 따로 구분 가능
    - NORMAL에 없는 숫자 열(나이 등)만 train 중앙값, 범주 열은 train 최빈값
    - 정상값은 데이터에서 계산하지 않는 고정값이라 누수 없음
    """
    train, test = train.copy(), test.copy()
    names = sorted({c.rsplit("_", 1)[0] for c in cols
                    if "_" in c and c.rsplit("_", 1)[1] in STATS})
    for d in (train, test):
        for n in names:
            d[f"{n}_missing"] = d[f"{n}_mean"].isna().astype(int)
    fill, fallback = {}, []
    for c in cols:
        base = c.rsplit("_", 1)[0] if "_" in c and c.rsplit("_", 1)[1] in STATS else None
        if base in NORMAL:
            fill[c] = NORMAL[base]
        else:
            fill[c] = train[c].median()
            if train[c].isna().any():
                fallback.append(c)
    mode = {c: train[c].mode().iloc[0] for c in cat_cols}
    for d in (train, test):
        d[list(cols)] = d[list(cols)].fillna(fill)
        for c in cat_cols:
            d[c] = d[c].fillna(mode[c])
    if fallback:
        print("정상값이 없어 train 중앙값으로 채운 열:", fallback)
    return train, test



def impute_mice(train, test, cols, cat_cols=(), seed=42, max_iter=10):
    """다른 변수들을 보고 결측을 추정해서 채움 (MICE, sklearn IterativeImputer).

    - 비슷한 환자들의 분포에서 무작위로 뽑아 채움 (sample_posterior=True)
      → 중앙값처럼 한 숫자에 몰리지 않고, 분포 모양이 유지됨
    - train으로만 학습(fit)하고 test에는 적용(transform)만 → 누수 없음. label은 쓰지 않음
    - 채운 값은 train에서 관측된 최소~최대 범위로 자름 (음수 빌리루빈 같은 값 방지)
    - <변수>_missing(1/0) 열은 다른 방법과 똑같이 만듦
    """
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    train, test = train.copy(), test.copy()
    cols = list(cols)
    names = sorted({c.rsplit("_", 1)[0] for c in cols
                    if "_" in c and c.rsplit("_", 1)[1] in STATS})
    for d in (train, test):
        for n in names:
            d[f"{n}_missing"] = d[f"{n}_mean"].isna().astype(int)
    empty = [c for c in cols if train[c].isna().all()]
    if empty:
        print("train에 값이 하나도 없어 채우지 않는 열:", empty)
        cols = [c for c in cols if c not in empty]
    lo, hi = train[cols].min().values, train[cols].max().values
    imp = IterativeImputer(sample_posterior=True, max_iter=max_iter, random_state=seed,
                           min_value=lo, max_value=hi)
    print(f"MICE 채우기 중 ({len(cols)}개 열, 최대 {max_iter}회 반복)...")
    train[cols] = imp.fit_transform(train[cols])
    test[cols] = imp.transform(test[cols])
    mode = {c: train[c].mode().iloc[0] for c in cat_cols}
    for d in (train, test):
        for c in cat_cols:
            d[c] = d[c].fillna(mode[c])
    return train, test


def drop_high_missing(train, test, cols, thr=0.7, keep=()):
    """train에서 결측 비율이 thr를 넘는 검사는 min/max/mean/last 열을 모두 뺌.
    keep에 든 검사(해석에 중요한 변수)는 결측이 많아도 남김. 남긴/뺀 목록을 출력."""
    names = sorted({c.rsplit("_", 1)[0] for c in cols
                    if "_" in c and c.rsplit("_", 1)[1] in STATS})
    rate = {n: train[f"{n}_mean"].isna().mean() for n in names}
    drop = [n for n in names if rate[n] > thr and n not in keep]
    kept = [n for n in names if rate[n] > thr and n in keep]
    for n in drop:
        print(f"  제거: {n} (결측 {rate[n]:.1%})")
    for n in kept:
        print(f"  결측 {rate[n]:.1%}지만 유지(keep): {n}")
    drop_cols = [f"{n}_{s}" for n in drop for s in STATS if f"{n}_{s}" in train]
    return (train.drop(columns=drop_cols), test.drop(columns=drop_cols),
            [c for c in cols if c not in drop_cols])

def main():
    p = argparse.ArgumentParser()
    p.add_argument("cohort", nargs="?", default="cohort.csv")
    p.add_argument("vitals", nargs="?", default="chartevents_final.csv")
    p.add_argument("admissions", nargs="?", default="admissions_clean.csv")
    p.add_argument("output", nargs="?", default="features.csv")
    p.add_argument("--labs", default="labevents_clean.csv", help="clean_labevents.py 결과 경로")
    p.add_argument("--no-labs", action="store_true", help="혈액검사 없이 생체신호만 (예전 방식)")
    p.add_argument("--in-dir", default=".", help="입력 CSV가 있는 폴더 (예: input)")
    p.add_argument("--out-dir", default=".", help="결과를 저장할 폴더 (예: output, 없으면 만듦)")
    p.add_argument("--lab-hours", type=int, default=24, help="혈액검사 관찰 시간 (기본 24, 예: 72)")
    p.add_argument("--lab-exclude", default="CRP,Bands,Procalcitonin",
                   help="뺄 검사, 쉼표로 구분 (기본: 결측 95%% 넘는 CRP,Bands,Procalcitonin). 빼지 않으려면 \"\"")
    p.add_argument("--no-range-filter", action="store_true", help="생체신호 생리적 범위 밖 값 제거를 끔 (예전 방식)")
    p.add_argument("--gap-hours", type=float, default=0,
                   help="예측 시점 직전 몇 시간을 비울지 (기본 0 = 예전 방식). 예: 12")
    p.add_argument("--window-hours", type=float, default=24,
                   help="생체신호 관찰 시간 (기본 24). 공백 앞쪽으로 이만큼. 예: 12 → −24~−12h")
    a = p.parse_args()

    for k in ("cohort", "vitals", "admissions", "labs"):
        setattr(a, k, os.path.join(a.in_dir, getattr(a, k)))
    os.makedirs(a.out_dir, exist_ok=True)
    a.output = os.path.join(a.out_dir, a.output)
    miss_path = os.path.join(a.out_dir, "feature_missing.csv")
    cov_path = os.path.join(a.out_dir, "window_coverage.csv")

    cohort = pd.read_csv(a.cohort, parse_dates=["t_pred", "window_start"])
    # 자료 마감 시각과 관찰 창 시작 (gap 0, window 24 이면 cohort.csv 의 window_start 와 같음)
    cohort["cutoff"] = cohort["t_pred"] - pd.Timedelta(hours=a.gap_hours)
    cohort["window_start"] = cohort["cutoff"] - pd.Timedelta(hours=a.window_hours)
    g, w = a.gap_hours, a.window_hours
    print(f"관찰 창: 생체신호 예측 시점 −{g + w:g}h ~ −{g:g}h, 혈액검사 −{g + a.lab_hours:g}h ~ −{g:g}h "
          f"(직전 {g:g}시간은 비움)")
    adm = pd.read_csv(a.admissions, usecols=lambda c: c in {
        "hadm_id", "admittime", "admission_type", "admission_location"}, parse_dates=["admittime"])

    v, names = load_window(a.vitals, cohort, adm, range_filter=not a.no_range_filter)
    feat = summarize(v, names)
    # 창 안에 생체신호가 하나라도 있는 시간 수 (입원별)
    has_vital = v[names].notna().any(axis=1)
    n_vh = v.loc[has_vital].assign(h=lambda d: d["time"].dt.floor("h")).groupby("hadm_id")["h"].nunique()
    n_lab = pd.Series(dtype=float)

    lab_names = []
    if a.no_labs:
        print("--no-labs: 혈액검사 제외")
    elif not os.path.exists(a.labs):
        print(f"경고: {a.labs} 가 없어 혈액검사 없이 진행합니다. clean_labevents.py를 먼저 실행하세요.")
    else:
        exclude = [x.strip() for x in a.lab_exclude.split(",") if x.strip()]
        lab_cohort = cohort.merge(adm[["hadm_id", "admittime"]], on="hadm_id", how="left")
        lab, lab_names = load_labs(a.labs, lab_cohort, a.lab_hours, exclude)
        if lab_names:
            feat = feat.merge(summarize(lab, lab_names), on="hadm_id", how="outer")
            n_lab = lab.groupby("hadm_id")[lab_names].count().sum(axis=1)
    names = names + lab_names

    base = cohort[["subject_id", "hadm_id", "label", "age"]].copy()
    if "gender_male" in cohort:  # 이미 인코딩된 cohort.csv
        base["gender_male"] = cohort["gender_male"].astype(int)
    else:
        base["gender_male"] = (cohort["gender"] == "M").astype(int)
    base = base.merge(adm.drop(columns="admittime"), on="hadm_id", how="left")
    out = base.merge(feat, on="hadm_id", how="left")  # 코호트 전원 유지 (요약값 없는 입원은 빈 칸)
    out.to_csv(a.output, index=False)

    # 창 안 자료가 얼마나 있나 (공백을 두면 자료가 없는 환자가 생김 → 숫자로 보고)
    cov = cohort[["hadm_id", "label"]].copy()
    if "hours_since_admit" in cohort:
        cov["hours_since_admit"] = cohort["hours_since_admit"]
    cov["n_vital_hours"] = cov["hadm_id"].map(n_vh).fillna(0).astype(int)
    cov["n_lab_results"] = cov["hadm_id"].map(n_lab).fillna(0).astype(int)
    cov["gap_hours"], cov["window_hours"] = a.gap_hours, a.window_hours
    cov.to_csv(cov_path, index=False)
    print(f"\n관찰 창 자료 유무 → {cov_path}")
    for lab_, nm in [(1, "감염 의심"), (0, "비감염")]:
        c = cov[cov["label"] == lab_]
        nv, nl = (c["n_vital_hours"] == 0).sum(), (c["n_lab_results"] == 0).sum()
        both = ((c["n_vital_hours"] == 0) & (c["n_lab_results"] == 0)).sum()
        print(f"  {nm} {len(c):,}명: 생체신호 없음 {nv:,} ({nv / len(c):.1%}), 혈액검사 없음 {nl:,} "
              f"({nl / len(c):.1%}), 둘 다 없음 {both:,}")
    if "hours_since_admit" in cov:
        nov = cov["n_vital_hours"] == 0
        print("  생체신호 없는 입원의 '입원 → 예측 시점' 시간(h) 중앙값:",
              round(cov.loc[nov, "hours_since_admit"].median(), 1) if nov.any() else "-",
              "/ 있는 입원:", round(cov.loc[~nov, "hours_since_admit"].median(), 1))
    print("  창 안 생체신호 시간 수 (군별):")
    print(cov.groupby("label")["n_vital_hours"].describe().round(1).to_string())

    # 입원 단위 결측: 변수별로 24시간 동안 한 번도 측정되지 않은 입원
    rows = []
    for n in names:
        miss = out[f"{n}_mean"].isna()
        rows.append({"변수": n, "결측 입원 수": int(miss.sum()), "결측 비율(%)": round(miss.mean() * 100, 2),
                     "감염군 결측(%)": round(miss[out["label"] == 1].mean() * 100, 2),
                     "비감염군 결측(%)": round(miss[out["label"] == 0].mean() * 100, 2)})
    miss = pd.DataFrame(rows)
    miss.to_csv(miss_path, index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    print(f"\n저장: {a.output} ({len(out):,}행, 열 {out.shape[1]}개)")
    print(f"\n입원 단위 결측 (관찰 창 동안 한 번도 측정 안 됨) → {miss_path}")
    print(miss.to_string(index=False))
    print("\n요약값 분포 (평균 기준):")
    print(out[[f"{n}_mean" for n in names]].describe().round(1).T.to_string())


if __name__ == "__main__":
    main()
