"""최종 분석 코호트 만들기 + 코호트 흐름도에 넣을 단계별 인원 출력.

코호트는 make_prediction_time.py 결과(prediction_time.csv, 입원 1건 = 1행)에서 시작합니다.
그 파일에 이미 "감염 의심 짝 찾기 → 입원 2시간 안 제외 → 비감염군 기준 시점" 단계가 반영되어 있어서,
여기서는 남은 조건만 차례로 적용합니다.

    1) 성인(입원 당시 18세 이상)                patients_clean.csv
    2) 예측 시점 직전 24시간에 생체신호가 있음     팀원 wide 표 (chartevents, ICU 기록만 있음)

입력:
    admissions_clean.csv   clean_admissions.py 결과 (admittime, 입원 당시 나이 계산용)
    patients_clean.csv     clean_patients_micro.py 결과 (gender, anchor_age, anchor_year)
    prediction_time.csv    make_prediction_time.py 결과
    vitals_wide.csv        팀원이 만든 1시간 간격 wide 표 (subject_id, hadm_id, stay_id, hour, Heart Rate, ...)

`hour` 열이 날짜·시각이면 그대로 쓰고, 숫자면 admittime 기준 경과 시간으로 봅니다.

사용법 (PowerShell):
    python build_cohort.py admissions_clean.csv patients_clean.csv prediction_time.csv vitals_wide.csv cohort.csv
    # 직전 24시간 중 생체신호가 있는 시간이 최소 6시간은 되어야 남기려면
    python build_cohort.py ... cohort.csv --min-vital-hours 6

출력:
    cohort.csv               최종 코호트 (hadm_id 1행): subject_id, hadm_id, label, t_pred, window_start,
                             hours_since_admit, age, gender, n_vital_hours
    cohort_flow_counts.csv   단계별 남은 입원 수 (감염군/비감염군) → 흐름도에 그대로 옮기면 됨
"""
import argparse

import pandas as pd

VITAL_COLS = [
    "Heart Rate", "Respiratory Rate", "Temperature", "O2 saturation pulseoxymetry",
    "Non Invasive Blood Pressure systolic", "Non Invasive Blood Pressure diastolic",
    "Non Invasive Blood Pressure mean", "Arterial Blood Pressure systolic",
    "Arterial Blood Pressure diastolic", "Arterial Blood Pressure mean",
]


def count(df, step, reason=""):
    n1 = int((df["label"] == 1).sum())
    return {"단계": step, "남은 입원": len(df), "감염군": n1, "비감염군": len(df) - n1, "뺀 이유": reason}


def vital_hours(vitals_path, cohort, adm, min_hours):
    """입원별로 window_start <= 시각 < t_pred 안에 생체신호가 하나라도 있는 시간 수를 셈."""
    header = pd.read_csv(vitals_path, nrows=0).columns
    cols = [c for c in VITAL_COLS if c in header]
    missing = [c for c in VITAL_COLS if c not in header]
    if missing:
        print(f"wide 표에 없는 생체신호 열 (무시): {missing}")
    win = cohort[["hadm_id", "t_pred", "window_start"]].merge(adm[["hadm_id", "admittime"]], on="hadm_id")

    counts = []
    for chunk in pd.read_csv(vitals_path, usecols=["hadm_id", "hour"] + cols, chunksize=2_000_000):
        chunk = chunk.merge(win, on="hadm_id")
        if chunk.empty:
            continue
        if pd.api.types.is_numeric_dtype(chunk["hour"]):
            chunk["time"] = chunk["admittime"] + pd.to_timedelta(chunk["hour"], unit="h")
        else:
            chunk["time"] = pd.to_datetime(chunk["hour"])
        ok = ((chunk["time"] >= chunk["window_start"]) & (chunk["time"] < chunk["t_pred"])
              & chunk[cols].notna().any(axis=1))
        counts.append(chunk.loc[ok, ["hadm_id", "time"]])
    if not counts:
        return pd.Series(0, index=cohort["hadm_id"], name="n_vital_hours")
    rows = pd.concat(counts).drop_duplicates()
    n = rows.groupby("hadm_id").size().rename("n_vital_hours")
    return n.reindex(cohort["hadm_id"], fill_value=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("admissions", help="admission_clean.csv")
    p.add_argument("patients", help="patients_clean.csv")
    p.add_argument("prediction_time", help="prediction_time.csv")
    p.add_argument("vitals", help="chartevents_final.csv")
    p.add_argument("output", help="cohort.csv")
    p.add_argument("--min-age", type=int, default=18)
    p.add_argument("--min-vital-hours", type=int, default=1,
                   help="직전 24시간 중 생체신호가 있어야 하는 최소 시간 수 (기본 1)")
    a = p.parse_args()

    adm = pd.read_csv(a.admissions, usecols=["subject_id", "hadm_id", "admittime"], parse_dates=["admittime"])
    pat = pd.read_csv(a.patients, usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    pat = pat.drop_duplicates(subset="subject_id")
    pred = pd.read_csv(a.prediction_time, parse_dates=["t_pred", "window_start"])

    flow = [{"단계": "정제 후 입원 (admissions_clean)", "남은 입원": len(adm), "감염군": None,
             "비감염군": None, "뺀 이유": "중복 hadm_id, 퇴원 < 입원"}]
    df = pred.copy()
    flow.append(count(df, "예측 시점 확정 (prediction_time)",
                      "입원 2시간 안 감염 의심, 기준 시점 없음 (make_prediction_time.py 출력 참고)"))

    # 1) 성인
    df = df.merge(adm[["hadm_id", "admittime"]], on="hadm_id").merge(pat, on="subject_id", how="left")
    df["age"] = df["anchor_age"] + (df["admittime"].dt.year - df["anchor_year"])
    no_pat = df["age"].isna()
    df = df[~no_pat & (df["age"] >= a.min_age)]
    flow.append(count(df, f"{a.min_age}세 이상", f"patients 정보 없음 {int(no_pat.sum()):,}건 포함"))

    # 2) 직전 24시간 생체신호
    n = vital_hours(a.vitals, df, adm, a.min_vital_hours)
    df = df.merge(n.reset_index(), on="hadm_id", how="left")
    df["n_vital_hours"] = df["n_vital_hours"].fillna(0).astype(int)
    df = df[df["n_vital_hours"] >= a.min_vital_hours]
    flow.append(count(df, f"직전 24시간 생체신호 {a.min_vital_hours}시간 이상",
                      "그 시간에 ICU에 없어서 chartevents 기록이 없음"))

    out = df[["subject_id", "hadm_id", "label", "t_pred", "window_start", "hours_since_admit",
              "age", "gender", "n_vital_hours"]].sort_values(["subject_id", "hadm_id"])
    out.to_csv(a.output, index=False)

    flow = pd.DataFrame(flow)
    prev = flow["남은 입원"].shift()
    flow.insert(2, "뺀 입원", (prev - flow["남은 입원"]).astype("Int64"))
    flow.to_csv("cohort_flow_counts.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    print("\n코호트 흐름 (cohort_flow_counts.csv):")
    print(flow.to_string(index=False))
    n1 = int(out["label"].sum())
    print(f"\n저장: {a.output} ({len(out):,}행) 감염군 {n1:,} ({n1 / max(len(out), 1):.1%}), "
          f"비감염군 {len(out) - n1:,}")
    print("직전 24시간 생체신호 있는 시간 수 (군별):")
    print(out.groupby("label")["n_vital_hours"].describe().round(1).to_string())


if __name__ == "__main__":
    main()
