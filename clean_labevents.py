"""MIMIC-IV labevents 표에서 감염 관련 검사와 필요한 열만 남기고 새 CSV로 저장.

labevents는 매우 크므로 chunk 단위로 읽으면서 itemid 필터를 먼저 적용합니다.

사용법:
    python clean_labevents.py hosp/labevents.csv.gz hosp/d_labitems.csv.gz \
        hosp/admissions.csv.gz labevents_clean.csv
    # 선택 열까지 유지
    python clean_labevents.py ... --keep-ref-range --keep-priority
"""
import argparse

import pandas as pd

# 감염 예측에 쓸 열
KEEP = [
    "subject_id",
    "hadm_id",  # labevents에서는 결측이 많음 → admissions 구간으로 다시 채움
    "specimen_id",  # 같은 검체 결과 묶기 (혈액 가스 등)
    "itemid",
    "charttime",  # 검체 채취 시점
    "storetime",  # 결과 확인 가능 시점 → 누수 방지 기준
    "valuenum",
    "valueuom",
    "flag",  # abnormal / 결측(정상)
]

# 제거하는 열 (참고용):
#   labevent_id         행 번호, 의미 없음
#   order_provider_id   무작위 익명 ID
#   value               문자열 원본 (숫자는 valuenum에 있음)
#   comments            익명화된 자유 텍스트
#   ref_range_lower/upper, priority   기본 제거, 옵션으로 유지 가능

# 감염 관련 검사 (d_labitems에서 label 확인 필요)
INFECTION_ITEMIDS = {
    51301: "WBC",
    51300: "WBC",
    51256: "Neutrophils",
    51144: "Bands",
    50813: "Lactate",
    50889: "CRP",
    51265: "Platelet",
    50912: "Creatinine",
    50885: "Bilirubin",
    50882: "Bicarbonate",
}

TIME_COLS = ["charttime", "storetime"]


def find_procalcitonin(d_labitems):
    hit = d_labitems[d_labitems["label"].str.contains("procalcitonin", case=False, na=False)]
    return {int(i): "Procalcitonin" for i in hit["itemid"]}


def fill_hadm_id(lab, admissions_path):
    """hadm_id가 비어 있는 행을 charttime이 입원 구간에 들어가는 입원으로 채움."""
    adm = pd.read_csv(admissions_path, usecols=["subject_id", "hadm_id", "admittime", "dischtime"])
    adm["admittime"] = pd.to_datetime(adm["admittime"])
    adm["dischtime"] = pd.to_datetime(adm["dischtime"])

    missing = lab["hadm_id"].isna()
    print(f"hadm_id 결측: {missing.sum():,} / {len(lab):,}")
    if not missing.any():
        return lab

    m = lab[missing].drop(columns="hadm_id").reset_index()
    m = m.merge(adm, on="subject_id", how="inner")
    m = m[(m["charttime"] >= m["admittime"]) & (m["charttime"] <= m["dischtime"])]
    m = m.drop_duplicates(subset="index")  # 구간이 겹치면 첫 번째만
    lab.loc[m["index"], "hadm_id"] = m["hadm_id"].values
    print(f"hadm_id 채움: {len(m):,}, 여전히 결측(입원 밖 검사): {lab['hadm_id'].isna().sum():,}")
    return lab


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("labevents", help="labevents.csv(.gz) 경로")
    parser.add_argument("d_labitems", help="d_labitems.csv(.gz) 경로")
    parser.add_argument("admissions", help="admissions.csv(.gz) 경로 (hadm_id 결측 채우기용)")
    parser.add_argument("output", help="저장할 CSV 경로")
    parser.add_argument("--keep-ref-range", action="store_true", help="ref_range_lower/upper 유지")
    parser.add_argument("--keep-priority", action="store_true", help="priority 유지")
    parser.add_argument("--drop-outside-admission", action="store_true",
                        help="입원 구간 밖 검사(hadm_id 결측) 제거")
    parser.add_argument("--chunksize", type=int, default=5_000_000)
    args = parser.parse_args()

    keep = KEEP[:]
    if args.keep_ref_range:
        keep += ["ref_range_lower", "ref_range_upper"]
    if args.keep_priority:
        keep += ["priority"]

    # 1) itemid 확인
    d = pd.read_csv(args.d_labitems)
    items = {**INFECTION_ITEMIDS, **find_procalcitonin(d)}
    check = d[d["itemid"].isin(items)][["itemid", "label", "fluid", "category"]]
    print("사용할 검사 (label이 기대와 맞는지 확인하세요):")
    print(check.to_string(index=False))
    not_found = set(items) - set(check["itemid"])
    if not_found:
        print(f"d_labitems에 없는 itemid: {sorted(not_found)}")

    # 2) chunk 단위로 읽으며 필터
    parts = []
    total = 0
    for chunk in pd.read_csv(args.labevents, usecols=keep, chunksize=args.chunksize):
        total += len(chunk)
        parts.append(chunk[chunk["itemid"].isin(items)])
    lab = pd.concat(parts, ignore_index=True)
    print(f"원본 {total:,}행 → 감염 관련 검사 {len(lab):,}행")

    # 3) 시간 파싱, storetime 결측은 charttime으로 대체
    for c in TIME_COLS:
        lab[c] = pd.to_datetime(lab[c], errors="coerce")
    no_store = lab["storetime"].isna()
    print(f"storetime 결측 → charttime으로 대체: {no_store.sum():,}")
    lab.loc[no_store, "storetime"] = lab.loc[no_store, "charttime"]

    # 4) 숫자 결과 없는 행 제거
    no_val = lab["valuenum"].isna()
    print("valuenum 결측 (검사별):")
    print(lab[no_val]["itemid"].map(items).value_counts().to_string())
    lab = lab[~no_val]

    # 5) flag → 0/1
    lab["abnormal"] = (lab["flag"] == "abnormal").astype(int)
    lab = lab.drop(columns="flag")

    # 6) hadm_id 결측 채우기
    lab = fill_hadm_id(lab, args.admissions)
    if args.drop_outside_admission:
        lab = lab[lab["hadm_id"].notna()]
    lab["hadm_id"] = lab["hadm_id"].astype("Int64")

    # 7) 검사 이름, 단위 확인
    lab["lab_name"] = lab["itemid"].map(items)
    print("검사별 단위:")
    print(lab.groupby("lab_name")["valueuom"].unique().to_string())

    lab = lab.sort_values(["subject_id", "charttime"])
    lab.to_csv(args.output, index=False)
    print(f"저장: {args.output} ({lab.shape[0]:,}행 x {lab.shape[1]}열)")


if __name__ == "__main__":
    main()
