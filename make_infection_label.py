"""MIMIC-IV 진단 코드(diagnoses_icd + d_icd_diagnoses)로 입원(hadm_id)별 감염/패혈증 라벨 생성.

진단 코드는 퇴원 시 청구용으로 붙는 정보이므로 라벨로만 쓰고 모델 입력 feature로는 쓰지 마세요.

사용법 (PowerShell, MIMIC 폴더에서 실행. 경로 3개는 꼭 다 적어야 합니다):
    python make_infection_label.py hosp/diagnoses_icd.csv.gz hosp/d_icd_diagnoses.csv.gz infection_label.csv
    # 진단이 하나도 없는 입원까지 0으로 포함하려면
    python make_infection_label.py hosp/diagnoses_icd.csv.gz hosp/d_icd_diagnoses.csv.gz infection_label.csv --admissions hosp/admissions.csv.gz

출력:
    infection_label.csv         hadm_id별 subject_id, sepsis(0/1), infection(0/1), 감염 코드 수,
                                질환군별 0/1 (grp_pneumonia, grp_uti, grp_skin, grp_other),
                                infection_group (진단 순서상 가장 앞선 감염 코드의 질환군 하나)
    infection_label_codes.csv   라벨에 쓴 ICD 코드 목록 (코드, 판, 이름, 선택 근거) → 꼭 눈으로 확인
"""
import argparse
from pathlib import Path

import pandas as pd

# 코드 접두어 (MIMIC은 점 없이 저장: 995.91 → 99591)
SEPSIS_PREFIX = {
    9: ["038", "99591", "99592", "78552"],  # 패혈증, 중증 패혈증, 패혈성 쇼크
    10: ["A40", "A41", "R652", "A021", "A227", "A267", "A327", "A427", "B377"],
}

# 패혈증 외 감염 (sepsis 코드도 infection에 포함됨)
INFECTION_PREFIX = {
    9: [
        "480", "481", "482", "483", "484", "485", "486",  # 폐렴
        "5990", "590",  # 요로감염, 신우신염
        "681", "682",  # 봉와직염
        "320", "321", "322",  # 수막염
        "421",  # 감염성 심내막염
        "567",  # 복막염
        "730",  # 골수염
        "00845",  # C. difficile
        "99859", "99931", "99932", "99933", "99662", "99664",  # 시술/카테터 관련 감염
    ],
    10: [
        "J12", "J13", "J14", "J15", "J16", "J17", "J18",  # 폐렴
        "N390", "N10",  # 요로감염, 신우신염
        "L03",  # 봉와직염
        "G00", "G01", "G02", "G03",  # 수막염
        "I33",  # 감염성 심내막염
        "K65",  # 복막염
        "M86",  # 골수염
        "A047",  # C. difficile
        "T814", "T802", "T827", "T8351", "T8571",  # 시술/카테터 관련 감염
    ],
}

# 질환군 (감염 의심군을 질환별로 나눠 하위 분석할 때 사용). 위 INFECTION_PREFIX와 같은 코드
GROUP_PREFIX = {
    "pneumonia": {9: ["480", "481", "482", "483", "484", "485", "486"],
                  10: ["J12", "J13", "J14", "J15", "J16", "J17", "J18"]},
    "uti": {9: ["5990", "590"], 10: ["N390", "N10"]},
    "skin": {9: ["681", "682"], 10: ["L03"]},
    "other": {9: ["320", "321", "322", "421", "567", "730", "00845",
                  "99859", "99931", "99932", "99933", "99662", "99664"],
              10: ["G00", "G01", "G02", "G03", "I33", "K65", "M86", "A047",
                   "T814", "T802", "T827", "T8351", "T8571"]},
}

# long_title 키워드로 접두어 목록을 보완
KEYWORDS = r"sepsis|septic|septicemia|bacteremia|infection|infectious|pneumonia|abscess|cellulitis"
# 감염이 '지금 있다'는 뜻이 아닌 코드 제외
EXCLUDE_WORDS = (
    r"history of|screening|contact with|exposure to|carrier|vaccin|"
    r"without (?:mention of )?infection|noninfectious|non-infectious|sequelae|late effect"
)


def starts_with_any(codes, prefixes):
    return codes.str.startswith(tuple(prefixes)) if prefixes else pd.Series(False, index=codes.index)


def build_code_table(d):
    """d_icd_diagnoses에 sepsis / infection 여부와 선택 근거(source)를 붙임."""
    d = d.copy()
    d["sepsis"] = False
    d["infection_prefix"] = False
    for ver in (9, 10):
        v = d["icd_version"] == ver
        d.loc[v, "sepsis"] = starts_with_any(d.loc[v, "icd_code"], SEPSIS_PREFIX[ver])
        d.loc[v, "infection_prefix"] = starts_with_any(d.loc[v, "icd_code"], INFECTION_PREFIX[ver])

    title = d["long_title"].fillna("")
    excluded = title.str.contains(EXCLUDE_WORDS, case=False, regex=True)
    # ICD-9 V코드, ICD-10 Z코드는 상태/이력 코드라 키워드 검색에서 제외
    status_code = ((d["icd_version"] == 9) & d["icd_code"].str.startswith("V")) | (
        (d["icd_version"] == 10) & d["icd_code"].str.startswith("Z")
    )
    keyword = title.str.contains(KEYWORDS, case=False, regex=True) & ~excluded & ~status_code

    d["infection"] = d["sepsis"] | d["infection_prefix"] | keyword
    d["source"] = ""
    d.loc[keyword, "source"] = "keyword"
    d.loc[d["infection_prefix"], "source"] = "prefix"
    d.loc[d["sepsis"], "source"] = "sepsis_prefix"

    d["group"] = ""
    for grp, prefixes in GROUP_PREFIX.items():
        for ver in (9, 10):
            hit = (d["icd_version"] == ver) & starts_with_any(d["icd_code"], prefixes[ver]) & (d["group"] == "")
            d.loc[hit, "group"] = grp
    return d.drop(columns="infection_prefix")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("diagnoses_icd", help="diagnoses_icd.csv(.gz) 경로 (환자별 진단)")
    parser.add_argument("d_icd_diagnoses", help="d_icd_diagnoses.csv(.gz) 경로 (코드 → 이름 사전)")
    parser.add_argument("output", help="저장할 라벨 CSV 경로")
    parser.add_argument("--admissions", help="admissions.csv(.gz) 경로. 주면 진단 없는 입원도 0으로 포함")
    args = parser.parse_args()

    # 1) 코드 사전: icd_code는 문자열로 읽어야 앞자리 0이 안 사라짐 (0389 → 389 방지)
    d = pd.read_csv(args.d_icd_diagnoses, dtype={"icd_code": str})
    d["icd_code"] = d["icd_code"].str.strip()
    print(f"d_icd_diagnoses: {len(d):,}행 (9판 {(d['icd_version'] == 9).sum():,}, "
          f"10판 {(d['icd_version'] == 10).sum():,})")
    n_dup = d.duplicated(subset=["icd_code", "icd_version"]).sum()
    print(f"(icd_code, icd_version) 중복: {n_dup}")
    d = d.drop_duplicates(subset=["icd_code", "icd_version"])

    codes = build_code_table(d)
    picked = codes[codes["infection"]]
    print(f"감염 코드 {len(picked):,}개 선택 (그중 패혈증 {picked['sepsis'].sum():,}개)")
    print("선택 근거별 개수:")
    print(picked.groupby(["icd_version", "source"]).size().to_string())

    # 2) 환자별 진단
    dx = pd.read_csv(args.diagnoses_icd, dtype={"icd_code": str})
    dx["icd_code"] = dx["icd_code"].str.strip()
    print(f"diagnoses_icd: {len(dx):,}행, 입원 {dx['hadm_id'].nunique():,}건")

    # 3) (icd_code, icd_version) 쌍으로 병합. code만으로 join하면 9판/10판이 섞임
    dx = dx.merge(codes[["icd_code", "icd_version", "long_title", "sepsis", "infection", "group"]],
                  on=["icd_code", "icd_version"], how="left")
    unmatched = dx["long_title"].isna()
    print(f"사전에 없는 진단 코드: {unmatched.sum():,}행")
    dx[["sepsis", "infection"]] = dx[["sepsis", "infection"]].fillna(False).astype(bool)
    dx["group"] = dx["group"].fillna("")
    for grp in GROUP_PREFIX:
        dx[f"grp_{grp}"] = dx["group"] == grp

    # 4) hadm_id 단위 라벨
    label = dx.groupby("hadm_id").agg(
        subject_id=("subject_id", "first"),
        sepsis=("sepsis", "max"),
        infection=("infection", "max"),
        n_infection_codes=("infection", "sum"),
        **{f"grp_{g}": (f"grp_{g}", "max") for g in GROUP_PREFIX},
    ).reset_index()

    # 대표 질환군 하나: 진단 순서(seq_num)가 가장 앞선 질환군 코드. 없으면 패혈증만 / 기타 감염 / 없음
    grouped = dx[dx["group"] != ""]
    if "seq_num" in grouped:
        grouped = grouped.sort_values("seq_num")
    first = grouped.drop_duplicates(subset="hadm_id").set_index("hadm_id")["group"]
    label["infection_group"] = label["hadm_id"].map(first)
    label.loc[label["infection_group"].isna() & (label["sepsis"] == 1), "infection_group"] = "sepsis_only"
    label.loc[label["infection_group"].isna() & (label["infection"] == 1), "infection_group"] = "other_infection"
    label["infection_group"] = label["infection_group"].fillna("none")

    if args.admissions:
        adm = pd.read_csv(args.admissions, usecols=["subject_id", "hadm_id"])
        no_dx = ~adm["hadm_id"].isin(label["hadm_id"])
        print(f"진단 기록 없는 입원 → 0으로 추가: {no_dx.sum():,}")
        label = pd.concat([label, adm[no_dx]], ignore_index=True)
        label["infection_group"] = label["infection_group"].fillna("none")

    flags = ["sepsis", "infection", "n_infection_codes"] + [f"grp_{g}" for g in GROUP_PREFIX]
    label[flags] = label[flags].fillna(0).astype(int)
    label = label.sort_values(["subject_id", "hadm_id"])

    n = len(label)
    print(f"입원 {n:,}건 중 infection=1: {label['infection'].sum():,} "
          f"({label['infection'].mean():.1%}), sepsis=1: {label['sepsis'].sum():,} "
          f"({label['sepsis'].mean():.1%})")

    print("대표 질환군 (infection_group):")
    print(label["infection_group"].value_counts().to_string())

    label.to_csv(args.output, index=False)
    print(f"저장: {args.output} ({label.shape[0]:,}행 x {label.shape[1]}열)")

    out = Path(args.output)
    codes_path = out.with_name(out.stem + "_codes.csv")
    picked[["icd_code", "icd_version", "long_title", "sepsis", "source"]].sort_values(
        ["icd_version", "icd_code"]).to_csv(codes_path, index=False)
    print(f"사용한 코드 목록: {codes_path} (source=keyword 행은 꼭 확인하세요)")


if __name__ == "__main__":
    main()
