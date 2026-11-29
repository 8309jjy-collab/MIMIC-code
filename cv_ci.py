"""5-fold 교차검증 결과를 '평균 ± SD' 대신 '평균 (95% CI)'로 바꿔서 test(bootstrap 95% CI)와 표기를 통일.

계산: 95% CI = 평균 ± t(0.975, 자유도 = fold 수 − 1) × SD / √fold 수
      fold 5개면 t = 2.776 → 평균 ± 1.24 × SD
주의: fold 끼리 학습 데이터를 공유해서 완전히 독립이 아니므로 이 CI 는 실제보다 약간 좁을 수 있음 (발표 노트에 한 줄 언급 권장)

입력: cv_folds.csv (evaluate_models.py 가 만든 fold 별 결과, 다시 학습할 필요 없음)
      파일 이름을 안 주면 지금 폴더와 그 아래 폴더(eval, eval_mice 등)에서 cv_folds.csv 를 자동으로 찾음.
      cv_folds.csv 가 없고 cv_results.csv(평균·SD)만 있으면 그걸로 계산 (fold 5개로 가정)
출력: cv_ci.csv + 화면에 슬라이드용 문자열

사용법 (PowerShell, cv_folds.csv 있는 폴더에서, 예: eval_mice):
    & C:\\Users\\USER\\anaconda3\\envs\\univ\\python.exe cv_ci.py
    & C:\\Users\\USER\\anaconda3\\envs\\univ\\python.exe cv_ci.py eval_mice\\cv_folds.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import t

p = argparse.ArgumentParser()
p.add_argument("folds", nargs="?", default=None, help="cv_folds.csv 또는 cv_results.csv 경로 (안 주면 자동 검색)")
p.add_argument("--out", default=None, help="기본: 입력 파일과 같은 폴더의 cv_ci.csv")
a = p.parse_args()


def find(name):
    hits = [f for f in glob.glob(os.path.join("**", name), recursive=True)]
    return sorted(hits, key=os.path.getmtime, reverse=True)


src = a.folds
if src is None:
    hits = find("cv_folds.csv") or find("cv_results.csv")
    if not hits:
        raise SystemExit(f"지금 폴더({os.getcwd()})와 그 아래에서 cv_folds.csv / cv_results.csv 를 못 찾았어요.\n"
                         "evaluate_models.py 를 실행한 폴더로 이동하거나, 파일 경로를 직접 적어 주세요.\n"
                         "  예) ...python.exe cv_ci.py C:\\Users\\USER\\Desktop\\MIMIC-IV\\eval_mice\\cv_results.csv")
    src = hits[0]
    print("찾은 파일:", *hits, sep="\n  ")
    print(f"→ 가장 최근 파일 사용: {src}\n")
out_path = a.out or os.path.join(os.path.dirname(src), "cv_ci.csv")

df = pd.read_csv(src)
if "fold" in df.columns:  # fold 별 결과
    groups = [(m, {met: g[met].to_numpy() for met in ["AUROC", "AUPRC"]}) for m, g in df.groupby("모델", sort=False)]
    stats = [(m, {met: (len(v), v.mean(), v.std(ddof=1)) for met, v in d.items()}) for m, d in groups]
else:  # cv_results.csv: 행 = 모델, 열 = AUROC_mean, AUROC_std ...
    df = df.rename(columns={df.columns[0]: "모델"})
    stats = [(r["모델"], {met: (5, r[f"{met}_mean"], r[f"{met}_std"]) for met in ["AUROC", "AUPRC"]})
             for _, r in df.iterrows()]

rows = []
print("[5-fold CV] 평균 (95% CI)   ← test 의 bootstrap 95% CI 와 같은 형식")
for m, st in stats:
    r = {"모델": m, "fold 수": st["AUROC"][0]}
    msg = []
    for met in ["AUROC", "AUPRC"]:
        n, mu, sd = st[met]
        half = t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        r.update({f"{met}_mean": round(mu, 4), f"{met}_sd": round(sd, 4),
                  f"{met}_ci_low": round(mu - half, 4), f"{met}_ci_high": round(mu + half, 4)})
        msg.append(f"{met} {mu:.3f} ({mu - half:.3f}–{mu + half:.3f})")
    rows.append(r)
    print(f"  {m:8s} " + "   ".join(msg))
pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
print(f"저장: {out_path}")
