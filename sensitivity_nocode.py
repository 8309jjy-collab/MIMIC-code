"""민감도 분석: '감염 진단코드 없음' 감염 의심 환자를 어떻게 다루느냐에 따라 결과가 얼마나 바뀌나.

배경: 감염 의심 라벨(배양 → 72h 안 항생제, 또는 항생제 → 24h 안 배양)이 붙었지만
      퇴원 진단에 감염 코드가 하나도 없는 환자(infection_group = none)를 XGBoost 가 가장 많이 놓침.
      → 이 환자들이 사실은 '감염이 아니었던' 환자(감염 배제 검사, 예방적 항생제)일 수도 있음.

세 가지 경우를 똑같은 방법으로 학습·평가해서 비교 (train·test 모두 같은 규칙 적용)
    기존 : 라벨 그대로 (팀 합의 정의, 본 결과)
    A 제외 : 감염 진단코드 없음 + 감염 의심(label 1) 환자를 train·test 에서 뺌
    B 0으로 : 그 환자들의 label 을 0(비감염)으로 바꿈
  ※ 진단코드는 퇴원 때 붙는 정보라 예측 시점에는 모름 → 입력 변수로는 절대 안 씀, 라벨을 고칠 때만 씀.
  ※ A·B 는 '정답 정의'를 바꾸는 것이라 본 결과는 기존 정의 유지, 이 분석은 참고(민감도 분석)용.

경우마다 (LR·RF·XGBoost, 설정은 evaluate_models.py 의 make_models 그대로, scale_pos_weight 는 경우마다 다시 계산)
1) 5-fold CV (train 의 fold 열) → fold 밖 예측으로 '리콜 75%' 임계값을 정함 (test 안 봄)
2) test AUROC·AUPRC + bootstrap 95% CI                                       sens_auc.csv, fig_sens_auroc.png
3) 임계값 0.431 과 리콜 75% 맞춤에서 리콜·PPV·특이도·FN·FP                    sens_threshold.csv
4) 공통 잣대 비교 (경우마다 test 정답이 달라서 위 숫자는 직접 비교가 어렵기 때문에)
   - 진단코드 있는 감염 의심 환자(세 경우 모두 1)를 몇 % 잡나
   - 원래 비감염(label 0, 세 경우 모두 0)에 경보를 몇 건 울리나
   - 진단코드 없는 감염 의심 환자에게는 경보를 몇 % 울리나                     sens_common.csv

사용법 (evaluate_models.py 와 같은 폴더, MICE 파일 사용)
    & C:\\Users\\USER\\anaconda3\\envs\\univ\\python.exe sensitivity_nocode.py --train train_imputed_mice.csv --test test_imputed_mice.csv --groups infection_label.csv
    (infection_label_cohort.csv 가 있으면 그걸 써도 됨: hadm_id, infection_group 열만 씀)
    빨리 확인만: --n-boot 200
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluate_models import CAT, COLORS, NAMES, make_models, split_xy, thr_for_recall, thr_metrics

SCEN = {"BASE": "기존 (라벨 그대로)", "A": "A: 진단코드 없음 제외", "B": "B: 진단코드 없음 → 0"}


def apply_scenario(df, scen):
    df = df.copy()
    nocode = (df["label"] == 1) & (df["infection_group"] == "none")
    df["nocode_pos"] = nocode  # 원래 '진단코드 없는 감염 의심' 표시 (평가용, 입력 아님)
    if scen == "A":
        df = df[~nocode].reset_index(drop=True)
    elif scen == "B":
        df.loc[nocode, "label"] = 0
    return df


def run(train0, test0, scen, a):
    train, test = apply_scenario(train0, scen), apply_scenario(test0, scen)
    feat = lambda d: d.drop(columns=["infection_group", "nocode_pos"])
    X_tr, y_tr = split_xy(feat(train))
    X_te, y_te = split_xy(feat(test))
    cat_cols = [c for c in CAT if c in X_tr]
    num_cols = [c for c in X_tr.columns if c not in cat_cols]
    spw = (y_tr == 0).sum() / (y_tr == 1).sum()
    print(f"\n===== {SCEN[scen]} =====  train {len(y_tr):,}(감염 의심 {y_tr.mean():.1%}) / "
          f"test {len(y_te):,}(감염 의심 {y_te.mean():.1%}), scale_pos_weight {spw:.3f}")

    oof = {m: np.full(len(y_tr), np.nan) for m in NAMES}
    for k in sorted(train["fold"].unique()):
        tr, va = (train["fold"] != k).values, (train["fold"] == k).values
        for m, pipe in make_models(cat_cols, num_cols, spw).items():
            oof[m][va] = pipe.fit(X_tr[tr], y_tr[tr]).predict_proba(X_tr[va])[:, 1]
    prob = {m: pipe.fit(X_tr, y_tr).predict_proba(X_te)[:, 1] for m, pipe in make_models(cat_cols, num_cols, spw).items()}

    rng = np.random.default_rng(42)
    boot = {m: {"AUROC": [], "AUPRC": []} for m in NAMES}
    done = 0
    while done < a.n_boot:
        idx = rng.integers(0, len(y_te), len(y_te))
        if y_te[idx].min() == y_te[idx].max():
            continue
        for m in NAMES:
            boot[m]["AUROC"].append(roc_auc_score(y_te[idx], prob[m][idx]))
            boot[m]["AUPRC"].append(average_precision_score(y_te[idx], prob[m][idx]))
        done += 1

    auc_rows, thr_rows, com_rows = [], [], []
    orig_pos = (test["label"] == 1).values | test["nocode_pos"].values  # 원래 라벨 1
    coded = orig_pos & ~test["nocode_pos"].values  # 진단코드 있는 감염 의심 (세 경우 모두 1)
    orig_neg = ~orig_pos  # 원래 비감염 (세 경우 모두 0)
    nocode = test["nocode_pos"].values
    for m in NAMES:
        r = {"경우": SCEN[scen], "모델": NAMES[m], "test n": len(y_te), "감염 의심 비율": round(y_te.mean(), 3)}
        for met, f in [("AUROC", roc_auc_score), ("AUPRC", average_precision_score)]:
            lo, hi = np.percentile(boot[m][met], [2.5, 97.5])
            r[met], r[f"{met} 95% CI"] = round(f(y_te, prob[m]), 3), f"{lo:.3f}–{hi:.3f}"
            r[f"_{met}_lo"], r[f"_{met}_hi"] = lo, hi
        auc_rows.append(r)
        print(f"  {NAMES[m]:8s} AUROC {r['AUROC']:.3f} ({r['AUROC 95% CI']})   AUPRC {r['AUPRC']:.3f} ({r['AUPRC 95% CI']})")

        ok = ~np.isnan(oof[m])
        t75 = thr_for_recall(y_tr[ok], oof[m][ok], a.recall_target)
        for name, t in [(f"공통 {a.threshold}", a.threshold), (f"리콜 {a.recall_target:.0%} 맞춤 (train CV)", t75)]:
            thr_rows.append({"경우": SCEN[scen], "모델": NAMES[m], "기준": name, **thr_metrics(y_te, prob[m], t)})
            alarm = prob[m] >= t
            com_rows.append({
                "경우": SCEN[scen], "모델": NAMES[m], "기준": name, "임계값": round(t, 3),
                "진단코드 있는 감염 의심 n": int(coded.sum()),
                "그중 잡은 비율(리콜)": round(alarm[coded].mean(), 3), "그중 놓친 수": int((~alarm[coded]).sum()),
                "원래 비감염 n": int(orig_neg.sum()), "원래 비감염 오경보 수": int(alarm[orig_neg].sum()),
                "원래 비감염 특이도": round(1 - alarm[orig_neg].mean(), 3),
                "진단코드 없음 n": int(nocode.sum()),
                "진단코드 없음에 경보 비율": round(alarm[nocode].mean(), 3) if nocode.any() else np.nan,
            })
    return auc_rows, thr_rows, com_rows


def plot(auc, out):
    fig, ax = plt.subplots(figsize=(8, 4))
    scen = list(SCEN.values())
    for j, m in enumerate(NAMES):
        d = auc[auc["모델"] == NAMES[m]].set_index("경우").reindex(scen)
        y = np.arange(len(scen)) + (j - 1) * 0.22
        ax.errorbar(d["AUROC"], y, xerr=[d["AUROC"] - d["_AUROC_lo"], d["_AUROC_hi"] - d["AUROC"]], fmt="o",
                    color=COLORS[m], capsize=4, markersize=7, label=NAMES[m])
        if m == "XGB":
            for yi, v in zip(y, d["AUROC"]):
                ax.text(v, yi - 0.12, f"{v:.3f}", ha="center", va="bottom", fontsize=9, color=COLORS[m])
    ax.set_yticks(range(len(scen)), scen, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel("test AUROC (bootstrap 95% 신뢰구간)", fontsize=11)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    ax.set_title("'감염 진단코드 없음' 환자 처리 방법에 따른 성능", loc="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out("fig_sens_auroc.png"), dpi=200, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train_imputed_mice.csv")
    ap.add_argument("--test", default="test_imputed_mice.csv")
    ap.add_argument("--groups", default="infection_label.csv", help="hadm_id, infection_group 열이 있는 파일")
    ap.add_argument("--out-dir", default="eval_sens_nocode")
    ap.add_argument("--threshold", type=float, default=0.431)
    ap.add_argument("--recall-target", type=float, default=0.75)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    out = lambda f: os.path.join(a.out_dir, f)

    grp = pd.read_csv(a.groups, usecols=["hadm_id", "infection_group"]).drop_duplicates("hadm_id")
    train0, test0 = pd.read_csv(a.train), pd.read_csv(a.test)
    if "fold" not in train0:
        raise SystemExit("train 파일에 fold 열이 없습니다.")
    for name, d in [("train", train0), ("test", test0)]:
        d["infection_group"] = d[["hadm_id"]].merge(grp, on="hadm_id", how="left")["infection_group"].fillna("none").values
        nc = ((d["label"] == 1) & (d["infection_group"] == "none")).sum()
        print(f"{name}: 감염 의심 {int((d['label'] == 1).sum()):,}명 중 진단코드 없음 {nc:,}명 "
              f"({nc / max(1, (d['label'] == 1).sum()):.1%})")

    auc, thr, com = [], [], []
    for s in SCEN:
        r1, r2, r3 = run(train0, test0, s, a)
        auc += r1; thr += r2; com += r3
    auc, thr, com = pd.DataFrame(auc), pd.DataFrame(thr), pd.DataFrame(com)
    auc.drop(columns=[c for c in auc if c.startswith("_")]).to_csv(out("sens_auc.csv"), index=False, encoding="utf-8-sig")
    thr.to_csv(out("sens_threshold.csv"), index=False, encoding="utf-8-sig")
    com.to_csv(out("sens_common.csv"), index=False, encoding="utf-8-sig")
    plot(auc, out)

    x = NAMES["XGB"]
    print("\n[요약: XGBoost]")
    print(auc[auc["모델"] == x][["경우", "test n", "감염 의심 비율", "AUROC", "AUROC 95% CI", "AUPRC", "AUPRC 95% CI"]].to_string(index=False))
    print(thr[thr["모델"] == x][["경우", "기준", "임계값", "리콜(민감도)", "양성예측도(PPV)", "특이도", "FN", "FP"]].round(3).to_string(index=False))
    print("\n[공통 잣대: 진단코드 있는 감염 의심 리콜 / 원래 비감염 오경보 / 진단코드 없음에 경보 비율]")
    print(com[com["모델"] == x][["경우", "기준", "임계값", "그중 잡은 비율(리콜)", "그중 놓친 수",
                                "원래 비감염 오경보 수", "진단코드 없음에 경보 비율"]].to_string(index=False))
    print(f"\n저장: {a.out_dir}/ sens_auc.csv, sens_threshold.csv, sens_common.csv, fig_sens_auroc.png")


if __name__ == "__main__":
    main()
