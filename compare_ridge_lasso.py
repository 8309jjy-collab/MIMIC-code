"""로지스틱 회귀: 규제 없음(오리지널) vs 릿지(L2) vs 라쏘(L1) vs 엘라스틱넷(L1+L2) 비교.

네 모델: ① 규제 없는 로지스틱 회귀(오리지널) ② 릿지(L2) ③ 라쏘(L1) ④ 엘라스틱넷(L1+L2)
  ②·③ 의 C, ④ 의 C 와 l1_ratio 는 train 교차검증으로 고름.
  (참고: evaluate_models.py 의 LR 은 sklearn 기본값이라 사실 '릿지, C=1' 이었음)
  - 규제 없음: 데이터에 가장 잘 맞는 계수를 그대로 씀 (변수가 많거나 서로 비슷하면 계수가 불안정해질 수 있음)
  - 릿지(L2): 계수를 전체적으로 0 쪽으로 '줄임' (0 이 되지는 않음) → 비슷한 변수끼리 나눠 갖게 함
  - 라쏘(L1): 덜 중요한 계수를 '정확히 0' 으로 만듦 → 변수 선택 효과
  - 엘라스틱넷: 릿지와 라쏘를 섞음. l1_ratio = 라쏘 비율 (0 = 릿지, 1 = 라쏘, 0.5 = 반반)
    → 라쏘처럼 변수를 0 으로 만들면서도, 서로 비슷한 변수(예: 평균·최고 체온)를 한 개만 남기지 않고 같이 줄임
  - C 가 작을수록 규제가 강함 (계수를 더 많이 줄임)

하는 일 (모두 evaluate_models.py 와 같은 전처리: 범주 원-핫, 숫자 표준화, class_weight="balanced")
1) C 고르기: train 의 fold 열(환자 단위 5-fold) 로 C 후보마다 CV AUROC 평균
   (엘라스틱넷은 C × l1_ratio 조합마다, 기본 l1_ratio 0.2·0.5·0.8)
   → 가장 높은 C (--rule 1se 면 '최고점 − 1 SE 안에서 가장 강한 규제', 라쏘가 더 많이 0 으로 만듦)
                                                                         ridge_lasso_cv_path.csv, fig_ridge_lasso_cv.png
2) 고른 C 로 train 전체 학습 → test AUROC·AUPRC + bootstrap 95% CI, 모델 간 차이(쌍 bootstrap)
                                                                         ridge_lasso_auc.csv, ridge_lasso_diff.csv
3) 임계값: 공통 임계값(기본 0.431) / 리콜 75% 맞춤(train CV 예측으로 정함) 에서 리콜·PPV·특이도·FN·FP
                                                                         ridge_lasso_threshold.csv
4) 계수: 세 모델의 오즈비(1 SD 당), 라쏘가 0 으로 만든 변수 목록                ridge_lasso_coef.csv,
                                                                         lasso_zero_vars.csv, fig_ridge_lasso_coef.png

사용법 (evaluate_models.py 와 같은 폴더에 두고, MICE 로 채운 파일 사용)
    & C:\\Users\\USER\\anaconda3\\envs\\univ\\python.exe compare_ridge_lasso.py --train train_imputed_mice.csv --test test_imputed_mice.csv --out-dir eval_ridge_lasso
    빨리 확인만: --n-boot 200
    엘라스틱넷 빼고 예전처럼: --no-enet   (엘라스틱넷은 saga 풀이라 몇 분 더 걸림)
    파일 이름은 예전과 같음(ridge_lasso_*.csv) → 엘라스틱넷 행/열이 추가될 뿐
    라쏘를 더 단순하게(변수 더 많이 0): --rule 1se
"""
import argparse
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from evaluate_models import CAT, ko_name, split_xy, thr_for_recall, thr_metrics  # 같은 폴더의 평가 스크립트

warnings.filterwarnings("ignore", category=FutureWarning)
NAMES = {"BASE": "규제 없음 (오리지널)", "RIDGE": "릿지 (L2, C 선택)", "LASSO": "라쏘 (L1, C 선택)",
         "ENET": "엘라스틱넷 (L1+L2, C·비율 선택)"}
COLORS = {"BASE": "#9a9a9a", "RIDGE": "#2c6fb0", "LASSO": "#d0742a", "ENET": "#3a9a5b"}
PEN_KO = {"l2": "릿지(L2)", "l1": "라쏘(L1)", "elasticnet": "엘라스틱넷"}
SK_NEW = tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 8)  # 1.8 부터 penalty 대신 l1_ratio


def make_lr(cat_cols, num_cols, penalty, C, l1_ratio=None):
    if penalty == "elasticnet":  # liblinear 는 엘라스틱넷 지원 안 함 → saga (숫자는 표준화돼 있어서 수렴 잘 됨)
        kw = {} if SK_NEW else {"penalty": "elasticnet"}
        clf = LogisticRegression(C=C, l1_ratio=l1_ratio, solver="saga", class_weight="balanced",
                                 max_iter=5000, tol=1e-3, **kw)
    elif penalty is None:  # 규제 없음: liblinear 는 지원 안 해서 lbfgs
        kw = {"C": np.inf} if SK_NEW else {"penalty": None}
        clf = LogisticRegression(solver="lbfgs", class_weight="balanced", max_iter=10000, **kw)
    elif SK_NEW:
        clf = LogisticRegression(C=C, l1_ratio=1.0 if penalty == "l1" else 0.0, solver="liblinear",
                                 class_weight="balanced", max_iter=5000)
    else:
        clf = LogisticRegression(C=C, penalty=penalty, solver="liblinear", class_weight="balanced", max_iter=5000)
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat_cols),
                             ("num", StandardScaler(), num_cols)])
    return Pipeline([("pre", pre), ("model", clf)])


def cv_path(train, X_tr, y_tr, cat_cols, num_cols, penalty, grid, ratios=(None,)):
    """C 후보(엘라스틱넷은 C × l1_ratio)마다 5-fold CV AUROC, 0 이 아닌 계수 개수(fold 평균)도."""
    rows = []
    folds = sorted(train["fold"].unique())
    for r in ratios:
        for C in grid:
            aucs, nz = [], []
            for k in folds:
                tr, va = (train["fold"] != k).values, (train["fold"] == k).values
                pipe = make_lr(cat_cols, num_cols, penalty, C, r).fit(X_tr[tr], y_tr[tr])
                aucs.append(roc_auc_score(y_tr[va], pipe.predict_proba(X_tr[va])[:, 1]))
                nz.append(int((pipe.named_steps["model"].coef_[0] != 0).sum()))
            rows.append({"규제": PEN_KO[penalty], "C": C, "l1_ratio": r if r is not None else (1.0 if penalty == "l1" else 0.0),
                         "CV AUROC 평균": np.mean(aucs), "CV AUROC SE": np.std(aucs, ddof=1) / np.sqrt(len(aucs)),
                         "0 아닌 계수 수": np.mean(nz)})
            rr = f" l1_ratio={r}" if r is not None else ""
            print(f"  {rows[-1]['규제']}{rr} C={C:<9.4g} CV AUROC {np.mean(aucs):.4f}   0 아닌 계수 {np.mean(nz):.0f}개")
    return pd.DataFrame(rows)


def pick_C(path, rule):
    """(C, l1_ratio) 반환. 1se 면 1-SE 안에서 가장 강한 규제(가장 작은 C, 같으면 라쏘 비율 큰 것)."""
    best = path["CV AUROC 평균"].idxmax()
    if rule == "best":
        return float(path.loc[best, "C"]), float(path.loc[best, "l1_ratio"])
    cut = path.loc[best, "CV AUROC 평균"] - path.loc[best, "CV AUROC SE"]
    ok = path[path["CV AUROC 평균"] >= cut].sort_values(["C", "l1_ratio"], ascending=[True, False])
    return float(ok.iloc[0]["C"]), float(ok.iloc[0]["l1_ratio"])


def oof_pred(train, X_tr, y_tr, make):
    oof = np.full(len(y_tr), np.nan)
    for k in sorted(train["fold"].unique()):
        tr, va = (train["fold"] != k).values, (train["fold"] == k).values
        oof[va] = make().fit(X_tr[tr], y_tr[tr]).predict_proba(X_tr[va])[:, 1]
    return oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train_imputed_mice.csv")
    ap.add_argument("--test", default="test_imputed_mice.csv")
    ap.add_argument("--out-dir", default="eval_ridge_lasso")
    ap.add_argument("--threshold", type=float, default=0.431, help="공통 임계값 (XGBoost 에서 정한 값)")
    ap.add_argument("--recall-target", type=float, default=0.75)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--rule", choices=["best", "1se"], default="best",
                    help="best = CV AUROC 최고 C / 1se = 최고점 − 1 SE 안에서 가장 강한 규제")
    ap.add_argument("--c-grid", default="0.0005,0.001,0.002,0.005,0.01,0.02,0.05,0.1,0.2,0.5,1,2,5,10")
    ap.add_argument("--en-ratios", default="0.2,0.5,0.8", help="엘라스틱넷 l1_ratio 후보 (라쏘 비율)")
    ap.add_argument("--no-enet", action="store_true", help="엘라스틱넷 빼고 3개만")
    a = ap.parse_args()
    if a.no_enet:
        NAMES.pop("ENET", None)
    os.makedirs(a.out_dir, exist_ok=True)
    out = lambda f: os.path.join(a.out_dir, f)
    grid = [float(c) for c in a.c_grid.split(",")]

    train, test = pd.read_csv(a.train), pd.read_csv(a.test)
    if "fold" not in train:
        raise SystemExit("train 파일에 fold 열이 없습니다. train_model.py 로 다시 만들어 주세요.")
    X_tr, y_tr = split_xy(train)
    X_te, y_te = split_xy(test)
    cat_cols = [c for c in CAT if c in X_tr]
    num_cols = [c for c in X_tr.columns if c not in cat_cols]
    print(f"train {len(X_tr):,} / test {len(X_te):,}, 변수 {X_tr.shape[1]}개 (sklearn {sklearn.__version__})")

    # ---------- 1) C 고르기 ----------
    print("\n[1] 규제 강도 C 고르기 (train 5-fold CV AUROC)")
    paths = {p: cv_path(train, X_tr, y_tr, cat_cols, num_cols, p, grid) for p in ["l2", "l1"]}
    if "ENET" in NAMES:
        ratios = [float(r) for r in a.en_ratios.split(",")]
        paths["elasticnet"] = cv_path(train, X_tr, y_tr, cat_cols, num_cols, "elasticnet", grid, ratios)
    pd.concat(paths.values()).to_csv(out("ridge_lasso_cv_path.csv"), index=False, encoding="utf-8-sig")
    C, R = {"BASE": np.inf}, {"BASE": None}
    for m, p in [("RIDGE", "l2"), ("LASSO", "l1"), ("ENET", "elasticnet")]:
        if p in paths:
            C[m], r = pick_C(paths[p], a.rule)
            R[m] = r if p == "elasticnet" else None
    pen = {"BASE": None, "RIDGE": "l2", "LASSO": "l1", "ENET": "elasticnet"}
    msg = f"  → 고른 C ({a.rule}): 릿지 {C['RIDGE']:g}, 라쏘 {C['LASSO']:g}"
    if "ENET" in NAMES:
        msg += f", 엘라스틱넷 C {C['ENET']:g} · l1_ratio {R['ENET']:g}"
    print(msg)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    for p, m in [("l2", "RIDGE"), ("l1", "LASSO"), ("elasticnet", "ENET")]:
        if p not in paths:
            continue
        d = paths[p]
        if p == "elasticnet":
            d = d[d["l1_ratio"] == R["ENET"]]  # 고른 비율의 곡선만
        ax.errorbar(d["C"], d["CV AUROC 평균"], yerr=d["CV AUROC SE"], color=COLORS[m], marker="o", ms=4,
                    capsize=2, label=NAMES[m].split(" (")[0] + (f" (l1_ratio {R[m]:g})" if m == "ENET" else ""))
        ax.axvline(C[m], color=COLORS[m], ls=":", lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("C (왼쪽일수록 규제 강함)", fontsize=11)
    ax.set_ylabel("교차검증 AUROC", fontsize=11)
    ax.set_title("규제 강도에 따른 성능 (점선 = 고른 C)", loc="left", fontsize=12, fontweight="bold")
    ax.legend(frameon=False)
    ax = axes[1]
    d = paths["l1"]
    ax.plot(d["C"], d["0 아닌 계수 수"], color=COLORS["LASSO"], marker="o", ms=4)
    ax.axvline(C["LASSO"], color=COLORS["LASSO"], ls=":", lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("C (왼쪽일수록 규제 강함)", fontsize=11)
    ax.set_ylabel("남은 변수 수 (계수 ≠ 0)", fontsize=11)
    ax.set_title("라쏘: 규제가 강할수록 변수가 0 이 됨", loc="left", fontsize=12, fontweight="bold")
    for axx in axes:
        for s in ["top", "right"]:
            axx.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out("fig_ridge_lasso_cv.png"), dpi=200, facecolor="white")
    plt.close(fig)

    # ---------- 2) test + bootstrap ----------
    makers = {m: (lambda m=m: make_lr(cat_cols, num_cols, pen[m], C[m], R[m])) for m in NAMES}
    models = {m: makers[m]().fit(X_tr, y_tr) for m in NAMES}
    prob = {m: models[m].predict_proba(X_te)[:, 1] for m in NAMES}
    oof = {m: oof_pred(train, X_tr, y_tr, makers[m]) for m in NAMES}

    print(f"\n[2] test 성능 + bootstrap 95% CI ({a.n_boot}회, 같은 resample)")
    rng = np.random.default_rng(42)
    n, boot, done = len(y_te), {m: {"AUROC": [], "AUPRC": []} for m in NAMES}, 0
    while done < a.n_boot:
        idx = rng.integers(0, n, n)
        if y_te[idx].min() == y_te[idx].max():
            continue
        for m in NAMES:
            boot[m]["AUROC"].append(roc_auc_score(y_te[idx], prob[m][idx]))
            boot[m]["AUPRC"].append(average_precision_score(y_te[idx], prob[m][idx]))
        done += 1
    rows = []
    for m in NAMES:
        coef = models[m].named_steps["model"].coef_[0]
        r = {"모델": NAMES[m], "C": C[m] if np.isfinite(C[m]) else "규제 없음",
             "l1_ratio": R[m] if m == "ENET" else {"RIDGE": 0.0, "LASSO": 1.0}.get(m, ""), "사용 변수 수(계수≠0)": int((coef != 0).sum()), "전체 변수 수": len(coef)}
        for met, f in [("AUROC", roc_auc_score), ("AUPRC", average_precision_score)]:
            lo, hi = np.percentile(boot[m][met], [2.5, 97.5])
            r[met], r[f"{met} 95% CI"] = round(f(y_te, prob[m]), 3), f"{lo:.3f}–{hi:.3f}"
        rows.append(r)
        print(f"  {NAMES[m]:22s} AUROC {r['AUROC']:.3f} ({r['AUROC 95% CI']})  AUPRC {r['AUPRC']:.3f} "
              f"({r['AUPRC 95% CI']})  변수 {r['사용 변수 수(계수≠0)']}/{r['전체 변수 수']}")
    pd.DataFrame(rows).to_csv(out("ridge_lasso_auc.csv"), index=False, encoding="utf-8-sig")

    diff_rows = []
    pairs = [("RIDGE", "BASE"), ("LASSO", "BASE"), ("LASSO", "RIDGE")]
    if "ENET" in NAMES:
        pairs += [("ENET", "BASE"), ("ENET", "RIDGE"), ("ENET", "LASSO")]
    for m1, m2 in pairs:
        d = np.array(boot[m1]["AUROC"]) - np.array(boot[m2]["AUROC"])
        obs = roc_auc_score(y_te, prob[m1]) - roc_auc_score(y_te, prob[m2])
        lo, hi = np.percentile(d, [2.5, 97.5])
        pval = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        diff_rows.append({"비교": f"{NAMES[m1]} − {NAMES[m2]}", "AUROC 차이": round(obs, 4),
                          "95% CI": f"{lo:.4f}–{hi:.4f}", "p(bootstrap)": "<0.001" if pval < 0.001 else round(pval, 3),
                          "결론": "유의" if (lo > 0 or hi < 0) else "유의하지 않음"})
        print(f"    {NAMES[m1]} − {NAMES[m2]}: {obs:+.4f} ({lo:+.4f}–{hi:+.4f}), {diff_rows[-1]['결론']}")
    pd.DataFrame(diff_rows).to_csv(out("ridge_lasso_diff.csv"), index=False, encoding="utf-8-sig")

    # ---------- 3) 임계값 ----------
    print("\n[3] 임계값 비교 (test)")
    trows = []
    for m in NAMES:
        trows.append({"기준": f"공통 임계값 {a.threshold}", "모델": NAMES[m], **thr_metrics(y_te, prob[m], a.threshold)})
    for m in NAMES:
        t = thr_for_recall(y_tr, oof[m], a.recall_target)
        trows.append({"기준": f"리콜 {a.recall_target:.0%} 맞춤 (train CV로 정함)", "모델": NAMES[m],
                      **thr_metrics(y_te, prob[m], t)})
    tdf = pd.DataFrame(trows)
    tdf.to_csv(out("ridge_lasso_threshold.csv"), index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 220, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print(tdf[["기준", "모델", "임계값", "정확도", "오류율", "리콜(민감도)", "특이도", "양성예측도(PPV)", "FN", "FP"]].to_string(index=False))

    # ---------- 4) 계수 비교 ----------
    names = [f.split("__", 1)[1] for f in models["BASE"].named_steps["pre"].get_feature_names_out()]
    coef = pd.DataFrame({"열 이름": names})
    coef["변수"] = coef["열 이름"].map(ko_name)
    for m in NAMES:
        b = models[m].named_steps["model"].coef_[0]
        coef[f"{m} 계수"] = b
        coef[f"{m} 오즈비(1SD)"] = np.exp(b)
    coef["라쏘에서 0"] = np.where(coef["LASSO 계수"] == 0, "O", "")
    if "ENET" in NAMES:
        coef["엘라스틱넷에서 0"] = np.where(coef["ENET 계수"] == 0, "O", "")
    coef = coef.reindex(coef["RIDGE 계수"].abs().sort_values(ascending=False).index)
    coef.to_csv(out("ridge_lasso_coef.csv"), index=False, encoding="utf-8-sig")
    zero = coef[coef["라쏘에서 0"] == "O"][["변수", "열 이름", "BASE 오즈비(1SD)", "RIDGE 오즈비(1SD)"]]
    zero.to_csv(out("lasso_zero_vars.csv"), index=False, encoding="utf-8-sig")
    print(f"\n[4] 라쏘가 0 으로 만든 변수: {len(zero)}개 / {len(coef)}개")
    if len(zero):
        print("  " + ", ".join(zero["변수"]))
    if "ENET" in NAMES:
        ez = coef[coef["엘라스틱넷에서 0"] == "O"]
        print(f"    엘라스틱넷이 0 으로 만든 변수: {len(ez)}개" + (": " + ", ".join(ez["변수"]) if len(ez) else ""))
        coef[coef["엘라스틱넷에서 0"] == "O"][["변수", "열 이름", "BASE 오즈비(1SD)", "RIDGE 오즈비(1SD)"]].to_csv(
            out("enet_zero_vars.csv"), index=False, encoding="utf-8-sig")
    show = coef.head(20)
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        print("\n  계수 큰 순 상위 20 (오즈비, 1 SD 당)")
        cols = ["변수"] + [f"{m} 오즈비(1SD)" for m in NAMES] + ["라쏘에서 0"] + (["엘라스틱넷에서 0"] if "ENET" in NAMES else [])
        print(show[cols].to_string(index=False))

    d = coef.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(d) + 1.6))
    y = np.arange(len(d))
    shown = [m for m in ["RIDGE", "LASSO", "ENET"] if m in NAMES]
    w = 0.8 / len(shown)
    for j, m in enumerate(shown):
        ax.barh(y + (j - (len(shown) - 1) / 2) * w, d[f"{m} 계수"], w * 0.95, color=COLORS[m], label=NAMES[m])
    for yi, z in zip(y, d["라쏘에서 0"]):
        if z:
            ax.text(0, yi + 0.19, "  라쏘 0", va="center", fontsize=9, color=COLORS["LASSO"])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, d["변수"], fontsize=10.5)
    ax.set_xlabel("계수 (1 SD 당 로그 오즈, 오른쪽 = 감염 의심 위험↑)", fontsize=11)
    ax.legend(frameon=False, loc="lower right")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_title(" vs ".join(NAMES[m].split(" (")[0] for m in shown) + " 계수 (릿지 기준 상위 20)", loc="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out("fig_ridge_lasso_coef.png"), dpi=200, facecolor="white")
    plt.close(fig)

    print(f"\n저장 폴더: {a.out_dir} (ridge_lasso_cv_path, ridge_lasso_auc, ridge_lasso_diff, ridge_lasso_threshold, "
          f"ridge_lasso_coef, lasso_zero_vars, enet_zero_vars .csv / fig_ridge_lasso_cv, fig_ridge_lasso_coef .png)")


if __name__ == "__main__":
    main()
