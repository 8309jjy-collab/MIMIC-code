"""세 모델(로지스틱 회귀·랜덤 포레스트·XGBoost) 평가 보완 (교수님 피드백 4·5·6번).

1) 5-fold 교차검증: train_imputed.csv 의 fold 열(환자 단위·층화, train_model.py 가 만든 것) 그대로 사용
   → 모델별 AUROC·AUPRC 평균 ± SD                                             cv_results.csv
2) test 성능 + bootstrap 95% 신뢰구간 (같은 resample 을 세 모델에 똑같이 써서 쌍으로 비교)
   → 모델별 AUROC·AUPRC 95% CI, 모델 간 AUROC 차이의 95% CI 와 p 값             bootstrap_auc.csv, bootstrap_diff.csv
3) 임계값 비교: 세 모델 모두 0.44 를 적용한 리콜·양성예측도(PPV)·특이도 등
   + 참고: 각 모델이 리콜 75% 가 되는 임계값에서의 비교 (확률 눈금이 모델마다 달라서).
     이 임계값은 test 가 아니라 train 교차검증의 fold 밖 예측으로 정함 → test 는 평가에만 씀  threshold_compare.csv
   + ROC 곡선의 Youden 최적 임계값(민감도 + 특이도 − 1 이 최대, 역시 train CV 로 정함) → test 리콜 확인
     ROC 곡선에 Youden 점·0.44 점 표시                                          fig_roc_youden.png
3-2) (--groups 를 주면) 질환군별 놓친 비율: 감염 의심군만, 임계값에서 놓친 비율(1 − 리콜) + Wilson 95% CI,
   질환군 간 차이 카이제곱 검정, 놓친 vs 잡은 환자의 생체신호 중앙값      group_miss.csv, group_miss_profile.csv, fig_group_miss.png
4) 변수 중요도: 로지스틱 회귀 = 오즈비(1 SD 당), RF·XGBoost = 평균 |SHAP|
   → 순위·방향 비교표, 비교 그림, SHAP 요약 그림                               importance_compare.csv, fig_*.png
   (4번 LR 오즈비는 예측 모델(변수 전부)의 계수라 신뢰구간이 없음 → 해석은 5번 표로)
5) 해석용 오즈비 + 95% 신뢰구간 + p 값 (statsmodels, 노트북 v2 의 해석 모델과 같은 방식)
   검사·생체신호마다 24시간 평균(_mean) 하나 + 나이·성별, 입원유형·경로 보정, 혈압은 MAP 만, 1 SD 당 OR
   → 오즈비 표, forest plot                                                     odds_ratio_ci.csv, fig_odds_ratio_forest.png

모델 설정은 노트북과 같게 맞춤 (다르면 make_models() 만 고치세요)
    LR : StandardScaler + LogisticRegression(class_weight="balanced", solver="liblinear")
    RF : RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced")
    XGB: n_estimators=300, max_depth=4, learning_rate=0.05, scale_pos_weight=비감염/감염

준비: pip install xgboost shap   (Colab 은 이미 있음)

사용법
    PowerShell (train_imputed.csv 있는 폴더):
        & C:\\Users\\USER\\anaconda3\\envs\\univ\\python.exe evaluate_models.py
    Colab:
        !python evaluate_models.py --train "/content/drive/MyDrive/mimic-train,test/train_imputed.csv" \\
            --test "/content/drive/MyDrive/mimic-train,test/test_imputed.csv" --out-dir /content/drive/MyDrive/mimic_project/eval
    질환군 분석 같이: ... evaluate_models.py --groups infection_label.csv
    빨리 확인만: --n-boot 200 --shap-n 500
    오즈비 신뢰구간만 (몇 초): ... evaluate_models.py --only-or
    임계값(Youden·0.44·리콜 75%) 비교 + ROC 그림만 (bootstrap·SHAP 생략): ... evaluate_models.py --only-thr
"""
import argparse
import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

matplotlib.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

DROP = ["label", "subject_id", "hadm_id", "fold"]
CAT = ["admission_type", "admission_location"]
NAMES = {"LR": "로지스틱 회귀", "RF": "랜덤 포레스트", "XGB": "XGBoost"}
COLORS = {"LR": "#6b7385", "RF": "#2c3e70", "XGB": "#b03a2e"}
KO = {
    "age": "나이", "gender_male": "성별(남성)", "HR": "심박수", "RR": "호흡수", "Temp": "체온",
    "SpO2": "SpO₂", "SBP": "수축기혈압", "DBP": "이완기혈압", "MAP": "평균동맥압(MAP)",
    "WBC": "백혈구", "Neutrophils": "호중구", "Platelet": "혈소판", "Creatinine": "크레아티닌",
    "Bicarbonate": "중탄산염", "Lactate": "젖산", "Bilirubin": "빌리루빈",
    "art_line": "동맥관 삽입 여부",
}
STAT_KO = {"min": "최저", "max": "최고", "mean": "평균", "last": "마지막", "missing": "미측정"}


def ko_name(col):
    if col in KO:
        return KO[col]
    if col.startswith("admission_type_"):
        return "입원유형=" + col[len("admission_type_"):]
    if col.startswith("admission_location_"):
        return "입원경로=" + col[len("admission_location_"):]
    parts = col.split("_")
    if len(parts) >= 2 and parts[0] in KO:
        stat = parts[-1]
        return f"{STAT_KO.get(stat, stat)} {KO[parts[0]]}"
    return col


def make_models(cat_cols, num_cols, spw):
    ohe = lambda: OneHotEncoder(handle_unknown="ignore", drop="first")
    lr = Pipeline([
        ("pre", ColumnTransformer([("cat", ohe(), cat_cols), ("num", StandardScaler(), num_cols)])),
        ("model", LogisticRegression(max_iter=5000, class_weight="balanced", solver="liblinear")),
    ])
    tree_pre = lambda: ColumnTransformer([("cat", ohe(), cat_cols), ("num", "passthrough", num_cols)])
    rf = Pipeline([
        ("pre", tree_pre()),
        ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                         n_jobs=-1, random_state=42)),
    ])
    xgb = Pipeline([
        ("pre", tree_pre()),
        ("model", XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, scale_pos_weight=spw,
                                eval_metric="logloss", n_jobs=-1, random_state=42)),
    ])
    return {"LR": lr, "RF": rf, "XGB": xgb}


def split_xy(df):
    X = df.drop(columns=[c for c in DROP if c in df])
    for c in X.columns:
        if X[c].dtype == bool:
            X[c] = X[c].astype(int)
    return X, df["label"].astype(int).values


def thr_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    rec = tp / (tp + fn) if tp + fn else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    return {
        "임계값": round(thr, 3), "리콜(민감도)": rec, "양성예측도(PPV)": ppv,
        "특이도": tn / (tn + fp) if tn + fp else np.nan, "음성예측도(NPV)": tn / (tn + fn) if tn + fn else np.nan,
        "F1": 2 * rec * ppv / (rec + ppv) if rec + ppv else np.nan, "경보 비율": pred.mean(),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def thr_for_recall(y, p, target):
    """리콜이 target 이상이 되는 가장 높은 임계값."""
    cand = np.unique(np.round(p, 4))[::-1]
    for t in cand:
        if ((p >= t) & (y == 1)).sum() / (y == 1).sum() >= target:
            return float(t)
    return float(cand[-1])


def thr_youden(y, p):
    """ROC 곡선에서 Youden J = 민감도 + 특이도 − 1 = TPR − FPR 이 가장 큰 임계값."""
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    i = int(np.argmax(j[1:]) + 1)  # 0번은 thr=inf (아무도 양성 아님) 이라 제외
    return float(thr[i]), float(j[i])


def threshold_compare(models, y_tr, oof, y_te, prob, a, out):
    print(f"\n[3] 임계값 비교 (test)")
    trows, youden = [], {}
    for m in models:
        ok = ~np.isnan(oof[m])
        t_y, j_y = thr_youden(y_tr[ok], oof[m][ok])  # train 교차검증 예측의 ROC 로 정함 (test 안 봄)
        youden[m] = t_y
        trows.append({"기준": "① Youden 최적 (ROC, train CV로 정함)", "모델": NAMES[m], "Youden J(train CV)": round(j_y, 3),
                      **thr_metrics(y_te, prob[m], t_y)})
    for m in models:
        trows.append({"기준": f"② 공통 임계값 {a.threshold}", "모델": NAMES[m], **thr_metrics(y_te, prob[m], a.threshold)})
    for m in models:
        ok = ~np.isnan(oof[m])
        t = thr_for_recall(y_tr[ok], oof[m][ok], a.recall_target)  # train 교차검증 예측으로 정한 임계값
        trows.append({"기준": f"③ 리콜 {a.recall_target:.0%} 맞춤 (train CV로 정함)", "모델": NAMES[m], **thr_metrics(y_te, prob[m], t)})
    for m in models:
        t_t, j_t = thr_youden(y_te, prob[m])
        trows.append({"기준": "참고: test ROC 에서 바로 찾은 Youden (낙관적)", "모델": NAMES[m], "Youden J(train CV)": np.nan,
                      **thr_metrics(y_te, prob[m], t_t)})
    tdf = pd.DataFrame(trows)
    tdf.to_csv(out("threshold_compare.csv"), index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 220, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print(tdf[["기준", "모델", "임계값", "리콜(민감도)", "특이도", "양성예측도(PPV)", "F1", "경보 비율", "FN", "FP"]]
              .to_string(index=False))

    # ROC 곡선 + Youden 점·공통 임계값 점 (test)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1, 1]})
    ax = axes[0]
    ax.plot([0, 1], [0, 1], ls="--", color="#bbbbbb", lw=1)
    for m in models:
        fpr, tpr, _ = roc_curve(y_te, prob[m])
        ax.plot(fpr, tpr, color=COLORS[m], lw=2, label=f"{NAMES[m]} (AUROC {roc_auc_score(y_te, prob[m]):.3f})")
    ax.set_xlabel("1 − 특이도 (오탐률)", fontsize=11)
    ax.set_ylabel("민감도 (리콜)", fontsize=11)
    ax.set_title("세 모델 ROC 곡선 (test)", loc="left", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10, frameon=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)

    best = "XGB" if "XGB" in models else list(models)[0]
    ax = axes[1]
    fpr, tpr, _ = roc_curve(y_te, prob[best])
    ax.plot([0, 1], [0, 1], ls="--", color="#bbbbbb", lw=1)
    ax.plot(fpr, tpr, color=COLORS[best], lw=2)
    pts = [(youden[best], f"Youden 최적", "#1f6fb2", "o"), (a.threshold, f"선택 임계값", "#e67e22", "D")]
    for t, lab, col, mk in pts:
        r = thr_metrics(y_te, prob[best], t)
        x, y = 1 - r["특이도"], r["리콜(민감도)"]
        ax.plot([x, x], [x, y], color=col, lw=1, ls=":")  # 대각선까지 거리 = Youden J
        ax.scatter(x, y, s=90, color=col, marker=mk, zorder=5, edgecolor="white", linewidth=1.5)
        ax.annotate(f"{lab} {t:.2f}\n리콜 {y:.1%} · 특이도 {r['특이도']:.1%}",
                    (x, y), xytext=(0.52, 0.30 if lab.startswith("Youden") else 0.12), textcoords="axes fraction",
                    fontsize=10.5, color=col, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=col, lw=1),
                    arrowprops=dict(arrowstyle="-", color=col, lw=1))
    ax.set_xlabel("1 − 특이도 (오탐률)", fontsize=11)
    ax.set_ylabel("민감도 (리콜)", fontsize=11)
    ax.set_title(f"{NAMES[best]}: Youden 최적 vs 선택 임계값", loc="left", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    for axx in axes:
        for sp in ["top", "right"]:
            axx.spines[sp].set_visible(False)
    fig.text(0.01, 0.01, "Youden J = 민감도 + 특이도 − 1 (점선 길이 = 대각선과의 세로 거리). 임계값은 train 5-fold 교차검증 예측으로 정하고 test 에 적용",
             fontsize=9, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out("fig_roc_youden.png"), dpi=200, facecolor="white")
    plt.close(fig)

    # 발표용 단일 그림 2장: Youden 점만 / Youden + 선택 임계값
    yd = (youden[best], "Youden 최적", "#1f6fb2", "o")
    sel = (a.threshold, "선택 임계값", "#e67e22", "D")
    for fname, pts, title in [
        ("fig_roc_youden_only.png", [yd], f"{NAMES[best]}: ROC 최적 임계값 (Youden)"),
        ("fig_roc_youden_vs_sel.png", [yd, sel], f"{NAMES[best]}: Youden 최적 vs 선택 임계값"),
    ]:
        fig, ax = plt.subplots(figsize=(6.6, 5.6))
        fpr, tpr, _ = roc_curve(y_te, prob[best])
        ax.plot([0, 1], [0, 1], ls="--", color="#bbbbbb", lw=1)
        ax.plot(fpr, tpr, color=COLORS[best], lw=2)
        for t, lab, col, mk in pts:
            r = thr_metrics(y_te, prob[best], t)
            x, y = 1 - r["특이도"], r["리콜(민감도)"]
            ax.plot([x, x], [x, y], color=col, lw=1, ls=":")
            ax.scatter(x, y, s=90, color=col, marker=mk, zorder=5, edgecolor="white", linewidth=1.5)
            ax.annotate(f"{lab} {t:.2f}\n리콜 {y:.1%} · 특이도 {r['특이도']:.1%}",
                        (x, y), xytext=(0.52, 0.30 if lab.startswith("Youden") else 0.12), textcoords="axes fraction",
                        fontsize=10.5, color=col, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=col, lw=1),
                        arrowprops=dict(arrowstyle="-", color=col, lw=1))
        ax.set_xlabel("1 − 특이도 (오탐률)", fontsize=11)
        ax.set_ylabel("민감도 (리콜)", fontsize=11)
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        fig.tight_layout()
        fig.savefig(out(fname), dpi=200, facecolor="white")
        plt.close(fig)
    return tdf


def tree_shap(pipe, X, n, seed):
    import shap
    pre, model = pipe.named_steps["pre"], pipe.named_steps["model"]
    Xs = X.sample(min(n, len(X)), random_state=seed)
    Xt = pre.transform(Xs)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
    names = [f.split("__", 1)[1] for f in pre.get_feature_names_out()]
    sv = shap.TreeExplainer(model).shap_values(Xt)
    if isinstance(sv, list):          # 예전 shap: 클래스별 리스트
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                  # 새 shap: (행, 변수, 클래스)
        sv = sv[:, :, 1]
    return sv, pd.DataFrame(Xt, columns=names)


def direction(values, shap_col):
    """변수 값이 클수록 SHAP 이 커지면 +, 작아지면 −."""
    if np.std(values) == 0 or np.std(shap_col) == 0:
        return "·"
    r = np.corrcoef(values, shap_col)[0, 1]
    return "↑ 위험" if r > 0.05 else ("↓ 보호" if r < -0.05 else "·")


GROUP_KO = {
    "pneumonia": "폐렴", "uti": "요로감염", "skin": "피부·연조직", "other": "기타 부위",
    "sepsis_only": "패혈증 코드만", "other_infection": "기타 감염 코드", "none": "감염 진단코드 없음",
}
PROFILE = ["Temp_max", "HR_mean", "RR_mean", "MAP_min", "SpO2_min", "WBC_max", "Lactate_max"]


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def group_miss(test, y_te, prob, thr, groups_path, out):
    """감염 의심군(label 1)만 대상으로, 질환군마다 임계값에서 놓친 비율(위음성률 = 1 − 리콜)."""
    from scipy.stats import chi2_contingency
    grp = pd.read_csv(groups_path, usecols=["hadm_id", "infection_group"]).drop_duplicates("hadm_id")
    pos = test.loc[y_te == 1].copy()
    pos = pos.merge(grp, on="hadm_id", how="left")
    pos["infection_group"] = pos["infection_group"].fillna("none").map(lambda g: GROUP_KO.get(g, g))
    pos_idx = np.where(y_te == 1)[0]
    print(f"\n[3-2] 질환군별 놓친 비율 (감염 의심 {len(pos):,}명, 임계값 {thr})")
    rows = []
    for m in prob:
        missed = prob[m][pos_idx] < thr
        pos[f"missed_{m}"] = missed
        all_rate = missed.mean()
        tab = pd.crosstab(pos["infection_group"], missed)
        pchi = chi2_contingency(tab)[1] if tab.shape == (len(tab), 2) and len(tab) > 1 else np.nan
        for g, d in pos.groupby("infection_group"):
            k, n = int(d[f"missed_{m}"].sum()), len(d)
            lo, hi = wilson(k, n)
            flag = "전체보다 많이 놓침" if lo > all_rate else ("전체보다 적게 놓침" if hi < all_rate else "")
            rows.append({"모델": NAMES[m], "질환군": g, "환자 수": n, "놓친 수": k, "놓친 비율": round(k / n, 3),
                         "95% CI": f"{lo:.3f}–{hi:.3f}", "리콜": round(1 - k / n, 3),
                         "전체 놓친 비율": round(all_rate, 3), "판정": flag,
                         "질환군 간 차이 p(카이제곱)": "<0.001" if pchi < 0.001 else round(pchi, 3)})
    gdf = pd.DataFrame(rows).sort_values(["모델", "놓친 비율"], ascending=[True, False])
    gdf.to_csv(out("group_miss.csv"), index=False, encoding="utf-8-sig")
    x = gdf[gdf["모델"] == NAMES["XGB"]]
    print(x[["질환군", "환자 수", "놓친 수", "놓친 비율", "95% CI", "판정"]].to_string(index=False))
    print(f"  질환군 간 차이 (XGBoost, 카이제곱) p = {x['질환군 간 차이 p(카이제곱)'].iloc[0]}")

    # 놓친 환자 vs 잡은 환자의 생체신호·검사 중앙값 (XGBoost 기준) → 왜 놓쳤는지
    cols = [c for c in PROFILE if c in pos]
    prof = []
    for g, d in pos.groupby("infection_group"):
        for status, dd in [("놓침", d[d["missed_XGB"]]), ("잡음", d[~d["missed_XGB"]])]:
            prof.append({"질환군": g, "XGBoost 결과": status, "n": len(dd),
                         **{c: round(dd[c].median(), 2) if len(dd) else np.nan for c in cols}})
    pd.DataFrame(prof).to_csv(out("group_miss_profile.csv"), index=False, encoding="utf-8-sig")
    print("  놓친 vs 잡은 환자 중앙값: group_miss_profile.csv")

    # 그림: XGBoost 질환군별 놓친 비율 + 95% CI, 점선 = 전체
    x = x.sort_values("놓친 비율")
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(x) + 1.6))
    yy = np.arange(len(x))
    ci = x["95% CI"].str.split("–", expand=True).astype(float)
    ax.errorbar(x["놓친 비율"], yy, xerr=[x["놓친 비율"] - ci[0], ci[1] - x["놓친 비율"]],
                fmt="o", color=COLORS["XGB"], capsize=4, markersize=8, linewidth=1.8)
    allr = x["전체 놓친 비율"].iloc[0]
    ax.axvline(allr, color="#6b7385", linestyle="--", linewidth=1.2)
    ax.text(allr, len(x) - 0.4, f" 전체 {allr:.1%}", color="#6b7385", fontsize=10, va="bottom")
    for yi, (_, r) in zip(yy, x.iterrows()):
        ax.text(ci.loc[r.name, 1] + 0.01, yi, f"{r['놓친 비율']:.1%}  ({r['놓친 수']}/{r['환자 수']})",
                va="center", fontsize=10)
    ax.set_yticks(yy, x["질환군"], fontsize=12)
    ax.set_xlabel(f"놓친 비율 (임계값 {thr} 미만, 95% CI)", fontsize=11)
    ax.set_xlim(0, min(1, ci[1].max() + 0.2))
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_title("XGBoost가 질환군별로 놓친 감염 의심 비율", loc="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out("fig_group_miss.png"), dpi=200, facecolor="white")
    plt.close(fig)


def odds_ratio_ci(X_tr, y_tr, X_te, y_te, out, tag="", title_note=""):
    """해석용 로지스틱 회귀 (statsmodels): OR + 95% CI + p. 노트북 v2 의 '발표용 해석 모델'과 같은 설정."""
    import statsmodels.api as sm
    vital = [c for c in X_tr.columns if c.endswith("_mean") and c not in ("SBP_mean", "DBP_mean")]
    demo = [c for c in ["age", "gender_male"] if c in X_tr.columns]
    cats = [c for c in CAT if c in X_tr.columns]
    use = demo + vital
    base = {c: X_tr[c].mode()[0] for c in cats}

    def design(df, ref=None):
        X = pd.get_dummies(df[use + cats], columns=cats, dtype=float)
        X = X.drop(columns=[f"{c}_{base[c]}" for c in cats if f"{c}_{base[c]}" in X])
        return X.reindex(columns=ref, fill_value=0.0) if ref is not None else X

    X = design(X_tr)
    rare = [c for c in X.columns if c not in use and X[c].sum() < 10]  # 드문 범주는 추정 불안정
    X = X.drop(columns=rare)
    # 한 범주 안에서 감염/비감염이 한쪽뿐이면(완전 분리) 추정이 무한대로 가서 계산이 깨짐 → 그 범주는 뺌
    ya = np.asarray(y_tr)
    sep = [c for c in X.columns if c not in use and len(set(ya[X[c].values == 1])) < 2]
    if sep:
        print("  한쪽 결과만 있는 범주라 보정에서 뺌:", sep)
        X = X.drop(columns=sep)
    num = [c for c in use if X[c].nunique() > 2]
    mu, sd = X[num].mean(), X[num].std()
    X[num] = (X[num] - mu) / sd
    res = sm.Logit(y_tr.astype(float), sm.add_constant(X.astype(float))).fit(disp=0, maxiter=200)

    Xt = design(X_te, ref=X.columns)
    Xt[num] = (Xt[num] - mu) / sd
    auc = roc_auc_score(y_te, res.predict(sm.add_constant(Xt.astype(float), has_constant="add")))

    ci = res.conf_int()
    t = pd.DataFrame({"열 이름": res.params.index, "OR": np.exp(res.params.values),
                      "CI_low": np.exp(ci[0].values), "CI_high": np.exp(ci[1].values),
                      "p": res.pvalues.values}).query("`열 이름` != 'const'")
    # 생체신호·검사는 모두 24시간(검사는 관찰 창) 평균값이라 이름에서 '평균'을 뺌 (평균동맥압 → '평균 평균동맥압' 방지)
    t["변수"] = t["열 이름"].map(lambda c: KO.get(c[:-5], c) if c.endswith("_mean") else ko_name(c))
    t["1 SD"] = t["열 이름"].map(lambda c: round(sd[c], 2) if c in sd.index else np.nan)
    t["OR (95% CI)"] = [f"{o:.2f} ({lo:.2f}–{hi:.2f})" for o, lo, hi in t[["OR", "CI_low", "CI_high"]].values]
    t["p 값"] = t["p"].map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}")
    t["유의(p<0.05)"] = np.where(t["p"] < 0.05, "O", "")
    t["구분"] = np.where(t["열 이름"].isin(use), "변수", "보정(입원유형·경로)")
    t = t.sort_values(["구분", "OR"], ascending=[False, False])
    cols = ["구분", "변수", "열 이름", "1 SD", "OR (95% CI)", "p 값", "유의(p<0.05)", "OR", "CI_low", "CI_high"]
    t[cols].to_csv(out(f"odds_ratio_ci{tag}.csv"), index=False, encoding="utf-8-sig")
    print(f"\n[5] 해석용 오즈비{title_note} (statsmodels, 1 SD 당, 입원유형·경로 보정, 변수는 관찰 창 평균값) — n={len(X):,}, 해석 모델 test AUROC {auc:.3f}")
    print(t.loc[t["구분"] == "변수", ["변수", "1 SD", "OR (95% CI)", "p 값", "유의(p<0.05)"]].to_string(index=False))

    # forest plot: 변수만 (보정용 입원유형·경로 제외), OR 큰 순서로 위에서부터
    d = t[t["구분"] == "변수"].sort_values("OR")
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(d) + 1.6))
    y = np.arange(len(d))
    sig = d["p"].values < 0.05
    col = np.where(~sig, "#b0b0b0", np.where(d["OR"].values > 1, "#e8833a", "#3b6fb6"))
    ax.errorbar(d["OR"], y, xerr=[d["OR"] - d["CI_low"], d["CI_high"] - d["OR"]], fmt="none", ecolor="#888888", capsize=3)
    ax.scatter(d["OR"], y, c=col, s=60, zorder=3)
    ax.axvline(1, color="black", lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_yticks(y, d["변수"], fontsize=12)
    xmax = d["CI_high"].max()
    for yi, (lab, p) in enumerate(zip(d["OR (95% CI)"], d["p 값"])):
        ax.text(xmax * 1.04, yi, f"{lab}   p {p}", va="center", fontsize=10)
    ax.set_xlim(d["CI_low"].min() / 1.05, xmax * 1.6)
    ax.set_xlabel("보정 오즈비 (95% 신뢰구간, 로그 눈금) · 1 SD 증가당, 성별은 남성 vs 여성", fontsize=11)
    for s_ in ["top", "right"]:
        ax.spines[s_].set_visible(False)
    ax.set_title(f"감염 의심과 관련된 변수{title_note} (회색 = 유의하지 않음)", loc="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out(f"fig_odds_ratio_forest{tag}.png"), dpi=200, facecolor="white")
    plt.close(fig)
    return t



def or_measured_only(X_tr, y_tr, X_te, y_te, out, full, names):
    """결측이 많은 검사는 '실제로 잰 환자만'으로 오즈비를 다시 구해, 채운 값 때문에 부풀려진 건 아닌지 확인."""
    rows = []
    for v in names:
        flag, col = f"{v}_missing", f"{v}_mean"
        if flag not in X_tr or col not in X_tr:
            print(f"\n[5-검증] {v}: {flag} 또는 {col} 열이 없어 건너뜀")
            continue
        mtr, mte = (X_tr[flag] == 0).values, (X_te[flag] == 0).values
        try:
            t = odds_ratio_ci(X_tr[mtr], y_tr[mtr], X_te[mte], y_te[mte], out,
                              tag=f"_{v}_measured", title_note=f" ({KO.get(v, v)} 실측 환자만)")
        except np.linalg.LinAlgError:
            print(f"\n[5-검증] {v}: 실측 환자만으로는 모델 계산이 안 됨 (변수끼리 완전히 겹침) → 건너뜀")
            continue
        a_ = full.set_index("열 이름").loc[col]
        b_ = t.set_index("열 이름").loc[col]
        rows.append({"검사": KO.get(v, v), "실측 환자 수(train)": int(mtr.sum()),
                     "전체(채운 값 포함) OR": a_["OR (95% CI)"], "실측 환자만 OR": b_["OR (95% CI)"],
                     "실측만 p": b_["p 값"],
                     "같은 방향": "O" if (a_["OR"] - 1) * (b_["OR"] - 1) > 0 else "X"})
    if rows:
        r = pd.DataFrame(rows)
        r.to_csv(out("odds_ratio_measured_check.csv"), index=False, encoding="utf-8-sig")
        print("\n[5-검증] 결측 많은 검사: 전체 vs 실제로 잰 환자만")
        print(r.to_string(index=False))
        print("→ 실측 환자만으로도 같은 방향·비슷한 크기면 '채운 값 때문이 아니라 실제 연관'으로 볼 수 있음")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train_imputed.csv")
    ap.add_argument("--test", default="test_imputed.csv")
    ap.add_argument("--out-dir", default="eval")
    ap.add_argument("--threshold", type=float, default=0.44)
    ap.add_argument("--recall-target", type=float, default=0.75)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--shap-n", type=int, default=3000, help="SHAP 계산에 쓸 test 행 수 (RF 가 느림)")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--groups", default=None,
                    help="infection_label.csv (hadm_id, infection_group): 질환군별로 놓친 비율 분석")
    ap.add_argument("--measured-check", default="Bilirubin,Lactate",
                    help="--only-or 때, 이 검사들은 실제로 잰 환자만으로 오즈비를 다시 구해 비교 (쉼표 구분)")
    ap.add_argument("--only-or", action="store_true", help="5) 해석용 오즈비 + 95%% CI 만 계산 (빠름)")
    ap.add_argument("--only-thr", action="store_true", help="1) 교차검증 + 3) 임계값 비교·ROC 그림만 (bootstrap·SHAP 생략)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    out = lambda f: os.path.join(a.out_dir, f)

    train, test = pd.read_csv(a.train), pd.read_csv(a.test)
    X_tr, y_tr = split_xy(train)
    X_te, y_te = split_xy(test)
    cat_cols = [c for c in CAT if c in X_tr]
    num_cols = [c for c in X_tr.columns if c not in cat_cols]
    spw = (y_tr == 0).sum() / (y_tr == 1).sum()
    print(f"train {len(X_tr):,} / test {len(X_te):,}, 변수 {X_tr.shape[1]}개, scale_pos_weight {spw:.3f}")
    if a.only_or:
        full = odds_ratio_ci(X_tr, y_tr, X_te, y_te, out)
        names = [v.strip() for v in a.measured_check.split(",") if v.strip()]
        or_measured_only(X_tr, y_tr, X_te, y_te, out, full, names)
        print(f"\n저장: {out('odds_ratio_ci.csv')}, {out('fig_odds_ratio_forest.png')}, "
              f"{out('odds_ratio_measured_check.csv')}")
        return

    # ---------- 1) 5-fold 교차검증 ----------
    print("\n[1] 5-fold 교차검증 (train 안, 환자 단위·층화 fold)")
    if "fold" not in train:
        raise SystemExit("train 파일에 fold 열이 없습니다. train_model.py 로 다시 만들어 주세요.")
    cv_rows = []
    oof = {m: np.full(len(y_tr), np.nan) for m in NAMES}  # fold 밖 예측 → 임계값은 이걸로 정함 (test 안 봄)
    for k in sorted(train["fold"].unique()):
        tr, va = (train["fold"] != k).values, (train["fold"] == k).values
        for m, pipe in make_models(cat_cols, num_cols, spw).items():
            pipe.fit(X_tr[tr], y_tr[tr])
            p = pipe.predict_proba(X_tr[va])[:, 1]
            oof[m][va] = p
            cv_rows.append({"모델": m, "fold": int(k), "AUROC": roc_auc_score(y_tr[va], p),
                            "AUPRC": average_precision_score(y_tr[va], p)})
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(out("cv_folds.csv"), index=False, encoding="utf-8-sig")
    cv_sum = cv.groupby("모델")[["AUROC", "AUPRC"]].agg(["mean", "std"]).reindex(NAMES)
    cv_sum.columns = [f"{m}_{s}" for m, s in cv_sum.columns]
    cv_sum.to_csv(out("cv_results.csv"), encoding="utf-8-sig")
    for m, r in cv_sum.iterrows():
        print(f"  {NAMES[m]:8s} AUROC {r['AUROC_mean']:.3f} ± {r['AUROC_std']:.3f}   "
              f"AUPRC {r['AUPRC_mean']:.3f} ± {r['AUPRC_std']:.3f}")

    # ---------- 2) test + bootstrap ----------
    models = make_models(cat_cols, num_cols, spw)
    prob = {}
    for m, pipe in models.items():
        pipe.fit(X_tr, y_tr)
        prob[m] = pipe.predict_proba(X_te)[:, 1]

    if a.only_thr:
        threshold_compare(models, y_tr, oof, y_te, prob, a, out)
        print(f"\n저장: {out('threshold_compare.csv')}, {out('fig_roc_youden.png')}")
        return

    print(f"\n[2] test 성능 + bootstrap 95% CI ({a.n_boot}회, 세 모델 같은 resample)")
    rng = np.random.default_rng(42)
    n = len(y_te)
    boot = {m: {"AUROC": [], "AUPRC": []} for m in models}
    done = 0
    while done < a.n_boot:
        idx = rng.integers(0, n, n)
        yb = y_te[idx]
        if yb.min() == yb.max():
            continue
        for m in models:
            boot[m]["AUROC"].append(roc_auc_score(yb, prob[m][idx]))
            boot[m]["AUPRC"].append(average_precision_score(yb, prob[m][idx]))
        done += 1
    rows = []
    for m in models:
        r = {"모델": NAMES[m]}
        for met, f in [("AUROC", roc_auc_score), ("AUPRC", average_precision_score)]:
            lo, hi = np.percentile(boot[m][met], [2.5, 97.5])
            r[met], r[f"{met} 95% CI"] = round(f(y_te, prob[m]), 3), f"{lo:.3f}–{hi:.3f}"
        rows.append(r)
        print(f"  {NAMES[m]:8s} AUROC {r['AUROC']:.3f} ({r['AUROC 95% CI']})   AUPRC {r['AUPRC']:.3f} ({r['AUPRC 95% CI']})")
    pd.DataFrame(rows).to_csv(out("bootstrap_auc.csv"), index=False, encoding="utf-8-sig")

    print("  모델 간 AUROC 차이 (쌍 bootstrap): 95% CI 가 0 을 포함하지 않으면 유의")
    diff_rows = []
    for m1, m2 in [("XGB", "RF"), ("XGB", "LR"), ("RF", "LR")]:
        d = np.array(boot[m1]["AUROC"]) - np.array(boot[m2]["AUROC"])
        obs = roc_auc_score(y_te, prob[m1]) - roc_auc_score(y_te, prob[m2])
        lo, hi = np.percentile(d, [2.5, 97.5])
        pval = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        sig = "유의" if (lo > 0 or hi < 0) else "유의하지 않음"
        diff_rows.append({"비교": f"{NAMES[m1]} − {NAMES[m2]}", "AUROC 차이": round(obs, 3),
                          "95% CI": f"{lo:.3f}–{hi:.3f}", "p(bootstrap)": "<0.001" if pval < 0.001 else round(pval, 3),
                          "결론": sig})
        print(f"    {NAMES[m1]} − {NAMES[m2]}: {obs:+.3f} ({lo:+.3f}–{hi:+.3f}), {sig}")
    pd.DataFrame(diff_rows).to_csv(out("bootstrap_diff.csv"), index=False, encoding="utf-8-sig")

    # AUROC 95% CI 그림
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for i, m in enumerate(models):
        lo, hi = np.percentile(boot[m]["AUROC"], [2.5, 97.5])
        v = roc_auc_score(y_te, prob[m])
        ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="o", color=COLORS[m], capsize=5, markersize=8, linewidth=2)
        ax.text(hi + 0.003, i, f"{v:.3f} ({lo:.3f}–{hi:.3f})", va="center", fontsize=11, color=COLORS[m])
    ax.set_yticks(range(len(models)), [NAMES[m] for m in models], fontsize=12)
    ax.set_xlabel("test AUROC (bootstrap 95% 신뢰구간)", fontsize=11)
    lo_all = min(np.percentile(boot[m]["AUROC"], 2.5) for m in models)
    hi_all = max(np.percentile(boot[m]["AUROC"], 97.5) for m in models)
    ax.set_xlim(lo_all - 0.01, hi_all + 0.05)
    ax.invert_yaxis()
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_title("세 모델 AUROC 비교", loc="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out("fig_auroc_ci.png"), dpi=200, facecolor="white")
    plt.close(fig)

    # ---------- 3) 임계값 비교 ----------
    threshold_compare(models, y_tr, oof, y_te, prob, a, out)

    # ---------- 3-2) 질환군별 놓친 비율 ----------
    if a.groups:
        group_miss(test, y_te, prob, a.threshold, a.groups, out)

    # ---------- 4) 변수 중요도 ----------
    print(f"\n[4] 변수 중요도: LR 오즈비(1 SD 당) vs RF·XGBoost 평균 |SHAP| (test {a.shap_n}행)")
    lr = models["LR"]
    names = [f.split("__", 1)[1] for f in lr.named_steps["pre"].get_feature_names_out()]
    coef = lr.named_steps["model"].coef_[0]
    imp = pd.DataFrame({"열 이름": names, "LR 오즈비(1SD)": np.exp(coef), "LR |계수|": np.abs(coef)})
    imp["LR 방향"] = np.where(coef > 0, "↑ 위험", "↓ 보호")
    for m in ["RF", "XGB"]:
        sv, Xt = tree_shap(models[m], X_te, a.shap_n, 42)
        s = pd.DataFrame({"열 이름": Xt.columns, f"{m} 평균|SHAP|": np.abs(sv).mean(0),
                          f"{m} 방향": [direction(Xt[c].values, sv[:, i]) for i, c in enumerate(Xt.columns)]})
        imp = imp.merge(s, on="열 이름", how="outer")
        try:
            import shap
            plt.figure()
            shap.summary_plot(sv, Xt.rename(columns=ko_name), max_display=a.top, show=False)
            plt.title(f"{NAMES[m]} SHAP 요약 (상위 {a.top}개)", fontsize=13)
            plt.tight_layout()
            plt.savefig(out(f"fig_shap_{m.lower()}.png"), dpi=200, facecolor="white", bbox_inches="tight")
            plt.close("all")
        except Exception as e:  # 그림 실패해도 표는 저장
            print(f"  ({m} SHAP 그림 생략: {e})")
    for col in ["LR |계수|", "RF 평균|SHAP|", "XGB 평균|SHAP|"]:
        imp[col.split()[0] + " 순위"] = imp[col].rank(ascending=False).astype(int)
    imp["변수"] = imp["열 이름"].map(ko_name)
    imp["평균 순위"] = imp[["LR 순위", "RF 순위", "XGB 순위"]].mean(1)
    imp["방향 일치"] = [
        "일치" if len({d for d in (r["LR 방향"], r["RF 방향"], r["XGB 방향"]) if d != "·"}) <= 1 else "불일치"
        for _, r in imp.iterrows()]
    imp = imp.sort_values("평균 순위")
    cols = ["변수", "열 이름", "LR 오즈비(1SD)", "LR 방향", "LR 순위", "RF 평균|SHAP|", "RF 방향", "RF 순위",
            "XGB 평균|SHAP|", "XGB 방향", "XGB 순위", "평균 순위", "방향 일치"]
    imp[cols].to_csv(out("importance_compare.csv"), index=False, encoding="utf-8-sig")
    top = imp.head(a.top)
    print(top[["변수", "LR 오즈비(1SD)", "LR 순위", "RF 순위", "XGB 순위", "방향 일치"]].to_string(index=False))
    for m1, m2 in [("LR", "RF"), ("LR", "XGB"), ("RF", "XGB")]:
        rho = imp[f"{m1} 순위"].corr(imp[f"{m2} 순위"], method="spearman")
        print(f"  순위 상관(Spearman) {NAMES[m1]} vs {NAMES[m2]}: {rho:.2f}")

    # 비교 그림: 상위 변수의 모델별 상대 중요도 (각 모델 최댓값 = 1)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(top) + 1.5))
    y = np.arange(len(top))
    for j, (m, col) in enumerate([("LR", "LR |계수|"), ("RF", "RF 평균|SHAP|"), ("XGB", "XGB 평균|SHAP|")]):
        v = top[col] / imp[col].max()
        ax.barh(y + (j - 1) * 0.27, v, 0.26, color=COLORS[m], label=f"{NAMES[m]} ({'|계수|' if m == 'LR' else '평균 |SHAP|'})")
    ax.set_yticks(y, top["변수"], fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel("상대 중요도 (모델별 최댓값 = 1)", fontsize=11)
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_title("모델별 변수 중요도 비교 (평균 순위 상위)", loc="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out("fig_importance_compare.png"), dpi=200, facecolor="white")
    plt.close(fig)

    # ---------- 5) 해석용 오즈비 + 95% CI ----------
    odds_ratio_ci(X_tr, y_tr, X_te, y_te, out)

    print(f"\n저장 폴더: {a.out_dir}  (cv_results, bootstrap_auc, bootstrap_diff, threshold_compare, "
          f"importance_compare, odds_ratio_ci .csv / fig_auroc_ci, fig_roc_youden, fig_importance_compare, fig_shap_rf, "
          f"fig_shap_xgb, fig_odds_ratio_forest .png)")


if __name__ == "__main__":
    main()
