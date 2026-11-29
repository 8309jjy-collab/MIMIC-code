"""질환군별 '맞춤 변수' 전용 모델: 질환마다 중요한 변수만 골라서 모델을 만들면 기존 모델보다 나은가?

group_models.py 의 다음 단계. 질환군마다 세 모델을 같은 test 환자에게 적용해 비교:
  기존 모델         : 지금까지의 최종 XGBoost (환자 전체, 변수 전부)
  전용 (전체 변수)  : 그 질환 감염 의심 + 전체 비감염으로 학습, 변수 전부           (group_models.py 와 같음)
  전용 (맞춤 변수)  : 위와 같은 환자, 그 질환에서 중요한 '검사·측정 항목' 만 골라 학습

변수 고르는 방법 (train 만 사용, test 는 평가에만)
  1) 변수를 '항목' 단위로 묶음: 체온의 최저·최고·평균·마지막·미측정 → '체온' 한 항목,
     입원유형 원-핫 → '입원유형' 한 항목, 나이·성별·동맥관은 각각 한 항목  (약 21개 항목)
     → 발표에서 "요로감염 모델은 나이·성별·크레아티닌 … 만 본다" 처럼 말할 수 있게
  2) 전용(전체 변수) 모델을 train 으로 학습 → train 일부(--shap-n)에서 평균|SHAP| 을 항목별로 더해 순위
  3) 상위 k 개 항목만 쓰는 모델을 k = 3, 5, 7, 10, 15 로 만들어 train 5-fold CV AUROC 비교
     → 가장 좋은 CV AUROC 에서 --tol(기본 0.005) 이내인 것 중 가장 적은 k 선택 (적게 써도 거의 같으면 적게)
  ※ 순위를 train 전체로 정한 뒤 CV 를 해서 CV 숫자는 살짝 낙관적일 수 있음 (k 고를 때만 씀, test 는 깨끗)

출력 (out-dir, 기본 eval_groups_select/)
  select_summary.csv      ★ 질환군마다 한 줄: 고른 항목, AUROC 세 모델 + 맞춤−기존 차이 CI·p,
                           같은 오경보 수준에서 리콜·놓친 수 (기존 0.431, 전용은 train CV 특이도를 맞춘 임계값)
  fig_select_auroc.png    ★ 질환군별 AUROC: 기존(회색) · 전용 전체 변수(연한 빨강) · 전용 맞춤 변수(빨강)
  fig_select_vars.png     ★ 변수 지도: 행 = 질환군, 열 = 항목, 칸 숫자 = 그 질환에서의 중요도 순위 (색칠 = 골라 씀)
  select_cv.csv           k 별 train CV AUROC (왜 그 k 를 골랐는지)
  select_rank.csv         질환군별 항목 중요도(평균|SHAP| 합)와 순위
  select_threshold.csv    세 모델의 임계값 결과 전부

사용법 (evaluate_models.py, group_models.py 와 같은 폴더)
    & C:\\Users\\USER\\anaconda3\\envs\\univ\\python.exe group_select.py --train train_imputed_mice.csv --test test_imputed_mice.csv --groups infection_label.csv
    일부만: --group-list uti,pneumonia      빨리 확인만: --n-boot 200 --shap-n 1000
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from evaluate_models import CAT, GROUP_KO, KO, split_xy, thr_metrics, tree_shap  # 한글 폰트 설정 포함
from group_models import fit_xgb, pval, thr_for_spec

BASE_C, FULL_C, SEL_C, INK, MUTED = "#8a8f99", "#e3a39b", "#b03a2e", "#222222", "#666666"
STATS = ("_min", "_max", "_mean", "_last", "_missing")
ITEM_KO = {**KO, "admission_type": "입원유형", "admission_location": "입원경로", "gender_male": "성별",
           "MAP": "평균동맥압", "SpO2": "SpO₂"}


def item_of(col):
    """원래 열 이름 또는 원-핫 된 이름 → 항목 이름."""
    for c in CAT:
        if col == c or col.startswith(c + "_"):
            return c
    for s in STATS:
        if col.endswith(s):
            return col[: -len(s)]
    return col


def cv_auc(X, y, folds):
    _, oof, _ = fit_xgb(X, y, folds)
    aucs = [roc_auc_score(y[folds == k], oof[folds == k]) for k in np.unique(folds)]
    return float(np.mean(aucs)), oof


def boot_auc(yt, probs, n, rng):
    keys = list(probs)
    b = {k: [] for k in keys}
    done = 0
    while done < n:
        idx = rng.integers(0, len(yt), len(yt))
        if yt[idx].min() == yt[idx].max():
            continue
        for k in keys:
            b[k].append(roc_auc_score(yt[idx], probs[k][idx]))
        done += 1
    return {k: np.array(v) for k, v in b.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train_imputed_mice.csv")
    ap.add_argument("--test", default="test_imputed_mice.csv")
    ap.add_argument("--groups", default="infection_label.csv")
    ap.add_argument("--group-list", default="all")
    ap.add_argument("--out-dir", default="eval_groups_select")
    ap.add_argument("--threshold", type=float, default=0.431)
    ap.add_argument("--ks", default="3,5,7,10,15", help="시험해 볼 항목 수")
    ap.add_argument("--tol", type=float, default=0.005, help="최고 CV AUROC 에서 이만큼 안이면 더 적은 k 선택")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--shap-n", type=int, default=3000, help="중요도 계산에 쓸 train 행 수")
    ap.add_argument("--small", type=int, default=50)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    out = lambda f: os.path.join(a.out_dir, f)
    gname = lambda g: GROUP_KO.get(g, g)
    ks = [int(k) for k in a.ks.split(",")]

    grp = pd.read_csv(a.groups, usecols=["hadm_id", "infection_group"]).drop_duplicates("hadm_id")
    train, test = pd.read_csv(a.train), pd.read_csv(a.test)
    if "fold" not in train:
        raise SystemExit("train 파일에 fold 열이 없습니다.")
    for d in (train, test):
        d["infection_group"] = d[["hadm_id"]].merge(grp, on="hadm_id", how="left")["infection_group"].fillna("none").values
    X_tr, y_tr = split_xy(train.drop(columns=["infection_group"]))
    X_te, y_te = split_xy(test.drop(columns=["infection_group"]))
    g_tr, g_te = train["infection_group"].values, test["infection_group"].values
    folds = train["fold"].values
    items = list(dict.fromkeys(item_of(c) for c in X_tr.columns))
    cols_of = {it: [c for c in X_tr.columns if item_of(c) == it] for it in items}
    print(f"변수 {X_tr.shape[1]}개 → 항목 {len(items)}개: {', '.join(ITEM_KO.get(i, i) for i in items)}")

    if a.group_list == "all":
        cnt = pd.Series(g_te[y_te == 1]).value_counts()
        groups = [g for g in cnt.index if ((y_tr == 1) & (g_tr == g)).sum() >= 30]
    else:
        groups = [g.strip() for g in a.group_list.split(",") if g.strip()]

    print("\n기존 모델 학습...")
    m_all, oof_all, _ = fit_xgb(X_tr, y_tr, folds)
    p_all = m_all.predict_proba(X_te)[:, 1]
    spec_all = (oof_all[y_tr == 0] < a.threshold).mean()

    rng = np.random.default_rng(42)
    summ, cv_rows, rank_rows, thr_rows = [], [], [], []
    for g in groups:
        tr_mask, te_mask = (y_tr == 0) | (g_tr == g), (y_te == 0) | (g_te == g)
        Xg, yg, fg = X_tr[tr_mask].reset_index(drop=True), y_tr[tr_mask], folds[tr_mask]
        Xt, yt = X_te[te_mask], y_te[te_mask]
        n_te = int(yt.sum())
        small = n_te < a.small
        print(f"\n===== {gname(g)} =====  train 감염 의심 {int(yg.sum()):,} / test {n_te:,}" + ("  ⚠ 환자 적음" if small else ""))

        # 전용(전체 변수) + 항목 중요도 (train 에서)
        m_full, oof_full, _ = fit_xgb(Xg, yg, fg)
        sv, Xs = tree_shap(m_full, Xg, a.shap_n, 42)
        imp = pd.Series(np.abs(sv).mean(0), index=[item_of(c) for c in Xs.columns]).groupby(level=0).sum()
        imp = imp.sort_values(ascending=False)
        rank = {it: i + 1 for i, it in enumerate(imp.index)}
        for it, v in imp.items():
            rank_rows.append({"질환군": gname(g), "항목": ITEM_KO.get(it, it), "항목(열)": it,
                              "중요도(평균|SHAP| 합)": round(v, 4), "순위": rank[it]})

        # k 고르기 (train CV)
        res = {}
        for k in [k for k in ks if k < len(imp)]:
            cols = [c for it in imp.index[:k] for c in cols_of[it]]
            res[k], _ = cv_auc(Xg[cols], yg, fg)
            cv_rows.append({"질환군": gname(g), "항목 수 k": k, "변수(열) 수": len(cols), "train CV AUROC": round(res[k], 4)})
        full_cv = float(np.mean([roc_auc_score(yg[fg == k], oof_full[fg == k]) for k in np.unique(fg)]))
        cv_rows.append({"질환군": gname(g), "항목 수 k": len(imp), "변수(열) 수": Xg.shape[1], "train CV AUROC": round(full_cv, 4)})
        best = max(list(res.values()) + [full_cv])
        k_sel = min([k for k, v in res.items() if v >= best - a.tol], default=len(imp))
        sel_items = list(imp.index[:k_sel])
        sel_cols = [c for it in sel_items for c in cols_of[it]]
        print("  k별 train CV AUROC: " + ", ".join(f"{k}개 {v:.3f}" for k, v in res.items()) + f", 전부 {full_cv:.3f}")
        print(f"  → {k_sel}개 항목 선택: {', '.join(ITEM_KO.get(i, i) for i in sel_items)}")

        m_sel, oof_sel, _ = fit_xgb(Xg[sel_cols], yg, fg)
        probs = {"기존": p_all[te_mask], "전용 전체": m_full.predict_proba(Xt)[:, 1],
                 "전용 맞춤": m_sel.predict_proba(Xt[sel_cols])[:, 1]}
        oofs = {"전용 전체": oof_full, "전용 맞춤": oof_sel}
        b = boot_auc(yt, probs, a.n_boot, rng)
        auc = {k: roc_auc_score(yt, p) for k, p in probs.items()}
        ci = {k: np.percentile(v, [2.5, 97.5]) for k, v in b.items()}

        row = {"질환군": gname(g), "test 감염 의심 n": n_te, "주의": "⚠ 환자 적음" if small else "",
               "고른 항목 수": k_sel, "고른 열 수": len(sel_cols), "고른 항목": ", ".join(ITEM_KO.get(i, i) for i in sel_items)}
        for k in probs:
            row[f"AUROC {k}"] = round(auc[k], 3)
            row[f"AUROC {k} 95% CI"] = f"{ci[k][0]:.3f}–{ci[k][1]:.3f}"
            row[f"_lo {k}"], row[f"_hi {k}"] = ci[k]
        for k in ["전용 전체", "전용 맞춤"]:
            dif = b[k] - b["기존"]
            lo, hi = np.percentile(dif, [2.5, 97.5])
            row[f"{k}−기존"] = round(auc[k] - auc["기존"], 3)
            row[f"{k}−기존 95% CI"] = f"{lo:.3f}–{hi:.3f}"
            row[f"{k}−기존 p"] = pval(dif)
        dif = b["전용 맞춤"] - b["전용 전체"]
        row["맞춤−전용전체"] = round(auc["전용 맞춤"] - auc["전용 전체"], 3)
        row["맞춤−전용전체 p"] = pval(dif)

        # 같은 오경보 수준 (임계값은 train CV 로)
        for k in probs:
            t = a.threshold if k == "기존" else thr_for_spec(oofs[k][yg == 0], spec_all)
            m = thr_metrics(yt, probs[k], t)
            thr_rows.append({"질환군": gname(g), "모델": k, "비교": "같은 오경보 수준", **m})
            row[f"리콜 {k}"] = round(m["리콜(민감도)"], 3)
            row[f"놓친 수 {k}"] = int(m["FN"])
            row[f"오경보 {k}"] = int(m["FP"])
        summ.append(row)
        print(f"  AUROC 기존 {auc['기존']:.3f} / 전용 전체 {auc['전용 전체']:.3f} / 전용 맞춤 {auc['전용 맞춤']:.3f} "
              f"(맞춤−기존 {row['전용 맞춤−기존']:+.3f}, p {row['전용 맞춤−기존 p']})")
        print(f"  같은 오경보 수준 리콜: 기존 {row['리콜 기존']:.1%} / 전용 전체 {row['리콜 전용 전체']:.1%} / "
              f"전용 맞춤 {row['리콜 전용 맞춤']:.1%}")

    summ = pd.DataFrame(summ)
    summ.drop(columns=[c for c in summ if c.startswith("_")]).to_csv(out("select_summary.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(cv_rows).to_csv(out("select_cv.csv"), index=False, encoding="utf-8-sig")
    rank_df = pd.DataFrame(rank_rows)
    rank_df.to_csv(out("select_rank.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(thr_rows).to_csv(out("select_threshold.csv"), index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250)
    print("\n[한 표 요약]")
    print(summ[["질환군", "test 감염 의심 n", "주의", "고른 항목 수", "AUROC 기존", "AUROC 전용 전체", "AUROC 전용 맞춤",
                "전용 맞춤−기존 95% CI", "전용 맞춤−기존 p", "리콜 기존", "리콜 전용 맞춤", "놓친 수 기존", "놓친 수 전용 맞춤"]]
          .to_string(index=False))
    print("\n[질환군별 고른 항목]")
    for _, r in summ.iterrows():
        print(f"  {r['질환군']}: {r['고른 항목']}")

    plot_auroc(summ, out)
    plot_vars(summ, rank_df, out)
    print(f"\n저장: {a.out_dir}/ select_summary.csv, fig_select_auroc.png, fig_select_vars.png (★), "
          f"select_cv.csv, select_rank.csv, select_threshold.csv")


def ylab(summ):
    return [f"{g}  (n={n})" + ("  ⚠" if w else "") for g, n, w in zip(summ["질환군"], summ["test 감염 의심 n"], summ["주의"])]


def plot_auroc(summ, out):
    fig, ax = plt.subplots(figsize=(10, 0.85 * len(summ) + 1.8))
    y = np.arange(len(summ))
    spec = [("기존", BASE_C, "기존 모델 (변수 전부)", -0.22), ("전용 전체", FULL_C, "전용 모델 (변수 전부)", 0.0),
            ("전용 맞춤", SEL_C, "전용 모델 (맞춤 변수)", 0.22)]
    for k, c, lab, off in spec:
        v = summ[f"AUROC {k}"]
        ax.errorbar(v, y + off, xerr=[v - summ[f"_lo {k}"], summ[f"_hi {k}"] - v], fmt="o", color=c, capsize=3,
                    markersize=7, lw=1.5, label=lab)
    xmax = max(summ[f"_hi {k}"].max() for k, *_ in spec)
    xmin = min(summ[f"_lo {k}"].min() for k, *_ in spec)
    for yi, (_, r) in zip(y, summ.iterrows()):
        p = r["전용 맞춤−기존 p"]
        sig = isinstance(p, str) or p < 0.05
        ax.text(xmax + 0.012, yi, f"{r['전용 맞춤−기존']:+.3f} (p {p})\n항목 {r['고른 항목 수']}개", va="center",
                fontsize=9.5, color=INK, fontweight="bold" if sig else "normal", linespacing=1.5)
    ax.text(xmax + 0.012, -0.8, "맞춤 − 기존", fontsize=10, color=MUTED, va="center")
    ax.set_yticks(y, ylab(summ), fontsize=11)
    ax.set_ylim(len(summ) - 0.5, -1.15)
    ax.set_xlim(xmin - 0.02, xmax + 0.12)
    ax.set_xlabel("test AUROC (그 질환군 감염 의심 vs 전체 비감염, bootstrap 95% 신뢰구간)", fontsize=10)
    ax.grid(axis="x", color="#eeeeee")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=10, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    ax.set_title("질환마다 변수를 골라 만든 모델 vs 기존 모델", loc="left", fontsize=13, fontweight="bold", pad=28)
    fig.text(0.01, 0.005, "n = test 감염 의심 환자 수 · ⚠ = 환자가 적어 신뢰구간이 넓음 · 굵은 글씨 = p<0.05",
             fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out("fig_select_auroc.png"), dpi=200, facecolor="white")
    plt.close(fig)


def plot_vars(summ, rank_df, out):
    """행 = 질환군, 열 = 항목 (어느 질환이든 골라진 항목만, 많이 골라진 순). 색칠 = 그 질환에서 골라 씀, 숫자 = 순위."""
    gs = list(summ["질환군"])
    k_of = dict(zip(summ["질환군"], summ["고른 항목 수"]))
    r = rank_df[rank_df["질환군"].isin(gs)].pivot(index="질환군", columns="항목", values="순위").reindex(gs)
    chosen = r.le(pd.Series(k_of)[gs].values, axis=0)
    order = chosen.sum().sort_values(ascending=False)
    order = order[order > 0]
    cols = sorted(order.index, key=lambda c: (-order[c], r[c].mean()))
    r, chosen = r[cols], chosen[cols]
    fig, ax = plt.subplots(figsize=(0.95 * len(cols) + 2.8, 0.62 * len(gs) + 1.9))
    for i, g in enumerate(gs):
        for j, c in enumerate(cols):
            sel = chosen.loc[g, c]
            rk = r.loc[g, c]
            shade = SEL_C if sel and rk <= 3 else ("#d9776c" if sel else "#f4f4f4")
            ax.add_patch(plt.Rectangle((j, i), 0.94, 0.9, color=shade, lw=0))
            ax.text(j + 0.47, i + 0.45, f"{int(rk)}", ha="center", va="center", fontsize=10,
                    color="white" if sel else "#aaaaaa", fontweight="bold" if sel else "normal")
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(gs), 0)
    ax.set_xticks(np.arange(len(cols)) + 0.47, [ITEM_KO.get(c, c) for c in cols], rotation=45, ha="right", fontsize=11)
    ax.set_yticks(np.arange(len(gs)) + 0.45, ylab(summ), fontsize=11)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("질환마다 고른 변수 (숫자 = 그 질환에서의 중요도 순위, 색칠 = 골라서 씀, 진한 색 = 1~3위)",
                 loc="left", fontsize=12, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(out("fig_select_vars.png"), dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
