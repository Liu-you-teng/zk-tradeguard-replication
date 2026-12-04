#!/usr/bin/env python3
"""
ZK-TradeGuard 實驗四之一：關鍵結果的統計信賴區間（成對 bootstrap）

讀取實驗一已存檔的測試期預測值（不重新訓練），對下列主要結果計算 95% 信賴區間：
  Elliptic（Weber et al., 2019）
    1. 上線模型 vs 規則式：PR-AUC 差異
    2. Recall = 0.90 時人工複查量降幅（參考值 53.4%）
  本隊合成帳戶圖
    3. 二至三跳制裁中轉召回率：混合模型、GraphSAGE、XGBoost、規則式，及與規則式之差
    4. Recall = 0.90 時人工複查量降幅

兩種重抽法：
  tx    ：以交易為單位重抽（標準作法）
  block ：以時間步為單位整塊重抽（保留同一時間步內的相依性，較保守）
每次重抽都對 5 個亂數種子各算一次再取平均，所以區間同時反映「資料抽樣」與「模型訓練隨機性」。

用法（於 exp4_robustness/ 下執行）：
  python3 run_exp4_bootstrap.py            # 預設 2,000 次重抽
  python3 run_exp4_bootstrap.py --B 500    # 快速版
輸出：../outputs/tables/exp4_bootstrap_ci.csv、exp4_bootstrap_ci.json
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TAB = ROOT / "outputs" / "tables"
sys.path.insert(0, str(ROOT / "exp1_ai_aml"))


def log(m):
    print(f"[INFO] exp4.1 {time.strftime('%H:%M:%S')} {m}", flush=True)


def alerts_for_recall(y, p, r):
    """與實驗一相同：達到召回率 r 所需警示筆數，同分一併列入（保守）。"""
    o = np.argsort(-p, kind="stable")
    ps, ys = p[o], y[o]
    ctp = np.cumsum(ys)
    P = int(ys.sum())
    need = int(math.ceil(r * P - 1e-9))
    if need <= 0:
        return 0
    i = int(np.searchsorted(ctp, need, side="left"))
    thr = ps[min(i, len(ps) - 1)]
    return int(np.searchsorted(-ps, -thr, side="right"))


def load(name):
    f = TAB / f"exp1_predictions_{name}.npz"
    if not f.exists():
        sys.exit(f"[FAIL] exp4.1 找不到 {f}，請先執行實驗一")
    z = np.load(f, allow_pickle=False)
    models = sorted(k[5:] for k in z.files if k.startswith("p_te_"))
    d = dict(y=z["y_te"].astype(np.int8), t=z["t_te"], te_idx=z["te_idx"], seeds=z["seeds"],
             p={m: z[f"p_te_{m}"] for m in models}, thr={m: z[f"thr_{m}"] for m in models})
    log(f"{name}：測試期 {len(d['y']):,} 筆（非法 {int(d['y'].sum()):,}），模型 {models}，種子 {list(d['seeds'])}")
    return d


def pick_production(name, models):
    """沿用實驗一的上線模型（exp1_results.json）；讀不到時 Elliptic 用 rf、合成圖用 xgb。"""
    try:
        J = json.loads((TAB / "exp1_results.json").read_text(encoding="utf-8"))
        prod = J["datasets"][name]["production"]
        if prod in models:
            return prod
    except Exception:
        pass
    return "rf" if name == "elliptic" else "xgb"


def bootstrap(idx_sampler, B, stat_fns, rng):
    out = {k: np.empty(B) for k in stat_fns}
    for b in range(B):
        ii = idx_sampler(rng)
        for k, fn in stat_fns.items():
            out[k][b] = fn(ii)
    return out


def samplers(t):
    n = len(t)
    steps = np.unique(t)
    by_step = {s: np.nonzero(t == s)[0] for s in steps}
    tx = lambda rng: rng.integers(0, n, n)
    block = lambda rng: np.concatenate([by_step[s] for s in rng.choice(steps, len(steps), replace=True)])
    return {"tx": tx, "block": block}


def summarize(point, draws, higher_is_better=True):
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    # 單尾：差異 ≤ 0 的重抽比例（越小越顯著）
    p_le0 = float(np.mean(draws <= 0)) if higher_is_better else float(np.mean(draws >= 0))
    return dict(point=float(point), ci_lo=float(lo), ci_hi=float(hi), share_le0=p_le0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    rows, J = [], {}

    # Elliptic
    E = load("elliptic")
    y, prod = E["y"], pick_production("elliptic", list(E["p"]))
    ns = len(E["seeds"])
    log(f"Elliptic 上線模型：{prod}")

    def ap_mean(m, ii):
        if y[ii].sum() == 0:
            return np.nan
        return float(np.mean([average_precision_score(y[ii], E["p"][m][s][ii]) for s in range(ns)]))

    def red90(m, ii):
        a_rule = np.mean([alerts_for_recall(y[ii], E["p"]["rule"][s][ii], 0.9) for s in range(ns)])
        a_m = np.mean([alerts_for_recall(y[ii], E["p"][m][s][ii], 0.9) for s in range(ns)])
        return 1 - a_m / a_rule if a_rule > 0 else np.nan

    full = np.arange(len(y))
    cmp_models = [m for m in ["rf", "xgb", "sage", "hybrid"] if m in E["p"]]
    fns = {"prauc_diff": lambda ii: ap_mean(prod, ii) - ap_mean("rule", ii)}
    for m in cmp_models:
        fns[f"red90_{m}"] = (lambda mm: (lambda ii: red90(mm, ii)))(m)
    points = {k: fn(full) for k, fn in fns.items()}
    log(f"檢查點估計：上線模型 Recall 0.9 複查降幅 = {points.get('red90_' + prod, float('nan')):.1%}（參考值 53.4%）")
    J["elliptic"] = {"production": prod}
    for mode, smp in samplers(E["t"]).items():
        t0 = time.time()
        dr = bootstrap(smp, args.B, fns, rng)
        log(f"Elliptic {mode} bootstrap {args.B} 次完成（{time.time() - t0:.0f} 秒）")
        for k in fns:
            s = summarize(points[k], dr[k])
            J["elliptic"].setdefault(k, {})[mode] = s
            rows.append(dict(dataset="Elliptic", metric=k, resample=mode, **{kk: round(v, 4) for kk, v in s.items()}))

    # 合成帳戶圖
    S = load("synthetic")
    log("重建合成圖以取得洗錢樣態標籤（固定種子，與實驗一相同）…")
    import run_exp1_ai as X  # noqa: E402
    D = X.generate_synthetic()
    if len(D["typ"]) <= int(S["te_idx"].max()) or not np.array_equal(D["y"][S["te_idx"]].astype(np.int8), S["y"]):
        sys.exit("[FAIL] exp4.1 合成圖重建結果與存檔不一致（可能當初用了 --quick）；請以完整參數重跑實驗一後再執行。")
    typ = np.asarray(D["typ"])[S["te_idx"]]
    ys = S["y"]
    hop = (ys == 1) & (typ == "sanctions_2plus")
    log(f"合成圖測試期二至三跳制裁中轉正例：{int(hop.sum())} 筆")
    prod_s = pick_production("synthetic", list(S["p"]))
    nss = len(S["seeds"])

    def hop_recall(m, ii):
        h = hop[ii]
        if h.sum() == 0:
            return np.nan
        return float(np.mean([(S["p"][m][s][ii][h] >= S["thr"][m][s]).mean() for s in range(nss)]))

    def red90_s(m, ii):
        a_rule = np.mean([alerts_for_recall(ys[ii], S["p"]["rule"][s][ii], 0.9) for s in range(nss)])
        a_m = np.mean([alerts_for_recall(ys[ii], S["p"][m][s][ii], 0.9) for s in range(nss)])
        return 1 - a_m / a_rule if a_rule > 0 else np.nan

    fns = {}
    for m in [m for m in ["hybrid", "sage", "gat", "xgb", "rf", "rule"] if m in S["p"]]:
        fns[f"hop_recall_{m}"] = (lambda mm: (lambda ii: hop_recall(mm, ii)))(m)
    for m in [m for m in ["hybrid", "sage"] if m in S["p"]]:
        fns[f"hop_diff_{m}_vs_rule"] = (lambda mm: (lambda ii: hop_recall(mm, ii) - hop_recall("rule", ii)))(m)
        fns[f"hop_diff_{m}_vs_{prod_s}"] = (lambda mm: (lambda ii: hop_recall(mm, ii) - hop_recall(prod_s, ii)))(m)
    for m in [m for m in ["hybrid", "sage", prod_s] if m in S["p"]]:
        fns[f"red90_{m}"] = (lambda mm: (lambda ii: red90_s(mm, ii)))(m)
    full = np.arange(len(ys))
    points = {k: fn(full) for k, fn in fns.items()}
    J["synthetic"] = {"production": prod_s, "n_hop_positives": int(hop.sum())}
    for mode, smp in samplers(S["t"]).items():
        t0 = time.time()
        dr = bootstrap(smp, args.B, fns, rng)
        log(f"合成圖 {mode} bootstrap {args.B} 次完成（{time.time() - t0:.0f} 秒）")
        for k in fns:
            s = summarize(points[k], dr[k])
            J["synthetic"].setdefault(k, {})[mode] = s
            rows.append(dict(dataset="合成帳戶圖", metric=k, resample=mode, **{kk: round(v, 4) for kk, v in s.items()}))

    TAB.mkdir(parents=True, exist_ok=True)
    with open(TAB / "exp4_bootstrap_ci.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    J["meta"] = dict(B=args.B, seed=args.seed, note="share_le0 = 重抽差異 ≤ 0 的比例（單尾）；block = 以時間步整塊重抽")
    (TAB / "exp4_bootstrap_ci.json").write_text(json.dumps(J, ensure_ascii=False, indent=1), encoding="utf-8")

    print("[INFO] exp4.1 摘要（95% 信賴區間）")
    for r in rows:
        pct = "red90" in r["metric"] or "hop" in r["metric"]
        f_ = (lambda v: f"{v:.1%}") if pct else (lambda v: f"{v:.3f}")
        print(f"[INFO]   {r['dataset']:<6} {r['metric']:<28} {r['resample']:<5} {f_(r['point'])}  "
              f"[{f_(r['ci_lo'])}, {f_(r['ci_hi'])}]  差異≤0 比例 {r['share_le0']:.3f}")
    log(f"寫出 {TAB / 'exp4_bootstrap_ci.csv'}")


if __name__ == "__main__":
    main()
