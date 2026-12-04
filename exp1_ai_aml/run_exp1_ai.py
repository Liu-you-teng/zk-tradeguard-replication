#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ZK-TradeGuard 實驗一：AI 洗錢風險分 R 與貿易信用分 S（純 CPU 版，v1.1）
v1.1 只新增輸出、不改任何模型或亂數：逐時間步 F1（圖 4-3）、第 43 步前後的漏放／審查量拆分、
預測值存檔（Replication Package 用）；計時改用單調時鐘，避免 WSL 校時造成負的訓練時間。

資料（雙模，自動判斷）
  A. Elliptic／Elliptic++ 公開比特幣交易圖（真實標註）：放在 ./data/ 底下任一層即可自動找到
     - Elliptic++：txs_features.csv、txs_classes.csv、txs_edgelist.csv
     - 原版 Elliptic：elliptic_txs_features.csv、elliptic_txs_classes.csv、elliptic_txs_edgelist.csv
       （加 --download 可自動從 PyTorch Geometric 鏡像下載原版）
  B. 本隊合成穩定幣帳戶圖（固定種子，必跑）：含拆分 smurfing、剝皮鏈 peel chain、環狀回流、
     制裁中轉（1 跳／2–3 跳）、TBML 發票高低報，以及薪資發放、造市商循環、OTC 過水、粉塵攻擊等良性干擾
  C. 合成中小企業貿易信用資料（固定種子，必跑）：訓練信用分 S（0–1000）
  合成資料只用於驗證方法與機制，不可當作真實世界的實證結果。

模型（5 個亂數種子，平均 ± 標準差）
  規則式基準線、邏輯斯迴歸、隨機森林、XGBoost、GraphSAGE（方向感知）、GAT、GraphSAGE 嵌入＋XGBoost

輸出（../outputs/）
  tables/table_4_1_ai_metrics.csv          表 4-1 模型指標
  tables/table_4_1_business_metrics.csv    表 4-1 下方商業指標（審查量降幅、STP、漏放率、S 模型 AUC）
  tables/exp1_review_reduction.csv         各召回率目標與各 R_max 下的人工審查量
  tables/exp1_credit_S_metrics.csv         信用分 S 模型指標
  tables/exp1_typology_recall.csv          合成圖各洗錢型態召回率
  tables/exp1_results.json                 完整結果（--plot-only 重畫用）
  figures/fig_4_2_pr_curve_and_review.png  圖 4-2（300 DPI）
  figures/fig_4_2b_synthetic_typology.png  圖 4-2b 合成圖各型態召回率（300 DPI）
  figures/fig_4_3_f1_by_timestep.png       圖 4-3 逐時間步 F1 與暗網市場關閉事件（300 DPI）
  tables/exp1_f1_by_timestep.csv           逐時間步 F1、召回率
  tables/exp1_predictions_<資料集>.npz       每個種子的驗證／測試預測值與門檻

用法
  python3 run_exp1_ai.py                # 自動：找到 Elliptic 就跑 Elliptic＋合成圖，否則只跑合成圖
  python3 run_exp1_ai.py --download     # 先下載原版 Elliptic 再跑
  python3 run_exp1_ai.py --quick        # 冒煙測試（2 個種子、少量 epoch，約 1–2 分鐘）
  python3 run_exp1_ai.py --no-gat       # 跳過 GAT 以縮短時間
  python3 run_exp1_ai.py --plot-only    # 只用 exp1_results.json 重畫圖

純 CPU：不呼叫 .cuda()，PyTorch 一律 device='cpu'；sklearn／XGBoost 一律 n_jobs=-1。
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # 強制不使用 GPU

import argparse
import json
import math
import platform
import shutil
import sys
import time
import traceback
import urllib.request
import warnings
import zipfile
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                                 precision_recall_curve, precision_score, recall_score,
                                 roc_auc_score, roc_curve)
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
except ImportError as exc:
    sys.exit(f"[FAIL] exp1 缺少套件（{exc}）。請執行：python3 -m pip install --user numpy pandas scikit-learn matplotlib")

try:
    import xgboost as xgb
    HAS_XGB = True
    XGB_MAJOR = int(str(xgb.__version__).split(".")[0])
except Exception:
    HAS_XGB = False
    XGB_MAJOR = 0
    from sklearn.ensemble import HistGradientBoostingClassifier

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
    DEVICE = torch.device("cpu")
except Exception:
    HAS_TORCH = False
    DEVICE = None

warnings.filterwarnings("ignore", message=".*sparse.*", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except ImportError:
    pass

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_DIR = HERE / "data"
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
RESULTS_JSON = TAB / "exp1_results.json"
PYG_URL = "https://data.pyg.org/datasets/elliptic"

EPP_FILES = ("txs_features.csv", "txs_classes.csv", "txs_edgelist.csv")
ORIG_FILES = ("elliptic_txs_features.csv", "elliptic_txs_classes.csv", "elliptic_txs_edgelist.csv")

TRAIN_MAX, VAL_MAX, SHOCK_T = 29, 34, 43   # 1–29 訓練、30–34 驗證、35–49 測試；第 43 步暗網市場關閉
TARGET_RECALLS = [0.70, 0.80, 0.90, 0.95]
RMAX_GRID = [20, 30, 40, 50, 60, 70, 80]
REC_GRID = np.linspace(0.0, 1.0, 201)
WL_GRID = np.round(np.arange(0.50, 1.0001, 0.01), 2)
SYN_SEED, CREDIT_SEED = 20261113, 20261114

MODEL_ORDER = ["rule", "lr", "rf", "xgb", "sage", "gat", "hybrid"]
MODEL_ZH = {"rule": "規則式基準線", "lr": "邏輯斯迴歸", "rf": "隨機森林", "xgb": "XGBoost",
            "sage": "GraphSAGE", "gat": "GAT", "hybrid": "GraphSAGE 嵌入＋XGBoost"}
MODEL_EN = {"rule": "Rule baseline", "lr": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost",
            "sage": "GraphSAGE", "gat": "GAT", "hybrid": "GraphSAGE emb. + XGBoost"}
# 類別色依固定順序指派（dataviz 參考色盤 slot 1–6），規則式基準線用中性灰
COLORS = {"rule": "#8a8f98", "lr": "#2a78d6", "rf": "#eb6834", "xgb": "#1baf7a",
          "sage": "#eda100", "gat": "#e87ba4", "hybrid": "#008300"}
TYPO_ZH = {"smurfing": "拆分（smurfing）", "peel_chain": "剝皮鏈（peel chain）", "cycle": "環狀回流",
           "sanctions_1hop": "制裁中轉（1 跳）", "sanctions_2plus": "制裁中轉（2–3 跳）", "tbml": "TBML 發票高低報"}
TYPO_ORDER = ["smurfing", "peel_chain", "cycle", "sanctions_1hop", "sanctions_2plus", "tbml"]

T_START = time.perf_counter()


def log(msg):
    print(f"[INFO] exp1 +{time.perf_counter() - T_START:6.1f}s {msg}", flush=True)


def warn(msg):
    print(f"[WARN] exp1 +{time.perf_counter() - T_START:6.1f}s {msg}", flush=True)


# 1. 資料：Elliptic／Elliptic++ 讀取與下載
def find_elliptic():
    if not DATA_DIR.exists():
        return None
    for kind, files in (("elliptic_pp", EPP_FILES), ("elliptic", ORIG_FILES)):
        for f in sorted(DATA_DIR.rglob(files[0])):
            if all((f.parent / x).exists() for x in files):
                return kind, f.parent
    return None


def download_elliptic():
    dest = DATA_DIR / "elliptic"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ORIG_FILES:
        if (dest / name).exists():
            log(f"已存在 {dest / name}，略過下載")
            continue
        url = f"{PYG_URL}/{name}.zip"
        tmp = dest / f"{name}.zip"
        log(f"下載 {url}")
        urllib.request.urlretrieve(url, tmp)
        with zipfile.ZipFile(tmp) as zf:
            members = [m for m in zf.namelist() if m.endswith(name)]
            if not members:
                raise RuntimeError(f"{tmp} 內找不到 {name}")
            with zf.open(members[0]) as src, open(dest / name, "wb") as out:
                shutil.copyfileobj(src, out)
        tmp.unlink()
    log(f"原版 Elliptic 已下載至 {dest}")


def _has_header(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        first = fh.readline().strip().split(",")[0].strip().strip('"')
    try:
        float(first)
        return False
    except ValueError:
        return True


def load_elliptic(kind, d):
    files = EPP_FILES if kind == "elliptic_pp" else ORIG_FILES
    label = "Elliptic++（Elmougy & Liu, 2023）" if kind == "elliptic_pp" else "Elliptic（Weber et al., 2019）"
    cache = DATA_DIR / f"cache_{kind}.npz"
    newest = max((d / f).stat().st_mtime for f in files)
    if cache.exists() and cache.stat().st_mtime >= newest:
        z = np.load(cache, allow_pickle=False)
        log(f"讀取快取 {cache.name}")
        return dict(name=kind, label=label, X=z["X"], y=z["y"], t=z["t"], edges=z["edges"],
                    feat_names=[str(s) for s in z["feat_names"]], typ=None, source=str(d))

    fpath = d / files[0]
    log(f"讀取 {fpath}（{fpath.stat().st_size / 1e6:.0f} MB），第一次約需 10–40 秒...")
    feat = pd.read_csv(fpath, header=0 if _has_header(fpath) else None, low_memory=False)
    ids = pd.to_numeric(feat.iloc[:, 0], errors="coerce").fillna(-1).to_numpy(np.int64)
    tstep = pd.to_numeric(feat.iloc[:, 1], errors="coerce").fillna(0).to_numpy(np.int64)
    body = feat.iloc[:, 2:]
    try:
        X = body.to_numpy(dtype=np.float32)
    except (ValueError, TypeError):
        X = body.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    if isinstance(feat.columns[0], str):
        names = [str(c) for c in feat.columns[2:]]
    elif X.shape[1] == 165:
        names = [f"local_{i}" for i in range(1, 94)] + [f"agg_{i}" for i in range(1, 73)]
    else:
        names = [f"f{i}" for i in range(X.shape[1])]
    del feat, body
    dup = pd.Index(ids).duplicated()
    if dup.any():
        warn(f"特徵檔有 {int(dup.sum())} 筆重複 txId，保留第一筆")
        ids, tstep, X = ids[~dup], tstep[~dup], X[~dup]
    index = pd.Index(ids)

    cpath = d / files[1]
    cls = pd.read_csv(cpath, header=0 if _has_header(cpath) else None, dtype=str)
    cid = pd.to_numeric(cls.iloc[:, 0], errors="coerce").fillna(-1).to_numpy(np.int64)
    lab = cls.iloc[:, 1].astype(str).str.strip().str.lower().map({"1": 1, "2": 0}).fillna(-1).to_numpy(np.int8)
    y = np.full(len(ids), -1, np.int8)
    pos = index.get_indexer(cid)
    ok = pos >= 0
    y[pos[ok]] = lab[ok]

    epath = d / files[2]
    e = pd.read_csv(epath, header=0 if _has_header(epath) else None)
    src = index.get_indexer(pd.to_numeric(e.iloc[:, 0], errors="coerce").fillna(-1).to_numpy(np.int64))
    dst = index.get_indexer(pd.to_numeric(e.iloc[:, 1], errors="coerce").fillna(-1).to_numpy(np.int64))
    keep = (src >= 0) & (dst >= 0) & (src != dst)
    edges = np.unique(np.stack([src[keep], dst[keep]], axis=1), axis=0).astype(np.int64)

    try:
        np.savez(cache, X=X, y=y, t=tstep, edges=edges, feat_names=np.array(names))
    except OSError:
        pass
    return dict(name=kind, label=label, X=X, y=y, t=tstep, edges=edges, feat_names=names, typ=None, source=str(d))


# 2. 資料：合成穩定幣帳戶圖（固定種子）
KIND = dict(retail=0, exchange=1, sme=2, payroll=3, mm=4, otc=5, listed=6, fresh=7)
SYN_FEATS = ["out_cnt", "in_cnt", "log_out_sum", "log_in_sum", "log_amt_mean", "log_amt_max", "amt_cv",
             "uniq_out_cp", "uniq_in_cp", "struct_out_ratio", "struct_in_ratio", "round_ratio", "passthrough",
             "dwell_steps", "burst", "active_steps", "frac_to_exchange", "frac_from_exchange",
             "trade_cnt", "trade_dev_mean", "trade_dev_hi_share", "is_exchange_tag", "is_listed",
             "nbr_listed_cnt", "nbr_fresh_frac", "nbr_logdeg_mean", "nbr_struct_mean", "nbr_exchange_frac"]


class _Reg:
    """節點登錄：出生時間步、類型、洗錢型態、是否非法、是否在制裁名單。"""

    def __init__(self):
        self.parts = []
        self.n = 0

    def add(self, births, kind, typ="", ill=False, lst=False):
        b = np.atleast_1d(np.asarray(births, dtype=np.int64))
        ids = np.arange(self.n, self.n + len(b))
        self.n += len(b)
        self.parts.append((b, np.full(len(b), kind, np.int8), np.full(len(b), typ, dtype=object),
                           np.full(len(b), ill, bool), np.full(len(b), lst, bool)))
        return ids

    def births(self):
        return np.concatenate([p[0] for p in self.parts])

    def arrays(self):
        return [np.concatenate([p[i] for p in self.parts]) for i in range(5)]


class _Tx:
    """轉帳登錄：src、dst、時間步、金額、發票／報關價值比（無發票為 NaN）。"""

    def __init__(self, T):
        self.cols = ([], [], [], [], [])
        self.T = T

    def add(self, s, d, t, a, r=np.nan):
        s, d, t, a, r = np.broadcast_arrays(np.atleast_1d(s), np.atleast_1d(d), np.atleast_1d(t),
                                            np.atleast_1d(a), np.atleast_1d(r))
        if s.size == 0:
            return
        self.cols[0].append(s.astype(np.int64))
        self.cols[1].append(d.astype(np.int64))
        self.cols[2].append(np.clip(t, 1, self.T).astype(np.int64))
        self.cols[3].append(np.round(a.astype(np.float64), 2))
        self.cols[4].append(r.astype(np.float64))

    def arrays(self):
        return [np.concatenate(c) for c in self.cols]


class _Pool:
    """依出生時間取樣「當時已存在」的對手方，權重為 Pareto（偏好依附，產生厚尾度數）。"""

    def __init__(self, ids, births, weights):
        o = np.argsort(births, kind="stable")
        self.ids, self.b, self.cw = ids[o], births[o], np.cumsum(weights[o])

    def sample(self, t, rng):
        t = np.atleast_1d(t)
        cnt = np.searchsorted(self.b, t, side="right")
        ok = cnt > 0
        tot = np.where(ok, self.cw[np.maximum(cnt - 1, 0)], 0.0)
        pos = np.searchsorted(self.cw, rng.random(len(t)) * tot, side="right")
        pos = np.minimum(pos, np.maximum(cnt - 1, 0))
        out = self.ids[pos].copy()
        out[~ok] = -1
        return out


def generate_synthetic(seed=SYN_SEED, scale=1.0, T=49, W=4, label_rate=0.30):
    rng = np.random.default_rng(seed)
    R, X = _Reg(), _Tx(T)
    sc = lambda v: max(2, int(round(v * scale)))

    # 良性實體
    # 各類良性實體的出生時間都分散在 1–49 步，測試期才會出現同樣的干擾樣態
    ex = R.add(np.ones(30), KIND["exchange"])
    otc = R.add(rng.integers(1, T + 1, sc(150)), KIND["otc"])
    mm = R.add(rng.integers(1, T + 1, sc(300)), KIND["mm"])
    pay = R.add(rng.integers(1, T + 1, sc(200)), KIND["payroll"])
    sme = R.add(rng.integers(1, T + 1, sc(4000)), KIND["sme"])
    ret = R.add(rng.integers(1, T + 1, sc(45000)), KIND["retail"])
    dep = R.add(rng.integers(1, T + 1, sc(8000)), KIND["retail"])  # 交易所充值地址（一次性、收到即歸集）
    lst = R.add(rng.integers(1, 41, 40), KIND["listed"], typ="listed", ill=True, lst=True)
    B = R.births()
    seg = rng.random(len(ret))  # 散戶分群：小額 60%、交易員（大額）20%、過水型 20%
    casual, trader, passer = ret[seg < 0.60], ret[(seg >= 0.60) & (seg < 0.80)], ret[seg >= 0.80]

    def pareto(ids, a=1.6):
        return rng.pareto(a, len(ids)) + 1.0

    P_ex, P_otc = _Pool(ex, B[ex], pareto(ex, 1.2)), _Pool(otc, B[otc], pareto(otc))
    P_mm, P_sme, P_ret = _Pool(mm, B[mm], pareto(mm)), _Pool(sme, B[sme], pareto(sme)), _Pool(ret, B[ret], pareto(ret, 3.0))

    def pick(pool, t):
        out = pool.sample(t, rng)
        bad = out < 0
        if bad.any():
            out[bad] = rng.choice(ex, bad.sum())
        return out

    def win_times(births, k):
        return np.minimum(np.repeat(births, k) + rng.integers(0, W, int(k.sum())), T)

    def fix_self(s, d, t):
        same = s == d
        if same.any():
            d[same] = pick(P_ex, t[same])
        return d

    # 散戶：付款給交易所／中小企業／其他散戶（P2P 對象多為低度數錢包），並自交易所提領
    for grp, lam, med, sig in ((casual, 5, None, None), (trader, 4, 4000.0, 1.3)):
        k = rng.poisson(lam, len(grp))
        s, t = np.repeat(grp, k), win_times(B[grp], k)
        u = rng.random(len(s))
        d = np.where(u < 0.25, pick(P_ex, t), np.where(u < 0.50, pick(P_sme, t), pick(P_ret, t)))
        d = fix_self(s, d, t)
        if med is None:
            a = np.where(u < 0.25, rng.lognormal(np.log(300), 1.1, len(s)),
                         np.where(u < 0.50, rng.lognormal(np.log(150), 1.0, len(s)), rng.lognormal(np.log(80), 1.1, len(s))))
        else:
            a = rng.lognormal(np.log(med), sig, len(s))
        rnd = rng.random(len(s)) < 0.20
        a[rnd] = np.maximum(10.0, np.round(a[rnd], -1))
        X.add(s, d, t, a)
        k = rng.poisson(1.2, len(grp))
        d, t = np.repeat(grp, k), win_times(B[grp], k)
        X.add(pick(P_ex, t), d, t, rng.lognormal(np.log(500 if med is None else med), 1.2, len(d)))
    # 過水型散戶：自交易所提領後很快轉給商家或其他錢包（過水的良性干擾）
    k = 1 + rng.poisson(1.5, len(passer))
    d, t = np.repeat(passer, k), win_times(B[passer], k)
    amt = rng.lognormal(np.log(2000), 1.2, len(d))
    X.add(pick(P_ex, t), d, t, amt)
    t2 = np.minimum(t + rng.integers(0, 2, len(d)), T)
    u = rng.random(len(d))
    dd = np.where(u < 0.4, pick(P_sme, t2), np.where(u < 0.8, pick(P_ret, t2), pick(P_ex, t2)))
    X.add(d, fix_self(d, dd, t2), t2, amt * rng.uniform(0.9, 0.999, len(d)))
    # 交易所充值地址：收 1–3 筆後在同步或下一步全數歸集到熱錢包（一次性過水的良性干擾）
    k = 1 + rng.poisson(0.7, len(dep))
    d, t = np.repeat(dep, k), win_times(B[dep], k)
    u = rng.random(len(d))
    srcs = np.where(u < 0.5, pick(P_ret, t), np.where(u < 0.8, pick(P_sme, t), pick(P_otc, t)))
    amt = rng.lognormal(np.log(1500), 1.4, len(d))
    X.add(srcs, d, t, amt)
    tot_in = np.bincount(np.searchsorted(dep, d), weights=amt, minlength=len(dep))
    ts = np.minimum(B[dep] + rng.integers(0, 2, len(dep)) + (k > 1), T)
    X.add(dep, pick(P_ex, ts), ts, tot_in * 0.9995)
    # 自有錢包搬遷鏈：新地址 → 新地址，每跳順手小額消費（剝皮鏈的良性干擾）
    for _ in range(sc(1500)):
        t0 = int(rng.integers(1, T - 2))
        L = int(rng.integers(2, 6))
        tt = np.minimum(t0 + np.cumsum(rng.integers(0, 2, L)) - 1 + 1, T)
        chain = R.add(tt, KIND["retail"])
        A = rng.lognormal(np.log(6000), 1.0)
        X.add(int(pick(P_ex, [int(tt[0])])[0]), chain[0], int(tt[0]), A)
        for j in range(L):
            spend = A * rng.uniform(0.01, 0.05)
            X.add(chain[j], int(pick(P_sme, [int(tt[j])])[0]), int(tt[j]), spend)
            A = (A - spend) * 0.999
            if j < L - 1:
                X.add(chain[j], chain[j + 1], int(tt[j + 1]), A)
            else:
                X.add(chain[j], int(pick(P_ex, [int(tt[j])])[0]), int(tt[j]), A)

    # 中小企業：B2B 貿易款（附發票／報關價值比）與換匯
    k = rng.poisson(6, len(sme))
    s, t = np.repeat(sme, k), win_times(B[sme], k)
    d = fix_self(s, pick(P_sme, t), t)
    ratio = rng.normal(1.0, 0.02, len(s))
    adj = rng.random(len(s)) < 0.12  # 良性干擾：分批出貨、議價調整、匯率差
    ratio[adj] = rng.uniform(0.6, 1.5, adj.sum())
    X.add(s, d, t, rng.lognormal(np.log(15000), 1.0, len(s)), ratio)
    k = rng.poisson(2, len(sme))
    s, t = np.repeat(sme, k), win_times(B[sme], k)
    X.add(s, np.where(rng.random(len(s)) < 0.6, pick(P_ex, t), pick(P_otc, t)), t,
          rng.lognormal(np.log(8000), 1.0, len(s)))
    k = rng.poisson(1.5, len(sme))
    d, t = np.repeat(sme, k), win_times(B[sme], k)
    X.add(pick(P_ex, t), d, t, rng.lognormal(np.log(8000), 1.0, len(d)))

    # 薪資發放服務：大量扇出、金額常落在 3,000 以下（拆分的良性干擾）
    for p in pay:
        b = int(B[p])
        X.add(pick(P_sme, np.full(2, b)), p, b, rng.lognormal(np.log(80000), 0.5, 2))
        for st in range(b, min(b + W, T + 1)):
            m = int(rng.poisson(40))
            if m:
                X.add(p, pick(P_ret, np.full(m, st)), st, rng.lognormal(np.log(1800), 0.45, m))

    # 造市商：彼此循環轉帳（環狀回流的良性干擾）＋大量交易所往來
    for i in mm:
        b = int(B[i])
        for _ in range(int(rng.poisson(8))):
            st = min(b + int(rng.integers(0, W)), T)
            others = [int(o) for o in pick(P_mm, np.full(int(rng.integers(2, 4)), st)) if o != i]
            ring = [int(i)] + others
            if len(ring) < 2:
                continue
            amt = rng.lognormal(np.log(20000), 0.8)
            for j in range(len(ring)):
                X.add(ring[j], ring[(j + 1) % len(ring)], st, amt)
                amt *= 0.999
        m = int(rng.poisson(10))
        tt = np.minimum(b + rng.integers(0, W, m), T)
        X.add(i, pick(P_ex, tt), tt, rng.lognormal(np.log(15000), 1.0, m))
        X.add(pick(P_ex, tt), i, tt, rng.lognormal(np.log(15000), 1.0, m))

    # OTC：收進來馬上轉交易所（過水的良性干擾）
    for o in otc:
        b = int(B[o])
        m = int(rng.poisson(15))
        tt = np.minimum(b + rng.integers(0, W, m), T)
        amt = rng.lognormal(np.log(12000), 1.0, m)
        X.add(np.where(rng.random(m) < 0.5, pick(P_sme, tt), pick(P_ret, tt)), o, tt, amt)
        t2 = np.minimum(tt + rng.integers(0, 2, m), T)
        X.add(o, pick(P_ex, t2), t2, amt * rng.uniform(0.995, 0.9995, m))

    # 粉塵攻擊：制裁地址對隨機散戶灑小額（1 跳曝險的良性干擾）
    m = 300
    src, tgt = rng.choice(lst, m), rng.choice(ret, m)
    tt = np.minimum(B[tgt] + rng.integers(0, W, m), T)
    ok = B[src] <= tt
    X.add(src[ok], tgt[ok], tt[ok], rng.uniform(0.01, 1.0, ok.sum()))

    # 洗錢型態
    def fresh(births, typ):
        return R.add(births, KIND["fresh"], typ=typ, ill=True)

    def origin(t0, typ):
        alive = lst[B[lst] <= t0]
        if len(alive) and rng.random() < 0.3:
            return int(rng.choice(alive))
        o = int(fresh([t0], typ)[0])
        k = int(rng.integers(3, 12))
        X.add(pick(P_ret, np.full(k, t0)), o, t0, rng.lognormal(np.log(3000), 1.0, k))
        return o

    for _ in range(sc(60)):  # 拆分：來源 → 多個人頭（金額略低於申報門檻）→ 歸集 → 交易所
        t0 = int(rng.integers(1, T - 3))
        tau = float(rng.choice([1000.0, 3000.0, 10000.0], p=[0.3, 0.45, 0.25]))
        o = origin(t0, "smurfing")
        k, c = int(rng.integers(8, 31)), int(rng.integers(1, 4))
        S = int(fresh([t0], "smurfing")[0])
        X.add(o, S, t0, k * tau * rng.uniform(0.9, 0.98))
        tm = np.minimum(t0 + rng.integers(0, 2, k), T)
        mules = fresh(tm, "smurfing")
        amt = rng.uniform(0.85 * tau, 0.995 * tau, k)
        half = rng.random(k) < 0.5
        amt[half] = np.round(amt[half], -1)
        X.add(S, mules, tm, amt)
        tc = min(t0 + 1, T)
        cons = fresh(np.full(c, tc), "smurfing")
        X.add(mules, rng.choice(cons, k), np.maximum(np.minimum(tm + 1, T), tc), amt * rng.uniform(0.97, 0.995, k))
        cover = rng.random(k) < 0.5
        X.add(mules[cover], pick(P_ret, tm[cover]), tm[cover], rng.lognormal(np.log(50), 1.0, cover.sum()))
        wd_ = rng.random(k) < 0.3  # 偽裝：人頭帳戶也有一般的交易所提領紀錄
        X.add(pick(P_ex, tm[wd_]), mules[wd_], tm[wd_], rng.lognormal(np.log(300), 1.0, wd_.sum()))
        to = min(tc + 1, T)
        X.add(cons, pick(P_ex, np.full(c, to)), to, amt.sum() * 0.97 / c)

    for _ in range(sc(80)):  # 剝皮鏈：每跳剝一小筆到旁支，餘額轉下一個新地址
        t0 = int(rng.integers(1, T - 3))
        o = origin(t0, "peel_chain")
        L, A, tt = int(rng.integers(6, 21)), rng.lognormal(np.log(40000), 1.0), t0
        prev = int(fresh([tt], "peel_chain")[0])
        X.add(o, prev, tt, A)
        for i in range(L):
            tt = min(tt + int(rng.random() < 0.5), T)
            peel = A * rng.uniform(0.02, 0.08)
            side = int(pick(P_ex, [tt])[0]) if rng.random() < 0.55 else int(fresh([tt], "peel_chain")[0])
            X.add(prev, side, tt, peel)
            if rng.random() < 0.4:  # 偽裝：順手付一筆給商家
                X.add(prev, int(pick(P_sme, [tt])[0]), tt, rng.lognormal(np.log(120), 1.0))
            A = (A - peel) * 0.999
            if i == L - 1:
                X.add(prev, int(pick(P_ex, [tt])[0]), tt, A)
            else:
                nxt = int(fresh([tt], "peel_chain")[0])
                X.add(prev, nxt, tt, A)
                prev = nxt

    for _ in range(sc(120)):  # 環狀回流：資金在 3–6 個新地址間繞 2–4 圈後出場
        t0 = int(rng.integers(1, T - 4))
        k = int(rng.integers(3, 7))
        ring = fresh(np.full(k, t0), "cycle")
        o = origin(t0, "cycle")
        A = rng.lognormal(np.log(8000), 1.0)
        X.add(o, ring[0], t0, A)
        reps = int(rng.integers(2, 5))
        for r in range(reps):
            st = min(t0 + r, T)
            for j in range(k):
                A *= rng.uniform(0.985, 0.999)
                X.add(ring[j], ring[(j + 1) % k], st, A)
        st = min(t0 + reps, T)
        X.add(ring[0], int((pick(P_ex, [st]) if rng.random() < 0.6 else pick(P_sme, [st]))[0]), st, A)
        tc = np.minimum(t0 + rng.integers(0, W, k), T)
        X.add(ring, pick(P_ret, tc), tc, rng.lognormal(np.log(60), 1.0, k))

    for _ in range(sc(600)):  # 制裁中轉：名單地址 → 1–3 跳新地址 → 交易所或中小企業
        # 偽裝型：每一跳的金額、停留時間、順手消費都仿照良性「自有錢包搬遷鏈」，
        # 單看該地址本身幾乎無法區分，唯一訊號是「與名單地址相距幾跳」（多跳曝險機制測試）
        t0 = int(rng.integers(2, T - 3))
        alive = lst[B[lst] <= t0]
        if not len(alive):
            continue
        prev, A, tt = int(rng.choice(alive)), rng.lognormal(np.log(6000), 1.0), t0
        hops = int(rng.choice([1, 2, 3], p=[0.4, 0.35, 0.25]))
        for i in range(hops):
            node = int(fresh([tt], "sanctions_1hop" if i == 0 else "sanctions_2plus")[0])
            X.add(prev, node, tt, A)
            spend = A * rng.uniform(0.01, 0.05)
            X.add(node, int(pick(P_sme, [tt])[0]), tt, spend)
            A = (A - spend) * 0.999
            prev = node
            tt = min(tt + int(rng.integers(0, 2)), T)
        X.add(prev, int((pick(P_ex, [tt]) if rng.random() < 0.6 else pick(P_sme, [tt]))[0]), tt, A)

    for _ in range(sc(120)):  # TBML：人頭進出口商之間發票／報關價值比持續偏離
        t0 = int(rng.integers(1, T - 3))
        E, I = R.add([t0, t0], KIND["sme"], typ="tbml", ill=True)
        m = int(rng.integers(3, 9))
        tt = np.minimum(t0 + rng.integers(0, W, m), T)
        ratio = rng.uniform(1.5, 3.0, m) if rng.random() < 0.65 else rng.uniform(0.25, 0.6, m)
        amt = rng.lognormal(np.log(25000), 0.8, m)
        X.add(I, E, tt, amt, ratio)
        nb = int(rng.integers(1, 3))
        tb = np.minimum(t0 + rng.integers(0, W, nb), T)
        X.add(pick(P_sme, tb), E, tb, rng.lognormal(np.log(15000), 1.0, nb), rng.normal(1.0, 0.02, nb))
        X.add(int(pick(P_otc, [t0])[0]), I, t0, amt.sum() * 1.05)
        te = min(t0 + W - 1, T)
        X.add(E, int(pick(P_ex, [te])[0]), te, amt.sum() * 0.95)

    births, kind, typ, ill, listed = R.arrays()
    s, d, t, a, r = X.arrays()
    n = len(births)
    feats, edges = _synthetic_features(n, births, kind, listed, s, d, t, a, r, W)

    # 部分標註（約 30%）＋少量標籤雜訊；名單地址由電路 C1 直接攔截，不納入 AI 評分
    y_true = ill.astype(np.int8)
    labeled = rng.random(n) < label_rate
    y = np.where(labeled, y_true, -1).astype(np.int8)
    y[labeled & (y_true == 1) & (rng.random(n) < 0.02)] = 0
    y[labeled & (y_true == 0) & (rng.random(n) < 0.003)] = 1
    y[listed] = -1
    typ = np.array([str(x) for x in typ])
    return dict(name="synthetic", label=f"合成穩定幣帳戶圖（seed={seed}）", X=feats, y=y, t=births.astype(np.int64),
                edges=edges, feat_names=list(SYN_FEATS), typ=typ, y_true=y_true, source="generated",
                n_transfers=int(len(s)))


def _synthetic_features(n, births, kind, listed, s, d, t, a, r, W):
    """每個地址只看「出生後 W 個時間步」的觀察窗，避免新舊地址的生命週期差異造成洩漏。"""
    ws = (t >= births[s]) & (t < births[s] + W)
    wd = (t >= births[d]) & (t < births[d] + W)
    so, do_, to_, ao, ro = s[ws], d[ws], t[ws], a[ws], r[ws]
    si, di, ti, ai, ri = d[wd], s[wd], t[wd], a[wd], r[wd]

    def bc(idx, w=None):
        return np.bincount(idx, weights=w, minlength=n).astype(np.float64)

    out_cnt, in_cnt = bc(so), bc(si)
    out_sum, in_sum = bc(so, ao), bc(si, ai)
    node = np.concatenate([so, si])
    amt = np.concatenate([ao, ai])
    tt = np.concatenate([to_, ti])
    rr = np.concatenate([ro, ri])
    tot = out_cnt + in_cnt
    den = np.maximum(tot, 1)
    mean = bc(node, amt) / den
    std = np.sqrt(np.maximum(bc(node, amt ** 2) / den - mean ** 2, 0))
    cv = np.where(mean > 0, std / np.maximum(mean, 1e-9), 0)
    amax = np.zeros(n)
    np.maximum.at(amax, node, amt)

    def uniq(x, y_):
        return bc(np.unique(x.astype(np.int64) * n + y_) // n)

    def band(x):
        return (((x >= 850) & (x < 1000)) | ((x >= 2550) & (x < 3000)) | ((x >= 8500) & (x < 10000))).astype(float)

    s_out = bc(so, band(ao)) / np.maximum(out_cnt, 1)
    s_in = bc(si, band(ai)) / np.maximum(in_cnt, 1)
    rnd = bc(node, (np.abs(amt - np.round(amt, -1)) < 1e-6).astype(float)) / den
    hi = np.maximum(out_sum, in_sum)
    pt = np.where(hi > 0, np.minimum(out_sum, in_sum) / np.maximum(hi, 1e-9), 0)
    fin, fout = np.full(n, np.inf), np.full(n, np.inf)
    np.minimum.at(fin, si, ti)
    np.minimum.at(fout, so, to_)
    both = np.isfinite(fin) & np.isfinite(fout)
    dwell = np.full(n, float(W))
    dwell[both] = np.clip(fout[both] - fin[both], -W, W)
    T2 = int(t.max()) + 2
    key, cnts = np.unique(node * T2 + tt, return_counts=True)
    kn = key // T2
    maxc = np.zeros(n)
    np.maximum.at(maxc, kn, cnts)
    burst, act = maxc / den, bc(kn)
    is_ex = (kind == KIND["exchange"]).astype(float)
    f_to = bc(so, is_ex[do_]) / np.maximum(out_cnt, 1)
    f_from = bc(si, is_ex[di]) / np.maximum(in_cnt, 1)
    has = ~np.isnan(rr)
    dev = np.where(has, np.abs(np.nan_to_num(rr, nan=1.0) - 1.0), 0.0)
    trade = bc(node, has.astype(float))
    tdev = bc(node, dev) / np.maximum(trade, 1)
    thi = bc(node, (has & (dev > 0.4)).astype(float)) / np.maximum(trade, 1)
    lstf = listed.astype(float)

    m = ws | wd
    e = np.unique(np.stack([s[m], d[m]], axis=1), axis=0)
    e = e[e[:, 0] != e[:, 1]].astype(np.int64)
    u = np.concatenate([e[:, 0], e[:, 1]])
    v = np.concatenate([e[:, 1], e[:, 0]])
    deg = bc(u)
    dd = np.maximum(deg, 1)
    feats = np.column_stack([
        out_cnt, in_cnt, np.log1p(out_sum), np.log1p(in_sum), np.log1p(mean), np.log1p(amax), cv,
        uniq(so, do_), uniq(si, di), s_out, s_in, rnd, pt, dwell, burst, act, f_to, f_from,
        trade, tdev, thi, is_ex, lstf,
        bc(u, lstf[v]), bc(u, (tot[v] <= 3).astype(float)) / dd, bc(u, np.log1p(deg[v])) / dd,
        bc(u, s_out[v]) / dd, bc(u, is_ex[v]) / dd,
    ]).astype(np.float32)
    return feats, e


# 3. 資料：合成中小企業貿易信用（S 模型）
CREDIT_FEATS = ["years_in_business", "log_revenue", "export_share", "n_buyers", "buyer_hhi",
                "receipt_cycle_days", "late_receipt_ratio", "invoice_customs_match", "invoice_payment_dev",
                "zk_proof_count", "high_risk_dest_share", "debt_ratio", "jcic_inquiries_6m", "prior_overdue",
                "fx_volatility"] + [f"industry_{i}" for i in range(6)]


def generate_credit(seed=CREDIT_SEED, n=20000, target_pd=0.04):
    rng = np.random.default_rng(seed)
    years = rng.gamma(2.2, 4.0, n) + 0.5
    log_rev = rng.normal(np.log(6e7), 1.0, n)
    export_share = rng.beta(2, 2, n)
    n_buyers = 1 + rng.poisson(4, n)
    hhi = 1.0 / n_buyers + rng.beta(2, 3, n) * (1 - 1.0 / n_buyers)
    cycle = rng.lognormal(np.log(45), 0.35, n)
    late = rng.beta(1.2, 12, n)
    match = rng.beta(30, 1.5, n)
    inv_dev = np.abs(rng.normal(0, 0.03, n)) + rng.binomial(1, 0.05, n) * rng.uniform(0.2, 0.8, n)
    zk_cnt = rng.poisson(np.exp(0.4 * np.log1p(years) + 1.0))
    hr = rng.beta(1, 15, n)
    debt = rng.beta(3, 4, n)
    inq = rng.poisson(1.0, n)
    overdue = rng.binomial(1, 0.06, n)
    fxv = rng.uniform(0.02, 0.15, n)
    ind = rng.integers(0, 6, n)
    ind_risk = np.array([-0.2, 0.0, 0.1, 0.25, -0.1, 0.35])[ind]
    # 資料生成機制（可稽核）：線性項＋交互作用＋門檻效果＋不可觀察的異質性
    lin = (-0.35 * np.log1p(years) - 0.25 * (log_rev - np.log(6e7)) + 3.0 * late + 0.9 * hhi
           + 0.012 * (cycle - 45) - 2.0 * (match - 0.95) + 2.5 * inv_dev + 1.8 * hr
           + 2.5 * np.maximum(debt - 0.65, 0) + 0.9 * overdue + 0.18 * inq - 0.08 * np.log1p(zk_cnt)
           + 1.5 * late * hhi + ind_risk)
    noise = rng.normal(0, 1.0, n)
    lo, hi = -15.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(mid + lin + noise)))).mean() < target_pd:
            lo = mid
        else:
            hi = mid
    p = 1 / (1 + np.exp(-(mid + lin + noise)))
    y = (rng.random(n) < p).astype(np.int8)
    onehot = np.eye(6)[ind]
    Xc = np.column_stack([years, log_rev, export_share, n_buyers, hhi, cycle, late, match, inv_dev, zk_cnt,
                          hr, debt, inq, overdue, fxv, onehot]).astype(np.float32)
    return Xc, y


def pd_to_S(pd_):
    """信用分 S（0–1000）：odds 20:1（PD ≈ 4.8%）對應 600 分，PDO = 60。"""
    pd_ = np.clip(pd_, 1e-4, 1 - 1e-4)
    return np.clip(np.round(600 + (60 / np.log(2)) * np.log(((1 - pd_) / pd_) / 20)), 0, 1000)


# 4. 模型
def dense_transform(X, fit_mask):
    """給 LR／GNN 用：厚尾欄位做 signed log1p，再以訓練期統計量標準化並截斷。"""
    Z = X.astype(np.float32, copy=True)
    amax = np.abs(Z[fit_mask]).max(axis=0)
    heavy = amax > 50
    Z[:, heavy] = np.sign(Z[:, heavy]) * np.log1p(np.abs(Z[:, heavy]))
    mu = Z[fit_mask].mean(axis=0)
    sd = Z[fit_mask].std(axis=0)
    sd[sd < 1e-6] = 1.0
    Z = (Z - mu) / sd
    np.clip(Z, -10, 10, out=Z)
    return Z.astype(np.float32)


def fit_rule(X, y, tr_idx, names, depth=3):
    """規則式基準線：以深度 3 決策樹從訓練期資料萃取 if-then 門檻規則（最多 8 條葉節點規則），
    模擬銀行以少數門檻組合設定的交易監控規則；分數 = 命中規則的訓練期非法比例，同一條規則內無法再排序。"""
    from sklearn.tree import DecisionTreeClassifier, export_text
    dt = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=max(20, len(tr_idx) // 500), random_state=0)
    dt.fit(X[tr_idx], y[tr_idx])
    feats = dt.tree_.feature
    used = [names[i] for i in sorted(set(int(f) for f in feats if f >= 0))]
    desc = [f"深度 {depth} 決策樹萃取 {dt.get_n_leaves()} 條 if-then 門檻規則", "使用欄位：" + "、".join(used)]
    text = export_text(dt, feature_names=[str(nm) for nm in names], decimals=3, show_weights=True)
    return (lambda Xq: dt.predict_proba(Xq)[:, 1]), desc, text


def make_gbm(seed):
    if HAS_XGB:
        kw = dict(n_estimators=800, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.7,
                  min_child_weight=1.0, reg_lambda=1.0, tree_method="hist", n_jobs=-1, random_state=seed,
                  eval_metric="aucpr", early_stopping_rounds=50)
        if XGB_MAJOR >= 2:
            kw["device"] = "cpu"
        return xgb.XGBClassifier(**kw)
    return HistGradientBoostingClassifier(max_iter=800, learning_rate=0.05, max_leaf_nodes=63, early_stopping=True,
                                          validation_fraction=0.15, n_iter_no_change=50, random_state=seed)


def fit_gbm(model, Xtr, ytr, Xva, yva):
    if HAS_XGB:
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    else:
        model.fit(Xtr, ytr)
    return model


def timed_predict(fn, Xq, repeats=3):
    ts = []
    out = None
    for _ in range(repeats):
        s = time.perf_counter()
        out = fn(Xq)
        ts.append(time.perf_counter() - s)
    return out, float(np.median(ts))


if HAS_TORCH:
    class DirSAGE(nn.Module):
        """方向感知 GraphSAGE（mean 聚合）：分開聚合「資金流入」與「資金流出」鄰居。"""

        def __init__(self, d_in, hid=64, emb=64, drop=0.3):
            super().__init__()
            self.l1 = nn.Linear(3 * d_in, hid)          # 第 1 層輸入 [x, mean_in(x), mean_out(x)] 事先算好
            self.l2_self = nn.Linear(hid, emb)
            self.l2_in = nn.Linear(hid, emb, bias=False)
            self.l2_out = nn.Linear(hid, emb, bias=False)
            self.head = nn.Linear(emb, 1)
            self.drop = drop

        def forward(self, X1, A_in, A_out):
            h = F.dropout(F.relu(self.l1(X1)), self.drop, self.training)
            e = F.relu(self.l2_self(h) + self.l2_in(torch.sparse.mm(A_in, h)) + self.l2_out(torch.sparse.mm(A_out, h)))
            return self.head(F.dropout(e, self.drop, self.training)).squeeze(-1), e

    class GATLayer(nn.Module):
        def __init__(self, d_in, d_out, heads, drop=0.2):
            super().__init__()
            self.W = nn.Linear(d_in, heads * d_out, bias=False)
            self.a_src = nn.Parameter(torch.empty(heads, d_out))
            self.a_dst = nn.Parameter(torch.empty(heads, d_out))
            self.bias = nn.Parameter(torch.zeros(heads * d_out))
            nn.init.xavier_uniform_(self.W.weight)
            nn.init.xavier_uniform_(self.a_src)
            nn.init.xavier_uniform_(self.a_dst)
            self.H, self.D, self.drop = heads, d_out, drop

        def forward(self, x, src, dst, dst_exp):
            n = x.size(0)
            h = self.W(x).view(n, self.H, self.D)
            e = F.leaky_relu((h * self.a_src).sum(-1)[src] + (h * self.a_dst).sum(-1)[dst], 0.2)
            with torch.no_grad():
                emax = torch.full((n, self.H), -1e30, dtype=e.dtype).scatter_reduce(
                    0, dst_exp, e, reduce="amax", include_self=True)
            w = torch.exp(e - emax[dst])
            den = torch.zeros(n, self.H, dtype=e.dtype).index_add(0, dst, w)
            alpha = F.dropout(w / (den[dst] + 1e-16), self.drop, self.training)
            out = torch.zeros(n, self.H, self.D, dtype=h.dtype).index_add(0, dst, h[src] * alpha.unsqueeze(-1))
            return out.reshape(n, self.H * self.D) + self.bias

    class GAT(nn.Module):
        def __init__(self, d_in, heads=4, hid=8, emb=32, drop=0.3):
            super().__init__()
            self.g1 = GATLayer(d_in, hid, heads)
            self.g2 = GATLayer(heads * hid, emb, 1)
            self.head = nn.Linear(emb, 1)
            self.drop = drop

        def forward(self, x, src, dst, dst_exp_h, dst_exp_1):
            h = F.dropout(F.elu(self.g1(x, src, dst, dst_exp_h)), self.drop, self.training)
            e = F.elu(self.g2(h, src, dst, dst_exp_1))
            return self.head(F.dropout(e, self.drop, self.training)).squeeze(-1), e


def build_graph_tensors(Z, edges, n):
    """建立 GNN 用的張量（全部在 CPU）。"""
    src = edges[:, 0].astype(np.int64)
    dst = edges[:, 1].astype(np.int64)

    def mean_adj(rows, cols):
        deg = np.bincount(rows, minlength=n).astype(np.float32)
        vals = (1.0 / deg[rows]).astype(np.float32)
        idx = torch.from_numpy(np.stack([rows, cols]).astype(np.int64))
        return torch.sparse_coo_tensor(idx, torch.from_numpy(vals), (n, n), device=DEVICE).coalesce()

    t0 = time.perf_counter()
    Zt = torch.from_numpy(np.ascontiguousarray(Z, dtype=np.float32)).to(DEVICE)
    A_in, A_out = mean_adj(dst, src), mean_adj(src, dst)
    with torch.no_grad():
        X1 = torch.cat([Zt, torch.sparse.mm(A_in, Zt), torch.sparse.mm(A_out, Zt)], dim=1)
    agg_s = time.perf_counter() - t0
    und = np.unique(np.concatenate([edges, edges[:, ::-1]]), axis=0)
    loops = np.arange(n, dtype=np.int64)
    gs = torch.from_numpy(np.concatenate([und[:, 0], loops]).astype(np.int64))
    gd = torch.from_numpy(np.concatenate([und[:, 1], loops]).astype(np.int64))
    return dict(Z=Zt, X1=X1, A_in=A_in, A_out=A_out, agg_s=agg_s, gs=gs, gd=gd)


def train_gnn(arch, G, y, tr_idx, va_idx, seed, max_epochs, patience):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = G["Z"].shape[0]
    if arch == "sage":
        model = DirSAGE(G["Z"].shape[1]).to(DEVICE)
        fwd = lambda: model(G["X1"], G["A_in"], G["A_out"])
        lr = 0.01
    else:
        heads = 4
        dst_exp = G["gd"].view(-1, 1).expand(-1, heads).contiguous()
        dst_exp1 = G["gd"].view(-1, 1).contiguous()
        model = GAT(G["Z"].shape[1], heads=heads).to(DEVICE)
        fwd = lambda: model(G["Z"], G["gs"], G["gd"], dst_exp, dst_exp1)
        lr = 0.005
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    tr = torch.from_numpy(tr_idx.astype(np.int64))
    va = torch.from_numpy(va_idx.astype(np.int64))
    ytr = torch.from_numpy(y[tr_idx].astype(np.float32))
    yva = y[va_idx]
    pos = float(ytr.sum())
    neg = float(len(ytr) - pos)
    pw = torch.tensor(min(10.0, max(1.0, math.sqrt(neg / max(pos, 1.0)))))
    best, best_state, bad, ep = -1.0, None, 0, 0
    t0 = time.perf_counter()
    for ep in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        logit, _ = fwd()
        loss = F.binary_cross_entropy_with_logits(logit[tr], ytr, pos_weight=pw)
        loss.backward()
        opt.step()
        if ep % 5 == 0 or ep == max_epochs:
            model.eval()
            with torch.no_grad():
                lv, _ = fwd()
            ap = average_precision_score(yva, torch.sigmoid(lv[va]).numpy())
            if ap > best + 1e-4:
                best, bad = ap, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 5
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    train_s = time.perf_counter() - t0
    model.eval()
    ts = []
    for _ in range(3):
        s = time.perf_counter()
        with torch.no_grad():
            logit, emb = fwd()
        ts.append(time.perf_counter() - s)
    infer_s = float(np.median(ts)) + (G["agg_s"] if arch == "sage" else 0.0)
    p = torch.sigmoid(logit).numpy().astype(np.float64)
    return dict(p=p, emb=emb.numpy().astype(np.float32), train_s=train_s, infer_ms=1000.0 * infer_s / n,
                epochs=ep, best_val_ap=float(best))


# 5. 評估工具
def safe_auc(y, p):
    try:
        return float(roc_auc_score(y, p))
    except ValueError:
        return float("nan")


def safe_ap(y, p):
    return float(average_precision_score(y, p)) if y.any() else float("nan")


def best_f1_threshold(y, p):
    P, Rr, T = precision_recall_curve(y, p)
    if len(T) == 0:
        return 0.5
    f = 2 * P[:-1] * Rr[:-1] / np.maximum(P[:-1] + Rr[:-1], 1e-12)
    return float(T[int(np.nanargmax(f))])


def evaluate(y, p, thr, t, has_shock):
    pred = p >= thr
    m = dict(precision=float(precision_score(y, pred, zero_division=0)),
             recall=float(recall_score(y, pred, zero_division=0)),
             f1=float(f1_score(y, pred, zero_division=0)),
             pr_auc=safe_ap(y, p), roc_auc=safe_auc(y, p), threshold=float(thr))
    if has_shock:
        post = t >= SHOCK_T
        m["f1_post43"] = float(f1_score(y[post], pred[post], zero_division=0)) if y[post].any() else float("nan")
        m["f1_pre43"] = float(f1_score(y[~post], pred[~post], zero_division=0)) if y[~post].any() else float("nan")
    else:
        m["f1_post43"] = m["f1_pre43"] = float("nan")
    return m


def pr_envelope(y, p):
    P, Rr, _ = precision_recall_curve(y, p)
    o = np.argsort(Rr, kind="stable")
    Rs, Ps = Rr[o], P[o]
    suf = np.maximum.accumulate(Ps[::-1])[::-1]
    idx = np.searchsorted(Rs, REC_GRID, side="left")
    return np.where(idx < len(Rs), suf[np.minimum(idx, len(Rs) - 1)], np.nan)


def alerts_for_recall(y, p, targets):
    """達到目標召回率所需的警示筆數；同分者一併列入（保守）。"""
    o = np.argsort(-p, kind="stable")
    ps, ys = p[o], y[o]
    ctp = np.cumsum(ys)
    P = int(ys.sum())
    out = []
    for r in np.atleast_1d(targets):
        need = int(math.ceil(r * P - 1e-9))
        if need <= 0:
            out.append(0)
            continue
        i = int(np.searchsorted(ctp, need, side="left"))
        thr = ps[min(i, len(ps) - 1)]
        out.append(int(np.searchsorted(-ps, -thr, side="right")))
    return np.array(out, dtype=np.int64)


def mstd(vals):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0


def fmt(m, s, d=3, pct=False):
    if not np.isfinite(m):
        return "—"
    if pct:
        return f"{100 * m:.1f}% ± {100 * s:.1f}"
    return f"{m:.{d}f} ± {s:.{d}f}"


# 6. 單一資料集的完整實驗（R 模型）
def run_dataset(D, args, seeds):
    X, y, t, edges = D["X"], D["y"], D["t"], D["edges"]
    n = len(y)
    lab = y >= 0
    tr_idx = np.nonzero(lab & (t <= TRAIN_MAX))[0]
    va_idx = np.nonzero(lab & (t > TRAIN_MAX) & (t <= VAL_MAX))[0]
    te_idx = np.nonzero(lab & (t > VAL_MAX))[0]
    test_period = np.nonzero(t > VAL_MAX)[0]
    y_tr, y_va, y_te, t_te = y[tr_idx], y[va_idx], y[te_idx], t[te_idx]
    has_shock = D["name"] != "synthetic" and t.max() >= SHOCK_T
    info = dict(label=D["label"], source=D["source"], n_nodes=int(n), n_edges=int(len(edges)), n_features=int(X.shape[1]),
                n_labeled=int(lab.sum()), n_illicit=int((y == 1).sum()), n_licit=int((y == 0).sum()),
                n_train=int(len(tr_idx)), n_val=int(len(va_idx)), n_test=int(len(te_idx)),
                test_illicit=int(y_te.sum()), n_test_period_nodes=int(len(test_period)),
                split="時間步 1–29 訓練、30–34 驗證、35–49 測試（只用有標註節點計分）")
    if D.get("n_transfers"):
        info["n_transfers"] = D["n_transfers"]
    log(f"[{D['name']}] 節點 {n:,}、邊 {len(edges):,}、特徵 {X.shape[1]}；訓練/驗證/測試 = "
        f"{len(tr_idx):,}/{len(va_idx):,}/{len(te_idx):,}（測試期非法 {int(y_te.sum())}）")
    if y_tr.sum() == 0 or y_va.sum() == 0 or y_te.sum() == 0:
        raise RuntimeError("訓練、驗證或測試集缺少非法樣本，無法評估")

    fit_mask = t <= TRAIN_MAX
    Z = dense_transform(X, fit_mask)
    models = [m for m in MODEL_ORDER if not (m == "gat" and args.no_gat)]
    res = {m: dict(per_seed=[], p_te=[], p_va=[], p_all=[], status="ok", note="") for m in models}

    rule_score, rule_desc, rule_text = fit_rule(X, y, tr_idx, D["feat_names"])
    log(f"[{D['name']}] 規則式基準線：" + "；".join(rule_desc))
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"exp1_rule_baseline_{D['name']}.txt").write_text(
        f"規則式基準線（{D['label']}）\n" + "\n".join(rule_desc) + "\n\n" + rule_text, encoding="utf-8")

    G = None
    if HAS_TORCH:
        try:
            G = build_graph_tensors(Z, edges, n)
            log(f"[{D['name']}] 圖張量就緒（鄰居特徵聚合 {G['agg_s']:.2f} 秒，GAT 邊數含自環 {len(G['gs']):,}）")
        except Exception:
            traceback.print_exc()
            G = None
    for m in ("sage", "gat", "hybrid"):
        if m in res and G is None:
            res[m]["status"] = "skipped"
            res[m]["note"] = "未安裝 PyTorch" if not HAS_TORCH else "圖張量建立失敗"
    if not HAS_XGB:
        for m in ("xgb", "hybrid"):
            if m in res and res[m]["status"] == "ok":
                res[m]["note"] = "未安裝 xgboost，以 sklearn HistGradientBoosting 代替"

    def record(m, seed, p_all, train_s, infer_ms, extra=None):
        p_va, p_te = p_all[va_idx], p_all[te_idx]
        thr = best_f1_threshold(y_va, p_va)
        met = evaluate(y_te, p_te, thr, t_te, has_shock)
        met.update(seed=seed, train_s=float(train_s), infer_ms_per_tx=float(infer_ms), val_pr_auc=safe_ap(y_va, p_va))
        if extra:
            met.update(extra)
        res[m]["per_seed"].append(met)
        res[m]["p_te"].append(p_te)
        res[m]["p_va"].append(p_va)
        res[m]["p_all"].append(p_all.astype(np.float32))
        log(f"[{D['name']}] seed {seed} {MODEL_ZH[m]:<18} F1 {met['f1']:.3f}｜PR-AUC {met['pr_auc']:.3f}｜"
            f"ROC-AUC {met['roc_auc']:.3f}｜訓練 {train_s:.1f}s")

    for si, seed in enumerate(seeds):
        if si == 0:
            s0 = time.perf_counter()
            p_all = rule_score(X)
            record("rule", seed, p_all, 0.0, 1000 * (time.perf_counter() - s0) / n)
        else:  # 規則式為確定性方法，各種子結果相同
            res["rule"]["per_seed"].append(dict(res["rule"]["per_seed"][0], seed=seed))
            for k in ("p_te", "p_va", "p_all"):
                res["rule"][k].append(res["rule"][k][0])

        s0 = time.perf_counter()
        lr = LogisticRegression(C=1.0, max_iter=3000)
        lr.fit(Z[tr_idx], y_tr)
        tr_s = time.perf_counter() - s0
        p_all, it = timed_predict(lambda q: lr.predict_proba(q)[:, 1], Z)
        record("lr", seed, p_all, tr_s, 1000 * it / n)

        s0 = time.perf_counter()
        rf = RandomForestClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=2, n_jobs=-1, random_state=seed)
        rf.fit(X[tr_idx], y_tr)
        tr_s = time.perf_counter() - s0
        p_all, it = timed_predict(lambda q: rf.predict_proba(q)[:, 1], X, repeats=1)
        record("rf", seed, p_all, tr_s, 1000 * it / n)

        s0 = time.perf_counter()
        gb = fit_gbm(make_gbm(seed), X[tr_idx], y_tr, X[va_idx], y_va)
        tr_s = time.perf_counter() - s0
        p_all, it = timed_predict(lambda q: gb.predict_proba(q)[:, 1], X, repeats=1)
        record("xgb", seed, p_all, tr_s, 1000 * it / n)

        sage_out = None
        if G is not None and res["sage"]["status"] == "ok":
            try:
                sage_out = train_gnn("sage", G, y, tr_idx, va_idx, seed, args.epochs, args.patience)
                record("sage", seed, sage_out["p"], sage_out["train_s"], sage_out["infer_ms"],
                       dict(epochs=sage_out["epochs"]))
            except Exception as exc:
                traceback.print_exc()
                res["sage"]["status"], res["sage"]["note"] = "failed", f"{type(exc).__name__}: {exc}"
        if "gat" in res and G is not None and res["gat"]["status"] == "ok":
            try:
                out = train_gnn("gat", G, y, tr_idx, va_idx, seed, args.gat_epochs, min(args.patience, 20))
                record("gat", seed, out["p"], out["train_s"], out["infer_ms"], dict(epochs=out["epochs"]))
            except Exception as exc:
                traceback.print_exc()
                res["gat"]["status"], res["gat"]["note"] = "failed", f"{type(exc).__name__}: {exc}"
        if sage_out is not None and res["hybrid"]["status"] == "ok":
            try:
                XH = np.hstack([X, sage_out["emb"]])
                s0 = time.perf_counter()
                hb = fit_gbm(make_gbm(seed), XH[tr_idx], y_tr, XH[va_idx], y_va)
                tr_s = sage_out["train_s"] + time.perf_counter() - s0
                p_all, it = timed_predict(lambda q: hb.predict_proba(q)[:, 1], XH, repeats=1)
                record("hybrid", seed, p_all, tr_s, sage_out["infer_ms"] + 1000 * it / n)
            except Exception as exc:
                traceback.print_exc()
                res["hybrid"]["status"], res["hybrid"]["note"] = "failed", f"{type(exc).__name__}: {exc}"
        elif "hybrid" in res and res["hybrid"]["status"] == "ok" and res["sage"]["status"] != "ok":
            res["hybrid"]["status"], res["hybrid"]["note"] = "skipped", "GraphSAGE 未完成"

    done = [m for m in models if res[m]["per_seed"] and len(res[m]["per_seed"]) == len(seeds)]
    for m in models:
        if res[m]["status"] == "ok" and m not in done:
            res[m]["status"] = "partial"

    # 彙整：指標、曲線、審查量
    summary = {}
    for m in done:
        ps = res[m]["per_seed"]
        row = {}
        for key in ("f1", "precision", "recall", "pr_auc", "roc_auc", "f1_post43", "f1_pre43", "threshold",
                    "train_s", "infer_ms_per_tx", "val_pr_auc"):
            row[key] = mstd([p[key] for p in ps])
        env = np.vstack([pr_envelope(y_te, p) for p in res[m]["p_te"]])
        row["pr_curve"] = np.nanmean(env, axis=0)
        row["wl_alerts"] = np.vstack([alerts_for_recall(y_te, p, WL_GRID) for p in res[m]["p_te"]])
        row["target_alerts"] = np.vstack([alerts_for_recall(y_te, p, TARGET_RECALLS) for p in res[m]["p_te"]])
        summary[m] = row

    ml_done = [m for m in done if m != "rule"]
    prod = max(ml_done, key=lambda m: summary[m]["val_pr_auc"][0])
    log(f"[{D['name']}] 上線模型（驗證期 PR-AUC 最高，不看測試集）：{MODEL_ZH[prod]}")

    n_te = len(te_idx)
    rule_alerts = summary["rule"]["target_alerts"][0]
    review_rows = []
    for m in done:
        A = summary[m]["target_alerts"]
        for j, r in enumerate(TARGET_RECALLS):
            share = A[:, j] / n_te
            red = 1 - A[:, j] / max(rule_alerts[j], 1)
            prec = np.array([y_te.sum() * r / max(a, 1) for a in A[:, j]])
            review_rows.append(dict(section="target_recall", dataset=D["name"], model=m, model_zh=MODEL_ZH[m],
                                    setting=f"recall≥{r:.2f}", alerts_mean=float(A[:, j].mean()),
                                    review_share_mean=float(share.mean()), review_share_std=float(share.std(ddof=1)) if len(share) > 1 else 0.0,
                                    approx_precision=float(prec.mean()),
                                    reduction_vs_rule_mean=float(red.mean()), reduction_vs_rule_std=float(red.std(ddof=1)) if len(red) > 1 else 0.0,
                                    rule_alerts=int(rule_alerts[j]), n_test_labeled=int(n_te)))

    # 較保守的比較：在「規則式基準線自己的操作點（驗證期門檻）」所達到的召回率下，模型需要審多少
    r_ps = res["rule"]["per_seed"][0]
    r0 = float(r_ps["recall"])
    rule_alerts0 = int((res["rule"]["p_te"][0] >= r_ps["threshold"]).sum())
    red_op = {}
    for m in done:
        A0 = np.array([alerts_for_recall(y_te, p, [r0])[0] for p in res[m]["p_te"]], dtype=float)
        red = 1 - A0 / max(rule_alerts0, 1)
        red_op[m] = mstd(red)
        review_rows.append(dict(section="rule_operating_point", dataset=D["name"], model=m, model_zh=MODEL_ZH[m],
                                setting=f"recall≥{r0:.3f}（規則式操作點）", alerts_mean=float(A0.mean()),
                                review_share_mean=float((A0 / n_te).mean()), review_share_std=mstd(A0 / n_te)[1],
                                reduction_vs_rule_mean=red_op[m][0], reduction_vs_rule_std=red_op[m][1],
                                rule_alerts=rule_alerts0, n_test_labeled=int(n_te)))

    # R = floor(100 × 校準後機率)；校準器只用驗證期資料擬合
    rgrid = sorted(set(RMAX_GRID + [int(args.rmax)]))
    rmax_stats = {r: dict(stp=[], stp_all=[], recall=[], leak=[], prec=[], share=[]) for r in rgrid}
    R_te_list = []
    for si in range(len(seeds)):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(res[prod]["p_va"][si], y_va)
        R_te = np.clip(np.floor(100 * iso.predict(res[prod]["p_te"][si])), 0, 100)
        R_all = np.clip(np.floor(100 * iso.predict(res[prod]["p_all"][si][test_period].astype(np.float64))), 0, 100)
        R_te_list.append(R_te)
        for r in rgrid:
            flag = R_te >= r
            st = rmax_stats[r]
            st["stp"].append(1 - flag.mean())
            st["stp_all"].append(1 - (R_all >= r).mean())
            rec = flag[y_te == 1].mean()
            st["recall"].append(rec)
            st["leak"].append(1 - rec)
            st["prec"].append(y_te[flag].mean() if flag.any() else float("nan"))
            st["share"].append(flag.mean())
    for r in rgrid:
        st = rmax_stats[r]
        review_rows.append(dict(section="rmax_grid", dataset=D["name"], model=prod, model_zh=MODEL_ZH[prod],
                                setting=f"R_max={r}", review_share_mean=mstd(st["share"])[0], review_share_std=mstd(st["share"])[1],
                                stp_labeled_mean=mstd(st["stp"])[0], stp_all_test_nodes_mean=mstd(st["stp_all"])[0],
                                recall_mean=mstd(st["recall"])[0], leakage_mean=mstd(st["leak"])[0],
                                leakage_std=mstd(st["leak"])[1], precision_mean=mstd(st["prec"])[0],
                                n_test_labeled=int(n_te)))

    j90 = TARGET_RECALLS.index(0.90)
    red90 = 1 - summary[prod]["target_alerts"][:, j90] / max(rule_alerts[j90], 1)
    st60 = rmax_stats[int(args.rmax)]
    business = dict(production_model=prod, production_model_zh=MODEL_ZH[prod],
                    review_reduction_at_recall_0_9=mstd(red90),
                    review_share_model_at_recall_0_9=mstd(summary[prod]["target_alerts"][:, j90] / n_te),
                    review_share_rule_at_recall_0_9=float(rule_alerts[j90] / n_te),
                    rule_recall_at_own_threshold=r0, review_reduction_at_rule_recall=red_op[prod],
                    rmax=int(args.rmax), stp_at_rmax=mstd(st60["stp"]), stp_all_test_nodes_at_rmax=mstd(st60["stp_all"]),
                    leakage_at_rmax=mstd(st60["leak"]), recall_at_rmax=mstd(st60["recall"]),
                    precision_at_rmax=mstd(st60["prec"]))

    # 逐時間步指標與第 43 步（暗網市場關閉）前後拆分
    ts_rows, decomp = [], None
    if has_shock:
        for m in done:
            for st in np.unique(t_te):
                msk = t_te == st
                yy = y_te[msk]
                f1s, recs, precs = [], [], []
                for i in range(len(seeds)):
                    pred = res[m]["p_te"][i][msk] >= res[m]["per_seed"][i]["threshold"]
                    f1s.append(float(f1_score(yy, pred, zero_division=0)) if yy.any() else float("nan"))
                    recs.append(float(pred[yy == 1].mean()) if yy.any() else float("nan"))
                    precs.append(float(yy[pred].mean()) if pred.any() else float("nan"))
                ts_rows.append(dict(dataset=D["name"], model=m, model_zh=MODEL_ZH[m], t=int(st), n_labeled=int(msk.sum()),
                                    n_illicit=int(yy.sum()), f1_mean=mstd(f1s)[0], f1_std=mstd(f1s)[1],
                                    recall_mean=mstd(recs)[0], precision_mean=mstd(precs)[0]))
        post = t_te >= SHOCK_T
        pre = ~post
        ill = y_te == 1
        dec = dict(leak_pre=[], leak_post=[], stp_pre=[], stp_post=[], share_post=[])
        for R_te in R_te_list:
            flag = R_te >= int(args.rmax)
            leaked = ill & ~flag
            dec["leak_pre"].append(leaked[pre].sum() / max(ill[pre].sum(), 1))
            dec["leak_post"].append(leaked[post].sum() / max(ill[post].sum(), 1))
            dec["stp_pre"].append(1 - flag[pre].mean())
            dec["stp_post"].append(1 - flag[post].mean())
            dec["share_post"].append(leaked[post].sum() / max(leaked.sum(), 1))
        rp = res["rule"]["p_te"][0][pre] >= r_ps["threshold"]
        r0_pre = float(rp[y_te[pre] == 1].mean())
        red_op_pre = [1 - alerts_for_recall(y_te[pre], p[pre], [r0_pre])[0] / max(int(rp.sum()), 1) for p in res[prod]["p_te"]]
        rule90_pre = alerts_for_recall(y_te[pre], res["rule"]["p_te"][0][pre], [0.9])[0]
        red90_pre = [1 - alerts_for_recall(y_te[pre], p[pre], [0.9])[0] / max(int(rule90_pre), 1) for p in res[prod]["p_te"]]
        decomp = dict(n_test_illicit_pre43=int(ill[pre].sum()), n_test_illicit_post43=int(ill[post].sum()),
                      leakage_pre43=mstd(dec["leak_pre"]), leakage_post43=mstd(dec["leak_post"]),
                      stp_pre43=mstd(dec["stp_pre"]), stp_post43=mstd(dec["stp_post"]),
                      leaked_share_from_post43=mstd(dec["share_post"]), rule_recall_pre43=r0_pre,
                      review_reduction_pre43_at_rule_recall=mstd(red_op_pre),
                      review_reduction_pre43_at_recall_0_9=mstd(red90_pre))
        log(f"[{D['name']}] R_max={args.rmax} 漏放率：第 43 步前 {decomp['leakage_pre43'][0]:.1%}、後 {decomp['leakage_post43'][0]:.1%}；"
            f"漏放案件 {decomp['leaked_share_from_post43'][0]:.0%} 發生於第 43 步後")

    # 預測值存檔（Replication Package）
    try:
        TAB.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            TAB / f"exp1_predictions_{D['name']}.npz", te_idx=te_idx, y_te=y_te, t_te=t_te, va_idx=va_idx, y_va=y_va,
            seeds=np.array(seeds), **{f"p_te_{m}": np.vstack(res[m]["p_te"]).astype(np.float32) for m in done},
            **{f"p_va_{m}": np.vstack(res[m]["p_va"]).astype(np.float32) for m in done},
            **{f"thr_{m}": np.array([p["threshold"] for p in res[m]["per_seed"]]) for m in done})
    except OSError as exc:
        warn(f"預測值存檔失敗：{exc}")

    typo = None
    if D.get("typ") is not None:
        typo = {}
        typ_te = D["typ"][te_idx]
        for m in done:
            typo[m] = {}
            for ty in TYPO_ORDER:
                mask = (y_te == 1) & (typ_te == ty)
                if mask.sum() == 0:
                    continue
                recs = [float((res[m]["p_te"][i][mask] >= res[m]["per_seed"][i]["threshold"]).mean()) for i in range(len(seeds))]
                typo[m][ty] = dict(n=int(mask.sum()), recall=mstd(recs))

    return dict(info=info, rules=rule_desc, models={m: dict(status=res[m]["status"], note=res[m]["note"]) for m in models},
                summary=summary, per_seed={m: res[m]["per_seed"] for m in done}, done=done, production=prod,
                business=business, review_rows=review_rows, typology=typo, has_shock=has_shock,
                timestep_rows=ts_rows, decomp=decomp,
                rmax_curve={r: dict(recall=mstd(rmax_stats[r]["recall"])[0], share=mstd(rmax_stats[r]["share"])[0]) for r in rgrid},
                n_test=n_te)


# 7. 信用分 S 實驗
def run_credit(args, seeds):
    n = 5000 if args.quick else 20000
    Xc, yc = generate_credit(n=n)
    log(f"[credit] 合成中小企業 {n:,} 家、特徵 {Xc.shape[1]}、違約率 {yc.mean():.2%}")
    out = {m: [] for m in ("lr", "rf", "xgb")}
    for seed in seeds:
        idx = np.arange(n)
        tr, tmp = train_test_split(idx, test_size=0.4, stratify=yc, random_state=seed)
        va, te = train_test_split(tmp, test_size=0.5, stratify=yc[tmp], random_state=seed)
        sc = StandardScaler().fit(Xc[tr])
        fits = {}
        lr = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(Xc[tr]), yc[tr])
        fits["lr"] = lambda q, lr=lr: lr.predict_proba(sc.transform(q))[:, 1]
        rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=5, n_jobs=-1, random_state=seed).fit(Xc[tr], yc[tr])
        fits["rf"] = lambda q, rf=rf: rf.predict_proba(q)[:, 1]
        gb = fit_gbm(make_gbm(seed), Xc[tr], yc[tr], Xc[va], yc[va])
        fits["xgb"] = lambda q, gb=gb: gb.predict_proba(q)[:, 1]
        for m, f in fits.items():
            p_va, p_te = f(Xc[va]), f(Xc[te])
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p_va, yc[va])
            pd_te = iso.predict(p_te)
            S = pd_to_S(pd_te)
            fpr, tpr, _ = roc_curve(yc[te], p_te)
            appr = S >= args.smin
            out[m].append(dict(auc=safe_auc(yc[te], p_te), pr_auc=safe_ap(yc[te], p_te), ks=float(np.max(tpr - fpr)),
                               brier=float(brier_score_loss(yc[te], pd_te)), val_auc=safe_auc(yc[va], p_va),
                               approval_rate=float(appr.mean()),
                               default_rate_approved=float(yc[te][appr].mean()) if appr.any() else float("nan"),
                               default_rate_rejected=float(yc[te][~appr].mean()) if (~appr).any() else float("nan"),
                               S_median=float(np.median(S))))
    summary = {m: {k: mstd([r[k] for r in rows]) for k in rows[0]} for m, rows in out.items()}
    best = max(summary, key=lambda m: summary[m]["val_auc"][0])
    log(f"[credit] 選用模型（驗證期 AUC 最高）：{MODEL_ZH[best]}；測試 AUC {summary[best]['auc'][0]:.3f}")
    return dict(n=n, base_default_rate=float(yc.mean()), smin=int(args.smin), summary=summary, best=best,
                gbm_impl="XGBoost" if HAS_XGB else "HistGradientBoosting")


# 8. 輸出表格
def write_csv(path, rows, columns=None):
    df = pd.DataFrame(rows, columns=columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    log(f"寫出 {path.relative_to(ROOT)}（{len(df)} 列）")


def write_tables(results):
    rows41, rows_bus, rows_rev, rows_typ = [], [], [], []
    for dname, R in results["datasets"].items():
        for m in MODEL_ORDER:
            if m not in R["models"]:
                continue
            st = R["models"][m]
            if m not in R["done"]:
                rows41.append(dict(dataset=dname, dataset_zh=R["info"]["label"], model=m, model_zh=MODEL_ZH[m],
                                   status=st["status"], note=st["note"]))
                continue
            S = R["summary"][m]
            rows41.append(dict(
                dataset=dname, dataset_zh=R["info"]["label"], model=m, model_zh=MODEL_ZH[m], n_seeds=len(R["per_seed"][m]),
                f1_illicit=fmt(*S["f1"]), pr_auc=fmt(*S["pr_auc"]), roc_auc=fmt(*S["roc_auc"]),
                f1_after_t43=fmt(*S["f1_post43"]) if R["has_shock"] else "不適用（合成資料）",
                infer_ms_per_tx=f"{S['infer_ms_per_tx'][0]:.4f}", precision=fmt(*S["precision"]), recall=fmt(*S["recall"]),
                f1_mean=S["f1"][0], f1_std=S["f1"][1], pr_auc_mean=S["pr_auc"][0], pr_auc_std=S["pr_auc"][1],
                roc_auc_mean=S["roc_auc"][0], roc_auc_std=S["roc_auc"][1],
                f1_post43_mean=S["f1_post43"][0], f1_post43_std=S["f1_post43"][1],
                f1_pre43_mean=S["f1_pre43"][0], precision_mean=S["precision"][0], recall_mean=S["recall"][0],
                threshold_mean=S["threshold"][0], val_pr_auc_mean=S["val_pr_auc"][0], train_s_mean=S["train_s"][0],
                infer_ms_per_tx_mean=S["infer_ms_per_tx"][0], is_production=(m == R["production"]),
                status=st["status"], note=st["note"]))
        b = R["business"]
        rows_bus += [
            dict(dataset=dname, metric_key="production_model", metric_zh="上線模型（依驗證期 PR-AUC 選定）",
                 value=b["production_model_zh"], unit="", note="不看測試集"),
            dict(dataset=dname, metric_key="review_reduction_at_recall_0.9", metric_zh="人工審查量降幅（Recall = 0.9 時）",
                 value=fmt(*b["review_reduction_at_recall_0_9"], pct=True), unit="%",
                 note=f"相對規則式基準線；規則需審 {b['review_share_rule_at_recall_0_9']:.1%}、模型需審 {b['review_share_model_at_recall_0_9'][0]:.1%}"),
            dict(dataset=dname, metric_key="review_reduction_at_rule_recall",
                 metric_zh="人工審查量降幅（在規則式基準線自身的召回率下，較保守）",
                 value=fmt(*b["review_reduction_at_rule_recall"], pct=True), unit="%",
                 note=f"規則式於驗證期門檻的測試期召回率 {b['rule_recall_at_own_threshold']:.3f}；建議企劃書並列兩種比較"),
            dict(dataset=dname, metric_key="stp_at_rmax", metric_zh=f"自動放行率 STP（R < {b['rmax']}）",
                 value=fmt(*b["stp_at_rmax"], pct=True), unit="%",
                 note=f"測試期已標註交易；含未標註交易為 {b['stp_all_test_nodes_at_rmax'][0]:.1%}"),
            dict(dataset=dname, metric_key="leakage_at_rmax", metric_zh=f"漏放率（非法交易 R < {b['rmax']} 的比例）",
                 value=fmt(*b["leakage_at_rmax"], pct=True), unit="%", note="= 1 − 召回率"),
            dict(dataset=dname, metric_key="precision_at_rmax", metric_zh=f"轉人工審查中的非法比例（R ≥ {b['rmax']}）",
                 value=fmt(*b["precision_at_rmax"], pct=True), unit="%", note="R = floor(100 × 驗證期 isotonic 校準機率)"),
        ]
        rows_rev += R["review_rows"]
        dc = R.get("decomp")
        if dc:
            rows_bus += [
                dict(dataset=dname, metric_key="leakage_pre_post_t43", metric_zh=f"漏放率拆分（R < {b['rmax']}）：第 43 步前／後",
                     value=f"{dc['leakage_pre43'][0]:.1%} ／ {dc['leakage_post43'][0]:.1%}", unit="%",
                     note=f"測試期非法：前 {dc['n_test_illicit_pre43']} 筆、後 {dc['n_test_illicit_post43']} 筆；"
                          f"漏放案件 {dc['leaked_share_from_post43'][0]:.0%} 發生於第 43 步（暗網市場關閉）後"),
                dict(dataset=dname, metric_key="stp_pre_post_t43", metric_zh=f"自動放行率拆分（R < {b['rmax']}）：第 43 步前／後",
                     value=f"{dc['stp_pre43'][0]:.1%} ／ {dc['stp_post43'][0]:.1%}", unit="%", note=""),
                dict(dataset=dname, metric_key="review_reduction_pre43_at_rule_recall",
                     metric_zh="人工審查量降幅（第 43 步前，規則式操作點）",
                     value=fmt(*dc["review_reduction_pre43_at_rule_recall"], pct=True), unit="%",
                     note=f"規則式第 43 步前召回率 {dc['rule_recall_pre43']:.3f}"),
                dict(dataset=dname, metric_key="review_reduction_pre43_at_recall_0.9",
                     metric_zh="人工審查量降幅（第 43 步前，Recall = 0.9）",
                     value=fmt(*dc["review_reduction_pre43_at_recall_0_9"], pct=True), unit="%", note=""),
            ]
        if R.get("typology"):
            for m, d in R["typology"].items():
                for ty in TYPO_ORDER:
                    if ty in d:
                        rows_typ.append(dict(dataset=dname, model=m, model_zh=MODEL_ZH[m], typology=ty,
                                             typology_zh=TYPO_ZH[ty], n_test_illicit=d[ty]["n"],
                                             recall=fmt(*d[ty]["recall"]), recall_mean=d[ty]["recall"][0],
                                             recall_std=d[ty]["recall"][1]))
    C = results.get("credit")
    rows_cr = []
    if C:
        for m, S in C["summary"].items():
            rows_cr.append(dict(model=m, model_zh=MODEL_ZH[m], auc=fmt(*S["auc"]), pr_auc=fmt(*S["pr_auc"]), ks=fmt(*S["ks"]),
                                brier=fmt(*S["brier"], d=4), approval_rate_at_smin=fmt(*S["approval_rate"], pct=True),
                                default_rate_approved=fmt(*S["default_rate_approved"], pct=True),
                                default_rate_rejected=fmt(*S["default_rate_rejected"], pct=True),
                                auc_mean=S["auc"][0], auc_std=S["auc"][1], ks_mean=S["ks"][0], is_selected=(m == C["best"]),
                                smin=C["smin"], base_default_rate=C["base_default_rate"], n_firms=C["n"],
                                note="合成資料，方法驗證，非實證結論" + ("" if HAS_XGB or m != "xgb" else "；xgboost 未安裝，以 HistGB 代替")))
        S = C["summary"][C["best"]]
        rows_bus += [
            dict(dataset="credit_synthetic", metric_key="S_model_auc", metric_zh="S 模型 AUC（合成資料）",
                 value=fmt(*S["auc"]), unit="", note=f"{MODEL_ZH[C['best']]}；方法驗證，非實證結論"),
            dict(dataset="credit_synthetic", metric_key="S_model_ks", metric_zh="S 模型 KS（合成資料）",
                 value=fmt(*S["ks"]), unit="", note=""),
            dict(dataset="credit_synthetic", metric_key="approval_rate_at_smin", metric_zh=f"S ≥ {C['smin']} 核准比例",
                 value=fmt(*S["approval_rate"], pct=True), unit="%",
                 note=f"核准群違約率 {S['default_rate_approved'][0]:.2%}、拒絕群 {S['default_rate_rejected'][0]:.2%}（母體 {C['base_default_rate']:.2%}）"),
        ]
    write_csv(TAB / "table_4_1_ai_metrics.csv", rows41)
    write_csv(TAB / "table_4_1_business_metrics.csv", rows_bus)
    write_csv(TAB / "exp1_review_reduction.csv", rows_rev)
    if rows_cr:
        write_csv(TAB / "exp1_credit_S_metrics.csv", rows_cr)
    if rows_typ:
        write_csv(TAB / "exp1_typology_recall.csv", rows_typ)
    rows_ts = [r for R in results["datasets"].values() for r in (R.get("timestep_rows") or [])]
    if rows_ts:
        write_csv(TAB / "exp1_f1_by_timestep.csv", rows_ts)


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def results_for_json(results):
    out = dict(meta=results["meta"], credit=results.get("credit"), datasets={})
    for dname, R in results["datasets"].items():
        curves = {}
        for m in R["done"]:
            S = R["summary"][m]
            curves[m] = dict(pr_auc=S["pr_auc"], pr_curve=S["pr_curve"],
                             wl_share_mean=(S["wl_alerts"] / R["n_test"]).mean(axis=0),
                             target_share_mean=(S["target_alerts"] / R["n_test"]).mean(axis=0))
        out["datasets"][dname] = dict(
            info=R["info"], rules=R["rules"], models=R["models"], done=R["done"], production=R["production"],
            business=R["business"], typology=R["typology"], has_shock=R["has_shock"], rmax_curve=R["rmax_curve"],
            timestep=R.get("timestep_rows"), decomp=R.get("decomp"),
            per_seed=R["per_seed"], curves=curves, rec_grid=REC_GRID, wl_grid=WL_GRID, target_recalls=TARGET_RECALLS)
    return to_jsonable(out)


# 9. 圖 4-2
def pick_cjk_font(font_manager):
    if os.environ.get("ZKTG_FORCE_EN") == "1":
        return None
    preferred = ["Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans CJK SC", "Noto Sans TC", "Source Han Sans TW",
                 "Microsoft JhengHei", "PingFang TC", "WenQuanYi Zen Hei", "AR PL UMing TW", "Droid Sans Fallback"]
    names = {f.name for f in font_manager.fontManager.ttflist}
    for nm in preferred:
        if nm in names:
            return nm
    keys = ["notosanscjk", "notoserifcjk", "sourcehan", "wqy", "droidsansfallback", "msjh", "uming", "ukai"]
    for path in font_manager.findSystemFonts():
        low = os.path.basename(path).lower()
        if any(k in low for k in keys):
            try:
                font_manager.fontManager.addfont(path)
                return font_manager.FontProperties(fname=path).get_name()
            except Exception:
                continue
    return None


def plot_figures(J):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        from matplotlib.lines import Line2D
    except ImportError:
        log("缺少 matplotlib，略過繪圖（python3 -m pip install --user matplotlib）")
        return
    font = pick_cjk_font(font_manager)
    zh = font is not None
    if zh:
        plt.rcParams["font.sans-serif"] = [font, "DejaVu Sans"]
        plt.rcParams["font.family"] = "sans-serif"
    else:
        log("提示：找不到中文字型，圖改用英文標籤；sudo apt install fonts-noto-cjk 後重跑 --plot-only")
    plt.rcParams["axes.unicode_minus"] = False
    name = (lambda m: MODEL_ZH[m]) if zh else (lambda m: MODEL_EN[m])
    ink, ink2, grid_c = "#1f2933", "#52606d", "#e4e7eb"

    dsets = J["datasets"]
    primary = next((k for k in ("elliptic_pp", "elliptic") if k in dsets), "synthetic")
    if primary not in dsets:
        log("沒有可繪圖的資料集")
        return
    D = dsets[primary]
    rec_grid, wl_grid = np.array(D["rec_grid"]), np.array(D["wl_grid"])
    prod = D["production"]
    done = [m for m in MODEL_ORDER if m in D["done"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.6), dpi=300)
    handles = []
    for m in done:
        c = D["curves"][m]
        pr = np.array(c["pr_curve"], dtype=float)
        lw = 2.6 if m == prod else 1.6
        ls = "--" if m == "rule" else "-"
        auc_m, auc_s = c["pr_auc"]
        lab = f"{name(m)}（PR-AUC {auc_m:.3f} ± {auc_s:.3f}）" if zh else f"{name(m)} (PR-AUC {auc_m:.3f} ± {auc_s:.3f})"
        if m == prod:
            lab += "*"
        ax1.plot(rec_grid, pr, color=COLORS[m], lw=lw, ls=ls, zorder=4 if m == prod else 3)
        handles.append(Line2D([0], [0], color=COLORS[m], lw=lw, ls=ls, label=lab))
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.02)
    ax1.set_xlabel("召回率（抓到的非法交易比例）" if zh else "Recall")
    ax1.set_ylabel("精確率（警示中真正非法的比例）" if zh else "Precision")
    ax1.set_title("(a) 測試期精確率–召回率曲線（種子平均）" if zh else "(a) Test-period precision-recall (seed mean)",
                  loc="left", fontsize=11, color=ink)

    show = [m for m in ("rule", "xgb", "sage", prod) if m in done]
    show = list(dict.fromkeys(show))
    for m in show:
        sh = np.array(D["curves"][m]["wl_share_mean"], dtype=float)
        ax2.plot(wl_grid, 100 * sh, color=COLORS[m], lw=2.6 if m == prod else 1.6, ls="--" if m == "rule" else "-",
                 zorder=4 if m == prod else 3)
    tr = list(D["target_recalls"])
    j = tr.index(0.9)
    r_share = D["curves"]["rule"]["target_share_mean"][j] * 100
    p_share = D["curves"][prod]["target_share_mean"][j] * 100
    red = D["business"]["review_reduction_at_recall_0_9"][0]
    ax2.axvline(0.9, color=ink2, ls=":", lw=1.1)
    ax2.annotate("", xy=(0.9, p_share), xytext=(0.9, r_share),
                 arrowprops=dict(arrowstyle="<->", color=ink, lw=1.2), zorder=6)
    ax2.plot([0.9], [r_share], marker="o", ms=8, mfc="white", mec=COLORS["rule"], mew=1.8, zorder=7)
    ax2.plot([0.9], [p_share], marker="o", ms=8, mfc="white", mec=COLORS[prod], mew=1.8, zorder=7)
    if red is not None:
        txt = f"Recall = 0.9 時\n人工審查量 −{100 * red:.0f}%" if zh else f"At recall 0.9\nreview workload −{100 * red:.0f}%"
        ax2.text(0.885, (r_share + p_share) / 2, txt, ha="right", va="center", fontsize=9.5, color=ink,
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d9e2ec"))
    rm = D["business"]["rmax"]
    rc = D["rmax_curve"].get(str(rm)) or D["rmax_curve"].get(rm)
    if rc and rc["recall"] is not None and rc["recall"] >= 0.5:
        ax2.plot([rc["recall"]], [100 * rc["share"]], marker="*", ms=13, color=COLORS[prod], mec="white", mew=1.0, zorder=8)
        ax2.annotate(f"R_max = {rm}", xy=(rc["recall"], 100 * rc["share"]), xytext=(-14, 12), textcoords="offset points",
                     ha="right", fontsize=9, color=ink)
    ax2.set_xlim(0.5, 1.0)
    ax2.set_ylim(bottom=0)
    ax2.set_xlabel("召回率（抓到的非法交易比例）" if zh else "Recall")
    ax2.set_ylabel("需人工審查比例（%，測試期已標註交易）" if zh else "Share sent to manual review (%)")
    ax2.set_title("(b) 達到相同召回率所需的人工審查量" if zh else "(b) Manual review needed for a given recall",
                  loc="left", fontsize=11, color=ink)
    for ax in (ax1, ax2):
        ax.grid(True, color=grid_c, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    title = ("圖 4-2　AI 洗錢風險模型 R：PR 曲線與人工審查量" if zh else "Fig. 4-2  AML risk model R: PR curves and review workload")
    fig.suptitle(f"{title}（{D['info']['label']}）" if zh else f"{title} ({primary})", x=0.01, y=0.995, ha="left",
                 fontsize=13, fontweight="bold", color="#102a43")
    fig.legend(handles=handles, loc="lower center", ncol=3 if len(handles) > 4 else len(handles), fontsize=8.6,
               frameon=False, bbox_to_anchor=(0.5, 0.055))
    if primary == "synthetic":
        note = ("資料：本隊合成穩定幣帳戶圖（固定種子），僅驗證方法與機制，非實證結果。" if zh else
                "Data: team-generated synthetic stablecoin graph (fixed seed); method validation only.")
    else:
        note = ("資料：Elliptic（Weber et al., 2019）／Elliptic++（Elmougy & Liu, 2023）；時間步 1–29 訓練、30–34 驗證、35–49 測試；"
                "門檻與上線模型皆於驗證期決定；* 為上線模型；R = floor(100 × 校準機率)。" if zh else
                "Data: Elliptic / Elliptic++; train t1-29, val t30-34, test t35-49; thresholds chosen on validation.")
    fig.text(0.01, 0.012, note, fontsize=7.8, color=ink2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.16, 1, 0.965))
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "fig_4_2_pr_curve_and_review.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    log(f"已輸出 {out.relative_to(ROOT)}")

    if D.get("timestep"):
        rows = D["timestep"]
        tm = [m for m in ("rule", "rf", "xgb", "sage", "hybrid", prod) if m in done]
        tm = list(dict.fromkeys(tm))
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.8), dpi=300, sharex=True,
                                     gridspec_kw=dict(height_ratios=[3, 1.1]))
        hs = []
        for m in tm:
            rr = sorted([r for r in rows if r["model"] == m], key=lambda r: r["t"])
            xs = [r["t"] for r in rr]
            ys = [np.nan if r["f1_mean"] is None else r["f1_mean"] for r in rr]
            lw = 2.6 if m == prod else 1.5
            ls = "--" if m == "rule" else "-"
            a1.plot(xs, ys, color=COLORS[m], lw=lw, ls=ls, marker="o", ms=4 if m == prod else 3, zorder=4 if m == prod else 3)
            hs.append(Line2D([0], [0], color=COLORS[m], lw=lw, ls=ls, marker="o", ms=4,
                             label=name(m) + ("*" if m == prod else "")))
        a1.axvline(SHOCK_T - 0.5, color=ink2, ls=":", lw=1.2)
        a1.text(SHOCK_T - 0.3, 0.97, "第 43 步：暗網市場關閉" if zh else "t43: dark market shutdown", fontsize=9,
                color=ink, va="top")
        a1.set_ylim(0, 1.02)
        a1.set_ylabel("非法類 F1（驗證期門檻）" if zh else "Illicit F1")
        pr = sorted([r for r in rows if r["model"] == prod], key=lambda r: r["t"])
        a2.bar([r["t"] for r in pr], [r["n_illicit"] for r in pr], width=0.7, color="#8a8f98", zorder=3)
        a2.axvline(SHOCK_T - 0.5, color=ink2, ls=":", lw=1.2)
        a2.set_ylabel("非法交易數" if zh else "# illicit")
        a2.set_xlabel("時間步（測試期）" if zh else "Time step (test period)")
        a2.set_xticks([r["t"] for r in pr])
        for ax in (a1, a2):
            ax.grid(True, axis="y", color=grid_c, lw=0.8, zorder=0)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
        a1.set_title("圖 4-3　逐時間步 F1 與第 43 步暗網市場關閉事件" if zh else
                     "Fig. 4-3  Illicit F1 by time step", loc="left", fontsize=13, fontweight="bold", color="#102a43")
        fig.legend(handles=hs, loc="lower center", ncol=len(hs), fontsize=8.8, frameon=False, bbox_to_anchor=(0.5, 0.045))
        dc = D.get("decomp") or {}
        note = ""
        if dc and zh:
            note = (f"R_max = {D['business']['rmax']} 時漏放率：第 43 步前 {dc['leakage_pre43'][0]:.1%}、第 43 步後 "
                    f"{dc['leakage_post43'][0]:.1%}；漏放案件 {dc['leaked_share_from_post43'][0]:.0%} 發生於第 43 步後。"
                    f"* 為上線模型；資料：{D['info']['label']}，種子平均。")
        fig.text(0.01, 0.01, note, fontsize=7.8, color=ink2, ha="left", va="bottom")
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        out = FIG / "fig_4_3_f1_by_timestep.png"
        fig.savefig(out, dpi=300)
        plt.close(fig)
        log(f"已輸出 {out.relative_to(ROOT)}")

    S = dsets.get("synthetic")
    if S and S.get("typology"):
        models = [m for m in ("rule", "rf", "xgb", "sage", "gat", "hybrid") if m in S["typology"]]
        typs = [ty for ty in TYPO_ORDER if any(ty in S["typology"][m] for m in models)]
        if models and typs:
            fig, ax = plt.subplots(figsize=(10, 6.6), dpi=300)
            hgt = 0.8 / len(models)
            for i, m in enumerate(models):
                vals = [S["typology"][m].get(ty, {}).get("recall", [None])[0] for ty in typs]
                vals = [v if v is not None else 0.0 for v in vals]
                ys = np.arange(len(typs)) + (i - (len(models) - 1) / 2) * hgt
                ax.barh(ys, vals, height=hgt * 0.86, color=COLORS[m], label=name(m), zorder=3)
            ax.set_yticks(np.arange(len(typs)))
            ax.set_yticklabels([(TYPO_ZH[ty] if zh else ty) + f"（n={S['typology'][models[0]][ty]['n']}）" for ty in typs])
            ax.invert_yaxis()
            ax.set_xlim(0, 1)
            ax.set_xlabel("召回率（驗證期門檻，種子平均）" if zh else "Recall at validation threshold (seed mean)")
            ax.grid(True, axis="x", color=grid_c, lw=0.8, zorder=0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=len(models), fontsize=8.8,
                       frameon=False, bbox_to_anchor=(0.5, 0.045))
            ax.set_title("圖 4-2b　合成穩定幣帳戶圖：各洗錢型態的召回率" if zh else "Fig. 4-2b  Recall by laundering typology (synthetic)",
                         loc="left", fontsize=13, fontweight="bold", color="#102a43")
            fig.text(0.01, 0.01, "合成資料，僅驗證「多跳曝險需圖模型」的機制，非實證結果；2–3 跳制裁中轉在單筆特徵中看不到名單鄰居。" if zh else
                     "Synthetic data; mechanism check only.", fontsize=7.8, color=ink2, ha="left", va="bottom")
            fig.tight_layout(rect=(0, 0.1, 1, 1))
            out = FIG / "fig_4_2b_synthetic_typology.png"
            fig.savefig(out, dpi=300)
            plt.close(fig)
            log(f"已輸出 {out.relative_to(ROOT)}")


# 10. 主程式
def hardware():
    cpu = platform.processor() or ""
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except (ValueError, OSError, AttributeError):
        mem = float("nan")
    return cpu, os.cpu_count(), mem


def physical_cores():
    try:
        import psutil
        c = psutil.cpu_count(logical=False)
        if c:
            return int(c)
    except Exception:
        pass
    return max(1, (os.cpu_count() or 2) // 2)


def main():
    ap = argparse.ArgumentParser(description="ZK-TradeGuard 實驗一（純 CPU）")
    ap.add_argument("--data", choices=["auto", "elliptic", "synthetic", "both"], default="auto")
    ap.add_argument("--download", action="store_true", help="從 PyG 鏡像下載原版 Elliptic 到 ./data/elliptic/")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=200, help="GraphSAGE 最多 epoch（早停）")
    ap.add_argument("--gat-epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--no-gat", action="store_true")
    ap.add_argument("--threads", type=int, default=0, help="PyTorch 執行緒數，預設＝實體核心數")
    ap.add_argument("--rmax", type=int, default=60)
    ap.add_argument("--smin", type=int, default=600)
    ap.add_argument("--quick", action="store_true", help="冒煙測試：2 個種子、少量 epoch、縮小合成資料、不跑 GAT")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    if args.plot_only:
        if not RESULTS_JSON.exists():
            sys.exit(f"[FAIL] exp1 找不到 {RESULTS_JSON}，請先完整執行一次")
        plot_figures(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))
        return

    if args.quick:
        args.seeds, args.epochs, args.gat_epochs, args.patience, args.no_gat = 2, 40, 30, 15, True
    seeds = [42 + i for i in range(args.seeds)]
    cpu, ncpu, mem = hardware()
    th = args.threads or physical_cores()
    if HAS_TORCH:
        torch.set_num_threads(th)
    log(f"硬體：{cpu}｜{ncpu} 執行緒｜{mem:.0f} GB；Python {platform.python_version()}；numpy {np.__version__}；"
        f"scikit-learn {__import__('sklearn').__version__}；xgboost {xgb.__version__ if HAS_XGB else '未安裝'}；"
        f"torch {torch.__version__ + f'（CPU，{th} 執行緒）' if HAS_TORCH else '未安裝'}")
    if not HAS_TORCH:
        warn("未安裝 PyTorch：GraphSAGE、GAT、混合模型將略過。安裝 CPU 版：python3 -m pip install --user torch "
            "--index-url https://download.pytorch.org/whl/cpu")
    if not HAS_XGB:
        warn("未安裝 xgboost：暫以 sklearn HistGradientBoosting 代替。安裝：python3 -m pip install --user xgboost")

    if args.download:
        try:
            download_elliptic()
        except Exception as exc:
            warn(f"下載失敗（{exc}）。可手動下載後放到 {DATA_DIR}/elliptic/，或改用 --data synthetic")

    found = find_elliptic()
    want_ell = args.data in ("auto", "elliptic", "both")
    want_syn = args.data in ("synthetic", "both") or (args.data == "auto")
    datasets = []
    if want_ell:
        if found:
            try:
                datasets.append(load_elliptic(*found))
            except Exception as exc:
                traceback.print_exc()
                warn(f"讀取 Elliptic 失敗（{exc}），改跑合成資料")
                want_syn = True
        else:
            log(f"未在 {DATA_DIR} 找到 Elliptic／Elliptic++ 檔案；只跑合成資料（加 --download 可自動下載原版 Elliptic）")
            want_syn = True
    if want_syn:
        log("產生合成穩定幣帳戶圖（固定種子）...")
        datasets.append(generate_synthetic(scale=0.4 if args.quick else 1.0))

    results = dict(meta=dict(cpu=cpu, threads=ncpu, mem_gb=mem, torch_threads=th, seeds=seeds,
                             python=platform.python_version(), numpy=np.__version__,
                             sklearn=__import__("sklearn").__version__,
                             xgboost=xgb.__version__ if HAS_XGB else None,
                             torch=torch.__version__ if HAS_TORCH else None, device="cpu",
                             epochs=args.epochs, gat_epochs=args.gat_epochs, patience=args.patience,
                             rmax=args.rmax, smin=args.smin, quick=args.quick,
                             started_at=time.strftime("%Y-%m-%d %H:%M:%S")),
                   datasets={})
    for D in datasets:
        try:
            results["datasets"][D["name"]] = run_dataset(D, args, seeds)
        except Exception as exc:
            traceback.print_exc()
            warn(f"資料集 {D['name']} 失敗：{exc}")
    try:
        results["credit"] = run_credit(args, seeds)
    except Exception as exc:
        traceback.print_exc()
        warn(f"信用分 S 實驗失敗：{exc}")
    if not results["datasets"]:
        sys.exit("[FAIL] exp1 沒有任何資料集完成，請檢查上方錯誤訊息")

    results["meta"]["runtime_s"] = round(time.perf_counter() - T_START, 1)
    write_tables(results)
    J = results_for_json(results)
    RESULTS_JSON.write_text(json.dumps(J, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"寫出 {RESULTS_JSON.relative_to(ROOT)}")
    try:
        plot_figures(J)
    except Exception:
        traceback.print_exc()
        warn("繪圖失敗，表格已輸出；修正後可用 --plot-only 重畫")

    print("[INFO] exp1 摘要")
    for dname, R in results["datasets"].items():
        print(f"[INFO] {R['info']['label']}：節點 {R['info']['n_nodes']:,}｜測試期已標註 {R['info']['n_test']:,}（非法 {R['info']['test_illicit']}）")
        for m in MODEL_ORDER:
            if m in R["done"]:
                S = R["summary"][m]
                extra = f"｜第 43 步後 F1 {fmt(*S['f1_post43'])}" if R["has_shock"] else ""
                print(f"[INFO]   {MODEL_ZH[m]:<18} F1 {fmt(*S['f1'])}｜PR-AUC {fmt(*S['pr_auc'])}｜ROC-AUC {fmt(*S['roc_auc'])}"
                      f"{extra}｜推論 {S['infer_ms_per_tx'][0]:.4f} ms/筆")
            elif m in R["models"]:
                print(f"[INFO]   {MODEL_ZH[m]:<18} {R['models'][m]['status']}：{R['models'][m]['note']}")
        b = R["business"]
        dc = R.get("decomp")
        if dc:
            print(f"[INFO]   R_max={b['rmax']} 漏放率拆分：第 43 步前 {dc['leakage_pre43'][0]:.1%}、後 {dc['leakage_post43'][0]:.1%}"
                  f"（漏放案件 {dc['leaked_share_from_post43'][0]:.0%} 在第 43 步後）｜第 43 步前審查量降幅："
                  f"規則式操作點 {fmt(*dc['review_reduction_pre43_at_rule_recall'], pct=True)}、Recall 0.9 "
                  f"{fmt(*dc['review_reduction_pre43_at_recall_0_9'], pct=True)}")
        print(f"[INFO]   上線模型：{b['production_model_zh']}｜Recall 0.9 時審查量降幅 {fmt(*b['review_reduction_at_recall_0_9'], pct=True)}"
              f"（規則式操作點召回率 {b['rule_recall_at_own_threshold']:.3f} 下降幅 {fmt(*b['review_reduction_at_rule_recall'], pct=True)}）"
              f"｜R_max={b['rmax']}：STP {fmt(*b['stp_at_rmax'], pct=True)}、漏放 {fmt(*b['leakage_at_rmax'], pct=True)}")
    if results.get("credit"):
        C = results["credit"]
        S = C["summary"][C["best"]]
        print(f"[INFO] 信用分 S（合成）：{MODEL_ZH[C['best']]} AUC {fmt(*S['auc'])}｜KS {fmt(*S['ks'])}｜S ≥ {C['smin']} 核准 "
              f"{fmt(*S['approval_rate'], pct=True)}")
    print(f"[INFO] exp1 總耗時 {time.perf_counter() - T_START:.1f} 秒")


if __name__ == "__main__":
    main()
