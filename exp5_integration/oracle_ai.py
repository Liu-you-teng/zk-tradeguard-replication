#!/usr/bin/env python3
"""
ZK-TradeGuard 實驗五：銀行 AI Oracle（評分模組）

把實驗一的「上線模型」做成可被系統呼叫的服務，輸出零知識電路要用的 R、S：
  R（洗錢風險分 0–100）＝ floor(100 × 驗證期 isotonic 校準後的隨機森林機率)，Elliptic 1–29 步訓練、30–34 步校準
  S（貿易信用分 0–1000）＝ 邏輯斯評分卡 → isotonic 校準 PD → S = 600 + 60/ln2 × ln(odds/20)
與實驗一設定相同（RF 300 棵、min_samples_leaf=2；信用模型 LR、60/20/20 分層切分），種子 42。

用法（於 exp5_integration/ 下執行）：
  python3 oracle_ai.py --train                      # 訓練並存 models/oracle_models.joblib（約 1 分鐘）
  python3 oracle_ai.py --sample 120 --out req.json  # 從測試期抽樣交易與企業，產生評分請求
  python3 oracle_ai.py --score req.json --out resp.json
  python3 oracle_ai.py --serve 8787                 # 本機 HTTP：POST /score {"tx_index":..,"firm_index":..}（之後 Demo 網頁使用）
簽章由 Node 端（circomlibjs，EdDSA-Poseidon）以 Oracle 金鑰完成，見 run_exp5_e2e.js。
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exp1_ai_aml"))
import run_exp1_ai as X  # noqa: E402  （沿用實驗一的資料載入、信用資料生成與 S 換算）

MODEL_FILE = HERE / "models" / "oracle_models.joblib"
SEED = 42
RMAX, SMIN = 60, 600


def log(m):
    print(f"[INFO] oracle {time.strftime('%H:%M:%S')} {m}", file=sys.stderr, flush=True)


def load_elliptic():
    found = X.find_elliptic()
    if not found:
        sys.exit("[FAIL] oracle 找不到 Elliptic 資料，請確認 exp1_ai_aml/data/ 下有原始 CSV 或快取。")
    kind, d = found
    return X.load_elliptic(kind, d)


def train():
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    t0 = time.perf_counter()
    D = load_elliptic()
    y, t = D["y"], D["t"]
    tr = np.nonzero((y >= 0) & (t <= X.TRAIN_MAX))[0]
    va = np.nonzero((y >= 0) & (t > X.TRAIN_MAX) & (t <= X.VAL_MAX))[0]
    rf = RandomForestClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=2, n_jobs=-1, random_state=SEED)
    rf.fit(D["X"][tr], y[tr])
    iso_r = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(rf.predict_proba(D["X"][va])[:, 1], y[va])
    log(f"風險模型：隨機森林，訓練 {len(tr):,} 筆、校準 {len(va):,} 筆")

    Xc, yc = X.generate_credit(n=20000)
    idx = np.arange(len(yc))
    trc, tmp = train_test_split(idx, test_size=0.4, stratify=yc, random_state=SEED)
    vac, tec = train_test_split(tmp, test_size=0.5, stratify=yc[tmp], random_state=SEED)
    sc = StandardScaler().fit(Xc[trc])
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(Xc[trc]), yc[trc])
    iso_s = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(lr.predict_proba(sc.transform(Xc[vac]))[:, 1], yc[vac])
    log(f"信用模型：邏輯斯評分卡，訓練 {len(trc):,} 家、校準 {len(vac):,} 家")

    meta = dict(version=f"oracle-{time.strftime('%Y%m%d')}-rf300-lr", seed=SEED,
                data_sha256=hashlib.sha256(D["X"][:2000].tobytes()).hexdigest()[:16], trained_s=round(time.perf_counter() - t0, 1))
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(rf=rf, iso_r=iso_r, sc=sc, lr=lr, iso_s=iso_s, credit_test=tec, meta=meta), MODEL_FILE, compress=3)
    log(f"寫出 {MODEL_FILE}（{meta['trained_s']} 秒）")
    return meta


class Oracle:
    def __init__(self):
        import joblib
        if not MODEL_FILE.exists():
            train()
        M = joblib.load(MODEL_FILE)
        self.__dict__.update(M)
        self.rf.n_jobs = 1          # 單筆即時評分：避免多執行緒啟動開銷
        self.D = load_elliptic()
        self.Xc, self.yc = X.generate_credit(n=20000)
        self.credit_names = ["經營年數", "營收(log)", "出口占比", "買方家數", "買方集中度", "收款週期", "逾期收款比", "報單吻合度",
                             "發票偏離", "歷史合規證明數", "高風險對手比", "負債比", "近期查詢", "曾逾期", "匯率波動"] + [f"產業{i}" for i in range(6)]

    def score(self, tx_index, firm_index):
        t0 = time.perf_counter()
        p = float(self.rf.predict_proba(self.D["X"][[tx_index]])[:, 1][0])
        p_cal = float(self.iso_r.predict([p])[0])
        R = int(np.clip(np.floor(100 * p_cal), 0, 100))
        t1 = time.perf_counter()
        z = self.sc.transform(self.Xc[[firm_index]])
        pd_raw = float(self.lr.predict_proba(z)[:, 1][0])
        pd_cal = float(self.iso_s.predict([pd_raw])[0])
        S = int(X.pd_to_S(np.array([pd_cal]))[0])
        contrib = self.lr.coef_[0] * z[0]               # 對違約勝算的貢獻（正＝增加風險）
        top = np.argsort(-np.abs(contrib))[:3]
        t2 = time.perf_counter()
        return dict(tx_index=int(tx_index), firm_index=int(firm_index), R=R, S=S, p_risk=round(p, 6), p_risk_cal=round(p_cal, 6),
                    pd=round(pd_cal, 6), s_factors=[dict(name=self.credit_names[i], effect=round(float(contrib[i]), 3)) for i in top],
                    risk_ms=round(1000 * (t1 - t0), 3), credit_ms=round(1000 * (t2 - t1), 3), model_version=self.meta["version"],
                    timestep=int(self.D["t"][tx_index]),
                    # 以下僅供實驗評估，不進入正式系統流程
                    eval_label_illicit=int(self.D["y"][tx_index]), eval_firm_default=int(self.yc[firm_index]))


def sample(n, out, seed=20261203, illicit_share=0.25):
    import joblib
    if not MODEL_FILE.exists():
        train()
    D = load_elliptic()
    M = joblib.load(MODEL_FILE)
    rng = np.random.default_rng(seed)
    te = (D["t"] > X.VAL_MAX) & (D["y"] >= 0)
    ill, lic = np.nonzero(te & (D["y"] == 1))[0], np.nonzero(te & (D["y"] == 0))[0]
    n_ill = int(round(n * illicit_share))
    txs = np.concatenate([rng.choice(ill, n_ill, replace=False), rng.choice(lic, n - n_ill, replace=False)])
    rng.shuffle(txs)
    firms = rng.choice(M["credit_test"], n, replace=False)
    req = [dict(case_id=i + 1, tx_index=int(a), firm_index=int(b)) for i, (a, b) in enumerate(zip(txs, firms))]
    Path(out).write_text(json.dumps(dict(seed=seed, illicit_share=illicit_share, requests=req), indent=1), encoding="utf-8")
    log(f"抽樣 {n} 筆測試期交易（非法 {n_ill}、合法 {n - n_ill}；分層抽樣以檢驗漏放），寫出 {out}")


def serve(port):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    O = Oracle()
    log(f"Oracle 服務啟動：http://127.0.0.1:{port}/score")

    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            b = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_POST(self):
            try:
                q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                self._send(200, O.score(int(q["tx_index"]), int(q["firm_index"])))
            except Exception as e:  # noqa: BLE001
                self._send(400, dict(error=str(e)))

        def log_message(self, *a):
            pass

    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--sample", type=int)
    ap.add_argument("--score")
    ap.add_argument("--serve", type=int)
    ap.add_argument("--out", default="resp.json")
    a = ap.parse_args()
    if a.train:
        print(json.dumps(train(), ensure_ascii=False))
    elif a.sample:
        sample(a.sample, a.out)
    elif a.score:
        O = Oracle()
        req = json.loads(Path(a.score).read_text(encoding="utf-8"))["requests"]
        res = [dict(case_id=r["case_id"], **O.score(r["tx_index"], r["firm_index"])) for r in req]
        Path(a.out).write_text(json.dumps(dict(model=O.meta, results=res), ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"完成 {len(res)} 筆評分，寫出 {a.out}")
    elif a.serve:
        serve(a.serve)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
