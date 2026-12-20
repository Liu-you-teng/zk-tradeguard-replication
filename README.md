# ZK-TradeGuard 實驗重現資料包

版本 1.0.1（程式與 v1.0.0 相同，只更新說明文件）。本資料包是「前瞻金融研究競賽」（兆豐銀行主題）參賽作品〈銀行端 AI 風控與零知識證明合規通道承接穩定幣跨境收款：全成本部分識別與臺灣出口收匯實證〉（團隊：Who is LCS?）所引用之原型系統實測的技術佐證：以單一指令重現四組核心實驗，並將輸出逐項與參考值比對。報告本身的實證分析與一鍵重現見 [zk-tradeguard-frontierfin](https://github.com/Liu-you-teng/zk-tradeguard-frontierfin)；報告引用的數字與本資料包驗證項目的對照見下方「與前瞻報告的對應」。

ZK-TradeGuard 是隱私合規的穩定幣跨境清算與融資協議：銀行端以 AI 模型給出洗錢風險分 R 與貿易信用分 S，企業以 Groth16 零知識證明向清算合約證明自己符合銀行規則，不必公開交易明細，監理機關需要時可依法解密。

## 1. 一鍵重現

```bash
git clone https://github.com/Liu-you-teng/zk-tradeguard-replication.git zk-tradeguard-replication
cd zk-tradeguard-replication
./run_all.sh            # 完整重現，並與 reference/expected_results.json 逐項比對
./run_all.sh --quick    # 冒煙測試：較少種子、證明次數與案件數，只檢查結構性項目
```

執行結束時，終端機只輸出四種標記：`[INFO]` 進度與不評分的數值，`[PASS]` 通過，`[WARN]` 環境與參考機器不同但不影響執行，`[FAIL]` 失敗。各實驗的完整紀錄寫在 `logs/`。全部評分項目通過時結束碼為 0，否則為 1。

```text
[INFO] ZK-TradeGuard replication package, profile: full, experiments: exp1,exp2,exp4,exp5
[PASS] data: Elliptic fetch and verification: finished in 9 s
[PASS] exp1: AI risk score R and credit score S: finished in 614 s
...
[PASS] exp2.n_constraints              observed 37,796, reference 37,796, exact
[PASS] exp5.onchain_tests_passed       observed 8, reference 8, exact
[INFO] exp2.prove_ms_median            observed 434.1 ms, reference 434.1 (ratio 1.00; hardware dependent, not graded)
[PASS] verification: 92 PASS, 0 FAIL, 6 INFO (not graded)
```

（上例為格式示意，耗時與毫秒數依硬體而定。）

其他選項：

| 選項 | 用途 |
|---|---|
| `--only exp2,exp5` | 只跑指定實驗。相依關係：exp4 需要 exp1 與 exp2 的輸出，exp5 需要 exp2 的電路與金鑰 |
| `--elliptic-dir DIR` | 已有 Elliptic 資料時直接連結，不重新下載 |
| `--verbose` | 把各實驗紀錄同步輸出到終端機 |
| `--record-reference` | 完整執行且全部通過後，記錄資料雜湊值與 Python 環境，供發布時提交 |

## 2. 實驗內容

| 實驗 | 研究問題 | 方法 | 資料 | 評分項目 |
|---|---|---|---|---|
| exp1 | AI 風險分 R 能否在維持召回率時減少人工審查；信用分 S 的區辨力 | 規則式基準線、邏輯斯迴歸、隨機森林、XGBoost、GraphSAGE、GAT、GraphSAGE 嵌入＋XGBoost；5 個種子；門檻與上線模型只依驗證期決定 | Elliptic（時間步 1–29 訓練、30–34 驗證、35–49 測試）；合成穩定幣帳戶圖；合成中小企業信用資料 | 51 |
| exp2 | 六大約束電路的規模、證明與驗證時間、對抗輸入是否被拒 | Circom 2.2.3、snarkjs Groth16、三方 Phase 2 信任設定（單機模擬）、7 種對抗 witness | 隨機產生的合法與對抗輸入 | 17 |
| exp4.1 | exp1 主要結果的統計不確定性 | 成對 bootstrap 2,000 次，逐筆與依時間步整塊兩種重抽 | exp1 測試期預測值 | 9 |
| exp4.2 | 證明產生與驗證的系統容量 | 並行 1、2、4、8 個行程同時產生證明 | exp2 金鑰 | 3 |
| exp5 | AI Oracle、零知識證明、鏈上清算串接後的實際行為 | Oracle 簽章、witness 組裝、Groth16 證明、Hardhat 本機 EVM（Cancun）清算與融資合約、7 種鏈上攻擊加 1 組對照、監理解密 | Elliptic 測試期分層抽樣 120 筆（非法 30 筆）配合成企業 | 18 |
| exp7 | 同一份合約在公開網路上的實際 gas、手續費與確認時間 | 部署至 Base Sepolia 測試網（chain id 84532），20 筆端到端、7 種攻擊加 1 組對照、監理解密 | 與 exp5 相同的抽樣規則，20 筆 | 不納入一鍵重現（需測試網錢包），結果見下方「公開測試網部署」 |

實驗編號沿用開發紀錄，故不連續。

### 與前瞻報告的對應

報告引用下列數字；[zk-tradeguard-frontierfin](https://github.com/Liu-you-teng/zk-tradeguard-frontierfin) 只把它們當作輸入參數讀入（`config/cost_params.json`），不在該儲存庫重跑。

| 參數 | 數值 | 報告位置 | 本資料包的驗證項目 |
|---|---|---|---|
| AI 人工複查降幅 δ（召回率 0.9，隨機森林對規則式） | 53.4%（時間步整塊 bootstrap 95% CI 40.0%–72.8%） | 3.3、5.4、附錄 A1 | `exp1.elliptic.review_reduction_at_recall_0_9`、`exp4.elliptic.red90_rf` |
| PR-AUC 差（隨機森林－規則式） | 0.128（95% CI 0.105–0.151） | 6.2 | `exp4.elliptic.prauc_diff` |
| Groth16 約束數、證明大小 | 37,796；256 bytes | 5.4 | `exp2.n_constraints`、`exp2.proof_bytes` |
| 證明、鏈下驗證時間（中位數） | 434 ms、18.9 ms | 5.4 | `exp2.prove_ms_median`、`exp2.verify_ms_median`（與硬體有關，不評分） |
| 清算交易 gas（本機中位數；公式值） | 325,930；313,080（+4.1%） | 第 4 章 | `exp5.gas.settle_median`、`exp2.settle_tx_gas_est` |
| Base Sepolia 上鏈確認時間（中位數） | 1,821 ms | 5.4 | `reference/testnet_deployment.json` |

### 主要數字與驗證項目對照

| 敘述 | 數值 | 驗證項目 |
|---|---|---|
| 上線模型（隨機森林）非法類 F1 | 0.802 | `exp1.elliptic.rf.f1_mean`、`exp1.claim.rf_f1_above_*` |
| Recall 0.9 時人工審查量降幅 | 53.4%（需審比例：規則式 86.3%，模型 40.2%） | `exp1.elliptic.review_reduction_at_recall_0_9`、`exp4.elliptic.red90_rf` |
| R_max = 60 漏放率；第 43 步前 | 28.4%；15.5% | `exp1.elliptic.leakage_at_rmax`、`exp1.elliptic.leakage_pre43` |
| 2–3 跳制裁中轉召回率（合成圖） | 規則 0.158，GraphSAGE 0.937，混合 0.963 | `exp1.synthetic.hop2plus_recall.*`、`exp4.synthetic.hop_diff.*` |
| 信用分 S：AUC、S ≥ 600 核准率 | 0.686、77.2% | `exp1.credit.*` |
| 電路約束數 | 37,796 | `exp2.n_constraints` |
| 證明、驗證時間（中位數） | 434 ms、18.9 ms | `exp2.prove_ms_median`、`exp2.verify_ms_median`（不評分） |
| 對抗 witness 全數拒絕 | 7 / 7 | `exp2.negative_tests_rejected` |
| 每小時證明數（8 並行） | 15,388 | `exp4.throughput.proofs_per_hour_best`（不評分） |
| 120 筆端到端：自動清算／人工複查／名單攔截 | 95 / 21 / 4 | `exp5.decisions.*` |
| 鏈上攻擊全數拒絕，對照組入帳 | 7 種攻擊＋1 組對照 | `exp5.onchain_tests_passed` |
| 每筆清算 gas（本機 EVM 收據中位數） | 325,930 | `exp5.gas.settle_median` |
| 公開測試網：每筆清算 gas、上鏈確認時間（中位數） | 325,942；1.8 秒 | `reference/testnet_deployment.json`，可在 Basescan 查證 |
| 端到端延遲（中位數） | 615.6 ms | `exp5.latency.end_to_end_median`（不評分） |

### 公開測試網部署（實驗七）

與 exp5 相同的電路、金鑰與清算合約，於 2026-12-04 部署至 Base Sepolia。所有交易可在 Basescan 查證。

| 合約 | 地址 |
|---|---|
| Groth16Verifier | [0x9d2F2fBd04bDD95b48995A789CEB9865E9D1Fdba](https://sepolia.basescan.org/address/0x9d2F2fBd04bDD95b48995A789CEB9865E9D1Fdba) |
| ZKTradeGuardSettlement | [0xd6e7E8E0f4874E50eD970dAFA6e99939ea18f6d1](https://sepolia.basescan.org/address/0xd6e7E8E0f4874E50eD970dAFA6e99939ea18f6d1) |

| 指標 | Base Sepolia | 本機 EVM（exp5） |
|---|---|---|
| 鏈上交易數 | 37（部署 2、清算 17、融資 15、名單更新 2、對照 1） | — |
| 部署 gas：Verifier／清算合約 | 485,942／634,855 | 485,942／634,855 |
| 清算 gas 中位數（範圍） | 325,942（325,906–325,954） | 325,930 |
| 上鏈確認時間：中位數／最長 | 1,821 ms／2,163 ms | — |
| 每筆清算手續費中位數 | 0.00000196 ETH（其中 L1 資料費 0.00000000015 ETH） | — |
| 攻擊測試 | 7 種全數被拒，對照組入帳 | 同左 |
| 監理解密 | 統編與金額正確還原 | 同左 |

說明：
1. 攻擊測試中，名單更新與對照組為真實交易，其餘以 eth_call 由測試網節點執行，不上鏈。
2. 測試網 verifyProof 266,866 為節點的 gas 估算值，估算允許少量誤差；以實際收據為準。
3. 手續費為測試網費用，不代表主網。
4. 自行重跑需要測試網錢包與測試幣：在 `exp5_integration/` 執行 `node make_wallet.js`（私鑰只寫入本機 `.env`，已列入 `.gitignore`），到水龍頭領取測試幣後執行 `npm run testnet:check` 與 `npm run testnet`。

## 3. 環境需求

| 元件 | 參考機器版本 | 安裝 |
|---|---|---|
| Python | 3.10.12 | 3.10 以上 |
| numpy／scikit-learn／xgboost | 2.2.6／1.7.2／3.2.0 | `python3 -m pip install -r env/requirements.txt` |
| PyTorch（CPU） | 2.14.1+cpu | `python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| Node.js | 20.20.2 | 18 以上，建議 20 |
| circom | 2.2.3 | 依 https://docs.circom.io/getting-started/installation/ 自原始碼編譯 |
| snarkjs／circomlib／circomlibjs | 0.7.6／2.0.5／0.1.7 | `run_all.sh` 自動安裝 |
| Hardhat／ethers | 2.22.17／6.13.4 | `run_all.sh` 自動安裝；solc 0.8.24 由 Hardhat 首次編譯時下載 |

參考機器：AMD Ryzen 9 9950X（16 核 32 執行緒）、30 GB RAM、無 GPU、Ubuntu 22.04。所有模型皆以 CPU 執行。exp1 在完整 Elliptic 圖上執行，建議 16 GB 以上記憶體。參考機器上 exp1 耗時 614 秒、exp2 耗時 143 秒；每次執行的各步驟耗時記錄於 `outputs/run_manifest.json`。

首次執行需要網路連線，用於下載 Elliptic 資料、npm 套件與 solc 編譯器。

## 4. 資料

**Elliptic Data Set**（Weber et al., 2019）：203,769 筆比特幣交易、234,355 條邊、166 維特徵（含時間步），其中非法 4,545 筆、合法 42,019 筆。

本資料包不附原始資料檔，理由有二：特徵檔為數百 MB，超過 GitHub 單檔 100 MiB 的上限；本團隊未取得再散布授權，而競賽簡章要求參賽作品涉及第三人著作或資料庫者須依法取得必要授權。因此改為提供取得方式與檢查程式。

`scripts/fetch_elliptic.py` 自 PyTorch Geometric 鏡像（https://data.pyg.org/datasets/elliptic ，與報告結果使用的來源相同）下載，並在任何實驗讀取之前做兩層檢查：

1. 結構：列數、欄數、各類別筆數、時間步範圍、邊的端點是否都在特徵檔中，皆與資料集公開描述比對，不依賴雜湊值。
2. 完整性：若 `reference/elliptic.sha256` 存在，比對三個檔案的 SHA-256。

也可自 Kaggle 的 Elliptic Data Set 頁面下載，放在任意目錄後以 `--elliptic-dir` 指定。

**合成資料**：合成穩定幣帳戶圖（種子 20261113）與合成中小企業信用資料（種子 20261114）在執行時由程式產生，不另存檔。兩者只用於驗證方法與機制，不作為真實世界的實證結論。

## 5. 驗證規則

`reference/expected_results.json` 共 98 個項目，每項寫明資料來源（CSV 欄位或 JSON 路徑）、規則與參考值。exp1 的模型指標參考值由報告執行所產生的 CSV 以程式複製，未經人工抄寫。

| 規則 | 用途 | 例 |
|---|---|---|
| exact | 理論上與硬體無關的量 | 約束數、公開輸入數、證明大小、公式 gas、對抗測試通過數 |
| abs／rel | 受函式庫版本與執行緒排程影響的統計量，容許範圍依 5 個種子的標準差設定 | 決策樹 ±0.005；隨機森林 F1 ±0.02；GNN PR-AUC ±0.06；鏈上 gas ±0.2% 至 ±0.5% |
| gt | 信賴區間是否排除 0 | PR-AUC 增益、2–3 跳召回率差異 |
| compare | 結論的方向，在數值水準移動時仍應成立 | 隨機森林 F1 高於其他六個模型；圖模型的 2–3 跳召回率高於 XGBoost |
| info | 與硬體相關，只報告與參考值的比值，不評分 | 證明時間、吞吐量、端到端延遲 |

`--quick` 只評結構性項目（33 項），其餘標為不適用。

## 6. 隨機性與可重現性

| 項目 | 種子或來源 | 說明 |
|---|---|---|
| exp1 模型 | 42–46 | 5 個種子，報告平均與標準差 |
| 合成帳戶圖／信用資料 | 20261113／20261114 | 固定 |
| exp4.1 bootstrap | 20261202 | 每次重抽在 5 個種子上取平均 |
| exp5 抽樣／Oracle 模型 | 20261203／42 | 分層抽樣，非法比例刻意提高至 25% 以檢驗漏放 |

已知的變異來源：

1. GAT 的 scatter-add 在多執行緒下非逐位元確定，PR-AUC 在同一台機器上也可能相差約 0.001。
2. Groth16 Phase 2 貢獻與證明盲化因子取自系統亂數，每次執行的 zkey 與證明不同；約束數、驗證結果與 verifyProof gas 不受影響。
3. exp5 的統一編號與發票金額為隨機值，使 calldata 不同；報告執行中清算 gas 介於 325,894 與 325,954 之間。
4. 時間類指標取決於硬體，列為 info。

## 7. 輸出

| 檔案 | 內容 |
|---|---|
| `outputs/tables/table_4_1_ai_metrics.csv` 等 | exp1 各模型指標、營運指標、逐時間步 F1、各洗錢型態召回率、信用分 S 指標 |
| `outputs/tables/exp1_predictions_*.npz` | 每個種子的驗證期與測試期預測值及門檻 |
| `outputs/tables/table_4_2_groth16_benchmark.csv`、`exp2_results.json` | exp2 電路規模、逐次計時、對抗測試、信任設定紀錄 |
| `outputs/tables/exp4_bootstrap_ci.*`、`exp4_throughput.*` | exp4 信賴區間與吞吐量 |
| `outputs/tables/exp5_e2e_cases.csv`、`exp5_onchain_tests.csv`、`exp5_e2e_summary.json` | exp5 逐筆案件、鏈上測試、彙總 |
| `outputs/figures/` | exp1 的 PR 曲線、審查量、逐時間步 F1 與型態召回率圖（300 DPI） |
| `outputs/verification_report.json` | 98 個驗證項目的結果 |
| `outputs/run_manifest.json` | 執行時間、各步驟耗時、軟硬體版本、種子、全部輸出檔的 SHA-256 |

## 8. 與研究原始碼的差異

本資料包中的實驗程式即產生報告數值的程式，僅做以下修改：

1. 主控台輸出改為 `[INFO]`／`[PASS]`／`[WARN]`／`[FAIL]` 格式，移除裝飾符號。
2. 註解與說明文字：移除本機路徑；信任設定三方改以角色標示（監理機關角色、銀行角色、徵信機構角色，單機模擬），不代表任何機構實際參與。
3. exp2 的結果檔不再記錄主機名稱。

以 token 層級比對修改前後程式（遮蔽字串與註解）：識別字、運算子與數值的差異只出現在日誌函式本身。電路檔只改註解且行數不變，因為 exp5 以電路行號判斷被哪一條約束拒絕（第 162 行為 C3 範圍約束）。

## 9. 揭露與限制

1. Elliptic 上樹模型（隨機森林）優於 GNN，與文獻方向一致；GNN 的優勢只在合成圖的多跳曝險測試中出現。
2. 第 43 步（暗網市場關閉）後所有模型 F1 降到 0.02–0.03，漏放案件有 54% 發生於此後，支持定期重訓與漂移監控。
3. 合成帳戶圖的 2–3 跳制裁中轉為刻意設計的能力測試，正例只有 38 筆；合成資料結果屬方法驗證。
4. Phase 2 為單機模擬三方，Powers of Tau 為本機單方產生，只能視為流程示範；正式部署應改用公開儀式檔與實際多方儀式。
5. exp5 的制裁名單為模擬：256 個隨機地址加上樣本中 8 筆非法交易地址（假設已公告）。非法樣本 30 筆，漏放比例的抽樣誤差大。
6. 一鍵重現的鏈上 gas 為 Hardhat 本機 EVM（Cancun 規則）收據；另於 Base Sepolia 測試網部署實測，清算 gas 中位數與本機相差 12 gas。測試網手續費不代表主網；exp2 的 L1／L2 單筆費用為情境參數，非取樣。
7. 程式中的監理機關金鑰與 AI Oracle 金鑰為公開的示範金鑰，只供重現使用；正式部署時須由監理機關與銀行各自產生並保管。

## 10. 未納入本資料包的部分

以下內容不在本資料包中：

1. 端到端全成本模型與銀行損益兩平分析（實驗四之三）：擴充版已公開於 [zk-tradeguard-frontierfin](https://github.com/Liu-you-teng/zk-tradeguard-frontierfin) 的 `b01`–`b03`，並與原模型逐項比對一致（62 項）。
2. 產品示範網頁（MVP）的前端。

評審如需查核上述內容，請透過主辦單位與本團隊聯繫。

## 11. 目錄

```text
run_all.sh                      一鍵重現入口
scripts/                        環境檢查、資料取得與檢查、結果驗證、執行紀錄
reference/                      驗證規格、參考環境、資料雜湊值
env/requirements.txt            Python 套件
exp1_ai_aml/                    實驗一
exp2_groth16_circuit/           實驗二（含實驗四之二吞吐量測試，沿用 exp2 金鑰）
exp4_robustness/                實驗四之一
exp5_integration/               實驗五（Oracle、清算合約、端到端測試）與實驗七（Base Sepolia 部署）
```

## 12. 參考文獻

- Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., & Leiserson, C. E. (2019). Anti-money laundering in Bitcoin: Experimenting with graph convolutional networks for financial forensics. KDD '19 Workshop on Anomaly Detection in Finance. arXiv:1908.02591.
- Groth, J. (2016). On the size of pairing-based non-interactive arguments. EUROCRYPT 2016, 305–326.
- iden3. circom、circomlib、snarkjs. https://github.com/iden3

## 13. 授權與 AI 使用聲明

授權見 `NOTICE.md`。本資料包的程式在撰寫過程中使用生成式 AI（Claude）協助，所有報告數值皆由本團隊在參考機器上實際執行產生，並以本資料包的驗證程式比對。
