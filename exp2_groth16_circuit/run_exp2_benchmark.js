#!/usr/bin/env node
'use strict';
/**
 * ZK-TradeGuard 實驗二：Groth16 一鍵基準測試
 * -------------------------------------------------------------
 * 需求：circom 2.2.x（PATH 中可執行）、Node.js 20、npm 套件 circomlib / snarkjs / circomlibjs
 *
 * 用法：
 *   node run_exp2_benchmark.js              # 編譯 → ptau → 三方信任設定 → 30 次證明 → 輸出表格
 *   node run_exp2_benchmark.js --runs=50    # 改變重複次數
 *   node run_exp2_benchmark.js --fresh      # 刪除 build/ 與 zkey 後全部重跑（ptau 仍會沿用）
 *   node run_exp2_benchmark.js --cost-only  # 只依 cost_params.json 重算表 B、表 C（不重跑證明）
 *
 * 輸出：
 *   ../outputs/tables/table_4_2_groth16_benchmark.csv
 *   ../outputs/tables/table_A_runs.csv、table_B_onchain_cost.csv、table_C_channel_compare.csv
 *   ../outputs/tables/table_A_B_C_full.csv（長表格式合併）
 *   ../outputs/tables/exp2_negative_tests.csv、exp2_mpc_transcript.txt、exp2_results.json
 *   ./input.json、./proof.json、./public.json、./vk.json、./Verifier.sol
 */

const fs = require('fs');
const path = require('path');
const os = require('os');
const crypto = require('crypto');
const { execSync } = require('child_process');
const { performance } = require('perf_hooks');

// 常數
const ROOT = __dirname;
const BUILD = path.join(ROOT, 'build');
const PTAU_DIR = path.join(ROOT, 'ptau');
const OUT_TABLES = path.resolve(ROOT, '..', 'outputs', 'tables');
const CIRCUIT = 'zktradeguard';
const N_LEVELS = 20;
const N_BLACKLIST = 256;
const P_FIELD = 21888242871839275222246405745257275088548364400416034343698204186575808495617n;
const SUB_ORDER = 2736030358979909402780800718157159386076813972158567259200215660948447373041n;

// 監理機關示範金鑰（須與 zktradeguard.circom 內 PKREG_X / PKREG_Y 一致）
const SK_REG = 1780127821308204475725804244854169263217281568165176870259953079127223275474n;
const PKREG_X = 12810233169226650183851733687925474061276813372214528855201793172441595002136n;
const PKREG_Y = 8163942661975175701514024936328734546576749375552683309593534864798994338115n;
const ORACLE_SEED = 'ZK-TradeGuard/oracle/demo-key/v1';

// 公開參數（企劃書情境）
const RMAX = 60n;          // 風險上限：R < 60 才自動放行
const SMIN = 600n;         // 融資門檻：S >= 600
const EPOCH = 20261111n;   // 名單版本／時間窗

const ARGS = process.argv.slice(2);
const RUNS = parseInt((ARGS.find(a => a.startsWith('--runs=')) || '--runs=30').split('=')[1], 10);
const FRESH = ARGS.includes('--fresh');
const COST_ONLY = ARGS.includes('--cost-only');

const DEFAULT_COST_PARAMS = {
  _note: '情境參數：正式引用前，請以取樣時點的實際值替換（Etherscan Gas Tracker、L2 測試網交易收據、CoinGecko 幣價），並記錄取樣時間與來源。',
  sampled_at_utc: 'SCENARIO (not sampled)',
  fx_twd_per_usd: 30,
  eth_usd: { low: 2000, mid: 3000, high: 3500 },
  networks: {
    'Ethereum L1': { gas_price_gwei: { low: 1, mid: 5, high: 20 }, l1_data_fee_usd: { low: 0, mid: 0, high: 0 } },
    'Arbitrum One': { gas_price_gwei: { low: 0.01, mid: 0.02, high: 0.1 }, l1_data_fee_usd: { low: 0.001, mid: 0.01, high: 0.05 } },
    'Base': { gas_price_gwei: { low: 0.001, mid: 0.01, high: 0.05 }, l1_data_fee_usd: { low: 0.0005, mid: 0.005, high: 0.03 } }
  },
  zk_reference_network: 'Arbitrum One',
  settle_overhead_gas: { tx_base: 21000, nullifier_sstore: 22100, event_and_logic: 5000 },
  bank_zk_fee_twd: 300,
  swift: { telecom_twd: 300, rate: 0.0005, min_twd: 120, max_twd: 800, time_note: '約 2 小時內（兆豐實測，工商時報 2026/03/11）' },
  cex_usdt: { fixed_usdt: 2, rate: 0.002, time_note: '約 20 分鐘內（兆豐實測，工商時報 2026/03/11）' },
  amounts_usd: [500, 1000, 2000, 5000, 6000, 7000, 10000, 20000, 50000, 100000]
};

// 工具
const t0Global = performance.now();
function log(msg) { console.log(`[INFO] exp2 +${((performance.now() - t0Global) / 1000).toFixed(1)}s ${msg}`); }
function die(msg, err) {
  console.error(`[FAIL] exp2 ${msg}`);
  if (err) console.error(err.stdout ? String(err.stdout) : '', err.stderr ? String(err.stderr) : '', err.message || err);
  process.exit(1);
}
function sh(cmd, label) {
  log(`$ ${cmd}`);
  const t0 = performance.now();
  try {
    const out = execSync(`${cmd} 2>&1`, { cwd: ROOT, encoding: 'utf8', maxBuffer: 1 << 28, shell: '/bin/bash' });
    return { out, ms: performance.now() - t0 };
  } catch (e) { die(`${label || cmd} 執行失敗`, e); }
}
function grab(text, re, fallback = null) { const m = text.match(re); return m ? Number(m[1]) : fallback; }
function randHex(nBytes) { return crypto.randomBytes(nBytes).toString('hex'); }
function randBits(bits) { return BigInt('0x' + randHex(Math.ceil(bits / 8))) & ((1n << BigInt(bits)) - 1n); }
function randField() { return BigInt('0x' + randHex(31)); }                       // < 2^248 < p
function randScalar() { return (BigInt('0x' + randHex(32)) % (SUB_ORDER - 1n)) + 1n; }
function randInt(min, maxInclusive) { return BigInt(crypto.randomInt(min, maxInclusive + 1)); }
const modP = (x) => ((x % P_FIELD) + P_FIELD) % P_FIELD;
const toStr = (v) => Array.isArray(v) ? v.map(toStr) : (typeof v === 'bigint' ? v.toString() : v);
function stringifyInput(obj) { const o = {}; for (const [k, v] of Object.entries(obj)) o[k] = toStr(v); return o; }

function stats(arr) {
  const a = [...arr].sort((x, y) => x - y); const n = a.length;
  const mean = a.reduce((s, x) => s + x, 0) / n;
  const median = n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
  const p95 = a[Math.min(n - 1, Math.ceil(0.95 * n) - 1)];
  const sd = Math.sqrt(a.reduce((s, x) => s + (x - mean) ** 2, 0) / Math.max(1, n - 1));
  return { n, mean, median, p95, min: a[0], max: a[n - 1], sd };
}
const r2 = (x) => (x === null || x === undefined || Number.isNaN(x)) ? '' : Math.round(x * 100) / 100;
const r4 = (x) => (x === null || x === undefined || Number.isNaN(x)) ? '' : Math.round(x * 10000) / 10000;

function csvCell(v) {
  if (v === null || v === undefined) return '';
  const s = String(v);
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}
function writeCsv(file, header, rows) {
  const lines = [header.map(csvCell).join(',')].concat(rows.map(r => header.map(h => csvCell(r[h])).join(',')));
  fs.writeFileSync(file, '﻿' + lines.join('\n') + '\n', 'utf8');   // BOM：Excel 正確顯示中文
  log(`寫出 ${path.relative(path.resolve(ROOT, '..'), file)}（${rows.length} 列）`);
}

async function loadModule(name, probeKey) {
  let m;
  try { m = await import(name); }
  catch (e) { die(`無法載入 ${name}，請在 ${ROOT} 執行：npm install ${name}`, e); }
  if (m && m[probeKey]) return m;
  if (m && m.default && m.default[probeKey]) return m.default;
  die(`${name} 載入後找不到 ${probeKey}，請確認版本（建議 snarkjs 0.7.x、circomlibjs 0.1.x）`);
}
function pkgVersion(name) {
  try { return JSON.parse(fs.readFileSync(path.join(ROOT, 'node_modules', name, 'package.json'), 'utf8')).version; }
  catch { return 'unknown'; }
}

// 成本計算（表 B、表 C）
function loadCostParams() {
  const f = path.join(ROOT, 'cost_params.json');
  if (!fs.existsSync(f)) {
    fs.writeFileSync(f, JSON.stringify(DEFAULT_COST_PARAMS, null, 2), 'utf8');
    log('已建立 cost_params.json（情境預設值）；取得實際 gas 價與幣價後可修改並以 --cost-only 重算');
  }
  return JSON.parse(fs.readFileSync(f, 'utf8'));
}

function computeCosts(res, cp) {
  const l = res.circuit.n_public;
  const gas = {
    l_public_inputs: l,
    pairing_gas_eip1108: 34000 * 4 + 45000,                 // 181,000
    verify_gas_eip1108_core: 34000 * 4 + 45000 + 6150 * l,  // pairing + 每個公開輸入 ecMul 6000 + ecAdd 150
    verify_gas_formula: 207700 + 7160 * l,                   // Orbiter Research 對 snarkjs Verifier 的實測式
  };
  const ov = cp.settle_overhead_gas;
  gas.settle_tx_gas_est = gas.verify_gas_formula + ov.tx_base + ov.nullifier_sstore + ov.event_and_logic;

  const tableB = [];
  for (const [net, p] of Object.entries(cp.networks)) {
    for (const sc of ['low', 'mid', 'high']) {
      const eth = cp.eth_usd[sc]; const gwei = p.gas_price_gwei[sc]; const l1 = p.l1_data_fee_usd[sc];
      const exec = gas.settle_tx_gas_est * gwei * 1e-9 * eth;
      tableB.push({
        network: net, scenario: sc, sampled_at_utc: cp.sampled_at_utc,
        gas_used: gas.settle_tx_gas_est, gas_basis: 'verify_gas_formula + tx_base + nullifier_sstore + event',
        gas_price_gwei: gwei, eth_usd: eth, l1_data_fee_usd: l1,
        exec_fee_usd: r4(exec), fee_usd: r4(exec + l1), fee_twd: r2((exec + l1) * cp.fx_twd_per_usd),
        source: 'cost_params.json（情境值，待以實際取樣替換）'
      });
    }
  }
  const ref = (sc) => tableB.find(x => x.network === cp.zk_reference_network && x.scenario === sc).fee_usd;
  const zkL2 = { low: ref('low'), mid: ref('mid'), high: ref('high') };

  const fx = cp.fx_twd_per_usd, sw = cp.swift, cx = cp.cex_usdt;
  const swiftUsd = (a) => (sw.telecom_twd + Math.min(Math.max(sw.rate * a * fx, sw.min_twd), sw.max_twd)) / fx;
  const cexUsd = (a) => cx.fixed_usdt + cx.rate * a;
  const zkUsd = (sc) => cp.bank_zk_fee_twd / fx + zkL2[sc];
  const e2eMs = res.bench ? res.bench.e2e_compute_ms.median : null;

  const tableC = [];
  for (const a of cp.amounts_usd) {
    const rows = [
      { channel: 'SWIFT 電匯', fee: swiftUsd(a), time: sw.time_note, basis: `郵電費 NT$${sw.telecom_twd}＋${sw.rate * 100}%（最低 NT$${sw.min_twd}、最高 NT$${sw.max_twd}）`, src: '兆豐實測（工商時報 2026/03/11）' },
      { channel: '境外交易所 USDT', fee: cexUsd(a), time: cx.time_note, basis: `${cx.fixed_usdt} USDT＋${cx.rate * 100}%`, src: '兆豐實測（工商時報 2026/03/11）' },
      { channel: 'ZK-TradeGuard', fee: zkUsd('mid'), time: e2eMs === null ? '待實測' : `運算 ${r2(e2eMs / 1000)} 秒（witness＋證明＋驗證中位數），另加 L2 上鏈與銀行入帳`, basis: `銀行合規清算費 NT$${cp.bank_zk_fee_twd}＋${cp.zk_reference_network} 清算交易費（mid；low–high：US$${zkL2.low}–${zkL2.high}）`, src: '本隊實測＋cost_params.json' }
    ];
    for (const x of rows) {
      tableC.push({ amount_usd: a, channel: x.channel, fee_usd: r2(x.fee), fee_pct: r4(x.fee / a * 100), time: x.time, fee_basis: x.basis, source: x.src, fx_twd_per_usd: fx });
    }
  }
  const firstCross = (f, g) => { for (let a = 1; a <= 200000; a++) if (f(a) > g(a)) return a; return null; };
  const crossovers = {
    swift_vs_usdt_usd: firstCross(cexUsd, swiftUsd),                       // USDT 開始比 SWIFT 貴的金額
    zk_vs_usdt_usd: firstCross(cexUsd, () => zkUsd('mid')),                // USDT 開始比 ZK 貴的金額
    zk_below_swift_all_range: (() => { for (let a = 1; a <= 200000; a += 1) if (zkUsd('mid') >= swiftUsd(a)) return false; return true; })(),
    mega_reported_usd: 7000
  };
  return { gas, tableB, tableC, zkL2, crossovers };
}

function writeAllTables(res, cp) {
  fs.mkdirSync(OUT_TABLES, { recursive: true });
  const c = computeCosts(res, cp);
  res.gas = c.gas; res.cost = { params: cp, zk_l2_fee_usd: c.zkL2, crossovers: c.crossovers, tableB: c.tableB, tableC: c.tableC };

  // 表 A：逐次執行紀錄
  const hw = res.meta;
  const tableA = (res.bench ? res.bench.runs : []).map(x => ({
    run_id: x.run, timestamp: x.timestamp, cpu: hw.cpu, cores: hw.cores, ram_gb: hw.ram_gb, os: hw.os,
    circom_ver: hw.circom, snarkjs_ver: hw.snarkjs, node_ver: hw.node, prover: 'snarkjs (wasm witness)',
    smt_depth: N_LEVELS, n_public: res.circuit.n_public, n_constraints: res.circuit.n_constraints, n_wires: res.circuit.n_wires,
    ptau_power: res.setup.ptau_power, zkey_mb: res.setup.zkey_mb,
    witness_ms: r2(x.witness_ms), prove_ms: r2(x.prove_ms), verify_offchain_ms: r2(x.verify_ms),
    proof_bytes: res.bench.proof_bytes, verified: x.verified, rss_mb: r2(x.rss_mb),
    verify_gas: c.gas.verify_gas_formula, settle_tx_gas: c.gas.settle_tx_gas_est
  }));
  const headA = ['run_id', 'timestamp', 'cpu', 'cores', 'ram_gb', 'os', 'circom_ver', 'snarkjs_ver', 'node_ver', 'prover', 'smt_depth', 'n_public', 'n_constraints', 'n_wires', 'ptau_power', 'zkey_mb', 'witness_ms', 'prove_ms', 'verify_offchain_ms', 'proof_bytes', 'verified', 'rss_mb', 'verify_gas', 'settle_tx_gas'];
  writeCsv(path.join(OUT_TABLES, 'table_A_runs.csv'), headA, tableA);

  const headB = ['network', 'scenario', 'sampled_at_utc', 'gas_used', 'gas_basis', 'gas_price_gwei', 'eth_usd', 'l1_data_fee_usd', 'exec_fee_usd', 'fee_usd', 'fee_twd', 'source'];
  writeCsv(path.join(OUT_TABLES, 'table_B_onchain_cost.csv'), headB, c.tableB);

  const headC = ['amount_usd', 'channel', 'fee_usd', 'fee_pct', 'time', 'fee_basis', 'source', 'fx_twd_per_usd'];
  writeCsv(path.join(OUT_TABLES, 'table_C_channel_compare.csv'), headC, c.tableC);

  // 合併長表
  const long = [];
  const push = (table, rows, head, idKey) => rows.forEach((row, i) => head.forEach(h => long.push({ table, row_id: idKey ? row[idKey] + (row.scenario ? `_${row.scenario}` : '') + (row.channel ? `_${row.channel}` : '') : i + 1, field: h, value: row[h] })));
  push('A', tableA, headA, 'run_id');
  push('B', c.tableB, headB, 'network');
  push('C', c.tableC, headC, 'amount_usd');
  writeCsv(path.join(OUT_TABLES, 'table_A_B_C_full.csv'), ['table', 'row_id', 'field', 'value'], long);

  // 表 4-2
  const b = res.bench, s = res.setup, ci = res.circuit;
  const feeOf = (net, sc) => c.tableB.find(x => x.network === net && x.scenario === sc).fee_usd;
  const rows42 = [
    ['n_constraints', '約束數（r1cs）', ci.n_constraints, '個', 'snarkjs r1cs info'],
    ['nonlinear_constraints', '非線性約束（circom）', ci.nonlinear_constraints, '個', 'circom 編譯輸出'],
    ['linear_constraints', '線性約束（circom）', ci.linear_constraints, '個', 'circom 編譯輸出（-O1 預設會消去多數線性約束）'],
    ['n_wires', 'Wires', ci.n_wires, '個', 'snarkjs r1cs info'],
    ['n_public', '公開輸入數 l', ci.n_public, '個', 'sanctionsRoot, Rmax, Smin, invoiceCommit, oraclePkHash, auditCtHash, nullifier, epoch'],
    ['n_private', '私密輸入數', ci.n_private, '個', '含 SMT 路徑 20 個'],
    ['ptau_power', 'Powers of Tau 規模', `2^${s.ptau_power}`, '', s.ptau_source],
    ['zkey_mb', 'zkey 大小', r2(s.zkey_mb), 'MB', 'zk_final.zkey'],
    ['witness_ms', 'Witness 產生（平均／中位／p95）', b ? `${r2(b.witness.mean)} / ${r2(b.witness.median)} / ${r2(b.witness.p95)}` : '', 'ms', `WASM，${b ? b.witness.n : 0} 次（另有 1 次暖機不計）`],
    ['prove_ms', '證明時間（平均／中位／p95）', b ? `${r2(b.prove.mean)} / ${r2(b.prove.median)} / ${r2(b.prove.p95)}` : '', 'ms', 'snarkjs groth16 prove'],
    ['verify_ms', '鏈下驗證（平均／中位／p95）', b ? `${r2(b.verify.mean)} / ${r2(b.verify.median)} / ${r2(b.verify.p95)}` : '', 'ms', 'snarkjs groth16 verify'],
    ['e2e_compute_ms', '端到端運算（witness＋證明＋驗證，中位）', b ? r2(b.e2e_compute_ms.median) : '', 'ms', '不含 L2 上鏈與銀行入帳'],
    ['proof_bytes', '證明大小', b ? b.proof_bytes : '', 'bytes', 'BN254 上 3 個群元素，ABI calldata'],
    ['verify_gas', 'verifyProof gas（公式）', c.gas.verify_gas_formula, 'gas', `207,700 + 7,160 × ${ci.n_public}；EIP-1108 核心 ${c.gas.verify_gas_eip1108_core}`],
    ['settle_tx_gas', '清算交易總 gas（估）', c.gas.settle_tx_gas_est, 'gas', '加交易基本費、nullifier 寫入、事件'],
    ['fee_l1_usd', '單筆費用 Ethereum L1（low／mid／high）', `${feeOf('Ethereum L1', 'low')} / ${feeOf('Ethereum L1', 'mid')} / ${feeOf('Ethereum L1', 'high')}`, 'USD', 'cost_params.json 情境值'],
    ['fee_arb_usd', '單筆費用 Arbitrum One（low／mid／high）', `${feeOf('Arbitrum One', 'low')} / ${feeOf('Arbitrum One', 'mid')} / ${feeOf('Arbitrum One', 'high')}`, 'USD', 'cost_params.json 情境值'],
    ['fee_base_usd', '單筆費用 Base（low／mid／high）', `${feeOf('Base', 'low')} / ${feeOf('Base', 'mid')} / ${feeOf('Base', 'high')}`, 'USD', 'cost_params.json 情境值'],
    ['mpc_setup', '信任設定', s.zkey_verify_ok ? `3 方貢獻（${s.contributors.join('、')}）＋zkey verify 通過` : 'zkey verify 未通過', '', `Phase 2 合計 ${r2(s.phase2_ms / 1000)} 秒`],
    ['negative_tests', '負面測試（應失敗者確實失敗）', res.negative ? `${res.negative.filter(x => x.pass).length} / ${res.negative.length}` : '', '項', 'exp2_negative_tests.csv'],
    ['regulator_decrypt', '監理解密驗證', res.regulator_decrypt_ok ? '通過' : '未通過', '', '以 sk_reg 解出統一編號與金額'],
    ['crossover_swift_usdt', 'SWIFT 與交易所 USDT 交叉點', c.crossovers.swift_vs_usdt_usd, 'USD', `匯率 ${cp.fx_twd_per_usd}；兆豐公布約 US$7,000`],
    ['crossover_zk_usdt', 'ZK-TradeGuard 與 USDT 交叉點', c.crossovers.zk_vs_usdt_usd, 'USD', 'ZK 採 mid 情境'],
    ['peak_rss_mb', '峰值記憶體（benchmark 行程）', r2(res.peak_rss_mb), 'MB', 'process.resourceUsage().maxRSS'],
    ['hardware', '硬體與版本', `${hw.cpu}｜${hw.cores} 執行緒｜${hw.ram_gb} GB`, '', `circom ${hw.circom}；snarkjs ${hw.snarkjs}；circomlib ${hw.circomlib}；circomlibjs ${hw.circomlibjs}；Node ${hw.node}`]
  ].map(([key, zh, value, unit, note]) => ({ metric_key: key, metric_zh: zh, value, unit, note }));
  writeCsv(path.join(OUT_TABLES, 'table_4_2_groth16_benchmark.csv'), ['metric_key', 'metric_zh', 'value', 'unit', 'note'], rows42);

  if (res.negative) writeCsv(path.join(OUT_TABLES, 'exp2_negative_tests.csv'), ['test', 'expect', 'result', 'pass', 'detail'], res.negative);
  fs.writeFileSync(path.join(OUT_TABLES, 'exp2_results.json'), JSON.stringify(res, (k, v) => typeof v === 'bigint' ? v.toString() : v, 2), 'utf8');
  log('寫出 outputs/tables/exp2_results.json');
  return c;
}

// 電路輸入產生
async function buildContext(clj) {
  const poseidon = await clj.buildPoseidon();
  const babyJub = await clj.buildBabyjub();
  const eddsa = await clj.buildEddsa();
  const F = babyJub.F;
  const H = (arr) => poseidon.F.toObject(poseidon(arr.map(x => BigInt(x))));
  const pt = (P) => [F.toObject(P[0]), F.toObject(P[1])];
  const mul = (P, e) => babyJub.mulPointEscalar(P, e);
  const toPoint = ([x, y]) => [F.e(x), F.e(y)];

  // 監理金鑰一致性檢查
  const pkReg = pt(mul(babyJub.Base8, SK_REG));
  if (pkReg[0] !== PKREG_X || pkReg[1] !== PKREG_Y) die('監理公鑰與電路常數不一致，請勿修改 SK_REG／PKREG_X／PKREG_Y');

  // 銀行 AI Oracle 金鑰
  const oraclePrv = crypto.createHash('sha256').update(ORACLE_SEED).digest();
  const oraclePub = eddsa.prv2pub(oraclePrv);
  const [Ax, Ay] = pt(oraclePub);

  // 制裁黑名單 SMT
  const tree = await clj.newMemEmptyTrie();
  const blacklist = [];
  for (let i = 0; i < N_BLACKLIST; i++) {
    const addr = randBits(160);
    await tree.insert(H([addr]), 1n);
    blacklist.push(addr);
  }
  const sanctionsRoot = tree.F.toObject(tree.root);
  const attackerSk = randScalar();
  return { poseidon, babyJub, eddsa, F, H, pt, mul, toPoint, oraclePrv, oraclePub, Ax, Ay, tree, blacklist, sanctionsRoot, pkReg, attackerPk: pt(mul(babyJub.Base8, attackerSk)) };
}

async function makeInput(ctx, opt = {}) {
  const { H, pt, mul, toPoint, babyJub, eddsa, F, tree } = ctx;

  // C1：找一個不在黑名單、且 SMT 路徑 < 20 層的地址
  let addr, addrKey, found;
  if (opt.blacklisted) {
    addr = ctx.blacklist[0]; addrKey = H([addr]); found = await tree.find(addrKey);
  } else {
    for (let tries = 0; ; tries++) {
      addr = randBits(160); addrKey = H([addr]); found = await tree.find(addrKey);
      if (!found.found && found.siblings.length < N_LEVELS) break;
      if (tries > 200) die('找不到 SMT 路徑小於 20 層的地址（不應發生）');
    }
  }
  const siblings = found.siblings.slice(0, N_LEVELS).map(s => tree.F.toObject(s));
  while (siblings.length < N_LEVELS) siblings.push(0n);
  let oldKey, oldValue, isOld0;
  if (found.found) { oldKey = addrKey; oldValue = found.foundValue !== undefined ? tree.F.toObject(found.foundValue) : 1n; isOld0 = 0n; }
  else {
    isOld0 = found.isOld0 ? 1n : 0n;
    oldKey = found.isOld0 ? 0n : tree.F.toObject(found.notFoundKey);
    oldValue = found.isOld0 ? 0n : tree.F.toObject(found.notFoundValue);
  }

  // 業務資料
  const R = opt.R !== undefined ? BigInt(opt.R) : randInt(0, Number(RMAX) - 1);
  const S = opt.S !== undefined ? BigInt(opt.S) : randInt(Number(SMIN), 1000);
  const taxId = randInt(10000000, 99999999);
  const A = randInt(1000, 100000) * 100n;                 // 美分
  const Pay = opt.P !== undefined ? BigInt(opt.P(A)) : A;
  const r = randField();
  const invoiceIdHash = H([randBits(64)]);
  const domain = opt.domain !== undefined ? BigInt(opt.domain) : 1n;
  const skSME = randScalar();
  const pkSmeHash = H(pt(mul(babyJub.Base8, skSME)));

  // C4 承諾、C2 簽章
  const invoiceCommit = H([A, r, invoiceIdHash]);
  const M = H([addrKey, taxId, R, S, invoiceCommit, EPOCH, pkSmeHash, domain]);
  const sig = eddsa.signPoseidon(ctx.oraclePrv, F.e(M));
  let Ssig = BigInt(sig.S);
  if (opt.badSig) Ssig = (Ssig + 1n) % SUB_ORDER;
  const [R8x, R8y] = pt(sig.R8);

  // C5 可審計密文
  const k = randScalar();
  const K = pt(mul(babyJub.Base8, k));
  const encPk = opt.fakeRegulator ? ctx.attackerPk : ctx.pkReg;
  const Sh = pt(mul(toPoint(encPk), k));
  const ct1 = modP(taxId + H([Sh[0], Sh[1], 1n]));
  const ct2 = modP(A + H([Sh[0], Sh[1], 2n]));
  const auditCtHash = H([K[0], K[1], ct1, ct2]);

  // C6 nullifier
  const nullifier = H([skSME, invoiceIdHash, domain]);
  const oraclePkHash = H([ctx.Ax, ctx.Ay]);

  const input = {
    sanctionsRoot: ctx.sanctionsRoot, Rmax: RMAX, Smin: SMIN, invoiceCommit, oraclePkHash, auditCtHash, nullifier, epoch: EPOCH,
    addr, siblings, oldKey, oldValue, isOld0, R, S, Ax: ctx.Ax, Ay: ctx.Ay, R8x, R8y, Ssig,
    taxId, A, P: Pay, r, invoiceIdHash, skSME, k, domain
  };
  return { input: stringifyInput(input), meta: { M, sig, K, ct1, ct2, taxId, A } };
}

// 主流程
async function main() {
  fs.mkdirSync(OUT_TABLES, { recursive: true });
  const cp = loadCostParams();
  const resultsFile = path.join(OUT_TABLES, 'exp2_results.json');

  if (COST_ONLY) {
    if (!fs.existsSync(resultsFile)) die('找不到 exp2_results.json，請先完整執行一次');
    const res = JSON.parse(fs.readFileSync(resultsFile, 'utf8'));
    writeAllTables(res, cp);
    log('完成（--cost-only）'); process.exit(0);
  }

  // 0. 環境檢查
  let circomVer;
  try { circomVer = execSync('circom --version', { encoding: 'utf8' }).trim(); }
  catch (e) { die('找不到 circom，請確認已安裝 circom 2.2.x 並在 PATH 中', e); }
  if (!fs.existsSync(path.join(ROOT, 'node_modules', 'circomlib', 'circuits', 'poseidon.circom'))) die(`找不到 circomlib，請在 ${ROOT} 執行：npm install circomlib`);
  const SNARKJS = fs.existsSync(path.join(ROOT, 'node_modules', '.bin', 'snarkjs')) ? path.join(ROOT, 'node_modules', '.bin', 'snarkjs') : 'npx --yes snarkjs';
  const snarkjs = await loadModule('snarkjs', 'groth16');
  const clj = await loadModule('circomlibjs', 'buildPoseidon');

  const res = {
    meta: {
      started_at: new Date().toISOString(), cpu: os.cpus()[0].model.trim(), cores: os.cpus().length,
      ram_gb: Math.round(os.totalmem() / 2 ** 30), os: `${os.type()} ${os.release()}`, node: process.version,
      circom: circomVer.replace(/^circom compiler\s*/i, ''), snarkjs: pkgVersion('snarkjs'), circomlib: pkgVersion('circomlib'), circomlibjs: pkgVersion('circomlibjs')
    }
  };
  log(`硬體：${res.meta.cpu}｜${res.meta.cores} 執行緒｜${res.meta.ram_gb} GB；circom ${res.meta.circom}；snarkjs ${res.meta.snarkjs}`);

  if (FRESH && fs.existsSync(BUILD)) { fs.rmSync(BUILD, { recursive: true, force: true }); log('已刪除 build/（--fresh）'); }
  fs.mkdirSync(BUILD, { recursive: true });
  fs.mkdirSync(PTAU_DIR, { recursive: true });

  // 1. 編譯
  const comp = sh(`circom ${CIRCUIT}.circom --r1cs --wasm --sym -o build -l node_modules`, '電路編譯');
  const r1csPath = path.join(BUILD, `${CIRCUIT}.r1cs`);
  if (!fs.existsSync(r1csPath)) die('編譯後找不到 r1cs 檔');

  // 2. r1cs info
  const info = sh(`${SNARKJS} r1cs info build/${CIRCUIT}.r1cs`, 'r1cs info').out;
  res.circuit = {
    compile_ms: comp.ms,
    nonlinear_constraints: grab(comp.out, /non-linear constraints:\s*(\d+)/i),
    linear_constraints: grab(comp.out, /(?<!non-)linear constraints:\s*(\d+)/i),
    template_instances: grab(comp.out, /template instances:\s*(\d+)/i),
    n_constraints: grab(info, /# of Constraints:\s*(\d+)/),
    n_wires: grab(info, /# of Wires:\s*(\d+)/),
    n_private: grab(info, /# of Private Inputs:\s*(\d+)/),
    n_public: grab(info, /# of Public Inputs:\s*(\d+)/),
    n_outputs: grab(info, /# of Outputs:\s*(\d+)/, 0),
    n_labels: grab(info, /# of Labels:\s*(\d+)/)
  };
  if (!res.circuit.n_constraints) die('無法從 r1cs info 讀出約束數：\n' + info);
  log(`約束數 ${res.circuit.n_constraints}、wires ${res.circuit.n_wires}、公開輸入 ${res.circuit.n_public}、私密輸入 ${res.circuit.n_private}`);

  // 3. Powers of Tau（沿用現有檔或本地產生最小夠用者）
  const need = res.circuit.n_constraints + res.circuit.n_public + res.circuit.n_outputs;
  const power = Math.max(10, Math.floor(Math.log2(need)) + 1);
  const setup = { ptau_power: power, contributors: ['party-A（監理機關角色，單機模擬）', 'party-B（銀行角色，單機模擬）', 'party-C（徵信機構角色，單機模擬）'] };
  let ptau = null;
  for (const dir of [PTAU_DIR, ROOT]) {
    for (const f of fs.readdirSync(dir)) {
      const m = f.match(/^(?:pot|powersOfTau28_hez_final_)(\d+)(?:_final)?\.ptau$/);
      if (m && Number(m[1]) >= power && (!ptau || Number(m[1]) < ptau.p)) ptau = { p: Number(m[1]), file: path.join(dir, f) };
    }
  }
  if (ptau) {
    setup.ptau_power = ptau.p; setup.ptau_source = `沿用 ${path.basename(ptau.file)}`; setup.ptau_ms = 0;
    log(`沿用 ${path.relative(ROOT, ptau.file)}（需要 2^${power}）`);
  } else {
    const p0 = `ptau/pot${power}_0000.ptau`, p1 = `ptau/pot${power}_0001.ptau`, pf = `ptau/pot${power}_final.ptau`;
    const a = sh(`${SNARKJS} powersoftau new bn128 ${power} ${p0}`, 'ptau new');
    const b = sh(`${SNARKJS} powersoftau contribute ${p0} ${p1} --name="phase1 single-party PoC" -e="${randHex(32)}"`, 'ptau contribute');
    const c = sh(`${SNARKJS} powersoftau prepare phase2 ${p1} ${pf}`, 'ptau prepare phase2');
    fs.rmSync(path.join(ROOT, p0), { force: true }); fs.rmSync(path.join(ROOT, p1), { force: true });
    ptau = { p: power, file: path.join(ROOT, pf) };
    setup.ptau_source = `本地產生 pot${power}_final.ptau（PoC 用；正式版請改用公開儀式檔）`;
    setup.ptau_ms = a.ms + b.ms + c.ms;
  }

  // 4. 三方 MPC 信任設定（Phase 2）
  const transcript = [];
  const g = sh(`${SNARKJS} groth16 setup build/${CIRCUIT}.r1cs ${ptau.file} build/zk_0000.zkey`, 'groth16 setup');
  transcript.push('## groth16 setup', g.out);
  const steps = [['zk_0000', 'zk_0001', 'party-A'], ['zk_0001', 'zk_0002', 'party-B'], ['zk_0002', 'zk_final', 'party-C']];
  let phase2 = g.ms; setup.contribution_ms = {};
  for (const [inp, outp, name] of steps) {
    const x = sh(`${SNARKJS} zkey contribute build/${inp}.zkey build/${outp}.zkey --name="${name}" -e="${randHex(32)}"`, `zkey contribute ${name}`);
    transcript.push(`## contribution: ${name}`, x.out); phase2 += x.ms; setup.contribution_ms[name] = x.ms;
  }
  const v = sh(`${SNARKJS} zkey verify build/${CIRCUIT}.r1cs ${ptau.file} build/zk_final.zkey`, 'zkey verify');
  transcript.push('## zkey verify', v.out);
  setup.zkey_verify_ok = /ZKey Ok!/i.test(v.out);
  if (!setup.zkey_verify_ok) die('zkey verify 未通過：\n' + v.out);
  sh(`${SNARKJS} zkey export verificationkey build/zk_final.zkey vk.json`, 'export vk');
  sh(`${SNARKJS} zkey export solidityverifier build/zk_final.zkey Verifier.sol`, 'export Verifier.sol');
  setup.phase2_ms = phase2; setup.zkey_verify_ms = v.ms;
  setup.zkey_mb = fs.statSync(path.join(BUILD, 'zk_final.zkey')).size / 1e6;
  for (const f of ['zk_0000', 'zk_0001', 'zk_0002']) fs.rmSync(path.join(BUILD, `${f}.zkey`), { force: true });
  fs.writeFileSync(path.join(OUT_TABLES, 'exp2_mpc_transcript.txt'), transcript.join('\n'), 'utf8');
  res.setup = setup;
  log(`信任設定完成：zkey ${r2(setup.zkey_mb)} MB，Phase 2 共 ${r2(phase2 / 1000)} 秒`);

  // 5. 產生合法輸入並做健全性檢查
  log(`建立黑名單 SMT（${N_BLACKLIST} 筆）與金鑰...`);
  const ctx = await buildContext(clj);
  const wasm = path.join(BUILD, `${CIRCUIT}_js`, `${CIRCUIT}.wasm`);
  const zkey = path.join(BUILD, 'zk_final.zkey');
  const vk = JSON.parse(fs.readFileSync(path.join(ROOT, 'vk.json'), 'utf8'));
  const wtnsFile = path.join(BUILD, 'bench.wtns');

  const first = await makeInput(ctx);
  if (!ctx.eddsa.verifyPoseidon(ctx.F.e(first.meta.M), first.meta.sig, ctx.oraclePub)) die('JS 端 EdDSA 自我驗證失敗');
  // 監理解密
  const Sh2 = ctx.pt(ctx.mul(ctx.toPoint(first.meta.K), SK_REG));
  const decTax = modP(first.meta.ct1 - ctx.H([Sh2[0], Sh2[1], 1n]));
  const decA = modP(first.meta.ct2 - ctx.H([Sh2[0], Sh2[1], 2n]));
  res.regulator_decrypt_ok = decTax === first.meta.taxId && decA === first.meta.A;
  log(`監理解密驗證：${res.regulator_decrypt_ok ? '通過' : '未通過'}`);
  fs.writeFileSync(path.join(ROOT, 'input.json'), JSON.stringify(first.input, null, 2), 'utf8');

  // 暖機（不計時）
  log('暖機一次（載入 WASM 與曲線執行緒）...');
  await snarkjs.wtns.calculate(first.input, wasm, wtnsFile);
  const warm = await snarkjs.groth16.prove(zkey, wtnsFile);
  if (!(await snarkjs.groth16.verify(vk, warm.publicSignals, warm.proof))) die('暖機證明驗證失敗');
  fs.writeFileSync(path.join(ROOT, 'proof.json'), JSON.stringify(warm.proof, null, 2), 'utf8');
  fs.writeFileSync(path.join(ROOT, 'public.json'), JSON.stringify(warm.publicSignals, null, 2), 'utf8');
  const expectPub = ['sanctionsRoot', 'Rmax', 'Smin', 'invoiceCommit', 'oraclePkHash', 'auditCtHash', 'nullifier', 'epoch'].map(k => first.input[k]);
  if (JSON.stringify(warm.publicSignals) !== JSON.stringify(expectPub)) console.log('[WARN] exp2 public.json 順序與預期不同（不影響驗證），請以 public.json 為準');

  // 6. 正式計時：RUNS 次不同 witness
  const runs = [];
  for (let i = 1; i <= RUNS; i++) {
    const { input } = await makeInput(ctx);
    const t0 = performance.now();
    await snarkjs.wtns.calculate(input, wasm, wtnsFile);
    const t1 = performance.now();
    const { proof, publicSignals } = await snarkjs.groth16.prove(zkey, wtnsFile);
    const t2 = performance.now();
    const ok = await snarkjs.groth16.verify(vk, publicSignals, proof);
    const t3 = performance.now();
    if (!ok) die(`第 ${i} 次證明驗證失敗`);
    runs.push({ run: i, timestamp: new Date().toISOString(), witness_ms: t1 - t0, prove_ms: t2 - t1, verify_ms: t3 - t2, verified: ok, rss_mb: process.memoryUsage().rss / 1e6 });
    if (i % 5 === 0 || i === RUNS) log(`證明 ${i}/${RUNS}：witness ${r2(t1 - t0)} ms、prove ${r2(t2 - t1)} ms、verify ${r2(t3 - t2)} ms`);
  }
  const proofElems = [...warm.proof.pi_a.slice(0, 2), ...warm.proof.pi_b[0].slice(0, 2), ...warm.proof.pi_b[1].slice(0, 2), ...warm.proof.pi_c.slice(0, 2)].length;
  res.bench = {
    runs, proof_bytes: proofElems * 32,
    witness: stats(runs.map(x => x.witness_ms)), prove: stats(runs.map(x => x.prove_ms)), verify: stats(runs.map(x => x.verify_ms)),
    e2e_compute_ms: stats(runs.map(x => x.witness_ms + x.prove_ms + x.verify_ms))
  };

  // 7. 負面測試：每一項都必須在 witness 階段失敗
  const negatives = [
    ['R = Rmax（風險分未達標）', { R: Number(RMAX) }],
    ['S = Smin − 1（信用分未達標）', { S: Number(SMIN) - 1 }],
    ['地址在黑名單中', { blacklisted: true }],
    ['竄改 Oracle 簽章', { badSig: true }],
    ['付款金額 ≠ 發票金額', { P: (A) => A + 1n }],
    ['domain = 3（非法用途）', { domain: 3 }],
    ['密文改用攻擊者公鑰', { fakeRegulator: true }]
  ];
  res.negative = [];
  for (const [name, opt] of negatives) {
    const { input } = await makeInput(ctx, opt);
    let failed = false, detail = '';
    try { await snarkjs.wtns.calculate(input, wasm, path.join(BUILD, 'neg.wtns')); }
    catch (e) { failed = true; detail = String(e.message || e).split('\n')[0].slice(0, 160); }
    res.negative.push({ test: name, expect: 'witness 失敗', result: failed ? 'witness 失敗' : 'witness 成功（異常）', pass: failed, detail });
    console.log(`${failed ? '[PASS]' : '[FAIL]'} exp2 負面測試「${name}」：${failed ? 'witness 依預期失敗' : 'witness 未失敗（異常）'}`);
  }

  res.peak_rss_mb = process.resourceUsage().maxRSS / 1024;
  res.meta.finished_at = new Date().toISOString();
  res.meta.total_s = (performance.now() - t0Global) / 1000;

  // 8. 成本與表格
  const c = writeAllTables(res, cp);
  console.log('[INFO] exp2 摘要');
  console.log(`[INFO]   約束數：${res.circuit.n_constraints}（非線性 ${res.circuit.nonlinear_constraints}）｜ptau 2^${res.setup.ptau_power}｜zkey ${r2(res.setup.zkey_mb)} MB`);
  console.log(`[INFO]   witness 中位 ${r2(res.bench.witness.median)} ms｜prove 中位 ${r2(res.bench.prove.median)} ms（p95 ${r2(res.bench.prove.p95)}）｜verify 中位 ${r2(res.bench.verify.median)} ms`);
  console.log(`[INFO]   verifyProof gas ≈ ${c.gas.verify_gas_formula}｜清算交易 ≈ ${c.gas.settle_tx_gas_est} gas｜ZK 單筆 L2 費（mid）US$${c.zkL2.mid}`);
  console.log(`[INFO]   交叉點（僅顯性手續費）：SWIFT vs USDT ≈ US$${c.crossovers.swift_vs_usdt_usd}；ZK vs USDT ≈ US$${c.crossovers.zk_vs_usdt_usd}`);
  console.log(`[INFO]   負面測試 ${res.negative.filter(x => x.pass).length}/${res.negative.length} 通過｜監理解密 ${res.regulator_decrypt_ok ? '通過' : '未通過'}｜總耗時 ${r2(res.meta.total_s)} 秒`);
  process.exit(0);
}

if (require.main === module) main().catch(e => die('未預期錯誤', e));
module.exports = { computeCosts, writeAllTables, stats, DEFAULT_COST_PARAMS };
