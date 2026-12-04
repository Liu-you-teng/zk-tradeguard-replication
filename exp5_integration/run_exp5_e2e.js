'use strict';
/**
 * ZK-TradeGuard 實驗五：端到端系統整合測試
 *   真實 AI Oracle（Elliptic 測試期交易的 R、合成企業的 S）
 *   → Oracle EdDSA 簽章 → 企業端組裝 witness → Groth16 證明 → 鏈下驗證
 *   → 本機 EVM 上的 Verifier.sol＋清算合約（實測 gas）→ 存款代幣入帳／出貨融資 → 監理解密
 *
 * 執行（exp5_integration/）：
 *   npm install            # 第一次：安裝 hardhat（本機 EVM 與 Solidity 編譯器）
 *   npm run e2e            # 預設 120 筆；E2E_ARGS="--n=200" npm run e2e 可調整筆數
 * 輸出：../outputs/tables/exp5_e2e_cases.csv、exp5_onchain_tests.csv、exp5_e2e_summary.json
 */
const hre = require('hardhat');
const { ethers } = hre;
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { spawnSync } = require('child_process');
const { performance } = require('perf_hooks');
const L = require('./zkt_lib');

const ARGS = process.argv.slice(2).concat((process.env.E2E_ARGS || '').split(' ').filter(Boolean));
const arg = (k, d) => { const a = ARGS.find((x) => x.startsWith(`--${k}=`)); return a ? a.split('=')[1] : d; };
const N = parseInt(arg('n', '120'), 10);
const N_LISTED = parseInt(arg('listed', '8'), 10);
const RMAX = 60n, SMIN_FIN = 600n, SMIN_SETTLE = 0n, FX = 32.85;
const OUT = path.resolve(__dirname, '..', 'outputs', 'tables');
const WASM = path.join(L.EXP2, 'build', 'zktradeguard_js', 'zktradeguard.wasm');
const ZKEY = path.join(L.EXP2, 'build', 'zk_final.zkey');
const VK = JSON.parse(fs.readFileSync(path.join(L.EXP2, 'vk.json'), 'utf8'));
const t0 = performance.now();
const log = (m) => console.log(`[INFO] exp5 +${((performance.now() - t0) / 1000).toFixed(1)}s ${m}`);
const med = (a) => { if (!a.length) return null; const s = [...a].sort((x, y) => x - y); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const pct = (a, q) => { if (!a.length) return null; const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(q * (s.length - 1) + 0.5))]; };
const r1 = (x) => (x === null ? null : Math.round(x * 10) / 10);

function py(args) {
  const r = spawnSync('python3', ['oracle_ai.py', ...args], { cwd: __dirname, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] });
  if (r.status !== 0) throw new Error('oracle_ai.py 執行失敗：' + args.join(' '));
  return r.stdout;
}
// 電路行號 → 約束（zktradeguard.circom）
const LINE2C = (ln) => (ln <= 90 ? 'C1 制裁名單' : ln <= 101 ? 'C4 發票承諾' : ln <= 110 ? 'C6 用途' : ln <= 138 ? 'C2 Oracle 簽章' : ln <= 168 ? 'C3 範圍' : ln <= 202 ? 'C5 監理密文' : 'C6 nullifier');
async function tryProve(input) {
  const buf = [];
  const ol = console.log, oe = console.error;
  console.log = (...a) => buf.push(a.join(' ')); console.error = (...a) => buf.push(a.join(' '));
  try { const r = await L.snarkjs.groth16.fullProve(input, WASM, ZKEY); return { ok: true, ...r }; }
  catch (e) { buf.push(String(e && e.message)); const m = buf.join('\n').match(/ZKTradeGuard_\d+ line: (\d+)/); const ln = m ? +m[1] : null; return { ok: false, line: ln, constraint: ln ? LINE2C(ln) : '未知' }; }
  finally { console.log = ol; console.error = oe; }
}
const callData = async (proof, pub) => JSON.parse('[' + (await L.snarkjs.groth16.exportSolidityCallData(proof, pub)) + ']');
const payeeOf = (firm) => ethers.getAddress('0x' + crypto.createHash('sha256').update('firm-' + firm).digest('hex').slice(0, 40));
async function expectRevert(fn, name) {
  try { await fn(); return { ok: false, got: 'no revert' }; } catch (e) {
    const msg = String(e.message || e);
    const got = (e.revert && e.revert.name) || (msg.match(/custom error '([A-Za-z]+)/) || [])[1] || msg.slice(0, 80);
    return { ok: got === name, got };
  }
}

async function main() {
  fs.mkdirSync(OUT, { recursive: true });
  for (const f of [WASM, ZKEY]) if (!fs.existsSync(f)) throw new Error(`找不到 ${f}，請先執行實驗二`);

  // 1. AI Oracle 評分（Python，沿用實驗一的上線模型設定）
  const ta = performance.now();
  if (!fs.existsSync(path.join(__dirname, 'models', 'oracle_models.joblib'))) { log('訓練 Oracle 模型（第一次約 1 分鐘）…'); py(['--train']); }
  py(['--sample', String(N), '--out', 'req.json']);
  py(['--score', 'req.json', '--out', 'resp.json']);
  const resp = JSON.parse(fs.readFileSync(path.join(__dirname, 'resp.json'), 'utf8'));
  const cases = resp.results;
  log(`Oracle 評分完成：${cases.length} 筆（含模型載入 ${((performance.now() - ta) / 1000).toFixed(1)} 秒）｜模型 ${resp.model.version}`);

  // 2. 制裁名單：256 筆背景地址＋自抽樣非法交易中選 N_LISTED 筆模擬「已公告制裁」
  const listedCases = cases.filter((c) => c.eval_label_illicit === 1).slice(0, N_LISTED);
  const ctx = await L.buildContext({ listedAddrs: listedCases.map((c) => L.addrOf(c.tx_index)) });
  log(`制裁名單 SMT：${256 + listedCases.length} 筆，root ${ctx.sanctionsRoot.toString().slice(0, 12)}…`);

  // 3. 部署合約（本機 EVM，Cancun 規則）
  const [bank, outsider] = await ethers.getSigners();
  const V = await ethers.deployContract('Groth16Verifier'); await V.waitForDeployment();
  const S = await ethers.deployContract('ZKTradeGuardSettlement', [await V.getAddress(), ctx.sanctionsRoot, ctx.oraclePkHash, L.EPOCH, RMAX, SMIN_FIN, SMIN_SETTLE]);
  await S.waitForDeployment();
  const gasDeployV = Number((await V.deploymentTransaction().wait()).gasUsed);
  const gasDeployS = Number((await S.deploymentTransaction().wait()).gasUsed);
  log(`部署完成：Verifier ${gasDeployV.toLocaleString()} gas、清算合約 ${gasDeployS.toLocaleString()} gas`);

  // 4. 逐筆端到端
  const rows = [];
  let auditCheck = null, spare = null, c3Demo = 0;
  for (const c of cases) {
    const row = { case_id: c.case_id, tx_index: c.tx_index, timestep: c.timestep, firm_index: c.firm_index, R: c.R, S: c.S,
      oracle_ms: r1(c.risk_ms + c.credit_ms), listed: ctx.listed.has(L.addrOf(c.tx_index).toString()) ? 1 : 0,
      eval_illicit: c.eval_label_illicit, eval_default: c.eval_firm_default };
    const addr = L.addrOf(c.tx_index);
    const taxId = BigInt(10000000 + crypto.randomInt(0, 89999999));
    const A = BigInt(crypto.randomInt(1000, 100001)) * 100n;          // 發票金額（美分）
    const sme = L.newSmeKey(ctx);
    const inv = L.commitInvoice(ctx, { A, invoiceNo: `INV-${c.case_id}` });
    row.amount_usd = Number(A) / 100;

    if (BigInt(c.R) >= RMAX) {
      row.decision = 'manual_review';
      if (c3Demo < 3 && !row.listed) {   // 示範：即使企業硬要產生證明，電路 C3 也會拒絕（排除名單地址，避免先被 C1 擋下）
        c3Demo++;
        const sig = L.oracleSign(ctx, { addr, taxId, R: c.R, S: c.S, invoiceCommit: inv.invoiceCommit, pkSmeHash: sme.pkHash, domain: 1 });
        const { input } = await L.buildInput(ctx, { addr, taxId, R: c.R, S: c.S, inv, sme, sig, P: A, domain: 1, Rmax: RMAX, Smin: SMIN_SETTLE });
        const t = await tryProve(input);
        row.c3_check = t.ok ? 'UNEXPECTED_PASS' : `rejected@${t.constraint}(line ${t.line})`;
      }
      rows.push(row); continue;
    }

    // 清算（domain = 1）
    let a = performance.now();
    const sig = L.oracleSign(ctx, { addr, taxId, R: c.R, S: c.S, invoiceCommit: inv.invoiceCommit, pkSmeHash: sme.pkHash, domain: 1 });
    row.sign_ms = r1(performance.now() - a);
    a = performance.now();
    const { input, audit } = await L.buildInput(ctx, { addr, taxId, R: c.R, S: c.S, inv, sme, sig, P: A, domain: 1, Rmax: RMAX, Smin: SMIN_SETTLE });
    row.build_ms = r1(performance.now() - a);
    a = performance.now();
    const tp = await tryProve(input);
    if (!tp.ok) { row.prove_ms = r1(performance.now() - a); row.fail_constraint = tp.constraint; row.decision = tp.constraint.startsWith('C1') ? 'blocked_C1_sanctions' : 'blocked_other'; rows.push(row); continue; }
    const { proof, publicSignals: pub } = tp;
    row.prove_ms = r1(performance.now() - a);
    a = performance.now();
    const okOff = await L.snarkjs.groth16.verify(VK, pub, proof);
    row.verify_ms = r1(performance.now() - a);
    if (!okOff) { row.decision = 'offchain_verify_failed'; rows.push(row); continue; }
    const [pa, pb, pc, pp] = await callData(proof, pub);
    a = performance.now();
    const rc = await (await S.settle(pa, pb, pc, pp, payeeOf(c.firm_index), BigInt(Math.round(Number(A) * FX)))).wait();
    row.chain_ms = r1(performance.now() - a);
    row.settle_gas = Number(rc.gasUsed);
    row.decision = 'auto_settled';
    row.e2e_ms = r1(row.oracle_ms + row.sign_ms + row.build_ms + row.prove_ms + row.verify_ms + row.chain_ms);
    if (!auditCheck) {
      const d = L.regulatorDecrypt(ctx, audit);
      auditCheck = { ok: d.taxId === taxId && d.A === A, taxId_match: d.taxId === taxId, amount_match: d.A === A };
    }
    if (!spare) spare = { pa, pb, pc, pp, payee: payeeOf(c.firm_index) };

    // 出貨融資（domain = 2，需 S ≥ 600）
    if (BigInt(c.S) >= SMIN_FIN) {
      const sig2 = L.oracleSign(ctx, { addr, taxId, R: c.R, S: c.S, invoiceCommit: inv.invoiceCommit, pkSmeHash: sme.pkHash, domain: 2 });
      const { input: in2 } = await L.buildInput(ctx, { addr, taxId, R: c.R, S: c.S, inv, sme, sig: sig2, P: A, domain: 2, Rmax: RMAX, Smin: SMIN_FIN });
      const b0 = performance.now();
      const { proof: p2, publicSignals: s2 } = await tryProve(in2);
      row.finance_prove_ms = r1(performance.now() - b0);
      const [qa, qb, qc, qp] = await callData(p2, s2);
      const rc2 = await (await S.finance(qa, qb, qc, qp, payeeOf(c.firm_index), A)).wait();
      row.finance_gas = Number(rc2.gasUsed);
      row.finance = 'financed';
    } else row.finance = 'not_eligible';
    rows.push(row);
    if (rows.length % 20 === 0) log(`進度 ${rows.length}/${cases.length}`);
  }

  // 5. 鏈上負面測試
  log('鏈上負面測試…');
  const T = [];
  const { pa, pb, pc, pp, payee } = spare;                       // 已入帳的證明（用於重放測試）
  const fresh = cases.find((c) => c.R < 60 && c.eval_label_illicit === 0) || cases[0];
  const sme = L.newSmeKey(ctx); const inv = L.commitInvoice(ctx, { A: 500000n, invoiceNo: 'INV-ONCHAIN-TEST' }); const tax = 12345678n;
  const sg = L.oracleSign(ctx, { addr: L.addrOf(fresh.tx_index), taxId: tax, R: fresh.R, S: fresh.S, invoiceCommit: inv.invoiceCommit, pkSmeHash: sme.pkHash, domain: 1 });
  const { input: inU } = await L.buildInput(ctx, { addr: L.addrOf(fresh.tx_index), taxId: tax, R: fresh.R, S: fresh.S, inv, sme, sig: sg, P: 500000n, domain: 1, Rmax: RMAX, Smin: SMIN_SETTLE });
  const pu = await tryProve(inU);
  const [ua, ub, uc, up] = await callData(pu.proof, pu.publicSignals);   // 尚未使用的有效證明
  T.push({ test: '重複提交已入帳的證明（雙重入帳）', expect: 'NullifierUsed', ...(await expectRevert(() => S.settle.staticCall(pa, pb, pc, pp, payee, 1n), 'NullifierUsed')) });
  const tampered = [...up]; tampered[3] = (BigInt(up[3]) + 1n).toString();
  T.push({ test: '竄改發票承諾（公開值被改）', expect: 'InvalidProof', ...(await expectRevert(() => S.settle.staticCall(ua, ub, uc, tampered, payee, 1n), 'InvalidProof')) });
  const tamperedPi = [...ua]; tamperedPi[0] = (BigInt(ua[0]) + 1n).toString();
  T.push({ test: '竄改證明本身（π_A 被改）', expect: 'InvalidProof', ...(await expectRevert(() => S.settle.staticCall(tamperedPi, ub, uc, up, payee, 1n), 'InvalidProof')) });
  const loose = [...up]; loose[1] = '80';
  T.push({ test: '自行放寬風險門檻 R_max = 80', expect: 'PolicyMismatch', ...(await expectRevert(() => S.settle.staticCall(ua, ub, uc, loose, payee, 1n), 'PolicyMismatch')) });
  T.push({ test: '非銀行帳戶呼叫清算', expect: 'NotBank', ...(await expectRevert(() => S.connect(outsider).settle.staticCall(ua, ub, uc, up, payee, 1n), 'NotBank')) });
  T.push({ test: '以清算證明申請融資（用途不符）', expect: 'PolicyMismatch', ...(await expectRevert(() => S.finance.staticCall(ua, ub, uc, up, payee, 1n), 'PolicyMismatch')) });
  await (await S.updateSanctionsRoot(ctx.sanctionsRoot + 1n)).wait();
  T.push({ test: '制裁名單更新後提交舊名單證明', expect: 'PolicyMismatch', ...(await expectRevert(() => S.settle.staticCall(ua, ub, uc, up, payee, 1n), 'PolicyMismatch')) });
  await (await S.updateSanctionsRoot(ctx.sanctionsRoot)).wait();
  let okCtl;
  try { await (await S.settle(ua, ub, uc, up, payee, 1n)).wait(); okCtl = { ok: true, got: '入帳成功' }; } catch (e) { okCtl = { ok: false, got: String(e.message).slice(0, 80) }; }
  T.push({ test: '對照組：同一張有效證明正常提交', expect: '入帳成功', ...okCtl });
  const vGas = Number(await V.verifyProof.estimateGas(pa, pb, pc, pp));

  // 6. 彙總
  const by = (f) => rows.filter(f);
  const ill = by((r) => r.eval_illicit === 1), lic = by((r) => r.eval_illicit === 0);
  const settled = by((r) => r.decision === 'auto_settled');
  const fin = by((r) => r.finance === 'financed');
  const summary = {
    n_cases: rows.length, model: resp.model.version, rmax: Number(RMAX), smin_finance: Number(SMIN_FIN),
    decisions: Object.fromEntries(['auto_settled', 'manual_review', 'blocked_C1_sanctions', 'blocked_other', 'offchain_verify_failed'].map((d) => [d, by((r) => r.decision === d).length])),
    illicit: { n: ill.length, auto_settled: ill.filter((r) => r.decision === 'auto_settled').length, manual_review: ill.filter((r) => r.decision === 'manual_review').length,
      blocked_C1: ill.filter((r) => r.decision === 'blocked_C1_sanctions').length, listed: ill.filter((r) => r.listed).length },
    licit: { n: lic.length, auto_settled: lic.filter((r) => r.decision === 'auto_settled').length, manual_review: lic.filter((r) => r.decision === 'manual_review').length },
    c3_rejection_demo: by((r) => r.c3_check).map((r) => r.c3_check),
    ai_missed_illicit: ill.filter((r) => r.R < 60).length,
    latency_ms_median: { oracle: r1(med(rows.map((r) => r.oracle_ms))), sign: r1(med(settled.map((r) => r.sign_ms))), build_witness_input: r1(med(settled.map((r) => r.build_ms))),
      prove: r1(med(settled.map((r) => r.prove_ms))), verify_offchain: r1(med(settled.map((r) => r.verify_ms))), chain_tx: r1(med(settled.map((r) => r.chain_ms))),
      end_to_end: r1(med(settled.map((r) => r.e2e_ms))), end_to_end_p95: r1(pct(settled.map((r) => r.e2e_ms), 0.95)) },
    gas: { deploy_verifier: gasDeployV, deploy_settlement: gasDeployS, verifyProof_estimate: vGas,
      settle_median: med(settled.map((r) => r.settle_gas)), settle_min: Math.min(...settled.map((r) => r.settle_gas)), settle_max: Math.max(...settled.map((r) => r.settle_gas)),
      finance_median: med(fin.map((r) => r.finance_gas)), formula_estimate_exp2: 313080 },
    finance: { eligible_and_financed: fin.length, settled_not_eligible: settled.length - fin.length,
      default_rate_financed: fin.length ? fin.filter((r) => r.eval_default).length / fin.length : null,
      default_rate_not_eligible: settled.length - fin.length ? settled.filter((r) => r.finance === 'not_eligible' && r.eval_default).length / (settled.length - fin.length) : null },
    regulator_decrypt: auditCheck, onchain_tests: T,
    note: 'eval_* 欄位為實驗評估用真實標籤，不進入系統決策；制裁名單中的非法地址為模擬公告；鏈上為 Hardhat 本機 EVM（Cancun gas 規則）',
  };
  const cols = ['case_id', 'tx_index', 'timestep', 'firm_index', 'R', 'S', 'listed', 'decision', 'finance', 'amount_usd', 'oracle_ms', 'sign_ms', 'build_ms', 'prove_ms', 'verify_ms', 'chain_ms', 'e2e_ms', 'settle_gas', 'finance_prove_ms', 'finance_gas', 'c3_check', 'fail_constraint', 'eval_illicit', 'eval_default'];
  fs.writeFileSync(path.join(OUT, 'exp5_e2e_cases.csv'), '﻿' + [cols.join(','), ...rows.map((r) => cols.map((k) => r[k] ?? '').join(','))].join('\n') + '\n');
  fs.writeFileSync(path.join(OUT, 'exp5_onchain_tests.csv'), '﻿' + ['test,expect,got,ok', ...T.map((t) => [t.test, t.expect, t.got, t.ok].join(','))].join('\n') + '\n');
  fs.writeFileSync(path.join(OUT, 'exp5_e2e_summary.json'), JSON.stringify(summary, null, 2));

  const lm = summary.latency_ms_median, g = summary.gas;
  console.log('[INFO] exp5 摘要：端到端系統整合');
  console.log(`[INFO]   案件 ${rows.length} 筆：自動清算 ${summary.decisions.auto_settled}｜人工複查 ${summary.decisions.manual_review}｜名單攔截（C1）${summary.decisions.blocked_C1_sanctions}｜鏈下驗證失敗 ${summary.decisions.offchain_verify_failed}`);
  console.log(`[INFO]   非法交易 ${ill.length} 筆：AI 判低風險 ${summary.ai_missed_illicit}（其中名單攔截 ${summary.illicit.blocked_C1}、最終漏放 ${summary.illicit.auto_settled}）；人工複查 ${summary.illicit.manual_review}`);
  console.log(`[INFO]   合法交易 ${lic.length} 筆：自動清算 ${summary.licit.auto_settled}（${(100 * summary.licit.auto_settled / lic.length).toFixed(1)}%）、人工複查 ${summary.licit.manual_review}`);
  console.log(`[INFO]   C3 示範（R ≥ 60 硬產證明）：${summary.c3_rejection_demo.join('、') || '無'}`);
  console.log(`[INFO]   延遲中位數（ms）：Oracle ${lm.oracle}｜簽章 ${lm.sign}｜組裝 ${lm.build_witness_input}｜證明 ${lm.prove}｜鏈下驗證 ${lm.verify_offchain}｜上鏈 ${lm.chain_tx}｜端到端 ${lm.end_to_end}（p95 ${lm.end_to_end_p95}）`);
  console.log(`[INFO]   Gas 實測：清算 ${g.settle_median?.toLocaleString()}（${g.settle_min?.toLocaleString()}–${g.settle_max?.toLocaleString()}）｜融資 ${g.finance_median?.toLocaleString()}｜verifyProof ${g.verifyProof_estimate.toLocaleString()}｜實驗二公式估算 313,080`);
  console.log(`[INFO]   出貨融資：${fin.length} 筆（違約率 ${summary.finance.default_rate_financed === null ? '—' : (100 * summary.finance.default_rate_financed).toFixed(1) + '%'}）；未達 S ≥ 600：${summary.finance.settled_not_eligible} 筆`);
  console.log(`${auditCheck && auditCheck.ok ? '[PASS]' : '[FAIL]'} exp5 監理解密：${auditCheck && auditCheck.ok ? '統編與金額皆正確還原' : '未能還原'}`);
  T.forEach((t) => console.log(`${t.ok ? '[PASS]' : '[FAIL]'} exp5 鏈上測試｜${t.test}：預期 ${t.expect}，實際 ${t.got}`));
  log(`寫出 ${path.join(OUT, 'exp5_e2e_summary.json')}`);
}

main().then(() => process.exit(0)).catch((e) => { console.error('[FAIL] exp5', e); process.exit(1); });
