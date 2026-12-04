'use strict';
/**
 * ZK-TradeGuard 實驗七：Base Sepolia 公開測試網部署與端到端實測
 *
 * 與實驗五相同的 AI Oracle、電路、金鑰與清算合約，改部署到 Base Sepolia（chain id 84532），
 * 量測公開網路上的實際 gas、手續費（L2 執行費＋L1 資料費）與上鏈確認時間。
 *
 * 執行（exp5_integration/）：
 *   node make_wallet.js                       第一次：產生測試錢包，私鑰只寫入本機 .env
 *   npm run testnet:check                     只檢查網路、地址與餘額，不送交易
 *   npm run testnet                           部署合約並跑 N 筆端到端（預設 20 筆）
 *   TESTNET_ARGS="--n=12" npm run testnet     調整筆數
 * 輸出：../outputs/tables/exp7_testnet_summary.json、exp7_testnet_txs.csv
 */
const hre = require('hardhat');
const { ethers } = hre;
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { spawnSync } = require('child_process');
const { performance } = require('perf_hooks');
const L = require('./zkt_lib');

const ARGS = process.argv.slice(2).concat((process.env.TESTNET_ARGS || '').split(' ').filter(Boolean));
const arg = (k, d) => { const a = ARGS.find((x) => x.startsWith(`--${k}=`)); return a ? a.split('=')[1] : d; };
const flag = (k) => ARGS.includes(`--${k}`);
const N = parseInt(arg('n', '20'), 10);
const N_LISTED = parseInt(arg('listed', '2'), 10);
const RMAX = 60n, SMIN_FIN = 600n, SMIN_SETTLE = 0n, FX = 32.85;
const CHAIN_ID = 84532n;
const EXPLORER = 'https://sepolia.basescan.org';
const OUT = path.resolve(__dirname, '..', 'outputs', 'tables');
const WASM = path.join(L.EXP2, 'build', 'zktradeguard_js', 'zktradeguard.wasm');
const ZKEY = path.join(L.EXP2, 'build', 'zk_final.zkey');
const VK = JSON.parse(fs.readFileSync(path.join(L.EXP2, 'vk.json'), 'utf8'));
const t0 = performance.now();
const say = (tag, m) => console.log(`[${tag}] exp7 +${((performance.now() - t0) / 1000).toFixed(1)}s ${m}`);
const info = (m) => say('INFO', m);
const med = (a) => { if (!a.length) return null; const s = [...a].sort((x, y) => x - y); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const r1 = (x) => (x === null ? null : Math.round(x * 10) / 10);
const eth = (wei) => Number(ethers.formatEther(wei));

function py(args) {
  const r = spawnSync('python3', ['oracle_ai.py', ...args], { cwd: __dirname, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] });
  if (r.status !== 0) throw new Error('oracle_ai.py 執行失敗：' + args.join(' '));
  return r.stdout;
}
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
let IFACE = null;   // 清算合約 ABI，用於解析 eth_call 回傳的自訂錯誤
async function expectRevert(fn, name) {
  try { await fn(); return { ok: false, got: 'no revert' }; } catch (e) {
    const msg = String(e.message || e);
    let parsed = null;
    const data = e.data || (e.error && e.error.data) || (e.info && e.info.error && e.info.error.data);
    if (IFACE && typeof data === 'string') { try { parsed = IFACE.parseError(data); } catch (_) { parsed = null; } }
    const got = (e.revert && e.revert.name) || (parsed && parsed.name) || (msg.match(/custom error '([A-Za-z]+)/) || [])[1] || msg.slice(0, 80);
    return { ok: got === name, got };
  }
}

// 送出交易並記錄：上鏈時間、gas、L2 執行費、L1 資料費（OP Stack 收據的 l1Fee 欄位）
const TXS = [];
async function sendTx(label, sendFn) {
  const a = performance.now();
  const tx = await sendFn();
  const rc = await tx.wait(1);
  const ms = performance.now() - a;
  const raw = await ethers.provider.send('eth_getTransactionReceipt', [rc.hash]);
  const l2Fee = rc.gasUsed * (rc.gasPrice ?? 0n);
  const l1Fee = raw && raw.l1Fee ? BigInt(raw.l1Fee) : 0n;
  const row = { label, tx_hash: rc.hash, block: rc.blockNumber, gas_used: Number(rc.gasUsed),
    l2_fee_eth: eth(l2Fee), l1_fee_eth: eth(l1Fee), fee_eth: eth(l2Fee + l1Fee), confirm_ms: r1(ms), url: `${EXPLORER}/tx/${rc.hash}` };
  TXS.push(row);
  return { rc, row };
}

async function main() {
  const net = await ethers.provider.getNetwork();
  if (net.chainId !== CHAIN_ID) throw new Error(`目前網路 chain id ${net.chainId}，不是 Base Sepolia（84532）；請用 --network baseSepolia`);
  const signers = await ethers.getSigners();
  if (!signers.length) throw new Error('找不到測試錢包：請先執行 node make_wallet.js，私鑰會寫入本機 .env');
  const bank = signers[0];
  const addr0 = await bank.getAddress();
  const bal0 = await ethers.provider.getBalance(addr0);
  const fee = await ethers.provider.getFeeData();
  const gp = fee.gasPrice ?? fee.maxFeePerGas ?? 0n;
  const needGas = 1_300_000n + BigInt(N) * 700_000n + 400_000n;
  const needWei = needGas * gp * 3n;
  say('PASS', `連上 Base Sepolia（chain id ${net.chainId}），區塊 ${await ethers.provider.getBlockNumber()}`);
  info(`測試錢包 ${addr0}｜餘額 ${eth(bal0)} ETH｜目前 gas price ${ethers.formatUnits(gp, 'gwei')} gwei`);
  info(`本次預估約 ${(Number(needGas) / 1e6).toFixed(1)}M gas，L2 執行費約 ${eth(needGas * gp)} ETH（另有少量 L1 資料費）`);
  const MIN_BAL = ethers.parseEther('0.005');           // L1 資料費無法事先精算，保留緩衝
  const enough = bal0 >= needWei && bal0 >= MIN_BAL;
  if (flag('check')) { say(enough ? 'PASS' : 'WARN', enough ? '餘額足夠，可執行 npm run testnet' : '餘額低於 0.005 ETH，建議先到水龍頭領取測試幣'); return; }
  if (bal0 < needWei) throw new Error(`餘額不足（${eth(bal0)} ETH），請先到水龍頭領取 Base Sepolia 測試幣`);
  if (bal0 < MIN_BAL) say('WARN', '餘額低於 0.005 ETH，若中途不足，交易會失敗');
  fs.mkdirSync(OUT, { recursive: true });
  for (const f of [WASM, ZKEY]) if (!fs.existsSync(f)) throw new Error(`找不到 ${f}，請先執行實驗二`);

  // 1. AI Oracle 評分（與實驗五相同的上線模型與抽樣規則）
  if (!fs.existsSync(path.join(__dirname, 'models', 'oracle_models.joblib'))) { info('訓練 Oracle 模型（第一次約 1 分鐘）'); py(['--train']); }
  py(['--sample', String(N), '--out', 'req_testnet.json']);
  py(['--score', 'req_testnet.json', '--out', 'resp_testnet.json']);
  const resp = JSON.parse(fs.readFileSync(path.join(__dirname, 'resp_testnet.json'), 'utf8'));
  const cases = resp.results;
  info(`Oracle 評分 ${cases.length} 筆｜模型 ${resp.model.version}`);

  // 2. 制裁名單（模擬）
  const listedCases = cases.filter((c) => c.eval_label_illicit === 1).slice(0, N_LISTED);
  const ctx = await L.buildContext({ listedAddrs: listedCases.map((c) => L.addrOf(c.tx_index)) });

  // 3. 部署
  info('部署 Groth16Verifier…');
  const V = await ethers.deployContract('Groth16Verifier');
  const { rc: rcV } = await sendTx('deploy_verifier', async () => V.deploymentTransaction());
  info('部署清算合約…');
  const S = await ethers.deployContract('ZKTradeGuardSettlement', [await V.getAddress(), ctx.sanctionsRoot, ctx.oraclePkHash, L.EPOCH, RMAX, SMIN_FIN, SMIN_SETTLE]);
  const { rc: rcS } = await sendTx('deploy_settlement', async () => S.deploymentTransaction());
  const addrV = await V.getAddress(), addrS = await S.getAddress();
  IFACE = S.interface;
  say('PASS', `Verifier ${addrV}（區塊 ${rcV.blockNumber}）`);
  say('PASS', `清算合約 ${addrS}（區塊 ${rcS.blockNumber}）`);
  info(`${EXPLORER}/address/${addrS}`);

  // 4. 逐筆端到端
  const rows = [];
  let auditCheck = null, spare = null;
  for (const c of cases) {
    const row = { case_id: c.case_id, R: c.R, S: c.S, listed: ctx.listed.has(L.addrOf(c.tx_index).toString()) ? 1 : 0, eval_illicit: c.eval_label_illicit };
    const addr = L.addrOf(c.tx_index);
    const taxId = BigInt(10000000 + crypto.randomInt(0, 89999999));
    const A = BigInt(crypto.randomInt(1000, 100001)) * 100n;
    const sme = L.newSmeKey(ctx);
    const inv = L.commitInvoice(ctx, { A, invoiceNo: `INV-T-${c.case_id}` });
    if (BigInt(c.R) >= RMAX) { row.decision = 'manual_review'; rows.push(row); continue; }
    const sig = L.oracleSign(ctx, { addr, taxId, R: c.R, S: c.S, invoiceCommit: inv.invoiceCommit, pkSmeHash: sme.pkHash, domain: 1 });
    const { input, audit } = await L.buildInput(ctx, { addr, taxId, R: c.R, S: c.S, inv, sme, sig, P: A, domain: 1, Rmax: RMAX, Smin: SMIN_SETTLE });
    let a = performance.now();
    const tp = await tryProve(input);
    row.prove_ms = r1(performance.now() - a);
    if (!tp.ok) { row.decision = tp.constraint.startsWith('C1') ? 'blocked_C1_sanctions' : 'blocked_other'; rows.push(row); continue; }
    if (!(await L.snarkjs.groth16.verify(VK, tp.publicSignals, tp.proof))) { row.decision = 'offchain_verify_failed'; rows.push(row); continue; }
    const [pa, pb, pc, pp] = await callData(tp.proof, tp.publicSignals);
    const { row: tr } = await sendTx(`settle_${c.case_id}`, () => S.settle(pa, pb, pc, pp, payeeOf(c.firm_index), BigInt(Math.round(Number(A) * FX))));
    Object.assign(row, { decision: 'auto_settled', settle_gas: tr.gas_used, settle_fee_eth: tr.fee_eth, settle_confirm_ms: tr.confirm_ms, settle_tx: tr.tx_hash });
    if (!auditCheck) { const d = L.regulatorDecrypt(ctx, audit); auditCheck = { ok: d.taxId === taxId && d.A === A, tx: tr.tx_hash }; }
    if (!spare) spare = { pa, pb, pc, pp, payee: payeeOf(c.firm_index) };
    if (BigInt(c.S) >= SMIN_FIN) {
      const sig2 = L.oracleSign(ctx, { addr, taxId, R: c.R, S: c.S, invoiceCommit: inv.invoiceCommit, pkSmeHash: sme.pkHash, domain: 2 });
      const { input: in2 } = await L.buildInput(ctx, { addr, taxId, R: c.R, S: c.S, inv, sme, sig: sig2, P: A, domain: 2, Rmax: RMAX, Smin: SMIN_FIN });
      const p2 = await tryProve(in2);
      const [qa, qb, qc, qp] = await callData(p2.proof, p2.publicSignals);
      const { row: fr } = await sendTx(`finance_${c.case_id}`, () => S.finance(qa, qb, qc, qp, payeeOf(c.firm_index), A));
      Object.assign(row, { finance: 'financed', finance_gas: fr.gas_used, finance_tx: fr.tx_hash });
    } else row.finance = 'not_eligible';
    rows.push(row);
    info(`案件 ${rows.length}/${cases.length}：${row.decision}${row.finance === 'financed' ? '＋融資' : ''}`);
  }
  if (!spare) throw new Error('沒有任何案件完成清算，無法進行鏈上負面測試');

  // 5. 負面測試：以 eth_call 由測試網節點執行（不上鏈、不花費）；名單更新與對照組為真實交易
  info('負面測試…');
  const T = [];
  const fresh = cases.find((c) => c.R < 60 && c.eval_label_illicit === 0) || cases[0];
  const smeU = L.newSmeKey(ctx); const invU = L.commitInvoice(ctx, { A: 500000n, invoiceNo: 'INV-T-ONCHAIN-TEST' }); const tax = 12345678n;
  const sg = L.oracleSign(ctx, { addr: L.addrOf(fresh.tx_index), taxId: tax, R: fresh.R, S: fresh.S, invoiceCommit: invU.invoiceCommit, pkSmeHash: smeU.pkHash, domain: 1 });
  const { input: inU } = await L.buildInput(ctx, { addr: L.addrOf(fresh.tx_index), taxId: tax, R: fresh.R, S: fresh.S, inv: invU, sme: smeU, sig: sg, P: 500000n, domain: 1, Rmax: RMAX, Smin: SMIN_SETTLE });
  const pu = await tryProve(inU);
  const [ua, ub, uc, up] = await callData(pu.proof, pu.publicSignals);
  const { pa, pb, pc, pp, payee } = spare;
  const outsider = ethers.Wallet.createRandom().address;   // 沒有權限、也沒有餘額的隨機帳戶
  T.push({ test: '重複提交已入帳的證明', expect: 'NullifierUsed', ...(await expectRevert(() => S.settle.staticCall(pa, pb, pc, pp, payee, 1n), 'NullifierUsed')) });
  const tampered = [...up]; tampered[3] = (BigInt(up[3]) + 1n).toString();
  T.push({ test: '竄改發票承諾', expect: 'InvalidProof', ...(await expectRevert(() => S.settle.staticCall(ua, ub, uc, tampered, payee, 1n), 'InvalidProof')) });
  const tamperedPi = [...ua]; tamperedPi[0] = (BigInt(ua[0]) + 1n).toString();
  T.push({ test: '竄改證明本身（π_A）', expect: 'InvalidProof', ...(await expectRevert(() => S.settle.staticCall(tamperedPi, ub, uc, up, payee, 1n), 'InvalidProof')) });
  const loose = [...up]; loose[1] = '80';
  T.push({ test: '自行放寬風險門檻 R_max = 80', expect: 'PolicyMismatch', ...(await expectRevert(() => S.settle.staticCall(ua, ub, uc, loose, payee, 1n), 'PolicyMismatch')) });
  T.push({ test: '非銀行帳戶呼叫清算', expect: 'NotBank', ...(await expectRevert(() => ethers.provider.call({ to: addrS, from: outsider, data: S.interface.encodeFunctionData('settle', [ua, ub, uc, up, payee, 1n]) }), 'NotBank')) });
  T.push({ test: '以清算證明申請融資', expect: 'PolicyMismatch', ...(await expectRevert(() => S.finance.staticCall(ua, ub, uc, up, payee, 1n), 'PolicyMismatch')) });
  await sendTx('update_sanctions_root', () => S.updateSanctionsRoot(ctx.sanctionsRoot + 1n));
  T.push({ test: '名單更新後提交舊名單證明', expect: 'PolicyMismatch', ...(await expectRevert(() => S.settle.staticCall(ua, ub, uc, up, payee, 1n), 'PolicyMismatch')) });
  await sendTx('restore_sanctions_root', () => S.updateSanctionsRoot(ctx.sanctionsRoot));
  let okCtl;
  try { const { row: cr } = await sendTx('control_settle', () => S.settle(ua, ub, uc, up, payee, 1n)); okCtl = { ok: true, got: '入帳成功', tx: cr.tx_hash }; }
  catch (e) { okCtl = { ok: false, got: String(e.message).slice(0, 80) }; }
  T.push({ test: '對照組：有效證明正常提交', expect: '入帳成功', ...okCtl });
  const vGas = Number(await V.verifyProof.estimateGas(pa, pb, pc, pp));

  // 6. 彙總
  const bal1 = await ethers.provider.getBalance(addr0);
  const by = (f) => rows.filter(f);
  const settleTx = TXS.filter((t) => t.label.startsWith('settle_'));
  const summary = {
    network: 'Base Sepolia', chain_id: Number(net.chainId), explorer: EXPLORER, run_at: new Date().toISOString(),
    contracts: { verifier: addrV, settlement: addrS, verifier_url: `${EXPLORER}/address/${addrV}`, settlement_url: `${EXPLORER}/address/${addrS}` },
    wallet: addr0, model: resp.model.version, n_cases: rows.length,
    decisions: Object.fromEntries(['auto_settled', 'manual_review', 'blocked_C1_sanctions', 'blocked_other', 'offchain_verify_failed'].map((d) => [d, by((r) => r.decision === d).length])),
    financed: by((r) => r.finance === 'financed').length,
    gas: { deploy_verifier: Number(rcV.gasUsed), deploy_settlement: Number(rcS.gasUsed), verifyProof_estimate: vGas,
      settle_median: med(settleTx.map((t) => t.gas_used)), settle_min: Math.min(...settleTx.map((t) => t.gas_used)), settle_max: Math.max(...settleTx.map((t) => t.gas_used)) },
    fee_eth: { settle_median: med(settleTx.map((t) => t.fee_eth)), settle_l1_median: med(settleTx.map((t) => t.l1_fee_eth)), total_spent: eth(bal0 - bal1) },
    confirm_ms: { settle_median: r1(med(settleTx.map((t) => t.confirm_ms))), settle_max: r1(Math.max(...settleTx.map((t) => t.confirm_ms))) },
    prove_ms_median: r1(med(by((r) => r.prove_ms).map((r) => r.prove_ms))),
    regulator_decrypt: auditCheck, tests: T, n_transactions: TXS.length,
    note: '負面測試除名單更新與對照組外，以 eth_call 由 Base Sepolia 節點執行，不上鏈；制裁名單為模擬；金額與統編為隨機測試值；手續費為測試網費用，不代表主網',
  };
  fs.writeFileSync(path.join(OUT, 'exp7_testnet_summary.json'), JSON.stringify(summary, null, 2));
  const cols = ['label', 'tx_hash', 'block', 'gas_used', 'l2_fee_eth', 'l1_fee_eth', 'fee_eth', 'confirm_ms', 'url'];
  fs.writeFileSync(path.join(OUT, 'exp7_testnet_txs.csv'), '﻿' + [cols.join(','), ...TXS.map((r) => cols.map((k) => r[k] ?? '').join(','))].join('\n') + '\n');

  const d = summary.decisions;
  info(`摘要：案件 ${rows.length} 筆｜自動清算 ${d.auto_settled}｜人工複查 ${d.manual_review}｜名單攔截 ${d.blocked_C1_sanctions}｜融資 ${summary.financed}`);
  info(`清算 gas 中位數 ${summary.gas.settle_median?.toLocaleString()}（${summary.gas.settle_min?.toLocaleString()}–${summary.gas.settle_max?.toLocaleString()}）｜verifyProof ${vGas.toLocaleString()}`);
  info(`每筆清算手續費中位數 ${summary.fee_eth.settle_median} ETH（其中 L1 資料費 ${summary.fee_eth.settle_l1_median} ETH）｜本次共花費 ${summary.fee_eth.total_spent} ETH`);
  info(`上鏈確認時間中位數 ${summary.confirm_ms.settle_median} ms（最長 ${summary.confirm_ms.settle_max} ms）｜共 ${TXS.length} 筆交易`);
  say(auditCheck && auditCheck.ok ? 'PASS' : 'FAIL', `監理解密：${auditCheck && auditCheck.ok ? '統編與金額皆正確還原' : '未能還原'}`);
  T.forEach((t) => say(t.ok ? 'PASS' : 'FAIL', `${t.test}：預期 ${t.expect}，實際 ${t.got}`));
  info(`清算合約：${EXPLORER}/address/${addrS}`);
  info(`寫出 ${path.join(OUT, 'exp7_testnet_summary.json')}、exp7_testnet_txs.csv`);
}

main().then(() => process.exit(0)).catch((e) => { console.error(`[FAIL] exp7 ${e.message || e}`); process.exit(1); });
