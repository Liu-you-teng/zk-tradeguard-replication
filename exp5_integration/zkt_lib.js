'use strict';
/**
 * ZK-TradeGuard 共用函式庫：Oracle 簽章、制裁名單 SMT、電路輸入組裝、監理解密
 * 與實驗二 run_exp2_benchmark.js 的 buildContext／makeInput 同一套規格（電路、金鑰、訊息格式完全一致），
 * 差別在於 R、S、地址、金額改由真實 AI Oracle 與業務資料決定，而非隨機產生。
 */
const crypto = require('crypto');
const path = require('path');
const { createRequire } = require('module');

const EXP2 = path.resolve(__dirname, '..', 'exp2_groth16_circuit');
const req2 = createRequire(path.join(EXP2, 'run_exp2_benchmark.js'));   // 沿用實驗二已安裝的 snarkjs／circomlibjs
const snarkjs = req2('snarkjs');
const clj = req2('circomlibjs');

const N_LEVELS = 20;
const P_FIELD = 21888242871839275222246405745257275088548364400416034343698204186575808495617n;
const SUB_ORDER = 2736030358979909402780800718157159386076813972158567259200215660948447373041n;
const SK_REG = 1780127821308204475725804244854169263217281568165176870259953079127223275474n;
const PKREG_X = 12810233169226650183851733687925474061276813372214528855201793172441595002136n;
const PKREG_Y = 8163942661975175701514024936328734546576749375552683309593534864798994338115n;
const ORACLE_SEED = 'ZK-TradeGuard/oracle/demo-key/v1';
const EPOCH = 20261111n;

const modP = (x) => ((x % P_FIELD) + P_FIELD) % P_FIELD;
const toStr = (v) => (Array.isArray(v) ? v.map(toStr) : typeof v === 'bigint' ? v.toString() : v);
const randHex = (n) => crypto.randomBytes(n).toString('hex');
const randBits = (bits) => BigInt('0x' + randHex(Math.ceil(bits / 8))) & ((1n << BigInt(bits)) - 1n);
const randField = () => BigInt('0x' + randHex(31));
const randScalar = () => (BigInt('0x' + randHex(32)) % (SUB_ORDER - 1n)) + 1n;

/** 地址識別碼：以交易索引代表企業穩定幣地址（PoC；正式系統為 20 bytes 地址） */
const addrOf = (txIndex) => BigInt(txIndex) + 1n;

async function buildContext({ listedAddrs = [], nRandomListed = 256 } = {}) {
  const poseidon = await clj.buildPoseidon();
  const babyJub = await clj.buildBabyjub();
  const eddsa = await clj.buildEddsa();
  const F = babyJub.F;
  const H = (arr) => poseidon.F.toObject(poseidon(arr.map((x) => BigInt(x))));
  const pt = (P) => [F.toObject(P[0]), F.toObject(P[1])];
  const mul = (P, e) => babyJub.mulPointEscalar(P, e);
  const toPoint = ([x, y]) => [F.e(x), F.e(y)];
  const pkReg = pt(mul(babyJub.Base8, SK_REG));
  if (pkReg[0] !== PKREG_X || pkReg[1] !== PKREG_Y) throw new Error('監理公鑰與電路常數不一致');
  const oraclePrv = crypto.createHash('sha256').update(ORACLE_SEED).digest();
  const [Ax, Ay] = pt(eddsa.prv2pub(oraclePrv));
  const tree = await clj.newMemEmptyTrie();
  const listed = new Set();
  for (const a of listedAddrs) { await tree.insert(H([a]), 1n); listed.add(a.toString()); }
  for (let i = 0; i < nRandomListed; i++) await tree.insert(H([randBits(160) + (1n << 160n)]), 1n);   // 與交易索引不相交
  return { poseidon, babyJub, eddsa, F, H, pt, mul, toPoint, oraclePrv, Ax, Ay, tree, listed,
    sanctionsRoot: tree.F.toObject(tree.root), oraclePkHash: H([Ax, Ay]), pkReg };
}

/** 企業端：產生自己的電路私鑰（正式系統存放於企業裝置） */
function newSmeKey(ctx) { const sk = randScalar(); return { sk, pkHash: ctx.H(ctx.pt(ctx.mul(ctx.babyJub.Base8, sk))) }; }

/** 企業端：建立發票承諾（發票明細不離開企業端） */
function commitInvoice(ctx, { A, invoiceNo }) {
  const r = randField();
  const invoiceIdHash = ctx.H([BigInt('0x' + crypto.createHash('sha256').update(String(invoiceNo)).digest('hex').slice(0, 15))]);
  return { A: BigInt(A), r, invoiceIdHash, invoiceCommit: ctx.H([BigInt(A), r, invoiceIdHash]) };
}

/** 銀行 AI Oracle：對 (addrKey, taxId, R, S, invoiceCommit, epoch, pkSmeHash, domain) 簽章 */
function oracleSign(ctx, { addr, taxId, R, S, invoiceCommit, pkSmeHash, domain }) {
  const M = ctx.H([ctx.H([addr]), taxId, BigInt(R), BigInt(S), invoiceCommit, EPOCH, pkSmeHash, BigInt(domain)]);
  const sig = ctx.eddsa.signPoseidon(ctx.oraclePrv, ctx.F.e(M));
  const [R8x, R8y] = ctx.pt(sig.R8);
  return { R8x, R8y, Ssig: BigInt(sig.S), M };
}

/** 企業端：組裝電路輸入（C1–C6 所需的全部 witness） */
async function buildInput(ctx, { addr, taxId, R, S, inv, sme, sig, P, domain, Rmax = 60n, Smin = 600n }) {
  const { H, pt, mul, toPoint, babyJub, tree } = ctx;
  const addrKey = H([addr]);
  const found = await tree.find(addrKey);
  const siblings = found.siblings.slice(0, N_LEVELS).map((s) => tree.F.toObject(s));
  if (found.siblings.length > N_LEVELS) throw new Error('SMT 深度超過 20 層');
  while (siblings.length < N_LEVELS) siblings.push(0n);
  let oldKey, oldValue, isOld0;
  if (found.found) { oldKey = addrKey; oldValue = 1n; isOld0 = 0n; }
  else { isOld0 = found.isOld0 ? 1n : 0n; oldKey = found.isOld0 ? 0n : tree.F.toObject(found.notFoundKey); oldValue = found.isOld0 ? 0n : tree.F.toObject(found.notFoundValue); }
  const k = randScalar();
  const K = pt(mul(babyJub.Base8, k));
  const Sh = pt(mul(toPoint(ctx.pkReg), k));
  const ct1 = modP(taxId + H([Sh[0], Sh[1], 1n]));
  const ct2 = modP(inv.A + H([Sh[0], Sh[1], 2n]));
  const input = {
    sanctionsRoot: ctx.sanctionsRoot, Rmax, Smin, invoiceCommit: inv.invoiceCommit, oraclePkHash: ctx.oraclePkHash,
    auditCtHash: H([K[0], K[1], ct1, ct2]), nullifier: H([sme.sk, inv.invoiceIdHash, BigInt(domain)]), epoch: EPOCH,
    addr, siblings, oldKey, oldValue, isOld0, R: BigInt(R), S: BigInt(S), Ax: ctx.Ax, Ay: ctx.Ay, R8x: sig.R8x, R8y: sig.R8y, Ssig: sig.Ssig,
    taxId, A: inv.A, P: BigInt(P), r: inv.r, invoiceIdHash: inv.invoiceIdHash, skSME: sme.sk, k, domain: BigInt(domain),
  };
  const o = {}; for (const [kk, v] of Object.entries(input)) o[kk] = toStr(v);
  return { input: o, audit: { K, ct1, ct2 } };
}

/** 監理機關：以門檻私鑰解密（PoC 以單一示範私鑰代表） */
function regulatorDecrypt(ctx, { K, ct1, ct2 }) {
  const Sh = ctx.pt(ctx.mul(ctx.toPoint(K), SK_REG));
  return { taxId: modP(ct1 - ctx.H([Sh[0], Sh[1], 1n])), A: modP(ct2 - ctx.H([Sh[0], Sh[1], 2n])) };
}

module.exports = { snarkjs, clj, EXP2, EPOCH, addrOf, randScalar, buildContext, newSmeKey, commitInvoice, oracleSign, buildInput, regulatorDecrypt };
