#!/usr/bin/env node
/**
 * ZK-TradeGuard 實驗四之二：系統容量（證明吞吐量）測試
 *
 * 放在 exp2_groth16_circuit/ 下執行（沿用實驗二的 build/、input.json、vk.json 與 node_modules）：
 *   node run_exp4_throughput.js                 # 並行 1、2、4、8 個企業同時產生證明，每個 6 張
 *   node run_exp4_throughput.js --per=10 --levels=1,2,4,8,16
 *
 * 量測：
 *   1. 每秒／每小時可完成的證明數（企業端或代管伺服器的容量）
 *   2. 並行時單張證明的延遲中位數與 p95（使用者等待時間）
 *   3. 鏈下驗證吞吐量（銀行端，每秒可驗證幾張）
 * 輸出：../outputs/tables/exp4_throughput.csv、exp4_throughput.json
 */
const fs = require('fs');
const path = require('path');
const os = require('os');
const { fork } = require('child_process');
const { performance } = require('perf_hooks');

const ROOT = __dirname;
const WASM = path.join(ROOT, 'build', 'zktradeguard_js', 'zktradeguard.wasm');
const ZKEY = path.join(ROOT, 'build', 'zk_final.zkey');
const INPUT = path.join(ROOT, 'input.json');
const VK = path.join(ROOT, 'vk.json');
const OUT = path.resolve(ROOT, '..', 'outputs', 'tables');
const ARGS = process.argv.slice(2);
const arg = (k, d) => { const a = ARGS.find(x => x.startsWith(`--${k}=`)); return a ? a.split('=')[1] : d; };

const pct = (a, q) => { const s = [...a].sort((x, y) => x - y); const i = (s.length - 1) * q; const lo = Math.floor(i), hi = Math.ceil(i); return s[lo] + (s[hi] - s[lo]) * (i - lo); };

// 子行程：連續產生 N 張證明
if (process.argv.includes('--worker')) {
  (async () => {
    const snarkjs = require('snarkjs');
    const input = JSON.parse(fs.readFileSync(INPUT, 'utf8'));
    const per = parseInt(arg('per', '6'), 10);
    await snarkjs.groth16.fullProve(input, WASM, ZKEY);          // 暖機，不計
    process.send({ ready: true });
    await new Promise(r => process.once('message', r));        // 等所有子行程就緒後同時開跑
    const lat = [];
    const t0 = performance.now();
    for (let i = 0; i < per; i++) {
      const a = performance.now();
      await snarkjs.groth16.fullProve(input, WASM, ZKEY);
      lat.push(performance.now() - a);
    }
    process.send({ done: true, lat, wall: performance.now() - t0 });
    process.exit(0);
  })().catch(e => { console.error(e); process.exit(1); });
  return;
}

// 主行程
(async () => {
  for (const f of [WASM, ZKEY, INPUT, VK]) if (!fs.existsSync(f)) { console.error(`[FAIL] exp4.2 找不到 ${f}，請先執行實驗二`); process.exit(1); }
  const levels = arg('levels', '1,2,4,8').split(',').map(Number);
  const per = parseInt(arg('per', '6'), 10);
  const cpu = os.cpus();
  console.log(`[INFO] exp4.2 CPU：${cpu[0].model}（${cpu.length} 執行緒）｜每個並行行程產生 ${per} 張證明（另暖機 1 張）`);
  const rows = [];
  for (const k of levels) {
    const kids = Array.from({ length: k }, () => fork(__filename, ['--worker', `--per=${per}`], { stdio: ['ignore', 'inherit', 'inherit', 'ipc'] }));
    await Promise.all(kids.map(c => new Promise((res, rej) => { c.once('message', m => m.ready ? res() : rej(m)); c.once('exit', code => code && rej(new Error('worker exit ' + code))); })));
    const t0 = performance.now();
    const results = await Promise.all(kids.map(c => { const p = new Promise(r => c.on('message', m => m.done && r(m))); c.send('go'); return p; }));
    const wall = (performance.now() - t0) / 1000;
    const lat = results.flatMap(r => r.lat);
    const n = lat.length;
    const row = { concurrency: k, proofs: n, wall_s: +wall.toFixed(2), proofs_per_s: +(n / wall).toFixed(3),
      proofs_per_hour: Math.round(n / wall * 3600), latency_median_ms: +pct(lat, 0.5).toFixed(1), latency_p95_ms: +pct(lat, 0.95).toFixed(1) };
    rows.push(row);
    console.log(`[INFO] exp4.2 並行 ${String(k).padStart(2)}：${n} 張／${row.wall_s} 秒，每小時 ${row.proofs_per_hour.toLocaleString()} 張｜單張延遲中位 ${row.latency_median_ms} ms、p95 ${row.latency_p95_ms} ms`);
  }

  // 鏈下驗證吞吐量（銀行端）
  const snarkjs = require('snarkjs');
  const vk = JSON.parse(fs.readFileSync(VK, 'utf8'));
  const { proof, publicSignals } = await snarkjs.groth16.fullProve(JSON.parse(fs.readFileSync(INPUT, 'utf8')), WASM, ZKEY);
  await snarkjs.groth16.verify(vk, publicSignals, proof);
  const nv = parseInt(arg('verify', '100'), 10);
  const v0 = performance.now();
  let ok = 0;
  for (let i = 0; i < nv; i++) ok += (await snarkjs.groth16.verify(vk, publicSignals, proof)) ? 1 : 0;
  const vs = (performance.now() - v0) / 1000;
  const verify = { verifications: nv, all_valid: ok === nv, wall_s: +vs.toFixed(2), verify_per_s: +(nv / vs).toFixed(1), verify_ms_mean: +(vs * 1000 / nv).toFixed(2) };
  console.log(`[INFO] exp4.2 鏈下驗證：${nv} 次／${verify.wall_s} 秒，每秒 ${verify.verify_per_s} 張（平均 ${verify.verify_ms_mean} ms）｜全部有效：${verify.all_valid}`);

  fs.mkdirSync(OUT, { recursive: true });
  const head = Object.keys(rows[0]);
  fs.writeFileSync(path.join(OUT, 'exp4_throughput.csv'), '﻿' + [head.join(','), ...rows.map(r => head.map(h => r[h]).join(','))].join('\n') + '\n');
  fs.writeFileSync(path.join(OUT, 'exp4_throughput.json'), JSON.stringify({ cpu: cpu[0].model, threads: cpu.length, per, prove: rows, verify, date: new Date().toISOString() }, null, 2));
  const best = rows.reduce((a, b) => (b.proofs_per_hour > a.proofs_per_hour ? b : a));
  console.log(`[INFO] exp4.2 摘要：最佳並行數 ${best.concurrency}：每小時 ${best.proofs_per_hour.toLocaleString()} 張證明（單張延遲中位 ${best.latency_median_ms} ms）`);
  console.log(`[INFO] exp4.2 以每日 8 小時計，單台可支撐每日約 ${(best.proofs_per_hour * 8).toLocaleString()} 筆合規收款`);
  console.log(`[INFO] exp4.2 寫出 ${path.join(OUT, 'exp4_throughput.csv')}`);
  process.exit(0);
})().catch(e => { console.error(e); process.exit(1); });
