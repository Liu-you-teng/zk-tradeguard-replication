'use strict';
/**
 * 產生一把只用於 Base Sepolia 測試網的新錢包。
 * 私鑰只寫入本機 .env（權限 600），畫面只印出地址；不要把 .env 傳給任何人或加入版本控制。
 */
const fs = require('fs');
const path = require('path');
const { Wallet } = require('ethers');

const envFile = path.join(__dirname, '.env');
const cur = fs.existsSync(envFile) ? fs.readFileSync(envFile, 'utf8') : '';
const m = cur.match(/^PRIVATE_KEY=(0x[0-9a-fA-F]{64})\s*$/m);
if (m) {
  console.log(`[INFO] .env 已有測試錢包，地址 ${new Wallet(m[1]).address}`);
  process.exit(0);
}
const w = Wallet.createRandom();
fs.writeFileSync(envFile, cur + (cur && !cur.endsWith('\n') ? '\n' : '') + `PRIVATE_KEY=${w.privateKey}\n`, { mode: 0o600 });
fs.chmodSync(envFile, 0o600);
console.log(`[PASS] 已建立測試錢包，私鑰只存於 ${envFile}（權限 600）`);
console.log(`[INFO] 地址 ${w.address}`);
console.log('[INFO] 這把錢包只用於測試網，不要轉入任何真實資產');
