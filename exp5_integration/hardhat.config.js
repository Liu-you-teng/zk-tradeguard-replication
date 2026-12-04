require('@nomicfoundation/hardhat-ethers');
const fs = require('fs');
const path = require('path');

// 讀取本機 .env（測試錢包私鑰與 RPC），不需額外套件；.env 不得加入版本控制
const ENV = {};
const envFile = path.join(__dirname, '.env');
if (fs.existsSync(envFile)) {
  for (const line of fs.readFileSync(envFile, 'utf8').split(/\r?\n/)) {
    const m = line.match(/^\s*([A-Z0-9_]+)\s*=\s*(.*?)\s*$/);
    if (m) ENV[m[1]] = m[2];
  }
}
const PK = process.env.PRIVATE_KEY || ENV.PRIVATE_KEY;

/** 本機 EVM（Hardhat Network，Cancun 規則）與 Base Sepolia 公開測試網 */
module.exports = {
  solidity: { version: '0.8.24', settings: { optimizer: { enabled: true, runs: 200 }, evmVersion: 'cancun' } },
  networks: {
    hardhat: { hardfork: 'cancun', blockGasLimit: 30_000_000 },
    baseSepolia: {
      url: process.env.BASE_SEPOLIA_RPC || ENV.BASE_SEPOLIA_RPC || 'https://sepolia.base.org',
      chainId: 84532,
      accounts: PK ? [PK] : [],
    },
  },
  paths: { sources: './contracts', cache: './cache', artifacts: './artifacts' },
};
