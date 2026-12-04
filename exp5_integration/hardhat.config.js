require('@nomicfoundation/hardhat-ethers');
/** 本機 EVM（Hardhat Network，Cancun 規則）：編譯 Groth16Verifier 與清算合約、量測實際 gas */
module.exports = {
  solidity: { version: '0.8.24', settings: { optimizer: { enabled: true, runs: 200 }, evmVersion: 'cancun' } },
  networks: { hardhat: { hardfork: 'cancun', blockGasLimit: 30_000_000 } },
  paths: { sources: './contracts', cache: './cache', artifacts: './artifacts' },
};
