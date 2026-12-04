// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @notice 實驗二由 snarkjs 匯出的 Groth16 驗證合約（Verifier.sol）
interface IGroth16Verifier {
    function verifyProof(uint256[2] calldata a, uint256[2][2] calldata b, uint256[2] calldata c, uint256[8] calldata pub)
        external view returns (bool);
}

/// @title ZK-TradeGuard 清算合約（PoC）
/// @notice 銀行只看到零知識證明與 8 個公開值；通過即以存款代幣入帳（清算）或登記應收帳款（融資）。
///         公開值順序：sanctionsRoot, Rmax, Smin, invoiceCommit, oraclePkHash, auditCtHash, nullifier, epoch
contract ZKTradeGuardSettlement {
    IGroth16Verifier public immutable verifier;
    address public immutable bank;

    uint256 public sanctionsRoot;      // 監理機關公告的制裁名單根
    uint256 public oraclePkHash;       // 銀行 AI Oracle 公鑰雜湊
    uint256 public epoch;              // 名單／評分版本
    uint256 public riskMax;            // R 上限（清算與融資共用）
    uint256 public creditMinFinance;   // 融資所需 S 下限
    uint256 public creditMinSettle;    // 清算所需 S 下限（PoC 設 0：清算不看信用分）

    mapping(uint256 => bool) public nullifierUsed;          // C6：同一發票同一用途只能用一次
    mapping(address => uint256) public depositToken;        // 存款代幣餘額（新臺幣分）
    mapping(address => uint256) public receivableFinanced;  // 已融資應收帳款（美分）

    event Settled(address indexed payee, uint256 amount, uint256 nullifier, uint256 invoiceCommit, uint256 auditCtHash);
    event Financed(address indexed payee, uint256 amount, uint256 nullifier, uint256 invoiceCommit, uint256 auditCtHash);

    error NotBank();
    error PolicyMismatch(uint8 field);
    error NullifierUsed();
    error InvalidProof();

    constructor(address verifier_, uint256 root, uint256 pkHash, uint256 epoch_, uint256 rMax, uint256 sMinFinance, uint256 sMinSettle) {
        verifier = IGroth16Verifier(verifier_);
        bank = msg.sender;
        sanctionsRoot = root; oraclePkHash = pkHash; epoch = epoch_;
        riskMax = rMax; creditMinFinance = sMinFinance; creditMinSettle = sMinSettle;
    }

    modifier onlyBank() { if (msg.sender != bank) revert NotBank(); _; }

    function updateSanctionsRoot(uint256 root) external onlyBank { sanctionsRoot = root; }

    function _check(uint256[8] calldata p, uint256 sMin) internal view {
        if (p[0] != sanctionsRoot) revert PolicyMismatch(0);
        if (p[1] != riskMax) revert PolicyMismatch(1);
        if (p[2] != sMin) revert PolicyMismatch(2);
        if (p[4] != oraclePkHash) revert PolicyMismatch(4);
        if (p[7] != epoch) revert PolicyMismatch(7);
        if (nullifierUsed[p[6]]) revert NullifierUsed();
    }

    /// @notice 清算：驗證通過即入帳存款代幣（amountTwdCents 由銀行依付款金額與匯率換算）
    function settle(uint256[2] calldata a, uint256[2][2] calldata b, uint256[2] calldata c, uint256[8] calldata p,
                    address payee, uint256 amountTwdCents) external onlyBank {
        _check(p, creditMinSettle);
        if (!verifier.verifyProof(a, b, c, p)) revert InvalidProof();
        nullifierUsed[p[6]] = true;
        depositToken[payee] += amountTwdCents;
        emit Settled(payee, amountTwdCents, p[6], p[3], p[5]);
    }

    /// @notice 出貨融資：須 S ≥ creditMinFinance，且用途 domain = 2 的 nullifier 未曾使用
    function finance(uint256[2] calldata a, uint256[2][2] calldata b, uint256[2] calldata c, uint256[8] calldata p,
                     address payee, uint256 receivableUsdCents) external onlyBank {
        _check(p, creditMinFinance);
        if (!verifier.verifyProof(a, b, c, p)) revert InvalidProof();
        nullifierUsed[p[6]] = true;
        receivableFinanced[payee] += receivableUsdCents;
        emit Financed(payee, receivableUsdCents, p[6], p[3], p[5]);
    }
}
