pragma circom 2.1.6;

//
// ZK-TradeGuard 核心電路（實驗二 PoC）
// 相容：circom 2.2.3 + circomlib 2.0.x
// 編譯：circom zktradeguard.circom --r1cs --wasm --sym -o build -l node_modules
//
// 公開輸入（順序固定，與企劃書一致）：
//   sanctionsRoot, Rmax, Smin, invoiceCommit, oraclePkHash, auditCtHash, nullifier, epoch
//
// 六大約束：
//   C1 黑名單非成員：SMTVerifier(20), fnc = 1（Poseidon 稀疏 Merkle 樹）
//   C2 Oracle 簽章：EdDSAPoseidonVerifier，且 Poseidon(Ax, Ay) == oraclePkHash
//   C3 範圍證明：R <= 100、S <= 1000、R < Rmax、S >= Smin
//   C4 發票承諾：invoiceCommit == Poseidon(A, r, invoiceIdHash)，P == A，A < 2^64
//   C5 可審計密文：K = k*B8、Sh = k*pkReg，ct1 = taxId + Poseidon(Sh, 1)、
//      ct2 = A + Poseidon(Sh, 2)，auditCtHash == Poseidon(Kx, Ky, ct1, ct2)
//   C6 防重複融資：nullifier == Poseidon(skSME, invoiceIdHash, domain)，domain ∈ {1, 2}
//
// 綁定設計（防止企業自行換鑰或換用途）：
//   Oracle 簽署 M = Poseidon(addrKey, taxId, R, S, invoiceCommit, epoch, pkSmeHash, domain)
//   其中 pkSmeHash = Poseidon(skSME * B8)。企業若換一把私鑰或改 domain，簽章即失效。
//

include "circomlib/circuits/poseidon.circom";
include "circomlib/circuits/comparators.circom";
include "circomlib/circuits/bitify.circom";
include "circomlib/circuits/babyjub.circom";
include "circomlib/circuits/escalarmulany.circom";
include "circomlib/circuits/eddsaposeidon.circom";
include "circomlib/circuits/smt/smtverifier.circom";

template ZKTradeGuard(nLevels) {
    // ---------------- 公開輸入（宣告順序 = public.json 順序） ----------------
    signal input sanctionsRoot;
    signal input Rmax;
    signal input Smin;
    signal input invoiceCommit;
    signal input oraclePkHash;
    signal input auditCtHash;
    signal input nullifier;
    signal input epoch;

    // ---------------- 私密輸入 ----------------
    signal input addr;                 // 企業穩定幣地址（以欄位元素表示）
    signal input siblings[nLevels];    // SMT 非成員證明路徑
    signal input oldKey;
    signal input oldValue;
    signal input isOld0;
    signal input R;                    // 洗錢風險分 0..100
    signal input S;                    // 貿易信用分 0..1000
    signal input Ax;                   // Oracle 公鑰
    signal input Ay;
    signal input R8x;                  // Oracle EdDSA 簽章
    signal input R8y;
    signal input Ssig;
    signal input taxId;                // 統一編號（只進監理密文）
    signal input A;                    // 發票金額（最小單位整數）
    signal input P;                    // 實際付款金額
    signal input r;                    // 承諾盲化因子
    signal input invoiceIdHash;        // 發票／報單號碼雜湊
    signal input skSME;                // 企業電路私鑰（BabyJubJub）
    signal input k;                    // 加密用一次性亂數
    signal input domain;               // 1 = 清算、2 = 融資

    // 監理機關公鑰（PoC 示範金鑰，seed = "ZK-TradeGuard/regulator/demo-key/v1"）
    var PKREG_X = 12810233169226650183851733687925474061276813372214528855201793172441595002136;
    var PKREG_Y = 8163942661975175701514024936328734546576749375552683309593534864798994338115;

    // C1 黑名單非成員（SMT exclusion）
    component hAddr = Poseidon(1);
    hAddr.inputs[0] <== addr;
    signal addrKey;
    addrKey <== hAddr.out;

    isOld0 * (isOld0 - 1) === 0;

    component smt = SMTVerifier(nLevels);
    smt.enabled <== 1;
    smt.fnc <== 1;                     // 1 = 證明「不在樹中」
    smt.root <== sanctionsRoot;
    for (var i = 0; i < nLevels; i++) {
        smt.siblings[i] <== siblings[i];
    }
    smt.oldKey <== oldKey;
    smt.oldValue <== oldValue;
    smt.isOld0 <== isOld0;
    smt.key <== addrKey;
    smt.value <== 0;

    // C4 發票承諾（先算，供 C2 簽章訊息使用）
    component aBits = Num2Bits(64);
    aBits.in <== A;
    P === A;

    component hInv = Poseidon(3);
    hInv.inputs[0] <== A;
    hInv.inputs[1] <== r;
    hInv.inputs[2] <== invoiceIdHash;
    hInv.out === invoiceCommit;

    // C6 domain 限制與企業公鑰
    (domain - 1) * (domain - 2) === 0;

    component pkSme = BabyPbk();
    pkSme.in <== skSME;
    component hPkSme = Poseidon(2);
    hPkSme.inputs[0] <== pkSme.Ax;
    hPkSme.inputs[1] <== pkSme.Ay;

    // C2 Oracle EdDSA-Poseidon 簽章
    component taxBits = Num2Bits(32);
    taxBits.in <== taxId;

    component hMsg = Poseidon(8);
    hMsg.inputs[0] <== addrKey;
    hMsg.inputs[1] <== taxId;
    hMsg.inputs[2] <== R;
    hMsg.inputs[3] <== S;
    hMsg.inputs[4] <== invoiceCommit;
    hMsg.inputs[5] <== epoch;
    hMsg.inputs[6] <== hPkSme.out;
    hMsg.inputs[7] <== domain;

    component sig = EdDSAPoseidonVerifier();
    sig.enabled <== 1;
    sig.Ax <== Ax;
    sig.Ay <== Ay;
    sig.S <== Ssig;
    sig.R8x <== R8x;
    sig.R8y <== R8y;
    sig.M <== hMsg.out;

    component hOracle = Poseidon(2);
    hOracle.inputs[0] <== Ax;
    hOracle.inputs[1] <== Ay;
    hOracle.out === oraclePkHash;

    // C3 範圍證明
    component rBits = Num2Bits(7);
    rBits.in <== R;
    component sBits = Num2Bits(10);
    sBits.in <== S;
    component rMaxBits = Num2Bits(8);
    rMaxBits.in <== Rmax;
    component sMinBits = Num2Bits(11);
    sMinBits.in <== Smin;

    component rLe100 = LessEqThan(7);
    rLe100.in[0] <== R;
    rLe100.in[1] <== 100;
    rLe100.out === 1;

    component sLe1000 = LessEqThan(10);
    sLe1000.in[0] <== S;
    sLe1000.in[1] <== 1000;
    sLe1000.out === 1;

    component rLtMax = LessThan(8);
    rLtMax.in[0] <== R;
    rLtMax.in[1] <== Rmax;
    rLtMax.out === 1;

    component sGeMin = GreaterEqThan(11);
    sGeMin.in[0] <== S;
    sGeMin.in[1] <== Smin;
    sGeMin.out === 1;

    // C5 可審計密文（ECDH + Poseidon）
    component kPub = BabyPbk();          // K = k * B8
    kPub.in <== k;

    component kBits = Num2Bits(253);
    kBits.in <== k;
    component shMul = EscalarMulAny(253); // Sh = k * pkReg
    for (var j = 0; j < 253; j++) {
        shMul.e[j] <== kBits.out[j];
    }
    shMul.p[0] <== PKREG_X;
    shMul.p[1] <== PKREG_Y;

    component pad1 = Poseidon(3);
    pad1.inputs[0] <== shMul.out[0];
    pad1.inputs[1] <== shMul.out[1];
    pad1.inputs[2] <== 1;
    component pad2 = Poseidon(3);
    pad2.inputs[0] <== shMul.out[0];
    pad2.inputs[1] <== shMul.out[1];
    pad2.inputs[2] <== 2;

    signal ct1;
    signal ct2;
    ct1 <== taxId + pad1.out;
    ct2 <== A + pad2.out;

    component hCt = Poseidon(4);
    hCt.inputs[0] <== kPub.Ax;
    hCt.inputs[1] <== kPub.Ay;
    hCt.inputs[2] <== ct1;
    hCt.inputs[3] <== ct2;
    hCt.out === auditCtHash;

    // C6 nullifier
    component hNull = Poseidon(3);
    hNull.inputs[0] <== skSME;
    hNull.inputs[1] <== invoiceIdHash;
    hNull.inputs[2] <== domain;
    hNull.out === nullifier;
}

component main {public [sanctionsRoot, Rmax, Smin, invoiceCommit, oraclePkHash, auditCtHash, nullifier, epoch]} = ZKTradeGuard(20);
