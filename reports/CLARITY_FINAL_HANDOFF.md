# CLARITY 隊友交接指南（10 分鐘讀懂 `experiments-cthou` 最終凍結成果）

> **AI Agent Fast-Absorb Entrypoint**: [`../AGENT_HANDOFF.md`](../AGENT_HANDOFF.md) · [`../outputs/phase6_final/agent_transfer_manifest.json`](../outputs/phase6_final/agent_transfer_manifest.json)
> **Branch**: `experiments-cthou` ｜ **Pre-Eval Commit**: `7fda3a4` ｜ **Initial Freeze**: `f3aed57` ｜ **Teammate Ref**: `origin/experiments-cpoe@2c25b22`
> **Eval 237 性質聲明**：**public-label offline reevaluation**（使用 CSE-UOI `task1_eval_labels.txt`，SHA 前綴 `d452123c7afd`；隊友先前已評估部分基準，本次為整合系統之事前登錄鎖定離線評估，非官方 leaderboard submission）。

---

## 1. 我們做了什麼？（一句話總結）

從資料 EDA 發現的「**同答異標（Same-Answer Different-Subquestion）**」結構痛點出發，我們建立了一套**可驗證、零微調也能強大運作**的結構化語意證據方法（**`Arch C` / `Qwen3.5-9B exp3_evidence`**），並將其與隊友的微調 Encoder（`SG43+D0`）及 `Llama-3.1-8B` 16 概念分數整合成多專家融合架構（**`F4b` / `F6`**），最後完成 **Outer-Fold 洩漏審計、固定模型 Sibling-Swap 干預驗證、實測雙 LLM 成本拆解，以及鎖定 Eval 237 一次性離線評分**。

## 2. 最核心成績速覽（Macro-F1）

| 模型 | Audited OOF (3,448) | Dev (308) | Disjoint (190) | **Eval 237*** | Eval ECE-10 | Eval Brier | Eval LL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `E1: SG43+D0 Avg`（實用基準） | 0.6817 | 0.6741 | 0.6695 | **0.7617** | 0.1244 | 0.3657 | 0.6747 |
| `Qwen Direct (exp1)` | — | 0.6520 | 0.6737 | **0.7685** | — | — | — |
| **`Qwen Evidence (exp3)`（零微調）** | 0.6492 | 0.7045 | 0.7282 | **0.8035** | — | — | — |
| `F1: 3-Expert Avg`（`F4b` 公平對照） | 0.6832 | 0.7354 | 0.7730 | **0.7808** | 0.1158 | 0.3084 | 0.5180 |
| `F2: Fixed PoE (CPoE)` | 0.7000 | 0.7435 | 0.7549 | **0.7767** | 0.1457 | 0.3545 | 0.7509 |
| **`F4b: Expert LR Stack`（主研究模型）** | 0.6932 | **0.7920** | **0.8307** | **0.7960** | 0.0718 | **0.2713** | **0.4545** |
| **`F6: Cond Gating`（實為近似常數混合）** | **0.7050** | 0.7631 | 0.8010 | **0.8058** | **0.0433** | 0.2725 | 0.4566 |
| `Arch C`（無隊友 Encoder，獨立原創） | 0.6741 | 0.7259 | 0.7542 | `unavailable`† | — | — | — |
| `M6`（`Arch C` + Llama 16 RCN） | 0.6936 | 0.7649 | 0.8267 | `unavailable`† | — | — | — |
| `M10`（全分支特徵串接） | 0.7043 | 0.7753 | 0.8212 | `unavailable`† | — | — | — |

† Phase 3 之 6 顆微調神經模型（`roberta_*` / `deberta_*`）未落盤 checkpoints（僅保留 Train/Dev `.npz`），且缺 BGE eval cache，依凍結規則標記為 `unavailable`，絕不補零替代。註：`ensemble_raw = 0.35*L3b + 0.40*DeBERTaPair + 0.25*RoBERTaPair`（非 9 模型平均），但 9 個 Base-9 模型仍為 `b9_vote_entropy`/`b9_disagreement_rate` 所需；且因 `track3_neural_pairwise.py` 的 Dev 採單次 Full Train，理論重建需 6 次 Full Train（非 36 次）＋ L2/L3a/L3b ＋ BGE，但考量凍結與權重不可再現仍不補跑。

## 3. 關鍵名詞：Arch C、Qwen Evidence、F4b、F6 是什麼？

- **`Qwen Evidence (exp3_evidence)`**：單卡 `Qwen3.5-9B`（`think=False`）一次讀完整回合，對**每個子問題**強制抽取 `requested_info`、`answer_evidence_quote`（原文逐字佐證，**Eval 佐證率 97.47%**、Train 93.65%、Dev 94.48%）、`missing_info` 與 `evidence_sufficiency`。光是這一個零訓練、無微調 Encoder 的 prompt，就在 Eval 237 衝上 **0.8035**（比 `Qwen Direct 0.7685` 高 **`+0.0350`**）！
- **`Arch C`**：我們獨立的原創貢獻——**不用隊友大型 Encoder**，把弱 Base-9（~0.60）＋ Qwen Evidence（~0.55–0.60）交給 L2 LR 融合，Train OOF **0.6741**（`+0.0588` vs Base，`p_holm < 1e-5`）、Dev **0.7259**（Mixed Exact `16/37`）。
- **`F4b`**：三專家機率 LR Stacking：`[E1 (SG43+D0 平均), E2u (Llama 16 RCN LR), E3u (Qwen Evid+Sib LR)]` → 9 維 `StandardScaler + LR`。已修復舊版 Level-2 OOF 洩漏並通過 Fold-1 canary `0.0`。**注意**：`E3u` 內含 `E1` 衍生的 `sib_ml_cr_gap_to_max`，但拔除它後仍達 OOF **0.6949** / Dev **0.7832** / Disjoint **0.8126**，證實增益非耦合假象。
- **`F6`**：條件式 Gating（`E1` vs `M9`），審計後發現其學到 `sigmoid(b) = 0.8832`、Eval 237 實測 `g(u) ∈ [0.8808, 0.8841]` 的**近似常數凸組合**（`~0.883×M9 + 0.117×E1`），並非動態逐題切換；**注意：`0.8058` 是 `F6` 的成績，非獨立 `M9`**（`M9` 為 36 維：OOF `0.6991` / Dev `0.7488` / Disj `0.8003`，未單獨列入 Eval 鎖定候選；而 `M10` 相對 `M9` 同時多了 `sg42` [3d] 與 `X_base` [18d]）。`F6` 同時取得**全場最高 Audited OOF（0.7050）與最高 Eval 237（0.8058）及最低 Eval ECE（0.0433）**！

## 4. 哪些東西最值得你們直接吸收？（Top 5）

1. **Qwen3.5-9B `exp3_evidence` 結構化證據 Prompt（[`prompts.py`](../experiments/phase5_llm/prompts.py)）**：零微調 Eval `0.8035`、97.47% 原文佐證，可直接拿去搭配任何報告案例與新架構。
2. **機率校準的 9×3 Stacking / 常數凸組合（`F4b` / `F6`）**：在 Eval 237 上把 `E1` / `SG43` / `F2 CPoE` 的 Log-loss 從 `0.6747–0.7601` 壓到 **`0.4545–0.4566`**，Brier 從 `0.36+` 壓到 **`0.2713`**！
3. **固定模型 Sibling-Swap 干預診斷方法**：證明 `F4b` 與 `Arch C+Sib` 真的在讀子問題專屬證據（NLL-CV 診斷版固定模型 Dev 交換後 `F4b` 掉 **`-0.0655`**，`0.7822 → 0.7167`，95% CI `[-0.0973, -0.0405]`，`Mixed Exact → 5/37`，flip `7.79%`）。
4. **Outer-Fold 洩漏 Canary 測試與 Eval 前處理檢查**：確認 Eval 含 `237/237` 發言者前綴、`iq 211/237` 與 `ia 231/237` 開頭換行，且 `question_order` 語意偏移、**Eval 含 0 個 `strict_mixed` turn**（`same=43, single=148`）。
5. **可攜帶免 GPU 重現包（[`outputs/phase6_final/portable/`](../outputs/phase6_final/portable/)）**：內含全部 OOF/Dev/Eval 機率 CSV 與 `F4b`/`F6` 參數 JSON，無需下載原始資料或跑 LLM 就能在 CPU 上驗證（**UID 注意**：`dev_probs_locked.csv` 為 `dev_0000..dev_0307`，對接 `experiments-cpoe` 需映射為 `test_0000..test_0307`）。

## 5. 哪些結果有統計支持？哪些要保守解讀？

- **有強統計支持**：
  - `Arch C` 勝 `Base-9 (A0)`：OOF `+0.0588`（95% CI `[+0.0437, +0.0747]`，`p_holm < 1e-5`）、Dev `+0.1248`（`p_holm = 3.23e-4`）。
  - `F6` / `M10` 勝 `E1`：OOF `+0.0233 / +0.0226`（CI 皆排除 0，`p_holm ≤ 1.27e-5`）。
  - **機率校準優勢**：`F4b` / `F6` 在 OOF、Dev、Eval 三處之 Log-loss 與 Brier 皆明顯優於 `SG43`、`E1` 與 `F2 CPoE`。
- **必須保守解讀**：
  - **`F4b` 在 Dev 的暴衝（`0.7920` / Disj `0.8307`）含有顯著樂觀偏移**：到了 Eval 237 收斂為 `0.7960`（勝 `F1` `+0.0152`、勝 `E1` `+0.0343`）。
  - **Eval 237 僅 43 URLs，所有成對比較 95% bootstrap CI 皆跨 0**（例如 `F4b vs F1` `[-0.0007, +0.0406]`；`Qwen Evid vs Direct` `[-0.0417, +0.0950]`）。**不可宣稱 Macro-F1 在 Eval 上已統計顯著。**
  - **條件性隔離提醒**：`F4b`/`F6`/`M10` 上游依賴 validation-selected `sel` Encoder（`SG43 sel-ep4-8 = +0.0316`、`D0 = +0.0195`），不可宣稱為「端到端零洩漏」。

## 6. 不要再浪費時間的方向

- **不要再宣稱「25% 題目 = 節省 75% GPU 成本」**：實測 `M9` 25% 題目會觸發 **`32.4%` turns、`36.9%` Qwen 生成 tokens、`36.7%` Qwen 實測延遲**（且不含固定 Encoder 開銷）。
- **不要再追討 `avg4-8` NPZ 或重訓 Encoder / Multi-Agent / 大規模超參搜尋**：邊際效益低且不改變研究結論。
- **不要再微調「動態 Router」於強 Encoder 上**：在 `F6` 中連正則化 Gating 都收斂回靜態凸組合。

## 7. 直接重現指令（免 GPU，GitHub Clone 即可跑）

```bash
python experiments/phase6_final/cli.py --mode cached         # 印出鎖定排行榜
python experiments/phase6_final/cli.py --mode verify         # 驗證 SHA256、folds、機率歸一化
python experiments/phase6_final/cli.py --mode reproduce-f4b  # 純 CPU 由可攜特徵+參數精確重現 F4b/F1 Eval 237
python experiments/phase6_final/cli.py --mode figures        # 由 CSV 重新繪製 8 張簡報圖
```

- **需要 GPU 的工作**：僅限重跑 `Qwen3.5-9B` Eval 推論（`run_eval_qwen.py`，單卡 A6000 約 5 分鐘）或重訓 Phase 3 / `SG43` / `D0` Encoder。

## 8. 如果整場簡報只能放 3 張圖，選這 3 張：

1. **`fig01_research_progression.png`**：一眼看懂從 `0.22` Majority → `Arch C` → `Qwen Evidence` → `F4b/F6 (0.80+)` 的完整演進。
2. **`fig03_arch_c_vs_f4b_architecture.png`**：講清楚我們原創 `Arch C` 與跨分支融合 `F4b`（含誠實標註 `E1→E3` 耦合線）。
3. **`fig06_generalization_oof_dev_eval.png`**：展現最成熟的科研誠信——攤開 OOF → Dev → Disjoint → Eval 的收斂現象與 5,000 次 URL 重抽波動帶。
