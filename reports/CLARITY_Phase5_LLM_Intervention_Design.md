# CLARITY Phase 5｜受控生成式 LLM 介入與淨收益路由實驗設計

> **核心研究問題（Capstone Research Question）**
>
> ***Can we identify when and how LLM reasoning should intervene in political question evasion detection?***
> （我們能否判斷政治人物迴避偵測中，哪些情況值得讓 LLM 介入，以及如何介入才能發揮最大的淨效益？）
>
> **對應程式骨架**：[experiments/phase5_llm/](../experiments/phase5_llm/README.md)（已於 CPU 完成 Dry-Run 測試與 Zero-GT 洩漏防護驗證）
> **前置實證報告**：[CLARITY_Error_Mining_Report.md](./CLARITY_Error_Mining_Report.md)

---

## 一、完整研究故事線（From Baseline to Intervention）

本專案已建立一條連貫且具實證支撐的 Data Mining 研究敘事：

1. **傳統特徵（TF-IDF / L2 / L3b）**能捕捉部分詞彙與結構線索，且機率校準極佳（`trad3_nll_depth2` ECE `0.0228`、`l3b_lr9to3` `0.0396`）。
2. **深度編碼器（RoBERTa / DeBERTa）**提升整體分類能力，卻在「同答異標」高相似兄弟子題上出現嚴重坍縮（`sim ≥ 0.70` 異標回合，`RoBERTa CE3` 有 **`95.04%`** 全判同類）。
3. **Pairwise 訓練與模型整合**改善了部分子題排序與互補性（`deberta_ce9to3_pair` 單模 OOF 僅 `0.5210`，卻擁有 **`58`** 題獨特救回，為 Exact $2^9$ Shapley 第 2 高）。
4. **Oracle 與角色分解**揭露既有 9 個非生成式基模已具強大潛力（Dev 108 錯中有 **`87`** 題可被現有模型群覆蓋；`CSE-UOI S2` 救回的 77 題中有 **`63`** 題早已存在於 Base-9 覆蓋內），但同時指出**實際如何挑對模型極具挑戰**。
5. **前人強 LLM 仍有相同結構弱點**：`CSE-UOI S2` 失敗的 19 組異標回合中仍有 **`15/19`** 全判同類；而盲目多 LLM 投票（`EnsRaw + CSE-S2 + CLaC-P`）雖將 F1 微升 `+0.0045`（`0.8100 → 0.8145`），卻使 `strict_mixed` 全對從 **`18 → 12/37`** 暴跌。
6. **不確定度與淨收益門控**顯示模型猶豫訊號具有高度篩選效率（Dev 25% 預算即可取得完整替換約 **57%** 的 Macro-F1 增益；相反地，挑「最長回答」比隨機還差）。
7. **Phase 5（本階段）**：以**單一固定本地 LLM Backbone（`qwen3.5-9b`）**進行嚴格控制變因實驗，驗證「**聯合閱讀＋證據抽取＋預期淨收益 $U(x)$ 路由＋模型裁決**」是否真正克服上述瓶頸。

---

## 二、Phase 4 審計意見完整吸收紀錄（Critique Absorption Log）

在進入 LLM Inference 前，我們針對第三方審計查出的 3 個關鍵解讀／穩定性問題完成程式與數據層級的徹底修正：

| 審計意見 | 根本原因 | 已實施修正 | 對 Phase 5 設計的影響 |
|---|---|---|---|
| **①「只有 16 題需要 LLM」解讀過滿** | `oracle_analysis.py` 計算 `err_recoverable_by_External_LLM_only` 時實際使用了 **8 組外部 LLM 池**（含 Grok、Gemini、GPT-5、Qwen 等），且先排除了 `CLaC Encoder` 可答對的樣本；報告卻誤簡化為兩組 LLM | 新增 `unanimous_wrong_external_breakdown()` 與 `oracle_unanimous_wrong_breakdown.csv`，逐一拆解 Dev 308（`n=21` 全錯）：**`CSE-S2` 單獨 = 14、`CLaC-P` 單獨 = 14、`CSE-S2 ∪ CLaC-P` = 16（排除 `CLaC-Enc` 為 15）、`CLaC-Enc` = 1、8 組 LLM 排除 `CLaC-Enc` = 16、全系統皆錯 = 4**；並拆出 `CSE-S2` 救回 77 題中有 **`63` 題已由 Base-9 覆蓋、`14` 題在 Base-9 之外** | 明確區分 LLM 的三種角色：**Classifier**（獨立重判）、**Judge**（裁決既有 9 模誰合理）、**Expert**（補足 9 模共同缺乏的語意推理）。Exp 5.5 專門驗證 **Judge** 角色 |
| **② `turn_best_sent_collision`「27 救回 : 1 退步」排序不穩定** | Top-25%（`k=77`）時有 **51 題高於門檻、36 題完全同分**（須挑 26 題），兩支腳本因排序穩定性不同導致 `27/1` vs `26/2` 的差異 | 在 `common_em.py` 建立共用 `eval_topk_tie_aware()` 與 `eval_routing_row_tie_aware()`（**1,000 次隨機打破同分、完全共用 RNG**），跨 CSV 誤差壓至 `<1e-3`。實測 `turn_best_sent_collision` 平均值為 **`25.92 [23,28]` 救回 / `2.83` 改錯 = 淨 `+23.09 [20.0, 26.0]`**；而零同分的 **`entropy`** 穩居 **`26 / 2 = +24.00`（Macro-F1 `0.7149`）**，`b9_vote_entropy` 均值為 **`31.57 / 8.18 = +23.39 [22.0, 25.0]`** | 所有離散訊號在 Phase 5 評估器 `evaluate_phase5.py` 一律強制啟用 1,000 次隨機破同分信賴區間，杜絕單一排序運氣偏差 |
| **③ 真正要預測的是預期淨收益 $U(x)$** | `Rescue AUROC` 僅衡量辨識 `+1`（救回）的能力，未懲罰 `-1`（原本對、交給 LLM 反被改錯）的風險 | 新增完整淨收益指標組：**`regression_auroc`**、**`utility_auroc_gap = rescue_auroc − regression_auroc`**、**`rescue_vs_harm_auroc`**、**`trinary_c_index`** 與同分不變的 **`qini_auuc`**；並於 `utility_router.py` 實作雙羅吉斯預期淨收益路由器 $\hat{U}(x) = \hat{P}(\text{rescue}\mid x) - \hat{P}(\text{harm}\mid x)$ | Exp 5.4 直接以 $U(x)$ 作為路由目標，並將 **Regret / Regression 控制**列為一級指標 |

---

## 三、目標系統架構（Aligned Phase 5 Architecture）

完整結合審計建議的藍圖與「既有模型跳接（Skip Connection）→ 最終裁決」設計：

```mermaid
flowchart TD
    A["原始訪談與所有子問題<br/>(interview_question, interview_answer, sub-Qs)"] --> B["既有 ML 與 Neural 模型群<br/>(Base-9: L2/L3a/L3b + RoBERTa/DeBERTa + Ensemble Raw)"]
    B --> C["信心與模型分歧分析<br/>(entropy, inv_max_prob, b9_vote_entropy,<br/>b9_disagreement_rate, turn_best_sent_collision)"]
    C --> D{"是否值得介入？<br/>預期淨收益 U(x) = P(rescue|x) − P(harm|x)"}
    D -->|"低預期收益"| E["保留原本預測<br/>(Zero LLM Cost)"]
    D -->|"高預期收益"| F["LLM 聯合閱讀整個回合<br/>(1 call per turn: ALL sub-Qs + answer)"]
    F --> G1["辨識各子題要求的資訊<br/>(requested_info)"]
    F --> G2["擷取各子題對應的回答證據<br/>(verbatim answer_evidence_quote)"]
    G1 --> H["逐題判斷證據是否充分<br/>(missing_info & Sufficient/Partial/Missing/Refused)"]
    G2 --> H
    H --> I["最終裁決 (Final Arbitration)<br/>9-class → 3-class + 衝突檢核"]
    B -.->|"Skip Connection:<br/>校準機率、票數與分歧摘要"| I
    E --> J["最終輸出"]
    I --> J
```

**架構亮點**：
- **單回合聯合閱讀（Joint Turn Reading）**：對抗 `strict_mixed` 同判坍縮，同時降低 ~30% input tokens（Dev 308 筆單題需 308 calls，整回合打包僅需 **~172 calls**，呼叫次數減少 **~44%**）。
- **強制逐字引證（Verbatim Evidence Grounding）**：每筆輸出透過 `check_quote_grounded()` 自動檢核是否真實出現在原始回答中，防止幻覺補完。
- **Skip Connection 至最終裁決**：保留我們校準良好的傳統／神經機率（避免 LLM 覆蓋原本答對的 22 題型傷害），並實證測試 LLM 身為 **Judge** 與 **Meta-Arbitrator** 的價值。

---

## 四、嚴格控制變因協定（Round 1 Experimental Control Protocol）

第一輪嚴格鎖定「同一個 LLM、相同資料、相同解碼設定」，徹底避免混淆「模型變強」與「架構有效」：

| 控制項目 | 固定設定 | 理由與防呆 |
|---|---|---|
| **Backbone LLM** | 本地 **`qwen3.5-9b`**（`Qwen/Qwen3.5-9B`, BF16, revision `c202236`） | 已部署於 `~/NAS2/cthou/llm/models/base/Qwen3.5-9B`；本機具 2× **NVIDIA RTX A6000 (48 GiB)**，可完全離線高速重現 |
| **推論引擎** | `llm serve qwen3.5-9b --gpu 0 --auto-port` (`max_model_len=8192`) | OpenAI-compatible JSON Schema 嚴格輸出（`strict: true`） |
| **解碼參數** | `temperature=0.0`, `top_p=1.0`, `seed=42`, `enable_thinking=False` | 確定性重現；若後續測試 Thinking Mode，必須單獨列為消融實驗，不得與架構變因混跑 |
| **標籤定義** | `prompts.py` 共用唯一 `TAXONOMY_BLOCK`（官方 9 類 → 3 類映射） | 所有實驗同時紀錄 `clarity_3class_direct` 與確定性 `clarity_from_9class`，並回報一致率 `projection_match_rate` |
| **雙切分回報** | 每項實驗**強制同步回報**：**(1) Full Dev (`n=308`)** 與 **(2) Disjoint-URL Dev (`n=190`)** | 徹底排除 Train ∩ Dev 共用 39 個訪談 URL 的樂觀偏差 |
| **Eval 保護** | `eval.csv`（237 筆）**保持完全鎖定** | `run_experiment.py` 僅接受 `--split dev` 與 `--split train` |
| **統計檢定** | Paired URL-clustered **5,000 次 Bootstrap** ΔF1 95% CI、Exact McNemar、Holm-Bonferroni | 考量同 URL 回合相關性，區分統計顯著與實務顯著 |

---

## 五、六項核心實驗設計（依審計建議優先順序）

| 優先度 | 實驗編號與名稱 | 實驗設計（單一控制變因） | 要證明的科學假說 | 關鍵指標 |
|---|---|---|---|---|
| ★★★★★ | **Exp 5.1｜Direct LLM Classification** (`exp1_direct`) | 逐題獨立輸入 `(Q, IQ, A)` → `{evasion_9class, clarity_3class}`（308 calls） | 建立純 `qwen3.5-9b` 基準線：不靠聯合閱讀與證據抽取，單模到底能拿幾分？ | Macro-F1 (9→3 vs direct3)、`mixed_exact`、`same_false_div`、vs `EnsRaw` 救回/改錯 |
| ★★★★★ | **Exp 5.2｜Joint Sub-question Reasoning** (`exp2_joint`) | 同回合所有子題 `(IQ, A, [Q_0..Q_{m-1}])` **一次輸入** → 僅輸出標籤陣列（**無強制證據欄位**） | 單純「聯合閱讀對比兄弟題」能否顯著改善 `strict_mixed` 同判坍縮與減少 tokens？ | Δ`mixed_exact` (vs Exp 5.1)、Δ`same_false_div`、Token 節省率 |
| ★★★★★ | **Exp 5.3｜Evidence-based Joint Reasoning** (`exp3_evidence`) | 在 Exp 5.2 基礎上**加入強制結構化欄位**：`requested_info`、`answer_evidence_quote`（逐字）、`missing_info`、`evidence_sufficiency`（附 Q1 過去時間 / Q2 未來意圖範例） | 「強制找證據＋缺失資訊檢核」能否在聯合閱讀上進一步提升語意判斷與抑制幻覺補完？ | ΔMacro-F1 (vs Exp 5.2)、`quote_grounded_rate`、高詞彙重疊×Dodging 錯誤率 |
| ★★★★★ | **Exp 5.4｜ML + LLM Selective Net-Utility Routing** (`exp4_routing`) | **(5.4a)** 零訓練推論期訊號（`entropy`, `inv_max_prob`, `b9_vote_entropy`, `turn_best_sent_collision` [1,000 次破同分]）在 `0..100%` 預算對 `EnsRaw → Exp 5.3` 進行 Row/Turn 路由；**(5.4b)** 待 Exp 5.3 跑完 Train OOF 後，以 `LearnedNetUtilityRouter` 擬合雙羅吉斯 $\hat{U}(x)=\hat{P}(+1|x)-\hat{P}(-1|x)$ 並 **zero-shot 評估於 Dev 308 / Disjoint-190** | 能否只用 10%–25% 推論預算取得大部分 Macro-F1 增益，並顯著壓低改錯（`-1`）風險？ | Qini AUUC、Utility AUROC Gap、`top25_net_mean` + 95% CI、每 100 calls 淨收益 |
| ★★★★☆ | **Exp 5.5｜LLM as Judge / Final Arbitrator** (`exp5_judge`) | 啟用 **Skip Connection**：**(5.5a)** Informed LLM Judge（提供 Exp 5.3 證據 + Base-9 各模型投票與 `EnsRaw` 校準機率 + 分歧率）；**(5.5b)** 零額外 LLM 成本的校準 Meta-Arbitrator（依 URL cross-fit 結合 `evidence_sufficiency` 與 `EnsRaw` 機率） | LLM 能否解鎖「9 模已有 87 題答案」的互補潛力？還是會受錯誤多數票錨定而退步？ | vs Exp 5.3 ΔF1、對 Base-9 覆蓋題之選中率、錨定偏差（Anchoring Rate） |
| ★★★☆☆ | **Exp 5.6｜Role-Separated Multi-Agent Discussion** (`exp6_multirole`) | 3 階段角色分離：`Question Analyst`（不看回答拆解要求）→ `Evidence Extractor`（不判標籤只抽逐字證據）→ `Sufficiency Judge`（最終裁決）。先對高不確定 / `strict_mixed` 子集實測 | 多角色資訊隔離能否比單次 `Exp 5.3` 帶來夠大的邊際收益，以值得 3× 呼叫成本？ | ΔF1 / 1k tokens、Δ`mixed_exact` (vs Exp 5.3)、`quote_grounded_rate` 變化 |

> **刻意降權（★★☆☆☆）**：**新增更多傳統 ML 特徵**。Phase 4 證實瓶頸在於跨句語意推理、隱含回答判定與子題區分，而非詞袋特徵數量，因此本輪不再投入特徵工程。

---

## 六、預估運算成本與推進關卡（Decision Gates）

| 實驗 | Dev 308 呼叫數 | 單張 RTX A6000 (`qwen3.5-9b`) 預估耗時 | 推進關卡（Go / No-Go Criteria） |
|---|---|---|---|
| **Exp 5.1 (`exp1_direct`)** | 308 calls | ~3–5 分鐘 | 確認 `qwen3.5-9b` 基準明顯優於 `ensemble_raw`（`0.5903`），否則先排查 Prompt / `enable_thinking` |
| **Exp 5.2 (`exp2_joint`)** | ~172 calls | ~2–4 分鐘 | 驗證 `mixed_exact` 與 token 效率變化（不論漲跌均如實報告！） |
| **Exp 5.3 (`exp3_evidence`)** | ~172 calls | ~4–7 分鐘 | `quote_grounded_rate ≥ 0.90` 且對 `exp2_joint` 具正向 ΔF1 或更低 `same_false_div` → **晉升為 Teacher candidate** |
| **Exp 5.4a (Zero-Train Routing)** | 0 extra calls | < 30 秒 (CPU) | 確認 `entropy` / `U(x)` 曲線在 **Disjoint-190** 上同樣大幅領先隨機與長回答 |
| **Exp 5.5 (`exp5_judge`)** | ~172 calls | ~4–7 分鐘 | 若錨定偏差導致退步，改採 **5.5b 零成本校準 Meta-Arbitrator** 作為 Skip Connection |
| **Exp 5.6 (`exp6_multirole`)** | ~516 calls (3×) | ~10–15 分鐘 | 僅當相對 `Exp 5.3` 的 ΔF1 95% CI > 0 或顯著提升 `mixed_exact` 才納入主流程 |
| **Round 2 (條件式擴展)** | Train OOF 3,448 筆 | ~45–75 分鐘 | 若 `Exp 5.3` 表現優異：(a) 訓練無洩漏 `LearnedNetUtilityRouter` $\hat{U}(x)$；(b) 評估 **Arch I** Teacher→`DeBERTa-v3` 蒸餾（供低成本部署 Eval 237）；(c) 視需要比較更大開源模型（例如 Qwen3-32B / 235B API） |

---

## 七、乾跑驗證狀態（Dry-Run Readiness）

- **程式模組**：`config.py`, `schemas.py`, `prompts.py`, `vllm_client.py`, `utility_router.py`, `evaluate_phase5.py`, `run_experiment.py`, `README.md` 已全部就位。
- **零 GPU 驗證**：`tests/test_phase5_design_scaffold.py` 覆蓋回合分組對齊（308 列完整無遺漏）、Strict JSON Schema、9→3 映射一致率、逐字引證檢核、Zero-GT 洩漏防護、`LearnedNetUtilityRouter` URL 交叉擬合，以及全流程 `exp3_evidence` / `exp1` / `exp2` / `exp5` / `exp6` 斷點續跑 Dry-Run 與雙切分評估。
- **啟動方式**：詳見 [experiments/phase5_llm/README.md](../experiments/phase5_llm/README.md)。
