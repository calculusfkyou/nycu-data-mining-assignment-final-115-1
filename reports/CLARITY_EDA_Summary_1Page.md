# CLARITY 期末專題｜EDA 重點一頁摘要（最終交接版｜NYCU Data Mining 第四組）

> **專題定位**：*Subquestion-Aware Political Evasion Detection（政治人物迴避偵測中的子問題辨識能力）*  
> **核心研究問題**：能否讓模型在面對同一段回答時，更準確地辨別哪些子問題有被回答，同時避免對原本應該同標的子問題過度區分？

---

## 1. 核心發現與實測數字一覽

1. **CSE-UOI Stage 2 總分背後の子題同判瓶頸**：
   - Dev 308 統一重評：`CLaC Encoder` **0.7051**（7/37）、`CLaC Prompt` **0.7815**（14/37）、`CSE-UOI Stage 1` **0.7941**（19/37）、`CSE-UOI Stage 2` **0.8100**（18/37）；`RoBERTa-base` 5F 整合 **0.5641**（3/37）、`Local TF-IDF+basic` **0.4849**（8/37）。
   - Stage 2 雖讓同標誤分歧減半（`13/49 → 7/49`），但在 37 組異標回合僅對 18 組，失敗的 19 組中有 **15/19 (78.9%)** 把所有子題判成同一類；在恰好兩題的 24 組中，失敗的 **11/11 (100%)** 兩題判成同類（其中 8 題人類標註也有分歧）。
2. **RTX 3090 GPU `RoBERTa-base` Cross-Encoder 基準（實證同樣存在子題同判）**：
   - Train URL 5-Fold OOF Macro-F1 = **0.5346**（`+0.0273` vs `direct3`, 95% CI `[-0.0002, +0.0539]`，信賴區間跨零，未達統計顯著提升），同標誤分歧僅 **38/480 (7.9%)**；但 416 組異標回合僅對 **16/416 (3.85%)**，失敗回合高達 **370/400 (92.5%)**（Dev **33/34 = 97.1%**）全判同一類，顯示模型對指定子問題的預測敏感度仍有限。
3. **九轉三權重修正（推翻「需 Transformer 才有效」推論）**：
   - 九分類用 `class_weight="balanced"` 會使三大類隱含權重變 **1:5:3**（僅得 `0.4127`）；改採三大類等權 `sample_weight` 後躍升至 **0.5112**（`+0.0985`, 95% CI `[+0.0769, +0.1197]`；61/416 全對、160/480 誤分歧）。
4. **問題資訊類型分布與截斷風險**：
   - Dev 上 `CSE-UOI Stage 2` 在 `Yes/No`（n=108）錯誤率最低（`12.0%`），而 `Method/How`（`23.5%`）、`Reason/Why`（`22.2%`）、`Entity/Fact`（`19.6%`）、`Time/When`（`19.1%`）偏高；`RoBERTa-base` 在 `Reason/Why` 錯誤率達 `44.4%`（Train `53.3%`）。
   - Train 28.57%（985/3,448）超過 512 RoBERTa tokens，在 `truncation="only_second"` 下有 **218/985 (22.13%)** 候選證據句被完全截斷。
5. **延伸語言假說與特徵階梯基準（L0–L4）**：
   - `H5` 開頭前 3 詞（`Yes/No` → `Clear 55.14%`；`I don't/What` → `Non-Reply 3.27×` / Dev `4.46×`）、`H10` `gz_ratio_a`（`H=202.72`）、`H12` `strict_mixed` 子題詞彙競爭（Train `51.54%` vs `32.26%`；Dev `60.42%` vs `28.12%`）、`H14` 冗長比例（`H=148.54`）及 `H15` Dev 9 類分歧回答長度差異（`270.6` vs `377.4` 詞）皆提供強訊號。
   - 無 TF-IDF 的 `L2_NowDongZoo_LGBM` 達 **0.5356** OOF；多視角詞袋 + `9→3` 投影 `L3b_MultiViewTFIDF+Zoo_LR9to3` 達 **0.5509** OOF（Dev `0.5225`）；而巢狀同回合比對 `L4` 凸顯 Precision / Divergence Tradeoff，成為後續拆分 Divergence Gate 與 Pairwise Ranking 的依據。

---

## 2. 經典雙題個案（忠於原始逐字稿）

- **Train 779 vs 780**：同一段回答（「我沒有跟他通話，也沒打算通話」），問「近期打算通話嗎？」為 `Clear Reply`、問「上次通話時間？」為 `Ambivalent (Dodging)`。
- **Dev 119 vs 299（Stage 2 救回）**：小布希原話為 `"Because Condi is handling those conversations, and she's doing a fine job of doing so.Yes."`（末尾 `Yes.` 為逐字稿雜訊），僅交代交由國務卿處理的原因（299=`Clear Reply`），未正面確認本人是否直接通話（119=`Ambivalent`）。
- **Dev 77 vs 171（Stage 2 失去）**：伊拉克是否處於內戰／門檻為何，Stage 1 兩題皆對，Stage 2 將 171 誤改為 Ambivalent 而失去該回合。

---

## 3. 下一步 2×2 實驗路線圖（A/B/C/D）

| 組別 | Cross-Encoder | 配對損失 $L_{\mathrm{CE}} + \lambda L_{\mathrm{pair}}$ | 資訊類型 | 狀態 / 優先度 |
|---|---|---|---|---|
| **A** | Yes | — | — | **已完成基準**（`RoBERTa-base` 5F OOF `0.5346` / Dev `0.5641`） |
| **B** | Yes | Yes | — | **★★★★★ 最優先核心**（搭配同標控制組，直接攻克 92.5% 失敗同判） |
| **C** | Yes | — | Yes | **★★★★☆ 獨立消融**（檢驗加入時間/數量/理由/方法資訊類型能否改善高錯誤率題型，仍待實驗） |
| **D** | Yes | Yes | Yes | **★★★★☆ 完整整合**（長回答選句/滑窗視 A/B 結果再決定） |

- **固定 5-Fold**：`outputs/handoff/folds_url_5fold.csv`｜**白名單與規範**：`outputs/handoff/column_whitelist.json`｜**完整報告**：`reports/CLARITY_EDA_Report.pdf` & `.md`｜**延伸篇**：`reports/CLARITY_EDA_Report_Extended.md`
