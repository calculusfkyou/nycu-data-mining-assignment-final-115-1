# CLARITY 子題對齊與分歧控制實驗報告（Track 1–3）

**研究問題**：*Can models distinguish which sub-question was actually answered?*  
當政治人物以同一段回答回應記者的多個子問題時，模型能否辨識「他究竟明確回答了哪一題」，並在不濫增同標誤分歧（false divergence）的前提下救回異標回合（`strict_mixed`）？

本報告完整彙整 **Track 2（Question-Aware Semantic Evidence Selection）**、**Track 3（Neural Cross-Encoder + Turn-Grouped Pairwise Ranking Loss）** 與 **Track 1（Divergence Gate + Fixed-False-Divergence Pareto Control + Ensemble Synthesis）** 的實驗結果，所有訓練與評估皆嚴格沿用固定 5-fold URL CV（`outputs/handoff/folds_url_5fold.csv`）與 Dev（`n = 308`）。

---

## 一、核心結論摘要

1. **最終整合模型兼顧整體效能與子題辨識**：`Ensemble+SemNeuralGate+FullRanker` 在 Train 5-fold URL OOF 達到 Macro-F1 **0.6047**，較 `L3b_MultiViewTFIDF+Zoo_LR9to3`（0.5509）顯著提升 **+0.0537**（95% URL-bootstrap CI `[+0.0335, +0.0755]`）；較強基準單模 `Track3_roberta_ce3`（0.5890）高 **+0.0157**（95% CI `[-0.0033, +0.0360]`）。
2. **異標全對與誤分歧雙向改善**：`Ensemble+SemNeuralGate+FullRanker` 的 `strict_mixed` 異標全對率達 **77/416 (18.5%)**，為 `Track3_roberta_ce3`（`18/416 (4.3%)`）的 **4.3 倍**；同時透過 Sem+Neural Divergence Gate 將 `strict_same` 同標誤分歧從無 Gate Ensemble 的 `118/480 (24.6%)` 降至 **100/480 (20.8%)**（減少 18 組誤分歧，還多救回 11 組異標回合）。Dev 上達成 Macro-F1 **0.5889**、異標全對 **7/37**、同標誤分歧 **13/49**。
3. **跨模態 Pairwise Ranking 突破 71%**：結合詞彙競爭特徵、BGE 語意證據特徵與 Neural 機率差距的 `Ranker_Full_Lex+Sem+Neural`，在恰好含一題 Clear Reply 與一題 Ambivalent 的 209 組嚴格多子題回合上，排序正確率從 `L3b_LogOdds` 的 **121/209 (57.89%)** 提升至 **149/209 (71.29%)**（**+13.40 pp**，95% CI `[+5.97, +20.99]`），Dev 達 **15/19 (78.95%)**。
4. **Divergence Gate 獲得單調全面提升**：加入 Track 2 語意證據特徵與 Track 3 Neural 機率/分歧特徵後，Logistic Regression Gate 在 Train All / Train 2Q / Dev All / Dev 2Q 四項 AUC 指標上皆單調上升（Train All AUC `0.6340 → 0.6518 → 0.6591`；Dev All AUC `0.5803 → 0.6365 → 0.6503`）。

---

## 二、Track 1A｜Pairwise Ranking 消融實驗

在恰好包含一題 `Clear Reply` 與一題 `Ambivalent` 的嚴格多子題回合（Train `n = 209`、Dev `n = 19`）上，比較不同特徵與模型對「哪一題回答得比較明確」的排序能力：

| Method | Train Wins / 209 | Train Acc | Δ vs L3b (95% CI) | Dev Wins / 19 | Dev Acc |
|---|---:|---:|---:|---:|---:|
| `L3b_LogOdds` | 121.0 | 0.5789 | +0.0000 [+0.0000, +0.0000] | 12.0 | 0.6316 |
| `Ranker_Lexical` | 146.0 | 0.6986 | +0.1196 [+0.0508, +0.1927] | 13.0 | 0.6842 |
| `Ranker_SemanticOnly` | 134.0 | 0.6411 | +0.0622 [-0.0216, +0.1480] | 12.0 | 0.6316 |
| `Ranker_Lexical+Semantic` | 147.0 | 0.7033 | +0.1244 [+0.0474, +0.2039] | 13.0 | 0.6842 |
| `Ranker_Lexical+Semantic+L3b` | 145.0 | 0.6938 | +0.1148 [+0.0383, +0.1934] | 13.0 | 0.6842 |
| `Neural_roberta_ce3` | 135.0 | 0.6459 | +0.0670 [-0.0179, +0.1523] | 16.0 | 0.8421 |
| `Neural_roberta_ce9to3` | 136.0 | 0.6507 | +0.0718 [-0.0093, +0.1553] | 15.0 | 0.7895 |
| `Neural_roberta_ce9to3_pair` | 139.0 | 0.6651 | +0.0861 [+0.0044, +0.1733] | 15.0 | 0.7895 |
| `Neural_roberta_ev_ce9to3_pair` | 134.0 | 0.6411 | +0.0622 [-0.0219, +0.1495] | 14.0 | 0.7368 |
| `Neural_deberta_ce3` | 134.0 | 0.6411 | +0.0622 [-0.0342, +0.1613] | 14.5 | 0.7632 |
| `Neural_deberta_ce9to3_pair` | 146.0 | 0.6986 | +0.1196 [+0.0311, +0.2097] | 13.0 | 0.6842 |
| **`Ranker_Full_Lex+Sem+Neural`** | **149.0** | **0.7129** | **+0.1340 [+0.0597, +0.2099]** | **15.0** | **0.7895** |

**關鍵觀察**：
- 在神經模型中，加入 Turn-Grouped Pairwise Loss 穩定提升了子題排序能力：RoBERTa 從 `0.6507`（`ce9to3`）升至 `0.6651`（`ce9to3_pair`），DeBERTa-v3 則從 `0.6411`（`ce3`）大幅升至 `0.6986`（`ce9to3_pair`，追平 `Ranker_Lexical`）。
- 融合詞彙競爭、語意證據與 Neural 訊號的 `Ranker_Full_Lex+Sem+Neural` 拿下全場最高的 **71.29% (149/209)**，Dev 亦達 **78.95% (15/19)**。

![Pairwise Ranking Ablation](../outputs/subq_alignment/figures/fig2_pairwise_ranking_ablation.png)

---

## 三、Track 1B｜Divergence Gate 消融實驗

在全部嚴格多子題回合（`strict_mixed = 416` vs `strict_same = 480`）上訓練二元分歧分類器，預測「同回合子題是否應該給出不同標籤」：

| Gate Model | # Features | Train All AUC | Train 2Q AUC | Dev All AUC | Dev 2Q AUC |
|---|---:|---:|---:|---:|---:|
| `Gate_Baseline_LR` | 57 | 0.6340 | 0.5831 | 0.5803 | 0.4702 |
| `Gate_PlusSemantic_LR` | 77 | 0.6518 | 0.6055 | 0.6365 | 0.5119 |
| `Gate_PlusSemantic_LGBM` | 77 | 0.6217 | 0.5672 | 0.6089 | 0.5226 |
| **`Gate_PlusSem+Neural_LR`** | **131** | **0.6591** | **0.6236** | **0.6503** | **0.5274** |
| `Gate_PlusSem+Neural_LGBM` | 131 | 0.6233 | 0.5838 | 0.6128 | 0.5000 |

**關鍵觀察**：
- **語意與神經特徵帶動全指標單調上升**：`Gate_Baseline_LR` → `Gate_PlusSemantic_LR` → `Gate_PlusSem+Neural_LR` 在四個評估切片全面進步：Train All AUC `+0.0251`、Train 2Q AUC `+0.0405`、Dev All AUC `+0.0700`、Dev 2Q AUC `+0.0572`（從低於隨機 `0.4702` 翻正至 `0.5274`）。
- **線性模型優於樹模型**：在 `n = 896` 回合的中小樣本規模下，高維（77–131 維）稀疏/共線特徵上 `LogisticRegression` 明顯比 `LightGBM` 抗過擬合（Train All AUC `0.6591` vs `0.6233`）。

![Divergence Gate AUC Ablation](../outputs/subq_alignment/figures/fig3_divergence_gate_auc.png)

---

## 四、Track 1C｜Fixed-False-Divergence Pareto 控制

由於強制全部同判會讓 `Macro-F1` 虛高（`0.5545`，異標全對 `0/416`），固定「可容忍的 `strict_same` 同標誤分歧比例（0%–30%）」來比較能救回多少 `strict_mixed` 異標回合更具鑑別力。下表節錄 `pareto_fixed_falsediv.csv` 在 `L3b` 基底上各 Gate 的表現：

| Gate | Target False-Div | Actual False-Div | Mixed Exact Turns (/416) | Macro-F1 |
|---|---:|---:|---:|---:|
| `Baseline_Gate_LR` | 0.05 / 0.10 / 0.15 / 0.20 | 0.0479 / 0.1000 / 0.1500 / 0.2000 | 15 / 26 / 38 / 51 | 0.5533 / 0.5547 / 0.5563 / 0.5562 |
| `Semantic_Gate_LR` | 0.05 / 0.10 / 0.15 / 0.20 | 0.0521 / 0.1042 / 0.1542 / 0.2042 | 21 / 26 / 35 / 51 | 0.5547 / 0.5540 / 0.5555 / 0.5544 |
| `Ranker_Spread_Only` | 0.05 / 0.10 / 0.15 / 0.20 | 0.0521 / 0.1042 / 0.1479 / 0.2042 | 17 / 28 / 41 / 49 | 0.5556 / 0.5570 / 0.5560 / 0.5576 |
| `Sem+Neural_Gate_LR` | 0.05 / 0.10 / 0.15 / 0.20 | 0.0500 / 0.1000 / 0.1542 / 0.2062 | 17 / 28 / 40 / 50 | 0.5566 / 0.5561 / 0.5575 / 0.5558 |

**關鍵觀察**：
- 在 **單純 `L3b` 基底** 上，因受限於 `L3b` 本身的分類機率上限，各 Gate 在固定 5%–20% 誤分歧預算下僅有小幅領先（例如 5% 誤分歧時 `Semantic_Gate_LR` 救回 `21` 組 vs `Baseline_Gate_LR` `15` 組；15% 時 `Ranker_Spread_Only` 與 `Sem+Neural_Gate_LR` 達 `41` 與 `40` 組 vs `38` 組）。
- 但當 Gate 與 Full Ranker 套用到 **Neural + Lexical Ensemble**（`Ensemble+SemNeuralGate+FullRanker`）時，Pareto 前緣大幅向外推進：在 **20.8% (`100/480`)** 同標誤分歧下救回 **77/416 (18.5%)** 異標回合，同時將 OOF Macro-F1 推升至 **0.6047**。

![Pareto Frontier Mixed vs False Divergence](../outputs/subq_alignment/figures/fig1_pareto_mixed_vs_falsediv.png)

---

## 五、Track 2｜Question-Aware Semantic Evidence Selection (`BAAI/bge-base-en-v1.5`)

Track 2 使用 `BAAI/bge-base-en-v1.5` 計算每回合內各子題與回答逐句的語意餘弦相似度矩陣，產出兩類應用並得到明確對照結論：

1. **作為軟特徵（Soft Features）**：提取句子碰撞率、Top-2 Jaccard、排他性語意差距（`sem_exclusive_gap`）與兄弟題相似度後，大幅改善了 Divergence Gate（Dev All AUC `0.5803 → 0.6365`），且在 Pairwise Ranking 與 `Ranker_Lexical` 結合後達 `70.33%`。
2. **作為硬截斷文本輸入（Hard Evidence-Trimmed Text）**：將原始回答替換為「首句 + 相似度最高前 3 句」餵給 Cross-Encoder（`Track3_roberta_ev_ce9to3_pair`）：
   - **正面效應**：`strict_mixed` 異標全對衝至所有單模型最高 **69/416 (16.6%)**（優於全文版 `50/416 (12.0%)`），因為抽離不相關句子後不同子題看到的上下文差異顯著放大。
   - **負面代價**：同標誤分歧同步上升至 **128/480 (26.7%)**（全文版僅 `84/480 (17.5%)`），且 OOF Macro-F1 略降至 `0.5626`、Dev Macro-F1 降至 `0.5264`（2Q-Rank 亦從 `66.51%` 降至 `64.11%`）。
   - **結論**：BGE 語意證據更適合作為「軟特徵」供 Gate 與 Ranker 使用；若直接硬截斷替換原文，雖放大異標區分度，卻容易犧牲回答整體語境而增加同標誤判。

---

## 六、Track 3 與全實驗總積分榜（All-Tracks Scoreboard）

下表彙整 `all_tracks_scoreboard.csv` 全部 9 組模型的 Train 5-fold URL OOF 與 Dev 表現：

| Model | OOF Macro-F1 | Δ vs L3b (95% CI) | Δ vs RoBERTa CE3 (95% CI) | OOF `strict_mixed` | OOF `strict_same` Div | Dev Macro-F1 | Dev `strict_mixed` | Dev `strict_same` Div |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L3b_MultiViewTFIDF+Zoo_LR9to3` | 0.5509 | +0.0000 [+0.0000, +0.0000] | -0.0380 [-0.0639, -0.0118] | 51/416 (12.3%) | 126/480 (26.2%) | 0.5225 | 4/37 | 11/49 |
| `Track3_roberta_ce3` | 0.5890 | +0.0380 [+0.0118, +0.0639] | +0.0000 [+0.0000, +0.0000] | 18/416 (4.3%) | 45/480 (9.4%) | 0.5721 | 2/37 | 9/49 |
| `Track3_roberta_ce9to3` | 0.5866 | +0.0357 [+0.0105, +0.0615] | -0.0023 [-0.0170, +0.0119] | 40/416 (9.6%) | 52/480 (10.8%) | 0.5438 | 5/37 | 16/49 |
| `Track3_roberta_ce9to3_pair` | 0.5662 | +0.0153 [-0.0105, +0.0415] | -0.0228 [-0.0416, -0.0044] | 50/416 (12.0%) | 84/480 (17.5%) | 0.5712 | 4/37 | 7/49 |
| `Track3_roberta_ev_ce9to3_pair` | 0.5626 | +0.0116 [-0.0139, +0.0360] | -0.0264 [-0.0440, -0.0091] | 69/416 (16.6%) | 128/480 (26.7%) | 0.5264 | 3/37 | 17/49 |
| `Track3_deberta_ce3` | 0.5792 | +0.0282 [+0.0013, +0.0545] | -0.0098 [-0.0293, +0.0085] | 32/416 (7.7%) | 69/480 (14.4%) | 0.5430 | 2/37 | 4/49 |
| `Track3_deberta_ce9to3_pair` | 0.5210 | -0.0299 [-0.0559, -0.0028] | -0.0680 [-0.0903, -0.0450] | 55/416 (13.2%) | 126/480 (26.2%) | **0.5917** | **9/37** | 13/49 |
| `Ensemble_L3b+DeBERTaPair+RoBERTaPair` | 0.6026 | +0.0517 [+0.0313, +0.0737] | +0.0137 [-0.0048, +0.0331] | 66/416 (15.9%) | 118/480 (24.6%) | 0.5903 | 5/37 | 11/49 |
| **`Ensemble+SemNeuralGate+FullRanker`** | **0.6047** | **+0.0537 [+0.0335, +0.0755]** | **+0.0157 [-0.0033, +0.0360]** | **77/416 (18.5%)** | **100/480 (20.8%)** | 0.5889 | 7/37 | 13/49 |

**關鍵現象剖析**：
1. **標準 `CE3` 嚴重低估同回合子題差異**：`Track3_roberta_ce3` 雖有最高單模 OOF F1（`0.5890`），但幾乎把同回合子題壓成同判（`strict_mixed` 僅 `18/416 (4.3%)`、Dev `2/37`），印證了先前的核心觀察——傳統 Macro-F1 會掩蓋子題辨識缺陷。
2. **9→3 細粒度監督 + Pairwise Loss 釋放子題區分力**：改用 9 類 Evasion 監督投影回 3 類（`roberta_ce9to3`）立即讓異標全對翻倍（`18 → 40/416`）且維持 OOF F1（`0.5866`）；再加上 Turn-Grouped Pairwise Ranking Loss 後，RoBERTa 異標全對升至 `50/416`、DeBERTa 升至 `55/416`（且 Dev 上 `deberta_ce9to3_pair` 拿下 `0.5917` F1 與 `9/37` 異標全對）。但單獨使用較強 Pairwise Loss 會在 OOF 壓低整體 Macro-F1（`roberta_ce9to3_pair` `0.5662`、`deberta_ce9to3_pair` `0.5210`）。
3. **Ensemble + Gate 解決單模取捨**：將 `L3b`、`DeBERTaPair` 與 `RoBERTaPair` 結合後，OOF Macro-F1 跳升至 `0.6026`；再由 `Sem+Neural Gate` 與 `Full Ranker` 控制分歧與排序，進一步將 OOF F1 推至 **0.6047**、異標全對推至 **77/416 (18.5%)**，同時把同標誤分歧壓回 **100/480 (20.8%)**。
4. **實作修補紀錄**：`transformers 5.x` 預設以 `float16` 載入 `microsoft/deberta-v3-base` 權重，若直接搭配 `AdamW` 與 `bfloat16` autocast 會在第一步產生 fp16 overflow（NaN）；在 `ClarityEncoder` 加上 `.float()` 強制轉為 fp32 master weights 後，所有 6 個 Neural arm 的 `.npz` 輸出皆驗證為 `0 NaN`。

![Neural Cross-Encoder & Pairwise Loss Ablation](../outputs/subq_alignment/figures/fig4_neural_pairwise_ablation.png)

---

## 七、限制與期末專題建議

1. **統計顯著性邊界**：`Ensemble+SemNeuralGate+FullRanker` 相比 `L3b` 的 OOF Macro-F1 提升（`+0.0537`, 95% CI `[+0.0335, +0.0755]`）具統計顯著性，但相比 `Track3_roberta_ce3` 的 `+0.0157`（95% CI `[-0.0033, +0.0360]`）仍橫跨 0，因此嚴謹論述應強調「**在維持/略優於 RoBERTa CE3 整體 F1 的同時，將異標全對率提升 4.3 倍（4.3% → 18.5%）**」。
2. **Dev 多子題樣本數有限**：Dev 嚴格多子題僅 `37` 組異標、`49` 組同標、`19` 組 2Q 排序，且存在與 Train 共用部分訪談網址的情況，因此研究主結論應以 5-fold URL OOF 為主、Dev 作為輔助驗證。
3. **期末報告敘事建議**：可直接沿用「**Macro-F1 盲點（強制同判不降反升、標準 RoBERTa CE3 異標全對僅 4.3%）→ 子題排序（Full Ranker 達 71.29%）→ 分歧門檻控制（Sem+Neural Gate 提升四項 AUC）→ 跨架構整合（OOF F1 0.6047、異標全對 18.5%）**」作為完整故事線。

---

## 八、Gain 深度拆解與歸因分析（Gain Decomposition & Attribution）

為了釐清 `Ensemble+SemNeuralGate+FullRanker` 相比 `L3b`（`+0.0537` OOF Macro-F1）與 `Track3_roberta_ce3`（`+0.0157` OOF Macro-F1、`4.3×` 異標全對）的增益究竟從何而來，我們在 [analyze_gains.py](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/experiments/subq_alignment/analyze_gains.py) 將 5-fold URL OOF 預測按**三類別 F1**、**資料切片（SingleQ / StrictSame / StrictMixed）**與**回合層級 McNemar 檢定**做完整拆解。

### 8.1 Per-Class F1 與資料切片歸因（OOF）

| Model | OOF Macro-F1 | Clear Reply F1 | Ambivalent F1 | Clear Non-Reply F1 | SingleQ F1 (n=1,292) | StrictSame F1 (n=1,107) | StrictMixed F1 (n=1,049) | StrictMixed Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L3b_MultiViewTFIDF+Zoo_LR9to3` | 0.5509 | 0.5034 | **0.6860** | 0.4635 | 0.6107 | 0.5503 | 0.4210 | 0.5253 |
| `Track3_roberta_ce3` | 0.5890 | 0.5220 | 0.6718 | 0.5731 | **0.6590** | 0.5979 | 0.4638 | 0.4986 |
| `Track3_roberta_ce9to3` | 0.5866 | 0.5393 | 0.6505 | 0.5701 | 0.6507 | 0.5853 | 0.4778 | 0.5110 |
| `Track3_roberta_ce9to3_pair` | 0.5662 | 0.5552 | 0.5925 | 0.5510 | 0.6292 | 0.5446 | 0.4842 | 0.5081 |
| `Track3_roberta_ev_ce9to3_pair` | 0.5626 | 0.5534 | 0.6212 | 0.5131 | 0.6069 | 0.5566 | 0.4780 | 0.5195 |
| `Track3_deberta_ce3` | 0.5792 | 0.5074 | 0.6384 | **0.5917** | 0.6244 | 0.6009 | 0.4760 | 0.4986 |
| `Track3_deberta_ce9to3_pair` | 0.5210 | 0.5505 | 0.5216 | 0.4909 | 0.5275 | 0.5219 | 0.4711 | 0.5148 |
| `Ensemble_L3b+DeBERTaPair+RoBERTaPair` | 0.6026 | **0.5843** | 0.6566 | 0.5669 | 0.6340 | **0.6127** | 0.5101 | 0.5605 |
| **`Ensemble+SemNeuralGate+FullRanker`** | **0.6047** | 0.5814 | 0.6608 | 0.5718 | 0.6340 | 0.6024 | **0.5242** | **0.5729** |

1. **對 `L3b` 的 `+0.0537` Macro-F1 來自哪裡？**
   - **Per-Class 拆解**：絕大部分來自 **`Clear Non-Reply`（`0.4635 → 0.5718`，+0.1083）** 與 **`Clear Reply`（`0.5034 → 0.5814`，+0.0780）**，而 `Ambivalent` 僅小幅讓步 `-0.0252`（`0.6860 → 0.6608`）。也就是說，神經語意模型把傳統 TF-IDF 最弱的「明確回答 / 明確拒答」兩端拉起來了，而不是靠多數類灌水。
   - **Slice 拆解**：三大切片全面進步——`SingleQ`（`+0.0233`）、`StrictSame`（`+0.0521`），而增益最大頭正是我們鎖定的核心難題 **`StrictMixed`（`0.4210 → 0.5242`，+0.1032 F1 / +4.76 pp Acc）**。
2. **對 `Track3_roberta_ce3` 的差異在哪裡？**
   - `RoBERTa CE3` 在單題（`SingleQ F1 = 0.6590`）最強，但在嚴格異標回合（`StrictMixed`）出現嚴重的同回合坍縮——其 `StrictMixed Acc` 甚至掉到 `0.4986`（低於 `L3b` 的 `0.5253`）。
   - `Ensemble+SemNeuralGate+FullRanker` 則把 **`StrictMixed F1` 拉高 `+0.0604`（`0.4638 → 0.5242`）、`StrictMixed Acc` 拉高 `+7.43 pp（0.4986 → 0.5729`）**，同時靠 **`Clear Reply F1`（`0.5220 → 0.5814`，+0.0594）** 補回單題些微差距，使整體 Macro-F1 仍超越 `RoBERTa CE3`（`0.6047` vs `0.5890`）。
3. **為什麼三個單獨看似中等的組件（`L3b` `0.5509` + `RoBERTaPair` `0.5662` + `DeBERTaPair` `0.5210`）合體能衝到 `0.6026`？**
   - 兩組 Pairwise 神經模型在訓練時被強迫拉開 `Clear Reply` vs `Ambivalent` 的邊界，因此 **`Clear Reply F1` 極強（`0.5552` 與 `0.5505`，高於兩個 CE3 基線）**，但代價是把部分 `Ambivalent` 推過頭（`Ambivalent F1` 掉到 `0.5925` 與 `0.5216`）。
   - `L3b` 恰好在 `Ambivalent` 上擁有全場最高 F1（`0.6860`）且詞彙特徵不與神經模型共線；三者機率平均後互相校準，立刻產生 **`Clear Reply = 0.5843`（全場最高）+ `StrictSame F1 = 0.6127`（全場最高）** 的互補加乘（Synergy）。

### 8.2 回合層級 McNemar 統計檢定（Exact Binomial Test）

| Model A vs Model B | `strict_mixed` Exact (+W / -L, Net, p-value) | `strict_same` False-Div 減少 (+Fix / -Reg, Net, p-value) |
|---|---|---|
| `Ensemble+SemNeuralGate+FullRanker` vs `Ensemble_Raw` | +35 / -24 (Net **+11**, p = 0.1925) | +43 / -25 (Net **+18**, **p = 0.0385**) |
| `Ensemble+SemNeuralGate+FullRanker` vs `Track3_roberta_ce3` | +70 / -11 (Net **+59**, **p < 1e-6**) | +29 / -84 (Net -55, p < 1e-6) |
| `Ensemble+SemNeuralGate+FullRanker` vs `L3b` | +51 / -25 (Net **+26**, **p = 0.0038**) | +69 / -43 (Net **+26**, **p = 0.0178**) |
| `Track3_roberta_ce9to3` vs `Track3_roberta_ce3` | +35 / -13 (Net **+22**, **p = 0.0021**) | +31 / -38 (Net -7, p = 0.4704) |
| `Track3_roberta_ce9to3_pair` vs `Track3_roberta_ce9to3` | +35 / -25 (Net +10, p = 0.2451) | +39 / -71 (Net -32, p = 0.0029) |

- **vs `L3b`**：`Ensemble+SemNeuralGate+FullRanker` 在 `strict_mixed` 異標全對（`+26` 回合，`p = 0.0038`）與 `strict_same` 誤分歧減少（`+26` 回合，`p = 0.0178`）**雙雙達統計顯著**。
- **vs `Ensemble_Raw`**：加入 `Sem+Neural Gate + FullRanker` 後，在維持甚至略增異標全對（`+11` 回合）的同時，**顯著減少 18 組同標誤分歧（`p = 0.0385`）**，且把 `StrictMixed F1` 再推進 `+0.0141`（`0.5101 → 0.5242`）。
- **vs `Track3_roberta_ce3`**：異標全對淨贏 `+59` 回合（`+70/-11`，`p < 1e-6`），代價是因 `RoBERTa CE3` 偏向同判而多出 `55` 組同標誤分歧。

### 8.3 各模組邊際貢獻總結（Waterfall Attribution）

1. **Neural Cross-Encoder（`RoBERTa CE3`）**：主要貢獻 `Clear Non-Reply`（`+0.1096` F1）與 `SingleQ` 整體準確率，但幾乎喪失區分異標子題的能力（`18/416`）。
2. **9→3 細粒度監督（`ce9to3`）**：在不傷整體 F1 的前提下，顯著救回 `+22` 組 `strict_mixed` 回合（`p = 0.0021`）且未顯著惡化誤分歧（`p = 0.47`）。
3. **Turn-Grouped Pairwise Loss（`ce9to3_pair`）**：進一步拉高 `Clear Reply` 邊界與 2Q 排序能力（DeBERTa 達 `69.86%`），但單模會過度拉開機率而增加同標誤分歧（`p = 0.0029`）。
4. **Cross-Architecture Ensemble（`L3b + RoBERTaPair + DeBERTaPair`）**：`L3b` 的 `Ambivalent` 校準與 Pairwise Neural 的 `Clear Reply` 互補，將 OOF F1 推上 `0.6026`、`StrictMixed F1` 推上 `0.5101`。
5. **Track 1+2 `Sem+Neural Gate + FullRanker`**：負責最後的「精準煞車與排序」——顯著消除 `18` 組同標誤分歧（`p = 0.0385`），並把 `StrictMixed` 推上全場最高 **`77/416 (18.5%)` / `0.5242 F1`** 與 **`0.6047` OOF Macro-F1**。

---

## 九、獨立審查修補與無洩漏消融驗證

針對外部獨立審查指出的四項驗證議題（Layer-2 非巢狀 OOF 洩漏風險、`strict_same` 是否僅「一致地答錯」、Gate 與 Ranker 獨立消融、Holm 多重比較校正與 4-way 切片命名），我們於 [validation_audit.py](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/experiments/subq_alignment/validation_audit.py) 完成全套補測，所有結果皆為 100% 重現數據。

### 9.1 100% 無洩漏 `Text+BGE Gate` 與 Gate / Ranker 獨立消融

我們移除所有上游分類器（`L2`、`L3a`、`L3b`、Neural）機率特徵，僅保留 50 維純文字統計、詞彙競爭與凍結 `BAAI/bge-base-en-v1.5` 語意特徵訓練 `Gate_TextBGE_Only_LR`，其表現如下：
- **Train All AUC = `0.6538`**、**Train 2Q AUC = `0.6058`**、**Dev All AUC = `0.6580`**、**Dev 2Q AUC = `0.5500`**（Dev 兩項指標皆優於含 Neural 機率的 131 維 Gate，且完全無 Layer-2 標籤洩漏風險）。

下表將 `Ensemble_Raw`（100% 無洩漏）分別接上獨立的 `TextBGE_Gate_Only`、`TextBGE_Ranker_Only`、`TextBGE_Gate+Ranker`，並將 `strict_same`（480 回合）拆為 **`same_exact`（全對）+ `same_const_wrong`（一致全錯）+ `same_false_div`（誤分歧）= 480**：

| Model | Leak-Free | OOF F1 | OOF Correct (/3,448) | OOF `mixed_exact` (/416) | OOF `same_exact` (/480) | OOF `same_const_wrong` (/480) | OOF `same_false_div` (/480) | Dev F1 | Dev `mixed` (/37) | Dev `same_exact` (/49) | Dev `same_false_div` (/49) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L3b_MultiViewTFIDF+Zoo_LR9to3` | Yes | 0.5509 | 2,092 | 51/416 | 251/480 | 103/480 | 126/480 | 0.5225 | 4/37 | 27/49 | 11/49 |
| `Track3_roberta_ce3` | Yes | 0.5890 | 2,112 | 18/416 | **297/480** | 138/480 | **45/480** | 0.5721 | 2/37 | 32/49 | 9/49 |
| `Track3_roberta_ce9to3` | Yes | 0.5866 | 2,079 | 40/416 | 282/480 | 146/480 | 52/480 | 0.5438 | 5/37 | 19/49 | 16/49 |
| `Ensemble_Raw` | Yes | **0.6026** | **2,137** | 66/416 | 253/480 | 109/480 | 118/480 | **0.5903** | 5/37 | 31/49 | 11/49 |
| `Ensemble+TextBGE_Gate_Only` | Yes | 0.6009 | 2,128 | 43/416 | 279/480 | 129/480 | 72/480 | 0.5868 | 4/37 | **33/49** | **7/49** |
| `Ensemble+TextBGE_Ranker_Only` | Yes | 0.5958 | 2,106 | **80/416** | 221/480 | 101/480 | 158/480 | 0.5872 | **8/37** | 26/49 | 17/49 |
| `Ensemble+TextBGE_Gate+Ranker` | Yes | 0.5970 | 2,111 | 55/416 | 259/480 | 126/480 | 95/480 | 0.5822 | 5/37 | 30/49 | 10/49 |
| `Ensemble+SemNeuralGate+FullRanker` | No (Non-Nested L2) | **0.6047** | **2,144** | 77/416 | 258/480 | 122/480 | 100/480 | 0.5889 | 7/37 | 29/49 | 13/49 |

**重要誠實發現**：
1. **非巢狀 Layer-2 確有樂觀偏差**：完全無洩漏的 `Ensemble+TextBGE_Gate+Ranker` OOF F1 為 `0.5970`（`55/416` 異標全對、`95/480` 誤分歧），低於先前非巢狀版 `0.6047`（`77/416`）。因此目前 **100% 無洩漏且整體表現最穩健的模型應定錨為 `Ensemble_Raw`（OOF `0.6026`、Dev `0.5903`）**。
2. **Gate 與 Ranker 各自效應完全拆清**：
   - `TextBGE_Gate_Only` 確實能大幅抑制同標誤分歧（OOF `118 → 72/480`、Dev `11 → 7/49`），且在 OOF 將 `same_exact` 拉升 **`+26` 回合（253 → 279/480）**（雖同時增加 `+20` 組一致全錯），證明它並非單純「一致答錯」，但代價是把 `mixed_exact` 壓回 `43/416`。
   - `TextBGE_Ranker_Only` 則把 `mixed_exact` 衝至全場最高 **`80/416`（Dev `8/37`）**，代價是誤分歧升至 `158/480`。
   - 兩者合體後如何用不洩漏的巢狀校準同時兼得 `mixed_exact` 與 `same_exact`，是下一階段最明確的建模課題。

### 9.2 修正 4-Way 資料切片拆解（3,448 列精確分割）

修正先前將「真正單題（`1,122` 列）」與「含重複子題的多題回合（`170` 列）」混稱為 `singleq` 的命名錯誤（`1,122 + 170 + 1,107 + 1,049 = 3,448`）：

| Model | Total Correct (/3,448) | TrueSingleQ (n=1,122) | RepeatSubQ (n=170) | StrictSame (n=1,107) | StrictMixed (n=1,049) |
|---|---:|---:|---:|---:|---:|
| `L3b_MultiViewTFIDF+Zoo_LR9to3` | 2,092 | 697 (0.6047 F1) | **114** (0.6389 F1) | 730 (0.5503 F1) | 551 (0.4210 F1) |
| `Track3_roberta_ce3` | 2,112 | **755** (0.6717 F1) | 95 (0.5717 F1) | **739** (0.5979 F1) | 523 (0.4638 F1) |
| `Ensemble_Raw`（無洩漏） | 2,137 (**+45** vs L3b) | 728 (+31) | 90 (-24) | 731 (+1) | 588 (**+37**) |
| `Ensemble+SemNeuralGate+FullRanker`（Non-Nested L2） | 2,144 (**+52** vs L3b) | 728 (+31) | 90 (-24) | 725 (-5) | **601** (**+50**) |

即使只看 100% 無洩漏的 `Ensemble_Raw`，相比 `L3b` 淨多答對的 `45` 題中，仍有 **`37` 題（82.2%）集中在 `StrictMixed`**。

### 9.3 Holm-Bonferroni（m = 10）與 URL-Bootstrap 配對檢定

| Model A vs Model B | `mixed_exact` Net | Raw p | Holm-10 p | URL 95% CI | `same_false_div` Net Reduced | Raw p | Holm-10 p | URL 95% CI |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `Ensemble+TextBGE_Gate+Ranker` vs `Ensemble_Raw` | -11 | 0.2145 | 0.7701 | [-6.12, +0.99] pp | +23 | 0.0206 | 0.1235 | [-8.52, -0.90] pp |
| `Ensemble+TextBGE_Gate+Ranker` vs `Track3_roberta_ce3` | **+37** | 0.000002 | **0.000018** | **[+5.12, +12.74] pp** | -50 | 0.000001 | **0.000007** | [+6.76, +14.29] pp |
| `Ensemble+TextBGE_Gate+Ranker` vs `L3b` | +4 | 0.7202 | 0.9407 | [-2.54, +4.53] pp | **+31** | 0.0062 | **0.0431** | **[-10.92, -1.91] pp** |
| `Ensemble+SemNeuralGate+FullRanker` vs `Ensemble_Raw` | +11 | 0.1925 | 0.7701 | [-0.67, +6.17] pp | +18 | 0.0385 | 0.1923 | [-6.96, -0.46] pp |
| `Track3_roberta_ce9to3` vs `Track3_roberta_ce3` | **+22** | 0.0021 | **0.0167** | **[+2.35, +8.33] pp** | -7 | 0.4704 | 0.9407 | [-1.81, +4.71] pp |

經過最嚴格的 Holm-10 多重比較校正與 URL 層級聚類 Bootstrap 後，**`Track3_roberta_ce9to3` 相比 `Track3_roberta_ce3` 的異標全對改善（`+22` 回合、`Holm-10 p = 0.0167`、URL 95% CI `[+2.35, +8.33] pp`）依然穩健成立**；而 Gate 對 `Ensemble_Raw` 誤分歧的單步減少（`Holm-10 p = 0.1235` / `0.1923`）則維持探索性結論，不在報告中過度宣稱。

---

## 十、高 ROI 無洩漏 CPU 快速實驗（Structure-Aware Routing、Soft Shrinkage Gate 與巢狀類別校準）

承接第九節診斷出的三個低成本、零 GPU 競爭的高 ROI 切入點，我們於 [structure_routing_and_shrinkage.py](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/experiments/subq_alignment/structure_routing_and_shrinkage.py) 完成全套 **100% 無洩漏巢狀 5-Fold URL CV** 實驗（所有 simplex 權重、Soft Shrinkage 參數、類別乘數皆僅在 `folds != k` 擬合後預測 `folds == k`；Dev 僅以全 Train 擬合一次且完全不觸碰 Dev 標籤）。

### 10.1 推論期可觀測結構分割與 Base-Model × 4-Slice 診斷矩陣

在完全不使用標籤的前提下，資料集的推論期結構分割如下：
- **Train (`n=3,448`)**：`TrueSingleQ = 1,122`、`RepeatSubQ = 170`、`StrictMultiQ = 2,156`
- **Dev (`n=308`)**：`TrueSingleQ = 105`、`RepeatSubQ = 0`、`StrictMultiQ = 203`
- **Eval (`n=237`)**：`TrueSingleQ = 148`、`RepeatSubQ = 0`、`StrictMultiQ = 89`

將 9 個無洩漏第一層模型拆解至 4-way 切片後（完整表見 [roi_fast_base_slice_matrix.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/subq_alignment/roi_fast_base_slice_matrix.csv)），明確解釋了為何 `Ensemble_Raw` 在非異標切片流失大量題數：
- `roberta_ce3` 在 `TrueSingleQ` 拿下 **`755/1,122`（F1 `0.6717`）**，高出 `Ensemble_Raw`（`728`）整整 **`+27` 題**。
- `l3b` 在 `RepeatSubQ` 拿下 **`114/170`（F1 `0.6389`）**，高出 `Ensemble_Raw`（`90`）整整 **`+24` 題**；反觀 `deberta_ce9to3_pair` 在 `RepeatSubQ` 僅 `62/170`（F1 `0.4067`）、整體 OOF F1 僅 `0.5210`（卻在 `Ensemble_Raw` 佔 `0.40` 權重）。

### 10.2 Global NLL vs Structure-Aware Routed Blends（嚴格巢狀 5-Fold URL CV）

使用凸 NLL Simplex（含均勻權重 L2 正則）在各外折內學習融合權重後，全 Train 學到的結構權重呈現高度直覺的互補性：
- **`Global_All7`**：`l3b=0.4046`、`roberta_ce3=0.2105`、`deberta_ce3=0.2038`、`roberta_ev_ce9to3_pair=0.0909`、`roberta_ce9to3=0.0902`（`deberta_ce9to3_pair` 與 `roberta_ce9to3_pair` 被壓為 `0.0`）。
- **`StructRouted_3Route`**：
  - `TrueSingleQ`：`roberta_ce3=0.3278` 為主力（`l3b=0.2181`, `roberta_ce9to3=0.2021`, `deberta_ce3=0.1629`, `roberta_ev_ce9to3_pair=0.0891`）。
  - `RepeatSubQ`：`l3b=0.4278` + `deberta_ce3=0.2169` 為主力。
  - `StrictMultiQ`：`l3b=0.4673` + `deberta_ce3=0.2308` + `roberta_ce3=0.1588` + `roberta_ev_ce9to3_pair=0.0859` + `roberta_ce9to3=0.0404` + `deberta_ce9to3_pair=0.0167`。

完整無洩漏計分板如下（見 [roi_fast_ablation_scoreboard.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/subq_alignment/roi_fast_ablation_scoreboard.csv)）：

| Model (100% Leak-Free Nested CV) | OOF F1 | Correct (/3,448) | TrueSingleQ (/1,122) | RepeatSubQ (/170) | StrictSame (/1,107) | StrictMixed (/1,049) | OOF `mixed_exact` (/416) | OOF `same_exact` (/480) | OOF `same_false_div` (/480) | Dev F1 | Dev `mixed` (/37) | Dev `same_false_div` (/49) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Ensemble_Raw` | 0.6026 | 2,137 | 728 | 90 | 731 | **588** | **66/416** | 253/480 | 118/480 | 0.5903 | **5/37** | 11/49 |
| `Global_All7_NLL_Nested` | 0.6204 | 2,218 | **775** | 108 | 779 | 556 | 40/416 | 292/480 | 79/480 | 0.5755 | 4/37 | 13/49 |
| `StructRouted_2Route_NLL_Nested` | 0.6199 | 2,224 | 764 | 108 | 784 | 568 | 47/416 | 285/480 | 97/480 | 0.5665 | 4/37 | 12/49 |
| `StructRouted_3Route_NLL_Nested` | **0.6242** | 2,229 | 769 | **109** | 785 | 566 | 47/416 | 293/480 | 86/480 | 0.5820 | 4/37 | 12/49 |
| `Global_All7+SoftShrink_Nested` | 0.6193 | 2,217 | 775 | 108 | 784 | 550 | 30/416 | 303/480 | 61/480 | 0.5794 | 4/37 | 11/49 |
| `Global_All7+SoftShrink+Ranker_Nested` | 0.6205 | 2,222 | 775 | 108 | 778 | 561 | 41/416 | 291/480 | 80/480 | 0.5831 | **5/37** | 12/49 |
| `Global_All7+ClassMult_Nested` | 0.6226 | **2,239** | 775 | 106 | **799** | 559 | 38/416 | 305/480 | 70/480 | 0.5908 | 3/37 | 12/49 |
| `Global_All7+SoftShrink+ClassMult_Nested` | 0.6184 | 2,228 | 771 | 107 | 797 | 553 | 30/416 | **310/480** | **58/480** | **0.5942** | 4/37 | 11/49 |

### 10.3 URL-Clustered Bootstrap 與 McNemar 檢定（[roi_fast_mcnemar_url_stats.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/subq_alignment/roi_fast_mcnemar_url_stats.csv)）

- `Global_All7_NLL_Nested` 相比 `Ensemble_Raw`：OOF Macro-F1 提升 **`+0.0177`**（5,000-URL Bootstrap 95% CI **`[+0.0042, +0.0309]`**，統計顯著）、總答對題數 **`+81` 題**（`2,137 → 2,218`）、`same_false_div` 淨減少 `39` 回合（Holm `p = 0.000888`），但 `mixed_exact` 淨減少 `26` 回合（Holm `p = 0.005171`）。
- `StructRouted_2Route_NLL_Nested` 相比 `Ensemble_Raw`：OOF Macro-F1 提升 **`+0.0173`**（95% CI **`[+0.0031, +0.0316]`**），相比 `Track3_roberta_ce3` 則同步提升 OOF F1 **`+0.0309`**（95% CI **`[+0.0143, +0.0475]`**）與 `mixed_exact` **`+29` 回合**（Holm `p = 0.000888`）。
- `Global_All7+SoftShrink_Nested` 相比 `Global_All7`：進一步減少 `18` 回合同標誤分歧（Holm `p = 0.000069`），但同時減少 `10` 回合 `mixed_exact`（Holm `p = 0.009766`），OOF F1 微降 `-0.0011`。

### 10.4 本輪關鍵科學結論（為何「不把話說滿」且指引下一輪 GPU 實驗）

1. **Non-Strict-Multi 止血大成功（+81 ~ +92 題），OOF F1 顯著突破 `0.620+`**：把 `roberta_ce3` 與 `deberta_ce3` 納入無洩漏 NLL 融合、並依推論期結構路由後，`TrueSingleQ` 立刻從 `728` 跳至 `775`（`+47`）、`RepeatSubQ` 從 `90` 跳至 `109`（`+19`）、`StrictSame` 從 `731` 跳至 `785`（`+54`），`StructRouted_3Route_NLL_Nested` 寫下目前無洩漏最高 OOF F1 **`0.6242`**（Dev `0.5820`）。
2. **Dev F1 差異的誠實診斷**：`Global_All7` Dev F1（`0.5755`）低於 `Ensemble_Raw`（`0.5903`），主因是 `deberta_ce9to3_pair` 在 Train OOF 僅 `0.5210` 卻在 Dev（`n=308`）剛好衝到 `0.5917`；然而加上巢狀類別乘數校準後，`Global_All7+ClassMult_Nested`（OOF **`0.6226`**, Dev **`0.5908`**）與 `Global_All7+SoftShrink+ClassMult_Nested`（OOF **`0.6184`**, Dev **`0.5942`**）在 **OOF 與 Dev 兩端同時超越 `Ensemble_Raw`**。
3. **後處理極限已見底（Pareto 曲線證明）**：在 [roi_fast_shrinkage_pareto.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/subq_alignment/roi_fast_shrinkage_pareto.csv) 中，無論 `SoftShrink`（`alpha_min=0.8` 達 `0.6207`）或 `HardGate`（`tau=0.4` 達 `0.6206`），只要門檻一收緊就是用 `mixed_exact` 換 `same_false_div`，代表單靠 50 維 `TextBGE_Gate`（`AUC ~0.65`）與後處理無法突破表徵瓶頸。**下一階段真正能同時拉高 F1 與 `mixed_exact` 的槓桿，回到 GPU 端改良第一層表徵與 Loss**：
   - 控制同批次採樣下的 `pair_weight ∈ {0, 0.05, 0.1, 0.2, 0.5}` 消融（解決 `deberta_ce9to3_pair` 過度分歧與 OOF `0.5210` 高變異問題）；
   - **Sibling-Aware Cross-Encoder**（將同回合其他子題直接放入 `[SEP]` 上下文讓 Encoder 顯式比較「哪一題真正被回答」）。

