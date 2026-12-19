# 參考文獻紀錄

每篇讀過的文獻都記在這裡，給報告的 Related Work 和 References 使用。

**閱讀程度**的寫法：
- 全文：整篇讀過。
- 摘要：只讀了摘要或頁面簡介。
- 經 agent：由 Researcher agent 讀過並摘要，主 agent 只核對過它確實存在。

**核對**欄位：主 agent 是否確認過文獻真的存在（例如開過連結、本地有檔案）。

## 1. 本任務與已重現系統

| # | 文獻 | 來源 | 閱讀程度 | 核對 | 重點 | 我們怎麼用 |
|---|------|------|---------|------|------|-----------|
| R1 | Amal et al. (2026). *AI@UMS at SemEval-2026 Task 6: Handling Long Question-Answer Pairs with Sliding-Window Models for Clarity and Evasion Analysis.* SemEval-2026, pp. 3544–3548. | `refs/paper/2026.semeval-1.437.pdf` | 全文 | 本地檔案 | 方法是 RoBERTa-base 滑窗，搭配 focal loss 和 class weight | P2 重現，strong baseline |
| R2 | Stefan & Nisioi (2026). *SG-UniBuc-NLP at SemEval-2026 Task 6.* arXiv:2604.26375 | `refs/paper2/`；github.com/gabriel-stefan/political-evasion-detection | 全文 | 本地檔案 | 方法是 RoBERTa-large 滑窗加 max-pooling，Task 1 和 Task 2 共用 encoder（multi-task），再用 7-fold ensemble | P2b 重現，最強 baseline |
| R3 | CSE-UOI（SemEval-2026 Task 6 參賽系統） | `third_party/CSE-UOI/`（只有 repo，沒有論文 PDF） | 讀過 repo | 本地檔案 | 方法是兩個付費 LLM（Grok + Gemini）做 self-consistency 投票，再加 DCG 後處理 | 只當 LLM 參考分數 |
| R4 | Al Nuaimi et al. (2025). FinNLP 2025 | `refs/paper/2025.finnlp-2.12.pdf` | 全文 | 本地檔案 | 見 `docs/01_paper_notes.md` §C | Related work |
| R5 | SemEval-2026 Task 6 CLARITY 任務頁 | `refs/task_page/index.html` | 全文 | 本地檔案 | 任務定義、資料、評估方式 | Task & Data |

## 2. 網路文獻（D03 調查，12-18）

### 2a. 相關方法（Researcher 2，12-18）

閱讀程度欄的「經 agent」表示由 Researcher 2 閱讀；「摘要」或「全文 HTML」指它實際讀到的範圍。
**核對**欄的「✔ arXiv」表示主 agent 已從 arXiv 頁面確認標題和作者相符，「✘」表示尚未核對。

#### 間接回答與問題可回答性

| # | 文獻 | URL | 閱讀程度 | 核對 | 重點 |
|---|------|-----|---------|------|------|
| W1 | Louis, Roth, Radlinski (2020). "I'd rather just go to bed": Understanding Indirect Answers. EMNLP 2020 | arxiv.org/abs/2010.03450 | 經 agent：摘要 | ✔ arXiv | 推出 Circa 資料集，共 34K 筆是非問題的間接回答。BERT 在 4 類上的準確率為 82–88% |
| W2 | Sanagavarapu et al. (2022). Disentangling Indirect Answers to Yes-No Questions in Real Conversations. NAACL 2022 | aclanthology.org/2022.naacl-main.345 | 經 agent：搜尋摘要 | ✘ ACL 連不上 | 真實對話中最佳 F1 只有 0.46；用合成語料訓練無法遷移到真實對話 |
| W3 | Wang, Rashid, Blanco (2024). Interpreting Answers to Yes-No Questions in Dialogues from Multiple Domains | arxiv.org/abs/2404.16262 | 經 agent：全文 HTML | ✔ arXiv | 以遠端監督搭配 blended training；用 McNemar 檢定顯著性；few-shot 的 LLM 贏不過微調模型 |
| W4 | Ruis et al. (2023). The Goldilocks of Pragmatic Understanding. NeurIPS 2023 | arxiv.org/abs/2210.14986 | 經 agent：摘要 | ✔ arXiv | 多數 LLM 在 implicature（言外之意）判斷上接近隨機；經 instruction tuning 的模型較好 |
| W5 | Rajpurkar, Jia, Liang (2018). Know What You Don't Know: Unanswerable Questions for SQuAD. ACL 2018 | arxiv.org/abs/1806.03822 | 經 agent：摘要 | ✔ arXiv | 推出 SQuAD 2.0，加入無法回答的問題 |

#### Evasion 偵測（CLARITY 以外，及 SemEval-2026 Task 6 參賽系統）

| # | 文獻 | URL | 閱讀程度 | 核對 | 重點 |
|---|------|-----|---------|------|------|
| W6 | Ferracane, Durrett, Li, Erk (2021). Did they answer? Subjective acts and intents in conversational discourse. NAACL 2021 | arxiv.org/abs/2104.04470 | 經 agent：全文 HTML | ✔ arXiv | 國會聽證資料，標籤為 act × intent；53.5% 的樣本標註者意見分歧；加入標註者特徵後 macro-F1 從 57.6 提升到 60.5 |
| W7 | Ma, Lin, Yang (2026). EvasionBench: Detecting Managerial Evasion in Earnings Call Q&A | arxiv.org/abs/2601.09142 | 經 agent：摘要 | ✔ arXiv | 財報電話會議，3 級標籤，用 LLM 共識標註；以 Qwen3-4B 微調的 Eva-4B 得 84.9 |
| W8 | AlNuaimi et al. (2025). Evasive Answers in Financial Q&A: Earnings Calls vs. FOMC Press Conferences. NeurIPS 2025 GenAI in Finance Workshop | neurips.cc/virtual/2025/132563 | 經 agent：摘要 | ✘ | 輕量特徵：hedge、冗長度、時態轉換、問答對齊。和 R4 是同一組作者 |
| W9 | Sage & Greco (2026). KCLarity at SemEval-2026 Task 6: Encoder and Zero-Shot Approaches | arxiv.org/abs/2603.06552 | 經 agent：全文 HTML | ✔ arXiv | 「直接預測」0.658 vs「先預測 evasion」0.661，兩者相同；加 class weight 反而變差；本地 LLM zero-shot 很差（Qwen3-32B 0.34、Llama-3.3-70B 0.53） |
| W10 | Thomas et al. (2026). SemEval-2026 Task 6: CLARITY – Unmasking Political Question Evasions（overview） | arxiv.org/abs/2603.14027 | 經 agent：全文 HTML | ✔ arXiv | 階層分解穩定優於扁平分類；微調 encoder 落在 0.76–0.81；把 CoT 蒸餾到 4–14B 模型具競爭力；TeleAI 0.89 |
| W11 | Syed & Pedersen (2026). Duluth at SemEval-2026 Task 6: DeBERTa with LLM-Augmented Data | arxiv.org/abs/2604.20168 | 經 agent：全文 HTML | ✔ arXiv | DeBERTa 搭配 LLM 合成資料；68% 的錯誤是 Ambivalent 和 Clear Reply 互相混淆；TF-IDF+LR 0.45 |

#### LLM 產生可解釋特徵，再接簡單分類器

| # | 文獻 | URL | 閱讀程度 | 核對 | 重點 |
|---|------|-----|---------|------|------|
| W12 | Ludan et al. (2023). Interpretable-by-Design Text Understanding with Iteratively Generated Concept Bottleneck (TBM) | arxiv.org/abs/2310.19660 | 經 agent：摘要 | ✔ arXiv | LLM 先發現概念、再為每筆資料打概念分數，最後接線性層；表現約和微調 DeBERTa 相當 |
| W13 | Benara et al. (2024). Crafting Interpretable Embeddings by Asking LLMs Questions (QA-Emb). NeurIPS 2024 | arxiv.org/abs/2405.16714 | 經 agent：摘要 | ✔ arXiv | 每一維特徵 = LLM 對一個是非問題的回答 |
| W14 | Sun et al. (2025). Concept Bottleneck Large Language Models. ICLR 2025 | arxiv.org/abs/2412.07992 | 經 agent：摘要 | ✔ arXiv | 用句向量自動為概念打分 |
| W15 | Singh et al. (2023). Augmenting Interpretable Models with LLMs during Training. Nature Communications | arxiv.org/abs/2209.11799 | 經 agent：搜尋摘要 | ✔ arXiv | 只在訓練時使用 LLM |
| W16 | Wan et al. (2024). TnT-LLM: Text Mining at Scale with LLMs | arxiv.org/abs/2403.12173 | 經 agent：摘要 | ✔ arXiv | LLM 建立 taxonomy 並標註資料，再訓練輕量分類器 |

#### 蒸餾

| # | 文獻 | URL | 閱讀程度 | 核對 | 重點 |
|---|------|-----|---------|------|------|
| W17 | Hsieh et al. (2023). Distilling Step-by-Step! Findings of ACL 2023 | arxiv.org/abs/2305.02301 | 經 agent：摘要 | ✔ arXiv | 用 rationale 當 multi-task 監督；770M 的 T5 贏過 540B 的 PaLM |
| W18 | Wang et al. (2023). SCOTT: Self-Consistent Chain-of-Thought Distillation. ACL 2023 | arxiv.org/abs/2305.01879 | 經 agent：摘要 | ✔ arXiv | 讓蒸餾出的 rationale 更忠實 |

#### 標註分歧

| # | 文獻 | URL | 閱讀程度 | 核對 | 重點 |
|---|------|-----|---------|------|------|
| W19 | Uma et al. (2021). Learning from Disagreement: A Survey. JAIR 72 | jair.org/index.php/jair/article/view/12752 | 經 agent：摘要 | ✘ | 綜述：利用 soft label 和 gold + soft 混合訓練 |
| W20 | Fornaciari et al. (2021). Beyond Black & White: Soft-Label Multi-Task Learning. NAACL 2021 | aclanthology.org/2021.naacl-main.204 | 經 agent：搜尋摘要 | ✘ ACL 連不上 | 以 soft label 作為輔助任務 |

#### 問答與回應關係

| # | 文獻 | URL | 閱讀程度 | 核對 | 重點 |
|---|------|-----|---------|------|------|
| W21 | Yin, Hay, Roth (2019). Benchmarking Zero-shot Text Classification: Entailment Approach. EMNLP 2019 | arxiv.org/abs/1909.00161 | 經 agent：摘要 | ✔ arXiv | 把分類改寫成 NLI（是否蘊含） |
| W22 | Ko et al. (2023). Discourse Analysis via Questions and Answers (QUD parsing). Findings of ACL 2023 | arxiv.org/abs/2210.05905 | 經 agent：摘要 | ✔ arXiv | 用 QUD（討論中的問題）建模句子間的回應關係 |

### 2b. CLARITY 任務與 SemEval-2026 Task 6 系統論文（Researcher 1，12-18）

**欄位說明**
- **閱讀程度**：「經 agent」表示由 Researcher 1 閱讀，後面註明它讀到全文或只讀到 README。
- **核對**：「✔ arXiv」表示主 agent 已確認 arXiv 頁面的標題和作者；「✔ README」表示主 agent 已抓取 README 並核對數字；「✘」表示尚未核對。

| # | 文獻 | URL | 閱讀程度 | 核對 | 重點 |
|---|------|-----|---------|------|------|
| T1 | Thomas et al. (2024). "I Never Said That": A dataset, taxonomy and baselines on response clarity classification. Findings of EMNLP 2024 | arxiv.org/abs/2409.13879 | 經 agent：全文（含附錄） | ✔ arXiv | CLARITY 資料集原始論文（見下方說明） |
| T2 | Thomas et al. (2026). SemEval-2026 Task 6 overview | arxiv.org/abs/2603.14027 | 經 agent：全文；主 agent 抽查 §3–4 | ✔ arXiv | 124 隊參加，30 篇系統論文（見下方說明） |
| T3 | Tzouvaras, Skianis, Voulodimos (2026). CSE-UOI at SemEval-2026 Task 6: Two-Stage Heterogeneous Ensemble with Deliberative Complexity Gating | arxiv.org/abs/2603.12453 | 經 agent：全文 HTML | ✔ arXiv | 即 R3 的論文本身（見下方說明） |
| T4 | Turk, Miquet-Westphal, Kosseim (2026). CLaC at SemEval-2026 Task 6 | arxiv.org/abs/2605.02170 | 經 agent：全文 HTML | ✔ arXiv | 部分凍結 encoder 和 LLM 多數決（見下方說明） |
| T5 | Tran Tan & Dinh Thien (2026). ttda704 at SemEval-2026 Task 6: Structured CoT Prompting | arxiv.org/abs/2606.15770 | 經 agent：全文 HTML | ✔ arXiv | 結構化 CoT 提示（見下方說明） |
| T6 | Kawada (2026). AsymVerify at SemEval-2026 Task 6: Asymmetric Confidence-Gated Verification | arxiv.org/abs/2607.20439 | 經 agent：全文 HTML | ✔ arXiv | 依信心值觸發的不對稱驗證（見下方說明） |
| T7 | YNU-HPCC (2026). Hierarchical Taxonomy Prompting and CoT Distillation. ACL 2026.semeval-1.45 | github.com/wencanning/SemEval2026-Task6 | 經 agent：只讀 README | ✔ README（數字已核對） | CoT 蒸餾到小型 LLM（見下方說明） |
| — | TeleAI（第 1 名，semeval-1.206）、B&B（1.384）、SilkPeak（1.253）、PFW（1.197） | aclanthology.org | 沒讀到 | — | ACL Anthology 連線逾時，只有 overview 中的描述 |

**T1：CLARITY 原始論文**
- 先預測 evasion、再對應到 clarity，通常比直接預測好：
  - ChatGPT：0.41 → 0.48
  - DeBERTa：0.44 → 0.54
  - Llama-70B LoRA：0.68 → 0.68（幾乎沒差）
- Encoder 只用沒被截斷的樣本訓練；large 版本塌縮成只輸出單一類別。
- 多問題的樣本比單一問題最多低 0.16 F1。人類標註者在兩者上只差 0.03。

**T2：SemEval-2026 Task 6 overview**
- 結果：
  - Task 1 中位數約 0.72。
  - 微調 encoder 大約落在 0.76–0.81。
  - 階層分解是最一致的致勝因素。
  - 把 CoT 蒸餾到 4–14B 的模型具有競爭力。
- 主 agent 已讀原文確認：eval 共 237 筆，每筆 2 位標註者。
- 評分方式：原文寫 "Any of the annotators' label is considered correct"。這句適用於 Task 1 還是只適用於 Task 2，原文沒有寫清楚。

**T3：CSE-UOI 論文**
- DCG 觸發的樣本中，約 81% 的正確答案是 Ambivalent。
- 用 7 個 agent 辯論，結果反而變差。

**T4：CLaC**
- Encoder 只解凍最上面 25% 的層，比全量微調好很多：59.1 vs 41.2。
- Encoder ensemble 在 dev 得 0.705；LLM 27-shot 多數決在 test 得 0.80。

**T5：ttda704**
- 分析順序是「直接性 → 主題一致性 → 結論」。
- 用 QLoRA 微調 Qwen3-32B，結果只有 0.565。

**T6：AsymVerify**
- 信心值 < 0.95 時觸發驗證，雙向進行：CR 或 CNR 降級為 Ambivalent，或 Ambivalent 升級為 CR。
- 用 GLM-4.7 在 dev 上，分數從 55.9 提升到 73.0。
- 錯誤組成：Ambivalent 判成 CR 佔 55%，CR 判成 Ambivalent 佔 29%，CR 和 CNR 互混只佔 3%。

**T7：YNU-HPCC（README 結果表）**
- Llama-3.1-8B：只做 SFT 是 0.530，加上 DeepSeek 的 CoT 蒸餾是 0.718。
- Qwen3-14B：只做 SFT 是 0.668，加上 CoT 蒸餾是 0.716。
- Qwen3-4B 加上 CoT 蒸餾是 0.704。
- README 沒有註明這是哪一個切分的結果。
