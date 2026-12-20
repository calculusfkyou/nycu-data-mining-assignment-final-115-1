# P5：構念 × 測量工具（LLM 行為問卷為主要新工具）

依據：`docs/decisions/D03_method_direction.md`（使用者 12-19 同意試做）。D02 的假設（H1 承諾、H2 回應）是骨幹。

## 1. 計畫

### 1.1 目標
回答一個問題：**同一個語用構念，用不同工具量測，哪一種帶來可驗證的分類增益？**

- 構念有三個：
  - **承諾 C**：回答有沒有表明立場、給出具體內容。
  - **回應這一題 R**：回答是否針對眼前這個子問題。
  - **明確不回應的行為 N**：拒答、說不知道、反問。
- 測量工具有三種：
  - **手寫 regex / TF-IDF**：D02 的 G1、cos。
  - **reranker**：ms-marco-MiniLM 對（子問題, 每個回答句）打分，取 ev_max。
  - **LLM 行為問卷**：本地 LLM 回答 16 個描述可觀察行為的是非題，特徵值 = logit(Yes) − logit(No)。
- 分類器一律是 LR，特徵各自有名稱，可以直接解讀。SG-UniBuc 只拿來比較和做錯誤分析，**不和我們的特徵堆疊**。

### 1.2 模型選擇（分析結果）

候選模型都放在實驗室公用快取 `/mnt/NAS2/public/hub`，只讀取，不修改。釋出日期由主 agent 查 HuggingFace API 的 `createdAt` 欄位。CLARITY 資料集在 arXiv 上的公開時間是 2024-09（2409.13879）。

| 模型 | 大小（bf16） | HF 建立日 | 授權 | 污染風險 | 評估 |
|------|------------|-----------|------|---------|------|
| **Qwen2.5-7B-Instruct** | 15GB | 2024-09-16 | Apache-2.0 | 低（建立日和 CLARITY 公開時間差不多，預訓練資料應該更早截止） | **主模型候選**：指令遵循能力強，不需要另外同意授權 |
| **Llama-3.1-8B-Instruct** | 15GB | 2024-07-18 | Llama 3.1（gated） | 最低（早於 CLARITY） | **對照（使用者已同意）**。YNU-HPCC 的 CoT 蒸餾中，Llama-3.1-8B 是表現最好的小模型（T7 README：0.718） |
| gemma-3-12b-it | 23GB | 2025-03 | Gemma（gated） | 高（晚於 CLARITY） | 備選：模型較大，可能更強，但污染風險高，成本約 1.6 倍 |
| phi-4（14B） | 28GB | 2024-12 | MIT | 中高 | 備選 |
| Mistral-7B-Instruct-v0.3 | 14GB | 2024-05 | Apache-2.0 | 最低 | 年代較舊，預期較弱，不採用 |
| Qwen3-8B | — | 2025-04 | Apache-2.0 | 高 | **公用快取中的權重檔壞掉**（只有 4KB 的斷連結），而且有 thinking 模式，不採用 |
| Qwen3-32B / Llama-3.3-70B | 62GB / 132GB | — | — | — | 放不進 48GB 的 GPU，又沒有量化套件，不可行 |

- **決定方式**：先導試跑兩個模型都跑。全量要用哪一個當主模型，**只看 train 上的先導指標**（第 2 節的條件 3、4），在看任何 OOF 分類結果之前就決定。
- **文獻參考（不同任務，只當方向）**：W9 中，本地大模型直接做 zero-shot 三分類只有 0.34–0.53。所以我們只問局部的行為題，不讓 LLM 直接下分類判斷。

### 1.3 做法
1. **概念題凍結**：題目放在 `configs/p5_concepts.yaml`，存 sha256。共 6 組：
   - R 6 題、C 6 題、N 4 題：我們的方法。
   - X 8 題：無關對照題。
   - T 9 題：taxonomy 探針，只當 baseline。
   - direct-3 / direct-9：同一個 LLM 直接分類，只當 baseline。
2. **先導試跑**（`src/pcq/pilot.py`，GPU 1 張）：
   - 資料：300 列 train，5 個 fold 各抽 60 列，random_state=0。
   - 推論設定：
     - 只做 zero-shot，不給範例；
     - 共用前綴的 KV cache；
     - 回答截在 1536 token，完整提問截在 384 token。
   - 同時抽出 hidden state 的 mean-pool，作為黑箱上限的參考。
   - 對照組：其中 100 列把回答換成**別的 URL** 的回答，重算 R 組題目。
   - 污染探針：取 100 列 train（只取回合裡只有一個子問題的列），給模型完整提問和回答，請它寫出標註者改寫的子問題，計算和 `question` 欄位的完全相同率和 ROUGE-L。Llama 的建立日早於 CLARITY 公開，當作「沒看過」的參考；Qwen 明顯高於 Llama 才算可疑。**完全不使用 Dev。**
3. **通過先導條件後跑全量**：3448 列 train、308 列 Dev、237 列 Eval，產生概念分數。Dev 和 Eval 的分數先存起來，**不評估**。
4. **reranker 全量**：MiniLM 對全部（子問題, 句子）配對打分，用 CPU 或 GPU 跑。
5. **ablation 與檢定**（`src/pcq/ablation.py`，CPU）：
   - 在 URL 5-fold 上算 OOF。
   - Set A：TF-IDF + 長度。
   - Set B：在每個 fold 內，用 ANOVA-F 從 A∪C 選 top-k，k 用 inner CV 決定。
   - Set C：照構念 × 工具分格。
   - 顯著性：URL-cluster paired bootstrap 2000 次，做 Holm 校正。
   - 特徵重要度：每組的 permutation importance，附 CI。
6. **改寫標籤檢查**：用 `restate.py` 的規則檢查每個概念，規則是：
   - 事先登記每個概念預期對應的類別；
   - 單變量 AUC ≥ 0.85，或分數最高 5% 的樣本中某一類佔 ≥ 0.8，就視為只是在改寫標籤。
7. **Dev 只評估一次**：嚴格計分和寬鬆計分（兩種寫法）都報告。**Eval 留到最後**才評估。

### 1.4 假設與未知
- **logit(Yes) − logit(No) 的計算**：要合併大小寫和前導空白的 token 變體。做法是取每組變體的 logsumexp，在程式裡用 assert 檢查變體的 token id 存在。
- **截斷長度**：1536 token 涵蓋 train 約 95% 的回答（推測，試跑時要量）。截斷與否另外記成一個特徵。
- **題目是英文**：資料本身是英文，題目也用英文。
- **T 組定義**：T 組的 9 個類別定義依 T1 的 taxonomy 改寫成一句話。這只當 baseline 用，題目文字會在報告附錄全文列出。
- **公用快取**：只讀取，載入時用 `local_files_only=True` 和 `HF_HUB_OFFLINE=1`，記錄 snapshot hash；我們自己的 HF 快取仍放在 `model/hf`。是否符合實驗室規定，由使用者確認。

### 1.5 風險與備案
| 風險 | 備案 |
|------|------|
| LLM 概念分數退化（幾乎全是 Yes 或全是 No）或沒有鑑別力 | 先導試跑沒通過，LLM 工具就降到附錄；主方法只剩 regex 和 reranker，2×2 架構不變 |
| GPU 被別人佔用 | 每次開跑前檢查；全量推論分段執行，可以斷點續跑 |
| 全量推論太慢 | 外推超過 3 小時就減少題目，或只跑一個模型 |
| 增益不顯著 | 照實回報負面結果；報告的主要宣稱放在「哪個工具量得到構念」的分析 |

### 1.6 預估資源
| 項目 | 估計 |
|------|------|
| GPU：先導試跑 | 兩個模型合計約 15–40 分鐘 |
| GPU：全量 | 每個模型約 1.5–2.5 小時 |
| CPU：ablation 和 bootstrap | 約 2–3 小時 |
| 磁碟：概念分數和 hidden state | < 1GB |
| 磁碟：模型 | 不複製，讀公用快取 |

### 1.7 時程
| 日期 | 工作 |
|------|------|
| 12-19 | 計畫、先導試跑 |
| 12-20 | 全量推論、reranker |
| 12-21 ~ 12-22 | ablation、檢定、效度檢查、Reviewer |
| 12-23 | Dev 評估一次、錯誤分析 |
| 12-24 | 收尾 |

### 1.8 程式與分支
- 程式放在 `src/pcq/`，設定放在 `configs/`。
- 同步到 repo 時開新分支 `exp/p5-construct-tool`。push 前先問使用者。

## 2. 驗收標準

**先導試跑通過條件**（只用 train，全部都要成立，才進全量）：
1. **吞吐量**：外推全量（3993 列）≤ 3 GPU 小時。
2. **不退化**：至少 80% 的 R/C/N 題目，回答 Yes 的比例在 5–95% 之間，而且 logit 差的標準差 > 1。
3. **鑑別力**：R/C/N 中至少 6 題，對目標類別的 AUC ≥ 0.60。目標類別是 CR vs 其他，或 CNR vs 其他；方向依事先登記。而且 bootstrap 95% CI 下界 > 0.5。
4. **效度**：
   - N1/N2/N3/C2/C3 中至少 3 題，和對應 regex 特徵的 Spearman ρ ≥ 0.3。
   - R1 在換成別的 URL 回答之後，對 CR 的 AUC ≤ 0.55，或比原本低至少 0.10。
5. **不是改寫標籤**：R/C/N 每一題都通過 restate 規則。
6. **污染**：子問題改寫的完全相同率 < 2%，而且 Qwen 的 ROUGE-L 減 Llama 的 ROUGE-L < 0.05。

**主要結果**（全量 OOF，URL-cluster bootstrap，Holm 校正）：

| 編號 | 比較 | 門檻 |
|------|------|------|
| P1 | A+G1+cos+ev_max − A+G1+cos | Holm p < 0.05 |
| P2 | A+G1+cos+LLM(R,C,N) − A+G1+cos | Holm p < 0.05 |
| P3 | A+LLM(R,C,N) − A+LLM(X) | 95% CI 下界 > 0 |
| P4 | 同一構念下，LLM 工具 − regex 工具 | 95% CI 下界 > 0 |

每一列都獨立判定通過或不通過，負面結果照實寫。

**可重現性**：`python -m src.pcq.pilot --config configs/p5_pilot.yaml` 可以從頭跑完，不需要人工介入。

## 3. Checklist
- [x] P5 計畫寫好
- [x] 概念題 yaml 凍結，記錄 sha256：`9d6e451a6689d4b5…`（存在每個 run 的 meta.json）
- [x] 先導試跑程式完成，5 列的 smoke test 通過。self-check：33 個概念，cached 和 full forward 的相關 0.9999，最大差 0.62（bf16 誤差；第一次單一概念差 0.25 觸發 assert，查證後改成以相關係數判斷）
- [x] 開跑前檢查 GPU。GPU 0 沒有任何 process，48.5GB 可用；腳本在每個模型開跑前會再檢查一次（log：`runs/logs/p5_pilot_20261219_0657.log`）
- [x] 先導試跑：Qwen2.5-7B（`runs/20261219_p5_pilot_qwen25_7b/`）
- [x] 先導試跑：Llama-3.1-8B（`runs/20261219_p5_pilot_llama31_8b/`）
- [x] 先導驗收條件 1–6 逐條核對：兩個模型都沒有全部通過（見第 4 節）。使用者在 D05 決定用 Llama
- [x] 使用者確認後跑全量推論：即第 5 節的 E1，`runs/20261219_p5_concepts_llama31_8b/`
- [ ] ~~reranker 全量推論~~：沒有做。D05 改了方向，不再需要
- [x] ablation 和檢定：被 D05 的 S2 和 P5_cpoe 的 C2 取代（`runs/20261219_enc_d0/s2_stack.json`、`runs/20261220_cpoe/cpoe.json`）
- [x] Reviewer：由 P5_cpoe 的 C3 執行，涵蓋 `cpoe.py`、`train.py`、`infer.py`、`regex_feats.py`、`stack.boot`；**S2 的 `stack.py` 主流程沒有逐行審查**
- [x] Dev 評估一次：由 P5_cpoe 的 C5 執行
- [x] 結果與 Review：見第 4、5 節，以及 `P5_cpoe.md` 第 4 節

## 4. 結果與 Review

### 4.1 先導試跑（12-19；`python -m src.pcq.pilot_eval --runs ...`；逐題結果在各 run 的 `concept_checks.csv`）

| 條件 | Qwen2.5-7B | Llama-3.1-8B |
|------|-----------|--------------|
| 1. 吞吐量 ≤ 3 小時 | ✅ 0.77 小時 | ✅ 0.71 小時 |
| 2. 不退化 ≥ 80% | ✅ 81% | ✅ 100% |
| 3. 鑑別題數 ≥ 6 | ✅ 13 題 | ✅ 10 題 |
| 4. 效度：regex 對應題 ρ ≥ 0.3 的題數 ≥ 3，且換掉回答後 R1 的 AUC 降到 0.55 以下 | ❌ ρ 只有 1 題達標（C3）；R1 從 0.761 降到 0.495 ✅ | ✅ 3 題（C2、C3、N2）；R1 從 0.762 降到 0.492 |
| 5. 沒有任何題目被標記為改寫標籤 | ❌ N2 被標記（AUC 0.879，對應 Claims ignorance） | ❌ C1（0.850）、N1（0.882）被標記 |
| 6. 污染：完全相同率 < 2%，且 Qwen − Llama 的 ROUGE-L 差 < 0.05 | ❌ 完全相同率 14%；ROUGE-L 差 −0.056 ✅ | ❌ 完全相同率 32% |

### 4.2 條件 6 的探針設計有缺陷（主 agent 查證）
- 抽到的單一子問題列中，有 52% 的 gold 子問題**原文就出現在記者的提問裡**。模型照抄就會完全相同，所以完全相同率主要反映「照抄」，不是記憶。
- 只看 gold 不在提問原文中的列：
  - Llama（早於 CLARITY 釋出，不可能背過）的完全相同率是 12.5%；
  - Qwen 是 4.2%，ROUGE-L 0.495 vs 0.515。
- 結論：沒有證據顯示 Qwen 比 Llama 更記得這份資料，是「< 2%」這個門檻設錯了。這是計畫本身的錯誤，必須揭露。

### 4.3 其他觀察（描述性）
- 換掉回答之後，R1 的 AUC 從約 0.76 掉到約 0.49。這代表 LLM 真的有讀回答內容，不是只看問題。
- 單題就能讓目標類別達到 AUC 0.80 以上的題目：Qwen 有 N1、N4；Llama 有 N1。這些題目的鑑別力和 T 組 taxonomy 探針（0.72–0.80）相當。
- direct-9 和 direct-3 的準確率（不是 macro-F1）：Qwen 0.61 / 0.64，Llama 0.60 / 0.62。
- 被截斷的列佔 1.3%。


---

## 5. D05 修訂：自訓 encoder + 自訂特徵（12-19，使用者確認）

依據：`docs/decisions/D05_method_direction.md`（含使用者決定）。這一節取代第 1 節的主實驗。先導試跑和概念題 v1 沿用。

### 5.1 計畫
**做法**
- **E1**：用 Llama-3.1-8B 對 train/dev/eval 全部列計算概念分數（`src/pcq/infer.py`）。程式只讀輸入文字，不讀標籤。
  - eval 的 237 列要改用「去掉發言者前綴」的文字重算，和 SG 的輸入一致。
- **S0**：D0 只跑 fold 1（`src/enc/train.py`）。
  - 骨幹是 deberta-v3-large，從 `model/pretrained/` 載入；配方和 SG 相同，只有以下差異：
    - 每個 fold 開跑前固定 seed；
    - 至少訓練 8 個 epoch；
    - 每個 epoch 都存 val 機率。
- **S1**：D0 補完 fold 2–5，用同一個 `--name`，最後組合出 OOF/dev/eval 的機率。
- **S2**（只用 CPU）：在 D0 的 OOF logit 上做巢狀 URL CV。
  - Set A：只用 D0 logit；
  - Set B：D0 logit + 在 fold 內選出的 top-k 特徵；
  - Set C：D0 logit + G1/G2（TF-IDF 在 fold 內 fit，`src/pcq/regex_feats.py`）+ 概念 R/C/N 16 題。
  - 另外計算 permutation 重要度。
- **S3**：只有 S2 通過才跑 D1（late concat）。
- **備案**：DeBERTa 在 S0 失敗時改用 R1，但**跑之前要先和使用者確認設定**。

**假設與未知**
- S0 的停損判準：D05 原本寫用「fold-1 訓練集內切出的 inner val」。實作時改成用 fold-1 val 做判斷，理由有兩個：
  1. 要切 inner val，就必須少用 10% 的訓練資料，和 SG 的比較會不公平；
  2. D05 已經禁止依結果改配方，所以 fold-1 val 只用在「繼續或停下」，不會產生分岔路徑。

  這是和 D05 不同的地方，必須揭露。
- DeBERTa 的速度和穩定性要到 S0 才會知道。

**資源**
- GPU：E1 0.7 小時、S0 約 1.5 小時、S1 約 5–7 小時、S3（如果跑）約 6–8 小時。
- 磁碟：checkpoint 每個 fold 約 1.7GB。

### 5.2 驗收標準
1. E1：三個 split 都完成，沒有 NaN；和先導試跑重疊的 300 列，每一題分數的相關係數 ≥ 0.98（同模型、同 prompt）。
2. S0：
   - 沒有塌縮：三個類別的預測比例都 ≥ 5%，CNR recall > 0；
   - fold-1 F1 ≥ 0.60；
   - 實測速度換算成 5-fold 時間 ≤ 8 小時。

   沒通過就停下，回報使用者。
3. S1：5 個 fold 都完成，OOF 沒有缺漏；每個 fold 至少有 8 個 epoch 的 val 機率。
4. S2：
   - 報告 Set A/B/C 的 macro-F1，並附 URL 分群 bootstrap CI；
   - 跑 D1 的門檻：Set C − Set A 的 Δ ≥ +0.01，而且 CI 下界 > 0。
5. H-C：挑戰者 − SG 的 CI（SE 用 √(SE_boot² + 2·0.007²) 計算）。用「val 挑 epoch」和「固定 E=8」兩種口徑分別報告。
6. Dev 只評估一次；Eval 留到最後。

### 5.3 Checklist
- [x] D05 裁決，使用者確認（12-19）
- [x] deberta-v3-large 複製到 `model/pretrained/`（SOURCE.md 記錄 sha256）；tokenizer 已可載入
- [x] regex 特徵移到 `src/pcq/regex_feats.py`，用 assert 確認和 D02 的暫存結果一致
- [x] E1 smoke 測試（每個 split 跑 5 列）
- [x] E1 全量（log：`runs/logs/p5_e1_llama_20261219_1029.log`，輸出：`runs/20261219_p5_concepts_llama31_8b/`）。3 個 split 都沒有 NaN；和先導重疊的 300 列，每題相關都是 1.0000，最大差 0.00；截斷比例 train 1.5% / dev 0.3% / eval 0.8%。**eval 是用還沒去掉前綴的文字算的，要重算**
- [x] E1 eval 用去掉前綴的文字重算（237 列，沒有 NaN；和舊版每題相關的中位數 0.966；舊版保留在 `eval_unstripped_prefix/`）
- [x] D0 smoke 測試。第一次失敗：前 64 列裡沒有 fold 1 的資料，val 是空的（smoke 設定的問題），已加上 assert。改跑 fold 2、2 個 epoch 後通過：輸出形狀正確；最終預測和最佳 epoch（epoch 1）的機率最大差 0.004（bf16 誤差），argmax 100% 一致
- [x] S0 通過（log：`runs/logs/enc_d0_s0_20261219_1545.log`，輸出：`runs/20261219_enc_d0/fold1*`）
  - 預測比例：29.5% / 62.4% / 8.1%
  - CNR recall：0.519
  - fold-1 F1：0.6805
  - 跑了 12 個 epoch，1.43 小時；推估 5-fold 約 7.2 小時
  - 描述用：同一個 fold 上 SG 是 0.675
- [x] ~~S1 第一次啟動~~（已停止）：17:13 啟動後，發現 GPU 0 上有其他使用者（實驗室其他成員）的 Blender 程序；GPU 1 上有 實驗室其他成員的遠端桌面程序。依規範立即停止（還沒寫出任何輸出），等使用者決定。19:45 GPU 0 空出來後重新啟動 S1（pid 3661484，log：`runs/logs/enc_d0_s1_20261219_1945.log`）
- [x] S1：12-19 19:45 到 12-20 01:11，在 GPU 0 上執行；19:59 起和實驗室其他成員的 Blender 共用 GPU 0（使用者同意）。log 在 `runs/logs/enc_d0_s1_20261219_1945.log`，輸出在 `runs/20261219_enc_d0_task1_kfold/`。
  - 各 fold 的 F1：.681 / .665 / .646 / .689 / .685
  - **D0 OOF 0.6738**（用 val 選 epoch）；固定 E=8 時是 0.6626；SG 是 0.6645
  - D0 − SG = +0.009；只用 bootstrap 的 CI 是 [−0.009, +0.028]；把 SE 放大後的 CI 是 [−0.018, +0.036]（H-B，描述性）
- [x] S2（`python -m src.enc.stack`，輸出 `runs/20261219_enc_d0/s2_stack.json`）
  - 分數：Set A（D0 logit + LR）0.638、B 0.6628、C 0.6585；D0 直接取 argmax 是 0.6738
  - C − A = +0.0204，CI [−0.0007, +0.0399]
  - B − A = +0.0248，CI [+0.007, +0.041]
  - **D1 門檻沒過**（CI 下界 −0.0007 沒有大於 0）→ 依事先登記，**不跑 D1**
  - 特徵重要度（Set C 整組打亂後的 F1 掉幅 / 翻轉率）：LLM_R .041/.16、LLM_N .041/.09、G1 .018/.10、G2 .010/.08、LLM_C .004/.05
- [x] H-C（挑戰者是 D0 + Set C 疊加層，用 val 選 epoch 的口徑）：C − SG = −0.006，SE 放大後的 CI 是 [−0.035, +0.022] → 沒有達到非劣（下界要 > −0.02），也沒有超越
- [ ] ~~H-C 固定 E=8 口徑~~：沒有做。D06/D07 已經放棄 S2 疊加路線，改用 CPoE（CPoE 在 D0 E8 上的結果見 `P5_cpoe.md`）
- [x] Reviewer：由 P5_cpoe 的 C3 執行（見上）


## 6. P5 結案（12-20）
P5 的方法路線演變：
- D04：重新設計特徵；
- D05：DeBERTa 加上特徵疊加，S2 沒過門檻；
- D06：特徵和 encoder 冗餘，但這個結論後來被推翻；
- D07：CPoE，驗收 A1–A5 通過，Dev 不顯著。

最終方法和結果見 `docs/plans/P5_cpoe.md`。

沒做的事項：
- reranker；
- H-C 的 E=8 口徑；
- D1；
- M1 CORE（P5_cpoe 的 C4）；
- S2 `stack.py` 主流程的逐行審查。
