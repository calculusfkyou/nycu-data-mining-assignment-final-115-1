# CLARITY 簡報素材包（Presentation Kit）

> 8 頁 16:9 簡報腳本 ＋ 30 秒 / 1 分鐘口語講稿 ＋ 8 題教授必問 Q&A
> 所有數據直接對齊 [unified_scoreboard.csv](../outputs/phase6_final/unified_scoreboard.csv) 與 `outputs/phase6_final/figures/`。

---

## 30 秒研究總結（Elevator Pitch）

> 我們研究 SemEval-2026 CLARITY 政治問答閃避偵測。從 EDA 發現「同一段回答對不同子問題有不同標籤」的痛點後，我們設計了讓 `Qwen3.5-9B` 強制抽取逐字原文佐證的結構化證據法，光靠零微調就在 Eval 237 衝上 **0.8035**、佐證率 **97.47%**。進一步和隊友的微調 Encoder 與 Llama 概念專家整合、並修復多層 Stacking 洩漏後，`F6` 拿下全場最高 **0.8058**，`F4b` 達成最佳機率校準（Brier **0.2713**、Log-loss **0.4545**），同時誠實揭露 Dev 樂觀偏移與 Eval 小樣本限制。

## 1 分鐘技術總結

> 我們在共享固定 URL 5-fold CV（`93db904f...`）上完成了三項核心推進：第一，提出原創 `Arch C`，將弱本地模型（0.60）與 `Qwen3.5-9B exp3_evidence` 結構化證據融合，OOF 從 0.6154 提升至 **0.6741**（`p_holm < 1e-5`）、Dev 達 **0.7259**、Mixed Exact 從 5/37 跳升至 16/37；第二，結合隊友 `SG43+D0` 與 `Llama-3.1-8B` 16 概念分數建構三專家融合 `F4b` 與近似常數混合 `F6`，並實作 **strict outer-fold isolation**，讓 Fold-1 canary 洩漏從 0.31–0.34 歸零；第三，在鎖定預測且事前登錄後完成 Eval 237 一次性離線評分：`F6 = 0.8058`、`Qwen Evidence = 0.8035`、`F4b = 0.7960`（勝同專家平均 `F1 = 0.7808` 與 `E1 = 0.7617`）。所有 OOF/Dev/Eval 預測與參數皆已打包成免 GPU 可攜包，一鍵重現。

---

## 8 頁簡報逐頁素材

### Slide 1: 完整研究演進總覽
- **一句核心訊息**：從 `0.22` Majority 到 `0.80+`，最大突破來自結構化語意證據與跨專家校準融合。
- **建議圖表**：`outputs/phase6_final/figures/fig01_research_progression.png`
- **重點**：
  - 統一 URL 5-fold CV，完整對比 OOF / Dev / Disjoint / Eval 237
  - 原創 `Arch C`（無隊友 Encoder）達 Dev `0.7259`
  - 零微調 `Qwen Evidence` 在 Eval 237 達 `0.8035`
  - `F4b` (`0.7960`) 與 `F6` (`0.8058`) 穩定領先 `E1` (`0.7617`) 與 `F2 CPoE` (`0.7767`)
- **20–40 秒講稿**：「這張圖濃縮我們整個學期的研究演進。大家可以看到從最左邊 Majority 只有 0.25，我們先靠原創 Arch C 做到 Dev 0.726；結合隊友大型 Encoder 和 Llama 概念後，F4b 和 F6 在 OOF、Dev 跟最終 Eval 237 都能站上 0.80 左右，而且所有數字都經過嚴格的洩漏審計與一次性鎖定評估。」

### Slide 2: 同答異標問題與回合行為
- **一句核心訊息**：單看回答不夠——模型必須對每個子問題獨立抽取對應證據，才能解開同答異標。
- **建議圖表**：`outputs/phase6_final/figures/fig02_same_answer_diff_subq.png`
- **重點**：
  - Train 有 `416` 個 `strict_mixed` / `480` 個 `strict_same` 回合；Dev `37` / `49`
  - 弱模型 `Base-9` 在 Mixed 回合幾乎全倒（Dev `5/37`）；加入證據後躍升至 **`16/37`**
  - 固定模型推論期 Sibling-Swap 干預（NLL-CV 診斷版）：`F4b` Dev 掉 **`-0.0655`**（`0.782 → 0.717`，`Mixed Exact → 5/37`，flip `7.79%`）
  - Eval 237 結構揭露：`mixed = 0, same = 43, single = 148`（真實分母重算）
- **講稿**：「我們在 EDA 最關鍵的發現是：同一段總統回答常常同時包含多個子問題，一題直答、另一題閃避。若沒有子問題專屬證據，模型會全部猜成同一個標籤。把 Qwen 證據加進來後，Mixed Exact 從 5/37 跳到 16/37；如果推論時把同回合的證據故意交換，F4b 會直接暴跌 0.066。」

### Slide 3: 架構設計對比 — `Arch C` vs `F4b`
- **一句核心訊息**：`Arch C` 證明結構化證據獨立有效；`F4b` 用 9 維機率 Stacking 安全融合跨模型專家。
- **建議圖表**：`outputs/phase6_final/figures/fig03_arch_c_vs_f4b_architecture.png`
- **重點**：
  - `Arch C`：Base-9 (18d) ＋ Qwen 證據 (7d) → L2 LR（不依賴隊友 Encoder）
  - `F4b`：`[E1: SG43+D0, E2u: Llama 16 RCN, E3u: Qwen Evid+Sib]` → 9d LR
  - 透明揭露 `E1 → E3` 透過 `sib_ml_cr_gap_to_max` 耦合（去耦合診斷版 OOF `0.6949` 依舊穩健）
  - `Arch C / M6 / M10` 因 Phase 3 未存權重，誠實標記 Eval `unavailable`
- **講稿**：「左邊是我們獨立開發的 Arch C，完全不用隊友的大型 Encoder 就能跑出 0.726 Dev；右邊是最終主要融合架構 F4b，把微調 Encoder、Llama 概念跟 Qwen 證據變成三個 3 維專家機率，再用嚴格隔離的 9 維 LR 做整合。圖上紅色虛線也誠實標出 E3 借用了 E1 的 P(CR) 訊號。」

### Slide 4: 三專家為什麼能互補？
- **一句核心訊息**：三個模型錯誤高度不重疊，Oracle ≥1 正確率高達 **88.9% OOF / 93.5% Dev**。
- **建議圖表**：`outputs/phase6_final/figures/fig04_expert_complementarity.png`
- **重點**：
  - 各自獨對（OOF 3,448）：`E1 = 203`、`E2 = 139`、`E3 = 207`
  - 明顯互補專長：`E1` 強在 `CNR recall (0.612)`，`E3` 的 `CNR` 僅 `0.169` 卻拿最高 `Mixed Exact (140/416)`
  - 當 `E2 + E3` 一致反對 `E1`（Dev `48` 筆），`E1` 僅 **27.1%** 正確而 `F4b` 達 **77.1%**
- **講稿**：「大家可能會問：已經有大型微調 Encoder，幹嘛還加兩個 LLM？因為三個專家的錯誤完全不同。Qwen 雖然抓不太到 Clear Non-Reply，但它解同答異標的能力甚至勝過 E1；當兩個 LLM 同時反對 Encoder 時，Encoder 只有 27.1% 對，F4b 跟著 LLM 改判後衝上 77.1%。」

### Slide 5: 消融實驗與 `F4b` vs 簡單平均 `F1`
- **一句核心訊息**：`F4b` 學到的是「類別專屬專家信任權重」，而不是單純調整類別先驗或純量權重。
- **建議圖表**：`outputs/phase6_final/figures/fig05_ablation_and_f4b_vs_avg.png`
- **重點**：
  - 7 子集消融：三專家 `F4b` 勝過所有單專家與雙專家組合
  - 控制實驗：同專家下，`F1 + Prior`（Dev `+0.000`）、`Scalar Weighted Avg`（Dev `-0.015`），唯獨 9×3 LR 達 `0.792` Dev
  - LR 係數反映專長（locked `C=0.3`）：`Out:CNR` 最信任 `E1_CNR (+0.42)`、`Out:CR` 最信任 `E3_CR (+0.32)`（NLL-CV 診斷 `C=0.03` 為 `+0.40 / +0.30`）
- **講稿**：「為了驗證不是單純靠平均或調門檻，我們用完全一樣的三專家機率做控制實驗。結果只調類別先驗完全沒差，純量加權還變差；只有 9×3 的 Stacking 學會在不同類別相信不同的專家。」

### Slide 6: 泛化差距審計 — OOF → Dev → Disjoint → Eval 237
- **一句核心訊息**：Dev 的 `0.7920` 含有樂觀偏移，鎖定 Eval 237 如實收斂為 **`0.7960`**（`F6` **`0.8058`**）。
- **建議圖表**：`outputs/phase6_final/figures/fig06_generalization_oof_dev_eval.png`
- **重點**：
  - URL 5,000 次重抽顯示 56 URLs（Dev 規模）波動帶為 `0.6911 ± 0.0242`
  - `E1` 從 1-fold OOF 到 5-fold Dev 平均使 ECE 從 `0.1449` 降至 `0.0688`
  - Eval 237 一次性評分：`F6 = 0.8058`、`Qwen Evid = 0.8035`、`F4b = 0.7960`、`E1 = 0.7617`
  - 統計誠實：Eval 僅 43 URLs，所有成對比較 95% CI 皆跨 0
- **講稿**：「這是我們最重視科學誠信的一頁。F4b 在 Dev 上比 E1 高了 0.118，我們沒有直接拿這當結論，而是做重抽模擬並跑鎖定 Eval 237。到了 Eval 上差距收斂成 +0.034，而且 Qwen Evidence 零微調就拿到 0.8035。因為只有 43 場訪談，我們也誠實註明 Macro-F1 差異未達統計顯著。」

### Slide 7: 推論成本與效率邊界
- **一句核心訊息**：「只送 25% 題目」並不等於「省 75% GPU」——必須以 Turn 與實測 Token/延遲計價。
- **建議圖表**：`outputs/phase6_final/figures/fig07_cost_performance_frontier.png`
- **重點**：
  - `M9` 25% Row 預算實測觸發：`32.4%` Turns、`36.9%` Qwen 生成 tokens、`36.7%` 實測延遲
  - 尚未計入 100% 必跑的固定 `SG43+D0` 訓練與前向推論成本
  - 實務取捨：要最低維護成本與可解釋性選 `Qwen Evidence`（Eval 237 僅 3.5 分鐘）
- **講稿**：「過去很多論文會直接把 25% 題目說成省 75% 算力，但我們把 JSONL 實測 token 跟延遲攤開來看，因為同回合必須整回合送進 Qwen，加上生成 token 比輸入更貴，實際花掉的是 35% 到 37% 的 LLM 算力，而且這還不算前面要先跑完微調 Encoder 的開銷。」

### Slide 8: 機率校準與 Eval 錯誤解剖
- **一句核心訊息**：多專家 Stacking 最跨資料集穩定的優勢，是把機率校準誤差（Log-loss / Brier）砍掉三成。
- **建議圖表**：`outputs/phase6_final/figures/fig08_calibration_and_errors.png`
- **重點**：
  - Eval 237 **Log-loss**：`SG43 0.7601`、`F2 CPoE 0.7509`、`E1 0.6747` → **`F4b 0.4545` / `F6 0.4566`**
  - Eval 237 **Brier**：`E1 0.3657` → **`F4b 0.2713` / `F6 0.2725`**
  - Eval 237 **ECE-10**：`E1 0.1244` → **`F6 0.0433` / `F4b 0.0718`**
  - `E2 (Llama)` 雖整體 F1 較低（0.7139），但 `SameFD = 5/43` 表現最穩
- **講稿**：「就算撇開 Macro-F1 在小樣本上的波動不談，F4b 和 F6 在機率校準上展現非常一致的壓倒性優勢。在 Eval 上把 Brier 從 0.366 降到 0.271、Log-loss 從 0.675 降到 0.455，這在需要信心分數或後續路由的真實系統裡非常關鍵。」

---

## 教授可能詢問的 8 個問題與標準回答

1. **Q：你們有多層 Stacking，怎麼確定沒有 OOF 資料洩漏？**
   - A：我們主動發現舊版 `e354f2a` 的 `F4b`/`F6` 確實有間接 OOF 洩漏（Fold-1 label-flip canary 高達 0.313/0.340）。修復為 strict outer-fold isolation 後 canary 全數歸零（0.0），OOF 分數幾乎不變（`0.6931→0.6932`、`0.7044→0.7050`）。同時我們也誠實區分：上游 `SG43`/`D0` 的 `sel` 仍含 validation-epoch 選擇偏差（`+0.032 / +0.020`），故不宣稱為端到端零洩漏。
2. **Q：`F4b` 的 `E3` 用到 `E1` 的 `P(CR)`，會不會只是把 `E1` 包兩層？**
   - A：好問題。我們做了去耦合診斷，把 `sib_ml_cr_gap_to_max` 拔掉後重跑三專家 Stacking，OOF 反而微升到 `0.6949`、Dev `0.7832`、Disjoint `0.8126`，證明增益主要來自 Qwen 語意證據而非 `E1→E3` 耦合。
3. **Q：為什麼 `F4b` 在 Dev 是 `0.792`，但到了 Eval 237 變成 `0.796` 卻輸給 `Qwen Evidence (0.8035)` 和 `F6 (0.8058)`？**
   - A：有三個原因：(1) Dev 的 `0.792` 含多重候選檢視選擇偏差與 5-fold 平均校準效應；(2) Eval 清理後回答中位數僅 **57 字**（原始 `59` 字；Train `207` / Dev `291.5`），短回答非常有利於 Qwen 的零微調閱讀；(3) Eval 只有 43 場訪談，0.796 與 0.806 僅差約 2 題，完全在抽樣誤差內。
4. **Q：Eval 237 有多少 `strict_mixed` 回合？為什麼報告沒有報 Eval 的 Mixed Exact？**
   - A：我們用驗證過 SHA 的 CSE-UOI 標籤重新計算後，確認 Eval 237 竟然有 **0 個 `strict_mixed` turns**（43 個 `strict_same`、148 個 `single`）。所以不硬報無意義的分母，改報 `SameFD`（`F6 11/43`、`E2 5/43`）。
5. **Q：Eval 237 的結果能宣稱是「官方 Leaderboard 成績」或「統計顯著超越」嗎？**
   - A：**兩者都不能**。標籤來自參賽隊伍公開的 `task1_eval_labels.txt`（public-label offline reevaluation），且隊友先前已評估過部分基準；統計上 43 個 URLs 的 paired bootstrap 95% CI 全部跨 0，只能報告方向性與校準優勢。
6. **Q：`F6` 叫「Conditional Gating」，它真的會依題目動態切換嗎？**
   - A：不會。我們檢查學到的參數後發現 `reg=0.5` 把所有特徵斜率都壓到接近 0，`sigmoid(b)=0.8832`、Eval 實測 `g(u) ∈ [0.881, 0.884]`，所以它實際上是一個 **近似常數的凸組合（`~0.883×M9 + 0.117×E1`）**。因此 `0.8058` 是 `F6` 的成績，不可誤寫為獨立 `M9`。
7. **Q：為什麼你們不報 `Arch C` / `M6` / `M10` 的 Eval 237 分數？**
   - A：Phase 3 訓練的 6 顆微調 RoBERTa/DeBERTa 當時僅儲存了 Train/Dev `.npz` 預測，沒有落盤 checkpoints（`ensemble_raw = 0.35*L3b + 0.40*DeBERTaPair + 0.25*RoBERTaPair`，且 9 個 Base-9 仍為 `b9_vote_entropy`/`b9_disagreement_rate` 所需，亦缺 BGE eval cache）。雖因 Dev 採 Full Train，沿用 OOF 時理論重建需 6 次 Full Train（非 36 次），但依凍結原則與權重不可再現性，我們不重訓亦不補零，直接誠實標記 `unavailable`。
8. **Q：如果實務上要部署一個最划算的模型，你們推薦哪個？**
   - A：如果重視**免微調、可解釋（97.47% 逐字原文佐證）與短訪談表現**，推薦 `Qwen3.5-9B exp3_evidence`（Eval `0.8035`）；如果要**最佳機率校準與低 Brier/Log-loss**，推薦 `F6`（OOF `0.7050` / Eval `0.8058` / ECE `0.0433`）。
