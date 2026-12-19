# D02 證據包：貼合作業評分的方法設計（P4/P5 對抗式討論用）

本檔只列證據和限制，不含主 agent 的結論。基本事實沿用 `docs/decisions/D01_evidence.md`（必讀），本檔只補充新的事實和限制。
上一輪討論的紀錄在 `docs/decisions/D01_method_direction.md`，可以參考，但**不必延續它的裁決**。

## 1. 使用者 12-18 的新要求（硬性限制）
- 使用者認為「把特徵堆疊在強 baseline（SG-UniBuc）上」看起來像在優化別人的系統，不像是我們提出的方法。
- 使用者選擇的方向：**以一個可檢驗的假設為主軸、貼合作業評分的方法**。這個方法由三部分組成：
  1. **診斷**：用實驗量出現有模型的弱點。
  2. **特徵**：我們自己設計的特徵（Set C），可以做 Set A / B / C ablation、permutation importance 或 SHAP、bootstrap CI。
  3. **模型**：選做，用來在神經網路上驗證同一個假設。
- 參考論文的模型（AI@UMS、SG-UniBuc、CSE-UOI）在報告中是**被分析和比較的對象**，不是被改裝的主體。
- 使用者已接受：我們的特徵模型分數可能輸給強 baseline。主要宣稱放在「特徵帶來可量測且顯著的增益」和「分析出模型的弱點」。

## 2. 作業評分（來源：`docs/00_requirements.md`）
- 配分（滿分 100）：
  - Abstract+Intro 7、Related Work 6、Task & Data 12、EDA 10、Method 13、Setup 10；
  - Results 18：主結果 8 + 特徵 ablation 10；
  - Analysis 16：特徵效果 8 + 錯誤分析 8；
  - Conclusion 5、分工 3。
- EDA 要有假設 H1 / H2。
- Baseline 要分三種強度：trivial、simple、strong。
- 至少 2 個指標，且要定義決策門檻。
- 和最強 baseline 的差距要做顯著性檢定。
- 評分重視特徵設計和可驗證性，不看模型複雜度。

## 3. 新增的事實
| 事實 | 數字 | 狀態 |
|------|------|------|
| 有「多個子問題、標籤不同」的回合（依 url + 回答分組） | Train 431、Dev 37、**Eval 0** | 主 agent 已驗證 |
| 永遠預測回合多數標籤的 oracle | macro-F1：Train 0.856、Dev 0.850 | 主 agent 已驗證 |
| 位置捷徑：同一回合中，較早出現的子問題較清楚的比例 | Train 0.796（820 對）、Dev 0.554 | 主 agent 已驗證 |
| SG-UniBuc 回合內配對 AUC | Dev 0.679（56 對）；Train OOF 0.428（7-fold 未分組，可能洩漏） | 主 agent 已驗證 |
| AI@UMS seed 42 回合內配對 AUC | val 0.619（139 對）、Dev 0.571 | 主 agent 已驗證 |
| Set A：TF-IDF + 基礎特徵 + LR（URL 5-fold） | OOF F1 0.487、Dev 0.462、OOF 配對 AUC 0.507 | 主 agent 已重跑驗證 |
| Set A 加上問題–回答對齊特徵（句子切分、TF-IDF 對齊、問題類型與回答類型是否相符、拒答用語） | OOF F1 0.502、Dev 0.502、OOF 配對 AUC 0.583 | 上一輪 Proposer 回報，主 agent 重跑中，**尚未驗證** |
| 相對特徵（同一回合子問題之間的差） | 沒有增益 | 上一輪 Proposer 回報，未驗證 |

## 4. 可用的資源
- **預測檔**：
  - SG-UniBuc URL 5-fold 的 OOF / Dev / Eval 機率，12-18 約 21:00 產生，位置 `runs/20261218_sgunibuc_urlfold_task{1,2}_kfold/`；checkpoint 會保留，可以做推論，例如換掉問題再預測。
  - AI@UMS seed 42 的預測。
  - CSE-UOI 的逐筆預測。
- **切分**：團隊的 URL 5-fold，`repo/outputs/handoff/folds_url_5fold.csv`。
- **已安裝**：scikit-learn、torch、transformers（`.venv`）。
- **新模型下載**：需要使用者同意，例如 SQuAD2 QA 模型約 500MB、句子 embedding 模型。
- **時間**：新方法的實驗要在 12-24 前完成。

## 5. 限制條件
同 `D01_evidence.md` 第 6 節：
- 單張 GPU，且是共用的；
- 不使用付費 API；
- Dev 只評估一次；
- 調參只在 train 的 CV 內進行。
