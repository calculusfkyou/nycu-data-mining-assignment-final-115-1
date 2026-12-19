# experiments/：P2–P5 實驗快照（branch `exp/p5-construct-tool`）

這是專案工作目錄的快照，包含程式、設定、計畫、決策紀錄和小型結果檔。
大型檔案不在這裡，包括資料、模型、checkpoint、hidden-state `.npy`、每個 fold 的 `.npz`，以及第三方程式碼。

程式裡的路徑都相對於**專案根目錄**的配置，例如 `data/processed/`、`model/pretrained/`、`runs/`、`repo/outputs/handoff/folds_url_5fold.csv`，所以不能直接在 repo 裡執行。

| 路徑 | 內容 |
|------|------|
| `src/aiums/` | P2：AI@UMS 重現（RoBERTa 滑窗） |
| `src/sgunibuc/` | P2b/P3：SG-UniBuc 移植（roberta-large、max-pool、雙頭），修改處標註 `# MODIFIED` |
| `src/pcq/` | P5：LLM 概念問卷計分（`score.py`、`pilot.py`、`infer.py`、`pilot_eval.py`）、移植過來的 regex 特徵（`regex_feats.py`） |
| `src/enc/` | P5/D05：DeBERTa-v3-large D0（`train.py`）、S2 特徵疊加 ablation（`stack.py`） |
| `configs/`、`scripts/` | 設定檔與執行腳本 |
| `docs/plans/` | 各階段計畫（含驗收標準、checklist、結果與 Review） |
| `docs/decisions/` | 對抗式討論 D01–D05 的證據包與裁決 |
| `results/` | 結果表、P2 / P2b 的 json |
| `results/runs/` | OOF / Dev / Eval 的預測機率（parquet）、S2 結果（`s2_stack.json`）、LLM 概念分數、先導試跑的逐題檢查 |

## 主要結果（Task 1 macro-F1，train URL 5-fold OOF；Dev 和 Eval 都還沒評估）

| 系統 | OOF |
|------|-----|
| SG-UniBuc（roberta-large） | 0.6645 |
| D0（deberta-v3-large，SG 配方，只用文字） | 0.6738（D0 − SG = +0.009，不顯著） |
| D0 + 自訂特徵（S2 Set C） | 0.6585 |

詳細內容見 `docs/plans/P5_construct_tool.md` 第 5 節，以及 `docs/decisions/D05_method_direction.md`。
