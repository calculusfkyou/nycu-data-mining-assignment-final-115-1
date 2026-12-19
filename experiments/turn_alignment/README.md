# CLARITY 同答多題實驗

本目錄搭配 [EDA-now-dong 的 af04a15](https://github.com/calculusfkyou/nycu-data-mining-assignment-final-115-1/tree/af04a15461539de17c1c8eaf35a425d3a1bb406b) 使用。預設從該版專案根目錄執行。壓縮檔只新增 `experiments/turn_alignment/`、`outputs/turn_alignment/` 和 `reports/CLARITY_Turn_Review.md`。未附原始訪談、原專案程式、GPU 權重或 Eval 預測。

## 快速試用

使用現有的 af04a15 checkout 即可。想另開工作目錄時，可在已經抓到該 commit 的 Git 專案根目錄執行下列兩行。

```bash
git worktree add --detach ../clarity-turn-review af04a15461539de17c1c8eaf35a425d3a1bb406b
cd ../clarity-turn-review
```

把壓縮檔的內容解到該目錄。用 Python 3.12 安裝依賴。Linux 的 LightGBM 需要 OpenMP。

```bash
python -m pip install -r requirements.txt -r experiments/turn_alignment/requirements-extra.txt
python experiments/turn_alignment/text_ranker.py
```

可以直接換一組英文問答。輸入格式見同目錄的 example.json，欄位為 interview_question、interview_answer 及 questions 字串陣列。使用 `python experiments/turn_alignment/text_ranker.py --input my_case.json`。模型不需要標籤，輸出同組內的相對分數，較高表示較可能回答到。分數沒有校準成機率。即使兩題都未獲回答，也會輸出排序。

隨附的 text_ranker.json 是用 Train 中 340 個可建立明確與含糊對照的回合、540 對子題訓練的純文字模型。兩個方向都建樣本，每回合權重總和為 1。模型的 41 項輸入包含內容詞、題型、提問位置估計和局部重疊等。其 69.9% 來自交叉驗證，完整訓練的 JSON 供新例子推論。含內折分數的排序模型為 70.3%，需先重建上游模型。完整三分類實驗 `split_rank` 亦須重訓上游模型。

## 驗證和重跑

已有原專案 data/train.csv、data/dev.csv 和固定的 outputs/handoff/folds_url_5fold.csv 即可離線跑。新工作目錄沒有資料時，原專案的 eda.load 會嘗試下載 Train 和 Dev，並查驗 Git blob。無須 Eval 檔案。若自動下載受限，從原 EDA 工作目錄複製已核對的兩份 CSV 即可。建議使用 LF 換行，以符合來源雜湊。

```bash
python experiments/turn_alignment/run.py --check-only
python experiments/turn_alignment/run.py --jobs 3
```

第一行核對 6 組資料與結果條件，含原分支 8 個模型的彙總結果。第二行執行完整實驗，會更新本實驗目錄中的結果。多程序只用於不同訓練折，記憶體有限時可用 `--jobs 1`。中間輸出與逐列預測在 data/external_cache/turn_alignment_* 下。全新執行預設建立獨立快取。若上次中斷，可從執行記錄取得路徑，設定 CLARITY_CACHE 並使用 `--reuse-cache`。程式或資料改變時應用全新快取。CLARITY_ROOT 可指定原專案目錄，CLARITY_OUT 可另設結果目錄。使用任意路徑時請優先用絕對路徑。

## 程式與產物

| 檔案 | 用途 |
|---|---|
| inputs.py、baselines.py | 核對固定資料、分組、五折與兩種同名 baseline |
| nested.py | 重建 L2、L3a、L3b 及 L4。每次排除 1、2 或 3 折，分別處理外層評估、堆疊模型和閾值選擇。相同的排除集合共用結果。 |
| pair.py、evidence.py | 問答特徵、是否分開判的模型，以及明確回答相對於含糊的條件排序。驗證標籤只用來算分。 |
| rank_audit.py、text_ranker.py、placebo.py | 拆解排序訊號，產生可直接用的輕量權重，替換相近長度的其他回答 |
| disjoint.py | 排除與 Dev 重疊的 39 個訪談網址，固定原折別重新訓練 |
| checks.py、evaluate.py、verify.py | H1、H5、H11、H12 診斷，固定預測下依 URL 配對重抽，檢查各組指標及回歸測試 |
| scores.csv、by_fold.csv | 所有方法的整體與分折結果。orig_ 為舊流程查核，nested_ 為修正後流程。 |
| paired_url_ci.csv、paired_flip.csv | 配對 bootstrap 與網址層級雙尾符號翻轉。後者的 up 表示指標增加，false_split 增加代表退步。 |
| turn_changes.csv | 逐回合成功、同判失敗與異判失敗的轉換。rows 是原始 CSV 的 0 起算列號，僅供檢查。 |
| two_question_ranking.csv、rank_features.csv、rank_folds.csv | 首份以所有訪談網址抽樣，含兩模型差值。後兩份專看包含目標雙題的網址與各折。不同重抽母體會造成少量區間端點差異。 |
| gate_auc.csv、answer_control.csv、hypothesis_audit.csv、disjoint_dev.csv | 依題數切分的分歧辨識、替換回答檢查、原假說審查和不重疊 Dev 實驗 |

`force_same` 將每個可評估回合的機率平均後同判。`merge_only` 只在分歧機率低於 0.5 時同判。`reorder` 保留原組預測類別數量，只重新指派明確與含糊。`rank_0.5`、`rank_1`、`rank_1.5` 使用固定的排序幅度。`split_rank` 讓幅度隨分歧模型的輸出改變。這些都接受相同的回合成員資訊。部署若只能取得單一子題，本次同回合方法便需要另行評估。

本套件在 Python 3.12.16、scikit-learn 1.8.0、LightGBM 4.6.0、snowballstemmer 3.0.1、單執行緒數值運算下測試。其他環境若出現不同的浮點結果，先比對輸入版本與預測差異，再決定是否更新測試基準。
