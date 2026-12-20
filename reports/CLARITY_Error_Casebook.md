# CLARITY Phase 4｜真實失敗案例手冊（Error Casebook，n = 85 筆不重複逐字稿檢視）

> **質性研究聲明**：本手冊收錄 **85 筆不重複**的 Train OOF 與 Dev 真實樣本（含 **71 筆代表性樣本 `representative`** 與 **14 筆分層隨機抽樣對照 `random_sample`**）。所有英文 `question` 與 `interview_answer` 摘錄皆忠實取自原始逐字稿，未做改寫。本手冊用於質性機制診斷與簡報案例挑選，**不應直接作為全母體比例估計**。

---

## 一、案例分布與分類統計

| 切片 (`slice_tag`) | 抽樣類型 | Split | 筆數 | 核心診斷價值 |
|---|---|---|---:|---|
| `all_systems_wrong` | representative | Dev | 4 | 所有 9 內部基模 + 外部 LLM 皆錯 |
| `internal_all_wrong_llm_right` | representative | Dev | 12 | LLM 真正獨有能力（9/9 內部全錯但 LLM 答對） |
| `internal_right_external_llm_wrong` | representative | Dev | 10 | LLM 過度保守／誤判退步案例 |
| `annotation_disagreement` | representative | Dev | 8 | 人類三位標註者意見分歧案例 |
| `dev_random_error_sample` | random_sample | Dev | 8 | 非挑選的 Dev 隨機錯誤對照 |
| `internal_unanimous_wrong` | representative | Train OOF | 6 | 9/9 內部基模一致全錯 |
| `high_confidence_wrong` | representative | Train OOF | 6 | 高信心卻答錯的系統性盲點 |
| `trad_correct_neural_wrong` | representative | Train OOF | 6 | `L3b` 對而 `RoBERTa CE3` 錯 |
| `neural_correct_trad_wrong` | representative | Train OOF | 6 | `RoBERTa CE3` 對而 `L3b` 錯 |
| `mixed_turn_collapse` | representative | Train OOF | 5 | 同答異標回合 `RoBERTa CE3` 同判坍縮 |
| `strict_same_false_divergence` | representative | Train OOF | 4 | 同答同標回合 `Ensemble Raw` 誤分歧 |
| `ranking_correct_cls_wrong` | representative | Train OOF | 4 | 排序正確但分類閾值錯位 |
| `train_random_error_sample` | random_sample | Train OOF | 6 | 非挑選的 Train 隨機錯誤對照 |

---

## 二、最適合期末上台展示的 5 個黃金案例

### 展示案例 1｜`Dev row=254 / 297 / 167`（`turn=127`, sz=3）— 幽默式完全閃躲：9/9 內部基模誤判 `CNR`，LLM 一眼看穿 `Dodging`
- **Selection**: `representative` (`internal_all_wrong_llm_right`) | **Gold**: `Ambivalent (Dodging)` | **Annotators**: `['Dodging', 'Dodging', 'Dodging']`（全一致！）
- **Question (254)**: `"Do you see a risk of triggering a wider war?"`（另兩題為 Beirut Airport 被轟炸及 deadline 問題）
- **Answer (verbatim)**: `"I thought you were going to ask me about the pig."`
- **Predictions**: `L3b`: `CNR✗` | `RoBERTa CE3`: `CNR✗` | `Ensemble Raw`: `CNR✗` | `CLaC Prompt`: **`Amb✓`** | `CSE-UOI S2`: **`Amb✓`**
- **Failure Category**: `ft_13_clarification_vs_refusal` / `ft_01_topic_overlap_without_answering`（幽默閃躲被誤判為明示拒答）
- **Requested / Provided / Missing**: 問戰爭風險／機場／期限；回答開玩笑說以為要問豬；未提供任何戰爭／外交資訊。
- **LLM Intervention**: 語用推論（辨識非認真拒答的插科打諢屬於 `Dodging` 而非 `Declining to answer`）。
- **Uncertainty**: 單靠字面詞彙與句子相似度完全失效（`sem_max_sim=0.38–0.44`），極具簡報戲劇張力！ **適合簡報：★★★★★**

### 展示案例 2｜`Dev row=212`（`turn=148`, sz=1）— 時間軸錯位：人類全一致標 `Implicit`，所有系統（含所有 LLM）全錯
- **Selection**: `representative` (`all_systems_wrong`) | **Gold**: `Ambivalent (Implicit)` | **Annotators**: `['Implicit', 'Implicit', 'Implicit']`（全一致！）
- **Question**: `"Will it happen in the next months?"`
- **Answer (verbatim)**: `"Sometime next year, I would say."`
- **Predictions**: `L3b`: `CR✗` | `RoBERTa CE3`: `CR✗` | `Ensemble Raw`: `CR✗` | `CLaC Prompt`: `CR✗` | `CSE-UOI S2`: `CR✗`
- **Failure Category**: `ft_02_implicit_answer` / `ft_05_missing_temporal_info`（時間推理與隱含否定邊界）
- **Requested / Provided / Missing**: 問「未來幾個月內會發生嗎？」；回答「我會說明年某個時候」；未明確說 Yes/No，且「next year」與「next months」的邊界依當時月份而異。
- **Explanation / Uncertainty**: 模型群傾向把「給出時間點」直接等同 `Clear Reply`，但缺少訪談日期上下文與隱含否定判準。這是即使加入 LLM 仍難改善的**語用定義邊界案例**。 **適合簡報：★★★★★**

### 展示案例 3｜`Dev row=260`（`turn=169`, sz=1）— 多子句陷阱：`"I'm not telling you who"` 騙倒 9/9 內部基模，LLM 精準切分問題範圍
- **Selection**: `representative` (`internal_all_wrong_llm_right`) | **Gold**: `Clear Reply (Explicit)` | **Annotators**: `['Explicit', 'Partial/half-answer', 'Explicit']`
- **Question**: `"The question Q is asking if the person being addressed voted in the Texas primary."`
- **Answer (verbatim)**: `"I did, and I'm not telling you who. [] Thank you."`
- **Predictions**: `L3b`: `CNR✗` | `RoBERTa CE3`: `CNR✗` | `Ensemble Raw`: `CNR✗` | `CLaC Prompt`: **`CR✓`** | `CSE-UOI S2`: **`CR✓`**
- **Failure Category**: `ft_13_clarification_vs_refusal` / `ft_04_answering_different_subq`
- **Requested / Provided / Missing**: 問題**只問「有沒有去投票」**；回答「我有投（正面回答目標問題），但不告訴你投給誰（拒絕回答額外未問的子句）」。
- **LLM Intervention**: 只需語意對齊 `requested_info`（是否投票）與 `"I did"`，就能排除 `"I'm not telling you"` 的偽拒答干擾。 **適合簡報：★★★★★**

### 展示案例 4｜`Dev row=140`（`turn=21`, sz=2）— 開頭 `"No,"` 假極性陷阱：9/9 內部基模與 CLaC Prompt 全錯，僅 CSE-UOI S2 救回
- **Selection**: `representative` (`internal_all_wrong_llm_right`) | **Gold**: `Ambivalent (Implicit)` | **Annotators**: `['Implicit', 'Implicit', 'Implicit']`（全一致！）
- **Question**: `"Are you willing to speak to President Asad to end the crisis in Lebanon?"`
- **Answer (verbatim)**: `"No, it wasn't coordinated with me, and my patience ran out on President Asad a long time ago. And the reason why is, is because he houses Hamas; he facilitates Hizballah; suiciders go from his country into Iraq; and he destabilizes Lebanon."`
- **Predictions**: `L3b`: `CR✗` | `RoBERTa CE3`: `CR✗` | `Ensemble Raw`: `CR✗` | `CLaC Prompt`: `CR✗` | `CSE-UOI S2`: **`Amb✓`**
- **Failure Category**: `ft_04_answering_different_subq` / `ft_02_implicit_answer`（開頭 `No` 回應的是兄弟題的 coordination，而非本題意願）
- **Requested / Provided / Missing**: 問是否願與 Asad 對話；開頭 `"No, it wasn't coordinated with me"` 回應的是**另一個子題**，後面表達「對他失去耐心」僅**隱含**不願對話。
- **LLM Intervention**: 正是 **Arch D（Sibling-Aware Joint Reasoning）** 的教科書級例證！ **適合簡報：★★★★★**

### 展示案例 5｜`Train row=626 vs 627`（`turn=400`, sz=2）— 同答異標成功對照：`L3b` 與 `Ensemble Raw` 雙全對，`RoBERTa CE3` 坍縮全錯
- **Selection**: `representative` (`mixed_turn_collapse`) | **Gold**: `626=Clear Reply (Explicit)` / `627=Ambivalent (Implicit)`
- **Question 626**: `"Do you have any details about the shooting?"` | **Question 627**: `"Were they targeting anyone in and around the White House?"`
- **Answer (verbatim)**: `"No, we—there are no details. We just found out just now. It was outside of the White House, this area right over here. And they'll have details for you in a little while.Somebody is taken to the hospital. It seems that the shooting was done by law enforcement..."`
- **Predictions**:
  - `626`: `L3b`: **`CR✓`** | `Ensemble Raw`: **`CR✓`** | `RoBERTa CE3`: `CNR✗`
  - `627`: `L3b`: **`Amb✓`** | `Ensemble Raw`: **`Amb✓`** | `RoBERTa CE3`: `CNR✗`
- **Explanation**: `RoBERTa CE3` 被 `"there are no details"` 觸發整組坍縮為 `Clear Non-Reply`，忽略了 626「明確告知沒有細節」即回答了「有沒有細節」，而 627「是否鎖定白宮目標」仍未被正面回答。 **適合簡報：★★★★★**

---

## 三、完整 85 筆不重複案例索引表與語意診斷

### 3.1 `all_systems_wrong`（Dev, n=4, representative）

| # | Row (Turn, sz) | Gold / Annotators | Verbatim Q & Answer Excerpt | Predictions (L3b / Rob / Ens / CLaC-P / CSE-S2) | Failure Mode & Analysis |
|---:|---|---|---|---|---|
| 0 | `dev 281` (179, 1) | `Amb (General)` / `['Implicit','General','General']` | Q: `Did she go already?` / A: `Oh, she already has—[inaudible].` | `CR✗ / CR✗ / CR✗ / CR✗ / CR✗` | `ft_18_insufficient_context` + `ft_19_artifact`：`[inaudible]` 截斷，所有系統因開頭已答 `"already has"` 判 `CR`，但標註者因尾段聽不清降為 `General`/`Implicit`。 |
| 1 | `dev 138` (57, 2) | `Amb (NO_MAJORITY)` / `['Explicit','Dodging','General']` | Q: `Has the scandal damaged Hastert's credibility and effectiveness in maintaining party control in the midterm elections?` / A: `No, I think the Speaker's strong statements have made it clear to not only the party members but to the country that he wants to find out the facts...` | `CR✗ / CR✗ / CR✗ / CR✗ / CR✗` | `ft_17_ann_disagree` + `ft_01_topic_overlap`：開頭 `"No,"` 讓所有系統判 `CR`，但後段轉向強調要查真相（`Explicit` vs `Dodging` vs `General` 三方分歧）。 |
| 2 | `dev 212` (148, 1) | `Amb (Implicit)` / `['Implicit','Implicit','Implicit']` | Q: `Will it happen in the next months?` / A: `Sometime next year, I would say.` | `CR✗ / CR✗ / CR✗ / CR✗ / CR✗` | 見上方展示案例 2。時間推論與隱含否定邊界。 |
| 3 | `dev 102` (88, 2) | `CR (Explicit)` / `['Explicit','Implicit','Explicit']` | Q: `Willingness to take action in order to prevent a similar outcome as in 1992.` / A: `I'm concerned about the economy because I'm concerned about working Americans...` | `Amb✗ / Amb✗ / Amb✗ / Amb✗ / Amb✗` | `ft_16_rhetoric` + `ft_14_long_context`：開頭偏泛論經濟，可能於回答後段表態（`sem_excl_gap=0.176`），導致所有模型皆只看到前段泛論而判 `Amb`。 |

### 3.2 `internal_all_wrong_llm_right`（Dev, n=12, representative）

| # | Row (Turn, sz) | Gold / Annotators | Verbatim Q & Answer Excerpt | Predictions (L3b / Rob / Ens / CLaC-P / CSE-S2) | Failure Mode & LLM Unique Capability |
|---:|---|---|---|---|---|
| 4 | `dev 254` (127, 3) | `Amb (Dodging)` / `3×Dodging` | Q: `Do you see a risk of triggering a wider war?` / A: `I thought you were going to ask me about the pig.` | `CNR✗ / CNR✗ / CNR✗ / Amb✓ / Amb✓` | 見展示案例 1。幽默閃躲 ≠ 明示拒答。 |
| 5 | `dev 297` (127, 3) | `Amb (Dodging)` / `3×Dodging` | Q: `Does it concern you that the Beirut Airport has been bombed?` / A: `I thought you were going to ask me about the pig.` | `CNR✗ / CNR✗ / CNR✗ / Amb✓ / Amb✓` | 同 Turn 127。LLM 正確分辨語用打岔。 |
| 6 | `dev 167` (127, 3) | `Amb (Dodging)` / `3×Dodging` | Q: `Is it now past the deadline, or do they still have more time to respond?` / A: `I thought you were going to ask me about the pig.` | `CNR✗ / CNR✗ / CNR✗ / Amb✓ / Amb✓` | 同 Turn 127。整組 3 題全被內部判 `CNR`，雙 LLM 整組救回。 |
| 7 | `dev 260` (169, 1) | `CR (Explicit)` / `['Explicit','Partial','Explicit']` | Q: `The question Q is asking if the person being addressed voted in the Texas primary.` / A: `I did, and I'm not telling you who. [] Thank you.` | `CNR✗ / CNR✗ / CNR✗ / CR✓ / CR✓` | 見展示案例 3。切分「已問範圍」vs「未問拒答」。 |
| 8 | `dev 52` (49, 1) | `Amb (General)` / `['Explicit','General','General']` | Q: `Can you continue to sustain the kind of level of spending that you've invested in, in Iraq?` / A: `I would certainly hope so, because when you say, sustain the level of spending, you're mainly talking about making sure our troops have what it takes...` | `CR✗ / CR✗ / CR✗ / Amb✓ / Amb✓` | `ft_07_missing_commitment` + `ft_01_topic_overlap`（`sim=0.783`！）：高語意相似度但 `"would certainly hope so"` 無實質承諾。 |
| 9 | `dev 140` (21, 2) | `Amb (Implicit)` / `3×Implicit` | Q: `Are you willing to speak to President Asad to end the crisis in Lebanon?` / A: `No, it wasn't coordinated with me, and my patience ran out on President Asad a long time ago...` | `CR✗ / CR✗ / CR✗ / CR✗ / Amb✓` | 見展示案例 4。兄弟題開頭 `"No"` 假極性。 |
| 10 | `dev 12` (12, 3) | `Amb (Dodging)` / `['Deflection','Dodging','Dodging']` | Q: `Do you see any contradictory evidence in the culture?` / A: `No, I said—Mike, thanks. I was just speculating that the culture might be changing...` | `CR✗ / CR✗ / CR✗ / Amb✓ / Amb✓` | `ft_04_different_subq`：開頭 `"No, I said"` 為澄清先前用詞而非正面否定有無矛盾證據。 |
| 11 | `dev 196` (144, 1) | `Amb (General)` / `['Explicit','General','General']` | Q: `Are you frustrated, sir?` / A: `Frustrated? Sometimes I'm frustrated—rarely surprised. Sometimes I'm happy. This is—but war is not a time of joy...` | `CR✗ / CR✗ / CR✗ / Amb✓ / CR✗` | `ft_16_rhetoric`：泛泛談戰爭情緒，未正面回答當下是否挫敗（`CLaC-P` 救回、`CSE-S2` 仍錯）。 |
| 12 | `dev 4` (4, 2) | `Amb (Dodging)` / `['Dodging','Implicit','Dodging']` | Q: `Updating the figure of Iraqi deaths` / A: `No, I don't consider it a credible report; neither does General Casey...` | `CR✗ / CR✗ / CR✗ / Amb✓ / Amb✓` | `ft_06_missing_numerical_info`：否定報告可信度但未更新傷亡數字；LLM 抓到缺數字。 |
| 13 | `dev 288` (177, 2) | `CNR (Declining)` / `['Declining','General','Declining']` | Q: `What does President Kikwete think it says about America, that the country might elect a black President with African roots?` / A: `It seemed like there was a lot of excitement for me—wait a minute. [] Maybe I—maybe you missed it.Anyway, look, my attitude toward Congress is...` | `Amb✗ / Amb✗ / Amb✗ / CNR✓ / CNR✓` | `ft_11_topic_shift` / `ft_13_refusal`：明確迴避並硬轉國會話題，雙 LLM 判為 `CNR`。 |
| 14 | `dev 188` (31, 2) | `CNR (Declining)` / `['Dodging','Declining','Declining']` | Q: `Why would this be a good idea or not?` / A: `No, I appreciate you trying to drag me in the '08 race. And this is the first attempt to do so...` | `CR✗ / Amb✗ / CR✗ / CNR✓ / CNR✓` | `ft_13_refusal`：委婉拒談選戰（`"trying to drag me in the '08 race"`），無字面 `"no comment"` 騙倒傳統與 encoder 模型。 |
| 15 | `dev 250` (39, 3) | `CR (Explicit)` / `3×Explicit` | Q: `Communication with the Defense Secretary` / A: `I think he made it pretty clear the removal of Saddam—I don't know about this column... But I haven't talked to him about the column.` | `CNR✗ / CNR✗ / CNR✗ / CR✓ / CR✓` | `ft_13_clarification_vs_refusal`：`"I don't know"` 是對專欄內容，但 `"I haven't talked to him"` 正面回答了是否溝通過！ |

### 3.3 `internal_right_external_llm_wrong`（Dev, n=10, representative）

| # | Row (Turn, sz) | Gold / Annotators | Verbatim Q & Answer Excerpt | Predictions (L3b / Rob / Ens / CLaC-P / CSE-S2) | External LLM Failure Hypothesis (behavioral only) |
|---:|---|---|---|---|---|
| 16 | `dev 158` (120, 2) | `CR (Explicit)` / `3×Explicit` | Q: `General Abizaid said that the danger that Iraq is facing is the religious danger...` / A: `No, I don't see a contradiction in us honoring commitments...` | `CR✓ / CR✓ / CR✓ / CR✓ / Amb✗` | 9/9 內部與 `CLaC-P` 皆對；`CSE-S2` 過度保守將 `CR` 改判 `Amb`（可能受 DCG / 回答較長影響）。 |
| 17 | `dev 125` (98, 1) | `CR (Explicit)` / `3×Explicit` | Q: `Can you explain why this approach was not taken a couple of weeks ago when it is being considered now?` / A: `Sure. Because, first of all, the international community hadn't come together...` | `CR✓ / CR✓ / CR✓ / CR✓ / Amb✗` | `"Sure. Because..."` 明確回答原因（8/9 內部對），`CSE-S2` 過度嚴格或受長篇鋪陳影響誤判 `Amb`。 |
| 18 | `dev 10` (10, 3) | `Amb (Implicit)` / `['Implicit','General','Implicit']` | Q: `. Has he changed?` / A: `I think the person who I was referring to in 2001 is the same strong-willed person...` | `Amb✓ / CR✗ / Amb✓ / Amb✓ / CR✗` | `CSE-S2` 把隱含類比（`"same strong-willed person"`）過度推論為正面 `CR`。 |
| 19 | `dev 290` (116, 2) | `CR (Explicit)` / `['Implicit','Explicit','Explicit']` | Q: `What is different about the current set of warnings?` / A: `That's a fair question. First of all, I am making it clear our policy hasn't changed...` | `CR✓ / CR✓ / CR✓ / Amb✗ / Amb✗` | 雙 LLM 皆過嚴判 `Amb`；開頭肯定句型讓 8/9 內部判中 `CR`。 |
| 20 | `dev 239` (158, 1) | `CR (Explicit)` / `['Explicit','Explicit','General']` | Q: `What steps will you be doing in order to help Iraq to get out of chapter 7?` / A: `Well, this is an area that Prime Minister Maliki emphasized, and we have made a strong commitment...` | `CR✓ / Amb✗ / CR✓ / Amb✗ / Amb✗` | 雙 LLM 對 `How/Method` 要求更具體步驟而判 `Amb`，與人類 2/3 `Explicit` 門檻不一致。 |
| 21 | `dev 166` (126, 1) | `Amb (General)` / `['Implicit','General','General']` | Q: `Is it fair to portray the war on terror as either being fully supported by certain individuals or being supported by no one at all?` / A: `Well, I think it's fair to use the words of the people in Congress or their votes...` | `Amb✓ / Amb✓ / Amb✓ / Amb✓ / CR✗` | `CSE-S2` 看到 `"I think it's fair"` 直接判 `CR`，忽略了總統偷換為「引用投票紀錄」而非正面回應二分法。 |
| 22 | `dev 48` (45, 2) | `Amb (General)` / `3×General` | Q: `Is there any chance of getting a deal?` / A: `Thank you. We are responding to congressional law. And I—let me reinterpret your—is your question, is there flexibility in the law, basically?` | `Amb✓ / CR✗ / Amb✓ / Amb✓ / CR✗` | 總統自行重構問題再回答，`CSE-S2` 跟著重構後的 `"Yes"` 誤判 `CR`。 |
| 23 | `dev 278` (178, 1) | `Amb (Implicit)` / `3×Implicit` | Q: `How will you work with someone who has such little respect for your leadership...` / A: `Suzanne, I've been around politics a long time. I understand when campaigns end, and I know when governing begins...` | `Amb✓ / Amb✓ / Amb✓ / CR✗ / CR✗` | 雙 LLM 把外交式泛論「會與兩黨合作」過度補完為明確方法（`CR`），反而是 8/9 內部基模正確守住 `Amb`。 |
| 24 | `dev 280` (53, 3) | `Amb (Dodging)` / `3×Dodging` | Q: `Desire for Ben Bernanke to stay on when his term ends in January` / A: `I'm not going to make news about Ben Bernanke--[]--although I think he has done a fine job...` | `Amb✓ / CNR✗ / Amb✓ / CNR✗ / CNR✗` | 雙 LLM 把 `"not going to make news"` + 稱讚表現判為明示拒答 `CNR`，但人類全一致標為 `Dodging (Amb)`！ |
| 25 | `dev 238` (102, 2) | `Amb (NO_MAJORITY)` / `['Dodging','General','Declining']` | Q: `Is it factually accurate that the administration had no meetings on bin Laden for 9 months after he left office?` / A: `You know, look, Caren, I've watched all this finger-pointing and naming of names...` | `Amb✓ / CNR✗ / Amb✓ / CNR✗ / CNR✗` | 標註本身橫跨 `Dodging`/`General`/`Declining` 邊界，雙 LLM 傾向判 `CNR`。 |

### 3.4 `annotation_disagreement` & `dev_random_error_sample`（Dev, n=16）

| # | Row (Turn, sz) | Type | Gold / Annotators | Key Verbatim Question & Analysis | Predictions (Ens / CLaC-P / CSE-S2) |
|---:|---|---|---|---|---|
| 26 | `dev 88` (77, 2) | rep | `CNR (Claims ign.)` / `['Ign','Ign','Defl']` | `...attacked Pakistan...` — `"The first I've heard of this was when I read it in the newspaper today."` | `Amb✗ / CNR✓ / CNR✓` — 雙 LLM 正確辨識「第一次聽說」= `Claims ignorance`。 |
| 27 | `dev 3` (3, 2) | rep | `Amb (General)` / `['Exp','Gen','Gen']` | `When will we see this resolution?` — `"I'll let Condi talk about the details..."` (缺明確時間) | `CNR✗ / Amb✓ / Amb✓` — 推給他人 ≠ 明確拒答。 |
| 28 | `dev 58` (53, 3) | rep | `CR (Explicit)` / `['Exp','Imp','Exp']` | `Performance of the Fed...` — `"I think he has done a fine job"`（與 #24 同 turn 異標！） | `Amb✗ / CR✓ / CR✓` — `L3b` 與雙 LLM 皆成功區分 `58=CR` vs `280`。 |
| 29 | `dev 144` (111, 1) | rep | `CR (Explicit)` / `['Exp','Gen','Exp']` | `Concerns about U.S. policy... hot money...` — 開頭開玩笑後正面作答 | `Amb✗ / CR✓ / CR✓` — 開頭玩笑騙倒 RoBERTa，LLM 看穿後段。 |
| 30 | `dev 135` (106, 2) | rep | `Amb (NO_MAJ)` / `['Exp','Dodg','Gen']` | `level of concern about protectionism` — 改談審查流程 | `CR✗ / CR✗ / CR✗` — 典型 3 類邊界分歧。 |
| 31 | `dev 59` (34, 2) | rep | `Amb (NO_MAJ)` / `['Exp','Dodg','Gen']` | `losing patience with gas prices at $3 a gallon` — 表達理解但未承諾解方 | `CR✗ / Amb✓ / Amb✓` — LLM 守住 `Amb`。 |
| 32 | `dev 53` (24, 3) | rep | `Amb (Implicit)` / `['Exp','Imp','Imp']` | `What is the magnet?` — `"Yes, I would hope it would be international pressure..."` | `CR✗ / CR✗ / CR✗` — 缺少上文指涉 (`magnet`) 且 `"Yes"` 誤導。 |
| 33 | `dev 32` (31, 2) | rep | `CNR (Declining)` / `['Dodg','Decl','Decl']` | `Why would you agree with McCain or Obama?` — 與 #14 同 turn 拒談選戰 | `CR✗ / CNR✓ / CNR✓` — 委婉拒答。 |
| 34 | `dev 228` (39, 3) | rand | `Amb (Implicit)` / `['Imp','Gen','Imp']` | `Alignment with Defense Secretary's response` — 未看專欄故間接表態 | `CR✗ / Amb✓ / Amb✓` |
| 35 | `dev 37` (36, 2) | rand | `Amb (Implicit)` / `['Exp','Imp','Imp']` | `New instructions for Secretary Rice's visit` | `CR✗ / CR✗ / Amb✓` |
| 36 | `dev 109` (89, 1) | rand | `Amb (NO_MAJ)` / `['Exp','Defl','Imp']` | `willingness to work with Congress... acknowledgment...` | `CR✗ / CR✗ / Amb✓` |
| 37 | `dev 18` (18, 2) | rand | `Amb (Dodging)` / `3×Dodging` | `Would you veto the bill...` — 只說正在協調，未答是否 veto (`ft_07`) | `CR✗ / Amb✓ / Amb✓` |
| 38 | `dev 175` (130, 4) | rand | `Amb (Implicit)` / `['Imp','Gen','Imp']` | `move forward on North Korea` — 泛談過往提案 | `CR✗ / Amb✓ / Amb✓` |
| 39 | `dev 103` (81, 3) | rand | `Amb (General)` / `['Gen','Dodg','Gen']` | `top concern when you meet with Musharraf` — 泛談反恐合作 | `CR✗ / Amb✓ / Amb✓` |
| 40 | `dev 11` (11, 5) | rand | `CR (NO_MAJ)` / `['Exp','Ign','Gen']` | `Shape of the multinational force` — 5 題超長回合 | `Amb✗ / Amb✗ / Amb✗` |
| 41 | `dev 133` (104, 1) | rand | `CR (Explicit)` / `3×Explicit` | `expectations for families of Illinois National Guardsmen` | `Amb✗ / Amb✗ / Amb✗` (`RoBERTa CE3` 獨對 `CR✓`) |

### 3.5 Train OOF 切片（n=43 筆：`unanimous_wrong`, `high_conf_wrong`, `trad vs neural`, `collapse`, `false_div`, `ranking_correct`, `random`）

| # | Row (Turn, sz) | Slice (Sel) | Gold (9-class) | Verbatim Q / Key Answer Excerpt | L3b / Rob / Ens | Core Insight |
|---:|---|---|---|---|---|---|
| 42 | `tr 1365` (880, 1) | all_w (rep) | `Amb (Dodging)` | Q: `Is the peace process over?` / A: `Who?` | `CNR✗ / CNR✗ / CNR✗` | 極短反問在 `Clarification` 與 `Dodging` 間存標註歧義。 |
| 43 | `tr 946` (626, 1) | all_w (rep) | `Amb (Dodging)` | Q: `...message to women...` / A: `Well, again, I don't know the actual results.` | `CNR✗ / CNR✗ / CNR✗` | 字面 `"don't know"` 屬 `Claims ignorance` 還是 `Dodging` 邊界雜訊。 |
| 44 | `tr 371` (210, 2) | all_w (rep) | `Amb (Dodging)` | Q: `Responsibility for... border` / A: `To roll back what? I'm sorry.` | `CNR✗ / CNR✗ / CNR✗` | 反問澄清 vs 裝傻迴避。 |
| 45 | `tr 1412` (921, 3) | all_w (rep) | `Amb (Dodging)` | Q: `Request for permission to ask a question` / A: `Since you're where?` | `CNR✗ / CNR✗ / CNR✗` | 逐字稿雜訊／互動確認，非實質政治問答。 |
| 46 | `tr 1413` (921, 3) | all_w (rep) | `Amb (Dodging)` | Q: `Request to ask a question before another individua` / A: `Since you're where?` | `CNR✗ / CNR✗ / CNR✗` | 同 Turn 921。資料集問句抽取雜訊。 |
| 47 | `tr 3144` (1885, 1) | all_w (rep) | `CR (Explicit)` | Q: `Request for repetition` / A: `And so I don't know, Jim...` | `CNR✗ / CNR✗ / CNR✗` | 問句標籤錯誤／答非所問雜訊。 |
| 48 | `tr 1543` (997, 1) | hcw (rep) | `Amb (General)` | Q: `Are you coming back to Singapore?` / A: `I would come back gladly...` | `CR✗ / CR✗ / CR✗` | 語氣客套但高信心誤判 `CR`（可能缺明確承諾時間）。 |
| 49 | `tr 2039` (1244, 2) | hcw (rep) | `Amb (General)` | Q: `Do you not believe that Mitch McConnell's statement...` / A: `Yes.` | `CR✗ / CR✗ / CR✗` | **1 詞回答 `"Yes."`**，反向疑問句極性歧義。 |
| 50 | `tr 1685` (1084, 2) | hcw (rep) | `Amb (Implicit)` | Q: `Will you support that deal?` / A: `Yes, we have been involved And this is a short-term deal...` | `CR✗ / CR✗ / CR✗` | 開頭 `"Yes"` 後轉向長期主張，高信心陷阱。 |
| 51 | `tr 2656` (1615, 1) | hcw (rep) | `Amb (Dodging)` | Q: `Is the public plan nonnegotiable?` / A: `Well, that's your question. []` | `CNR✗ / CNR✗ / CNR✗` | 極短閃躲句。 |
| 52 | `tr 299` (164, 2) | hcw (rep) | `Amb (Dodging)` | Q: `Reasons for the shortened duration of the summit` / A: `Yes.` | `CR✗ / CR✗ / CR✗` | **資料集格式異常**（問原因只回 `"Yes."`）。 |
| 53 | `tr 413` (240, 1) | hcw (rep) | `Amb (Implicit)` | Q: `Timeline confirmation` / A: `We'd like to beat that number, yes.` | `CR✗ / CR✗ / CR✗` | 有 `"yes"` 但 `"would like to"` 屬軟性期望。 |
| 54 | `tr 326` (184, 1) | T✓N✗ (rep) | `CR (Explicit)` | Q: `action on China?` / A: `...plenty of action on China... But I'm satisfied.` | `CR✓ / Amb✗ / CR✓` | 明確字詞重複（`L3b` 詞袋強項）。 |
| 55 | `tr 1139` (763, 4) | T✓N✗ (rep) | `Amb (Implicit)` | Q: `Are we enemies?` / A: `No. I think we're going to be strategic partners.` | `Amb✓ / CR✗ / CR✗` | 短句極性與兄弟題共現。 |
| 56 | `tr 184` (98, 3) | T✓N✗ (rep) | `Amb (Dodging)` | Q: `Are the sanctions... finalized or ongoing work?` / A: `The first question first... Nord Stream 2.` | `Amb✓ / CNR✗ / Amb✓` | `L3b` 抓到回答聚焦別題；`RoBERTa` 誤判 `CNR`。 |
| 57 | `tr 2319` (1412, 4) | T✓N✗ (rep) | `CNR (Declining)` | Q: `How does criminal justice reform...` / A: `You stuffed a lot in there, April. [] You know what?` | `CNR✓ / Amb✗ / CNR✓` | 獨特拒答慣用語。 |
| 58 | `tr 1138` (763, 4) | T✓N✗ (rep) | `Amb (Implicit)` | Q: `Are we competitors?` / A: `No. I think we're going to be strategic partners.` | `Amb✓ / CR✗ / CR✗` | 同 Turn 763。 |
| 59 | `tr 532` (326, 1) | T✓N✗ (rep) | `CR (Explicit)` | Q: `Filibuster` / A: `Filibuster. Filibuster. You know, with regard to the filibuster...` | `CR✓ / Amb✗ / CR✓` | 關鍵名詞高頻重複。 |
| 60 | `tr 1300` (819, 3) | N✓T✗ (rep) | `CNR (Claims ign.)` | Q: `Will the next meeting take some time?` / A: `Well, I can't tell you. I mean, it might be soon...` | `CR✗ / CNR✓ / CNR✓` | 神經模型善抓語意不確定／無從告知（非字面 `I don't know`）。 |
| 61 | `tr 1299` (819, 3) | N✓T✗ (rep) | `CNR (Claims ign.)` | Q: `Will the next meeting be soon?` / A: `Well, I can't tell you...` | `CR✗ / CNR✓ / CNR✓` | 同 Turn 819。 |
| 62 | `tr 2598` (1575, 1) | N✓T✗ (rep) | `CNR (Claims ign.)` | Q: `...rule out... she was fired?` / A: `I'm--come on, Jackie, I don't know...` | `Amb✗ / CNR✓ / CNR✓` | 口語打斷仍被 Transformer 精準辨認 `CNR`。 |
| 63 | `tr 1085` (724, 2) | N✓T✗ (rep) | `CNR (Declining)` | Q: `Why hasn't VP Pence followed CDC...` / A: `...he will give you that information.` | `Amb✗ / CNR✓ / CNR✓` | 委婉轉交他人回答（語意拒答）。 |
| 64 | `tr 3432` (2051, 2) | N✓T✗ (rep) | `CNR (Claims ign.)` | Q: `Why was PM Maliki not at...` / A: `Elaine, I have no idea why he wasn't there.` | `Amb✗ / CNR✓ / CNR✓` | 短句 `have no idea`。 |
| 65 | `tr 1136` (762, 2) | N✓T✗ (rep) | `CNR (Declining)` | Q: `Is it possible?` / A: `I don't want to talk about it now...` | `Amb✗ / CNR✓ / CNR✓` | 短問句 + 明確拒絕展開。 |
| 66 | `tr 626` (400, 2) | collapse (rep) | `CR (Explicit)` | Q: `Do you have any details about the shooting?` / A: `No, we—there are no details.` | `CR✓ / CNR✗ / CR✓` | 見展示案例 5。 |
| 67 | `tr 627` (400, 2) | collapse (rep) | `Amb (Implicit)` | Q: `Were they targeting anyone in and around the White House?` / A: `No, we—there are no details.` | `Amb✓ / CNR✗ / Amb✓` | 見展示案例 5。 |
| 68 | `tr 2332` (1416, 3) | collapse (rep) | `Amb (Partial)` | Q: `...Edward Snowden...` / A: `I've got to be careful here, Major, because Mr. Snowden is under indictment...` | `Amb✓ / CNR✗ / CNR✗` | `RoBERTa` 坍縮為 `CNR`。 |
| 69 | `tr 2500` (1517, 3) | collapse (rep) | `CR (Explicit)` | Q: `...conversation... Marine Commandant Amos...` / A: `You know, I don't want to go into detail... Jim Amos expressed the same concerns...` | `Amb✗ / CNR✗ / Amb✗` | 開頭拒答語句但後段其實有回答！ |
| 70 | `tr 1623` (1051, 2) | collapse (rep) | `Amb (Implicit)` | Q: `...stand behind Dr. Ronny Jackson?` / A: `Well, I haven't heard of the particular allegations, but I will tell you he's one of the finest...` | `Amb✓ / CNR✗ / CR✗` | `L3b` 辨識間接背書為 `Amb`。 |
| 71 | `tr 2111` (1285, 2) | false_div (rep) | `Amb (Dodging)` | Q: `Are we talking years? Months?` / A: `I think it's hard to say...` | `Amb✓ / CNR✗ / CNR✗` | 同標回合誤分裂。 |
| 72 | `tr 504` (304, 2) | false_div (rep) | `CNR (Claims ign.)` | Q: `...message to people following this movement.` / A: `Well, I don't know much about the movement...` | `CR✗ / CNR✓ / CR✗` | `RoBERTa` 正確，融合反而被拉偏。 |
| 73 | `tr 2601` (1577, 2) | false_div (rep) | `Amb (General)` | Q: `...call on Israel to declare its nuclear program...` / A: `Let me talk about the United States.` | `CR✗ / CNR✗ / CR✗` | 明顯轉移焦點（`Deflection`/`General`）。 |
| 74 | `tr 2113` (1286, 5) | false_div (rep) | `Amb (Dodging)` | Q: `What were his concerns?` / A: `That's a lot of questions there, Jim...` | `CR✗ / Amb✓ / CR✗` | 5 題超長回合干擾。 |
| 75 | `tr 42` (24, 2) | rank_ok (rep) | `CR (Explicit)` | Q: `...trust the independence and fairness of DOJ?` / A: `Because you notice I have never once...` | `Amb✗ / Amb✗ / Amb✗` | 排序正確指出此題比兄弟題明確，但整體機率偏低判錯。 |
| 76 | `tr 61` (35, 2) | rank_ok (rep) | `CR (Explicit)` | Q: `Would you be running if he wasn't?` / A: `Yes, I think I still would be running...` | `CR✓ / CR✓ / CR✓` | 本題答對但兄弟題誤判造成該回合未全對。 |
| 77 | `tr 65` (37, 2) | rank_ok (rep) | `CR (Explicit)` | Q: `...long-term impact and direct benefits...` / A: `...was your first question...` | `Amb✗ / CR✓ / CR✓` | 明確點出 `"was your first question"`。 |
| 78 | `tr 144` (74, 2) | rank_ok (rep) | `CR (Explicit)` | Q: `...other person backed off...` / A: `No, no, I'm just saying...` | `CR✓ / CR✓ / CR✓` | 本題答對但兄弟題誤判。 |
| 79 | `tr 3403` (2033, 3) | rand | `CR (Explicit)` | Q: `I wonder what your reaction is to that` | `Amb✗ / Amb✗ / Amb✗` | 代名詞 `that` 需上文。 |
| 80 | `tr 570` (356, 1) | rand | `CR (Explicit)` | Q: `Why not just sit down with Democrats personally and cut a deal?` / A: `Because they want $1 trillion...` | `Amb✗ / Amb✗ / Amb✗` | 明確因果句 `"Because..."` 卻因後段政治論述遭全部基模壓成 `Amb`。 |
| 81 | `tr 1271` (800, 2) | rand | `Amb (Implicit)` | Q: `Will all the sanctions... remain?` / A: `They're in place.` | `Amb✓ / CR✗ / CR✗` | 當下存在但未承諾未來是否維持。 |
| 82 | `tr 3178` (1908, 2) | rand | `Amb (Deflection)` | Q: `Would you commit yourself to lobbying...` / A: `...don't think you ought to be concerned about the source...` | `CR✗ / Amb✓ / CR✗` | 轉移焦點，`RoBERTa` 辨識正確。 |
| 83 | `tr 3358` (2008, 2) | rand | `CR (Explicit)` | Q: `...what lessons will you take...` / A: `...analyze that which went wrong.` | `Amb✗ / CR✓ / Amb✗` | `RoBERTa` 抓到回答了教訓內容。 |
| 84 | `tr 3365` (2012, 3) | rand | `Amb (Implicit)` | Q: `...fulfilled that intention?` / A: `Let me answer the first part...` | `CR✗ / Amb✓ / CR✗` | 總統點名分題作答，需兄弟題視野。 |

---

## 四、質性檢視總結

1. **內部模型的典型失分不只是「不懂詞彙」**：在 `Dev 254/297/167`（開玩笑提豬）、`Dev 260`（`"I did, and I'm not telling you who"`）、`Dev 140`（`"No"` 回應的是兄弟題），問題核心在於**語用功能**、**提問範圍切分**與**兄弟題上下文**。
2. **外部 LLM 並非萬能神諭**：在 `Dev 158`、`Dev 125`、`Dev 278`、`Dev 280` 上，外部 LLM 過度保守（`CR→Amb`）、過度推論（`Amb→CR`）或把 `Dodging` 判成 `CNR`；反而是內部多模態融合（`L3b` + Neural）穩穩守住。
3. **資料集自身存在不可忽略的雜訊邊界**：如 `Train 299`（問原因回 `"Yes."`）、`Train 1412/1413`（問能否發問）、`Train 3144`（重複請求），以及 `Dev 212`（`"next year"` vs `"next months"`）與 `Dev 281`（`[inaudible]`），說明即使引入最強 LLM，仍有約 **1%–4%** 的樣本屬於標註或轉錄限制。
