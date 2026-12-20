# CLARITY Phase 5｜LLM 介入實驗執行腳本

> 完整設計與研究問題請見 [CLARITY_Phase5_LLM_Intervention_Design.md](../../reports/CLARITY_Phase5_LLM_Intervention_Design.md)。
>
> **安全與資料規範**：
> - `outputs/phase5_llm/local_cache/` 已加入 `.gitignore`，禁止提交含逐字稿的 LLM 原始回覆。
> - 官方 `Eval`（237 筆）保持鎖定，本腳本僅接受 `--split dev`（或未來訓練路由器用的 `--split train`）。
> - API Key 只從環境變數 `VLLM_API_KEY` 或 `~/.config/lab-llm/api-key` 讀取，不寫死於程式碼。

## 1. 啟動本地 vLLM 伺服器（固定 `qwen3.5-9b`）

```bash
source ~/NAS2/cthou/llm/shell.rc
llm gpu
llm serve qwen3.5-9b --gpu 0 --auto-port
# 記下啟動後顯示的 port（預設 8768）
```

## 2. 5 回合煙霧測試（Smoke Test）

```bash
PY=/tmp/venv-clarity-em/bin/python
$PY experiments/phase5_llm/run_experiment.py --exp exp3_evidence --split dev --limit 5 --base-url http://127.0.0.1:8768/v1
```

## 3. CPU Dry-Run（零 GPU 驗證管線）

```bash
$PY experiments/phase5_llm/run_experiment.py --exp exp3_evidence --split dev --dry-run --evaluate
```

## 4. 正式 Round-1 控制變因實驗（全部同步回報 Dev 308 ＋ Disjoint-190）

```bash
BASE="http://127.0.0.1:8768/v1"
$PY experiments/phase5_llm/run_experiment.py --exp exp1_direct    --split dev --base-url "$BASE" --evaluate
$PY experiments/phase5_llm/run_experiment.py --exp exp2_joint     --split dev --base-url "$BASE" --evaluate
$PY experiments/phase5_llm/run_experiment.py --exp exp3_evidence  --split dev --base-url "$BASE" --evaluate
$PY experiments/phase5_llm/run_experiment.py --exp exp5_judge     --split dev --base-url "$BASE" \
  --prior-exp3-cache outputs/phase5_llm/local_cache/exp3_evidence_dev_qwen3.5-9b.jsonl --evaluate
$PY experiments/phase5_llm/run_experiment.py --exp exp6_multirole --split dev --base-url "$BASE" --evaluate
```
