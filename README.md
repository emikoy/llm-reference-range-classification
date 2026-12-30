# LLM Reference Range Classification

Code and data for *Large Language Models for Clinical Laboratory Reference-Range Classification: Effects of Model Scale, Prompt Language, and Contextual Information*.

Given a synthetic laboratory measurement and an explicit reference range, can a language model classify the measurement as **LOW**, **IN**, or **HIGH**? We evaluated 10 models across 39 laboratory tests and 8 prompt conditions. All measurements are synthetic. No patient records were used.

## Where to start

| Goal | Files |
|---|---|
| Inspect the reported results | [Analysis inputs and outputs](data/analysis_result.tar.gz), including tables and figures |
| Recompute the results without running the models | The two archives listed here and [make_paper_all.py](scripts/make_paper_all.py) |
| Inspect individual model responses | [Raw inference logs](data/llm_output.tar.gz) |
| Regenerate the measurements and prompts | [Source data and templates](data/raw/) and the generation scripts below |

## Task and evaluation

For a measurement `x` and inclusive reference range `[l, u]`, the correct label is `LOW` if `x < l`, `IN` if `l ≤ x ≤ u`, and `HIGH` if `x > u`.

Each measurement appears in four conditions in each language (English and Japanese). All prompts include the measurement and both reference limits. The four conditions add neither the test name nor the unit, the unit only, the test name only, or both. We developed the English and Japanese templates in parallel and kept the output labels in English in both languages.

The primary prediction is the label with the highest combined probability at the first generation step. For each label, we sum the probabilities of its token variants with and without a leading space. We evaluate greedy responses separately to assess output format and exact-match accuracy.

The primary accuracy measure gives equal weight to each test–label combination. We generate measurements separately for sex-specific ranges, then pool them under a single `item_id` for each test name. We resample whole tests in the cluster bootstrap.

## Setup

Run the commands from the repository root in a Bash shell. Python 3.10 or later is required for the analysis.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scipy matplotlib openpyxl
```

The analysis and data generation steps do not require a GPU or model weights.

## Recompute tables and figures

Run all commands from the **repository root**. Both conversion scripts read fixed paths relative to the current working directory.

### 1. Extract the archives

In a fresh checkout, extract both archives from the same directory, preserving their stored paths.

```bash
tar -xzf data/llm_output.tar.gz
tar -xzf data/analysis_result.tar.gz
```

The first archive contains the raw model outputs used for Table 2 and for rebuilding the long-format files. The second contains the published long-format files and analysis results. If you plan to rebuild the long-format files from the raw logs, you can skip the second command.

Check that each model directory under `data/processed/logit/` contains both `logits_en.jsonl` and `logits_ja.jsonl`. If the archive uses a different top-level directory, place the model directories under this path before continuing. Unpack any nested log archives first.

```bash
for model in Qwen3-{0.6,1.7,4,8,14,32}B gemma-4-{E2B,E4B,12B,31B}-it; do
  for lang in en ja; do
    file="data/processed/logit/$model/logits_${lang}.jsonl"
    test -s "$file" || echo "Missing or empty file: $file"
  done
done
```

Resolve any missing files before proceeding. The converters warn about missing files and continue, which can produce incomplete results.

### 2. Use the published long-format files or rebuild them

Skip this step if `logit_long_format.jsonl` and `logit_long_format_gemma4.jsonl` are already in the repository root and you want to use the published files.

To rebuild both files from the raw logs, run the following commands. They overwrite any existing long-format files with the same names in the repository root.

```bash
python scripts/long_format.py
python scripts/long_format_gemma4.py
```

Check that both scripts report zero errors. The [Qwen3 converter](scripts/long_format.py) writes `logit_long_format.jsonl` and the [Gemma 4 converter](scripts/long_format_gemma4.py) writes `logit_long_format_gemma4.jsonl`.

### 3. Run the analysis

```bash
python scripts/make_paper_all.py \
  --input logit_long_format.jsonl \
  --gemma-input logit_long_format_gemma4.jsonl \
  --raw-dir data/processed/logit \
  --item-name-map data/raw/item_names.csv \
  --output-dir paper_results_recomputed
```

The script writes family-specific results under `paper_results_recomputed/qwen3/` and `paper_results_recomputed/gemma4/`, along with combined outputs under `paper_results_recomputed/`. Add `--boundary-only` to generate only the supplementary boundary analyses (Tables S4 and S5). See `python scripts/make_paper_all.py --help` for additional options.

## Regenerate the evaluation data

The reference limits come from the [University of Tokyo Hospital laboratory reference table](https://www.h.u-tokyo.ac.jp/patient/kensa/saiketu/pdf/ketueki.pdf) (in Japanese, revised July 2024). The repository includes the [input workbook](data/raw/UTH_labtest_ref.xlsx) and the [generated measurements](data/raw/data.jsonl).

```bash
mkdir -p work
python scripts/generate_range_comparison_data.py \
  data/raw/UTH_labtest_ref.xlsx work/data.jsonl \
  --max-per-class 90 --include-exact-boundaries
cmp work/data.jsonl data/raw/data.jsonl
```

Both options are needed to reproduce the distributed file. The generation limit applies to each class within each reference range.

| Stage | Tests | Measurements |
|---|---:|---:|
| Generated data | 43 | 6,459 |
| After excluding three tests with fewer than six distinct values in at least one class | 40 | 6,429 |
| After excluding the prothrombin time ratio, which has no unit | 39 | 6,363 |

The analysis script excludes all four tests. To generate prompts for the final evaluation set only, apply the same exclusions before expanding the templates.

```bash
python - <<'PY'
import json
from collections import Counter
from pathlib import Path

excluded = {"総ビリルビン", "直接ビリルビン", "赤沈", "プロトロンビン時間（比）"}
source = Path("data/raw/data.jsonl")
rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
rows = [row for row in rows if row["item_ja"] not in excluded]
assert len({row["item_ja"] for row in rows}) == 39
assert Counter(row["expected_label"] for row in rows) == {"LOW": 2121, "IN": 2121, "HIGH": 2121}
with Path("work/evaluation.jsonl").open("w", encoding="utf-8") as out:
    for row in rows:
        print(json.dumps(row, ensure_ascii=False), file=out)
PY

for lang in en ja; do
  python scripts/make_prompt.py \
    --input work/evaluation.jsonl \
    --templates "data/raw/prompt_template_${lang}.jsonl" \
    --output "work/prompts_${lang}.jsonl"
done
wc -l work/prompts_*.jsonl
```

Expected counts are 25,452 prompts per language, 50,904 per model, and 509,040 across all 10 models.

## Run inference (optional)

We used PyTorch 2.13.0 and Transformers 5.14.0 with thinking disabled. Install PyTorch for your hardware, along with Transformers, `accelerate`, and `tqdm`. Ensure you have access to the selected model's weights.

| Model family | Hugging Face model IDs |
|---|---|
| Qwen3 | `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `Qwen/Qwen3-14B`, `Qwen/Qwen3-32B` |
| Gemma 4 | `google/gemma-4-E2B-it`, `google/gemma-4-E4B-it`, `google/gemma-4-12B-it`, `google/gemma-4-31B-it` |

The example below runs Qwen3-0.6B with first-step scores and greedy generation only. Use a fresh checkout or back up existing logs first. This example writes to the same paths as the published logs.

```bash
mkdir -p data/processed/logit/Qwen3-0.6B
for lang in en ja; do
  python scripts/logit.py \
    --input "work/prompts_${lang}.jsonl" \
    --output "data/processed/logit/Qwen3-0.6B/logits_${lang}.jsonl" \
    --model Qwen/Qwen3-0.6B \
    --use-chat-template --no-run-sampling \
    --device auto --dtype auto
done
```

For a full rerun, repeat the example for each model, changing both the model ID and the output directory. Use the directory names in step 1, then repeat steps 2 and 3 to analyze the new logs.

## Citation

Please use [CITATION.cff](CITATION.cff) to cite this repository.

## License

The source code is licensed under the [MIT License](LICENSE). The datasets are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), except where otherwise noted.
